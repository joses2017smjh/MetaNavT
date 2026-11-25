"""Agent loops against single-shot RAG, with open LLMs as the policy (M47).

    python -m app.eval.agent_loops --design-findings --bootstrap-sim     # CPU, outcome-free: agent_loops_design.json

PLAN.md rows 2.1 (the retrieval loop) and 8 (Deep Research) say the two loops are built and their answers are not
evaluated. This module measures them against single-shot RAG on fixture v1's 34 multi-step questions, with an open
LLM (Ollama) in the answer slot and, in the "+llm" arms, at the loop's own nodes (app/agent/llm_nodes.py). The bar,
the arms, the prompts, the label rule and the verdict list were declared before any M47 output existed and are fixed
in git by bench/prereg/agent_loops.md (F1, appended once at F2 with the pilot-decided values); this module's
constants are checked against that file by tests/eval/test_agent_loops.py.

Six arms share one search function, search(q) = prefer_current(index.retrieve(q, k=50).hits, clusters, q), over the
jury configuration (app/eval/llm_eval.py DEFAULT_CONFIG), and one answer prompt (app/agent/generate.py build_prompt)
with `n` passed explicitly:

  single-shot          one search, the top 8 shown (n = 8): the parent
  single-shot-wide     DeepResearchAgent(n_queries=1, llm=None): every scratchpad item shown (n = len(shown))
  retrieval-loop       RetrievalAgent as built (overlap grader, path-token rewriter), shared search, n = 8
  retrieval-loop+llm   the LLM grades the last search's top 8 and rewrites the query (2 to 6 calls), n = 8
  deep-research        DeepResearchAgent as built (heuristic expansion), every scratchpad item shown
  deep-research+llm    DeepResearchAgent with the LLM writing the alternative queries, every scratchpad item shown

The declared primary (V0) is deep-research+llm minus single-shot-wide with qwen3.5:27b (reasoning off), pass^1 over
trials 1 to 5 on the 34 multi-step questions: the one comparison that separates "the agent's searching helps" from
"more context helps". VERDICTS lists all 42 declared comparisons; every one but V0 and R0 is exploratory and not
corrected for multiplicity.

Outcome-free CPU commands committed with the bar (F1):
- `--design-findings` recomputes the findings the brief was designed on (hash embedder, no reranker, router on, plus
  the committed jury_v3 files): how often the loops act as built, how much context each arm shows, the staleness gap
  in llm_eval's answer context, the headroom in the committed gpt-oss:120b verdicts, exact match against the judge on
  single-value multi-step golds, and where the fixture-written expander rule fires.
- `--bootstrap-sim` measures the declared verdict rule's error at n = 34 with mostly-zero deltas (deterministic
  cases, simulated nulls and alternatives), beside an exact paired sign-flip test.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import statistics
import sys
from collections import Counter
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.agent import llm_nodes
from app.agent.deep_research import DeepResearchAgent, expand_queries
from app.agent.generate import OllamaGenerator, sources_block
from app.agent.retrieval_loop import RetrievalAgent
from app.eval.gold import GoldQuestion, load_gold
from app.eval.harness import _paths_from_hits, _retrieve, project_root
from app.eval.index_loader import build_index
from app.eval.judge import exact_match_label
from app.eval.latency import StageTimer
from app.eval.llm_eval import DEFAULT_CONFIG, TOP_N
from app.eval.provenance import command_line, git_sha, git_state, run_provenance, scrub
from app.eval.report import verdict as verdict_word
from app.eval.rerank_arms import split_questions
from app.eval.stats import DEFAULT_N_BOOT, DEFAULT_SEED, RNG_NAME, mean_ci, resample_indices
from app.graph.staleness import cluster_versions, prefer_current
from app.rl.results import gold_form
from app.rl.reward import normalise

PREREG = "bench/prereg/agent_loops.md"
DESIGN_FILE = "bench/results/agent_loops_design.json"
JURY_V3_JUDGE = "bench/results/jury_v3_judge_gpt-oss-120b.json"
JURY_V3_SETS = {"qwen3.5:27b reasoning off": "bench/results/jury_v3_answers_qwen3.5-27b_think-off.json",
                "gemma4:26b default reasoning": "bench/results/jury_v3_answers_gemma4-26b.json"}

# ---- the arms --------------------------------------------------------------------------------------------------
ARMS = ("single-shot", "single-shot-wide", "retrieval-loop", "retrieval-loop+llm", "deep-research", "deep-research+llm")
LLM_POLICY_ARMS = ("retrieval-loop+llm", "deep-research+llm")
AS_BUILT_ARMS = ("retrieval-loop", "deep-research")
LOOP_ARMS = ("retrieval-loop", "retrieval-loop+llm", "deep-research", "deep-research+llm")
P1_ARMS = ("single-shot", "single-shot-wide", "retrieval-loop+llm", "deep-research+llm")
CONTROL = {"deep-research+llm": "single-shot-wide", "deep-research": "single-shot-wide"}  # context-matched controls
PARENT = "single-shot"
ARM_N = {"single-shot": TOP_N, "retrieval-loop": TOP_N, "retrieval-loop+llm": TOP_N}  # the others: n = len(shown)
AS_BUILT_LABEL = "as built: heuristic nodes with keyword rules written for this fixture (PLAN row 8), the LLM only in the answer slot"
SEARCH_K = 50
MAX_ITERS = 3  # RetrievalAgent as built
SCRATCHPAD_TOKENS = 2048  # DeepResearchAgent as built
DEEP_N_QUERIES = 3

# ---- questions -------------------------------------------------------------------------------------------------
MULTI_STEP = ("aggregation", "comparative", "conditional", "multi_hop")
SIMPLE = "simple_factual"
BAR_POPULATION = "multi_step"  # the 34 multi-step questions of fixture v1
FALLBACK_POPULATION = "multi_step_single_value"  # judge failed its gates: the 19 single-value multi-step golds
SF_POPULATION = "simple_factual"
P1_POPULATION = "p1_templates"
DEV_SEEDS = (201, 202)
REPLICATION_SEEDS = (101, 102, 103, 104)
M44_TRAINING_SEEDS = tuple(range(1, 33))
PILOT_PER_CORPUS = 10  # the first 10 multi-step questions in gold order of each dev corpus
PILOT_TRIALS = (0, 1)

# ---- label rules -----------------------------------------------------------------------------------------------
BAR_LABEL_RULE = "bar"
LABEL_RULES = {
    "bar": ("correct under the bar's rule: bounded exact match (judge.exact_match_label, bounded=True) on simple_factual; "
            "the gated judge's correctness verdict (gpt-oss:120b, judge.correctness_prompt) on every other category; "
            "failures (model-side failures, uncited answers, loop refusals, NOT IN SOURCES alone) score 0 and stay in "
            "the denominator; partial counts 0"),
    "em_bounded": "bounded exact match (judge.exact_match_label, bounded=True)",
    "judge_with_em_on_single_value": ("the bar's rule with the judge's label replaced by bounded exact match on the 19 "
                                      "single-value multi-step golds (label sensitivity, E rows)"),
    "bar_rule_neutralised": ("the bar's rule, with every deep-research+llm episode that ran a rule-written query "
                             "(rule-id, rule-current) given its control's success for that (question, trial) (N rows)"),
}
FALLBACK_LABEL_RULE = "em_bounded"
FALLBACK_LABEL = "judge failed its gate; a smaller population whose label under-credits paraphrase"

# ---- models and sampling (resolved before the pilot; bench/prereg/agent_loops.md) -----------------------------------
OLLAMA_VERSION = "0.40.16"
MODELS = {
    "qwen3.5:27b": {"key": "Q", "stage": "P0", "think": False, "digest_prefix": "64ae5b1d651f",
                    "params_blob": "sha256:9371364b27a52acac9d87f88bd93c9db1174d8d6ec57f6888925cdc1788871ff",
                    "params": {"presence_penalty": 1.5, "temperature": 1, "top_k": 20, "top_p": 0.95},
                    "hf_repo": "Qwen/Qwen3.5-27B", "hf_revision": "81a287ca484a5e71148f5beb7f367bb5286d70f9"},
    "gemma4:26b": {"key": "G", "stage": "P0", "think": False, "digest_prefix": "001e5dafc3c7",
                   "params_blob": "sha256:2365fbb6d97bf654fdda0353b7505baa2254c662122cff0f153e4b47e6220ded",
                   "params": {"draft_num_predict": 3, "temperature": 1, "top_k": 64, "top_p": 0.95},
                   "hf_repo": "google/gemma-4-26B-A4B-it", "hf_revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"},
    "qwen3.5:122b": {"key": "X", "stage": "P2", "think": False, "digest_prefix": "8b9d11d807c5",
                     "params_blob": "sha256:f6417cb1e26962991f8e875a93f3cb0f92bc9b4955e004881251ccbf934a19d2",
                     "params": {"temperature": 1, "top_k": 20, "top_p": 0.95},
                     "hf_repo": "Qwen/Qwen3.5-122B-A10B", "hf_revision": "dc4d348443bc740c68e2d77492492c11606384d5"},
}
MODEL_BY_KEY = {v["key"]: k for k, v in MODELS.items()}
JUDGE_MODEL = "gpt-oss:120b"
JUDGE_DIGEST_PREFIX = "714d86958b6e"
JUDGE_THREADS = 16
SAMPLING_KEYS = ("temperature", "top_k", "top_p", "min_p", "presence_penalty", "repeat_penalty")
# Trials 1 to 5: every key sent explicitly on every call (grader, rewriter, expander, answer), seed = the trial.
# Precedence key by key: the pinned card's non-thinking (instruct) recommendation, else the params blob, else neutral.
SAMPLED_OPTIONS = {
    "qwen3.5:27b": {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0},
    "gemma4:26b": {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0},
    "qwen3.5:122b": {"temperature": 0.7, "top_k": 20, "top_p": 0.8, "min_p": 0.0, "presence_penalty": 1.5, "repeat_penalty": 1.0},
}
SAMPLED_SOURCES = {
    "qwen3.5:27b": dict.fromkeys(SAMPLING_KEYS, "card"),
    "gemma4:26b": {"temperature": "card", "top_k": "card", "top_p": "card", "min_p": "neutral", "presence_penalty": "neutral",
                   "repeat_penalty": "neutral"},
    "qwen3.5:122b": dict.fromkeys(SAMPLING_KEYS, "card"),
}
TRIAL0_OPTIONS = {"temperature": 0, "seed": 0}  # the committed request; the params blob fills the other keys
TRIALS = (0, 1, 2, 3, 4, 5)
SAMPLED_TRIALS = (1, 2, 3, 4, 5)
NODE_NUM_PREDICT = 256  # grader, rewriter and expander calls (not under gemma's reasoning-on branch); answers: none
CLIENT_TIMEOUT_S = 600.0
MAX_ERRORS_IN_A_ROW = 5


def request_options(model: str, trial: int, *, node: bool, reasoning_on_branch: bool = False) -> dict[str, Any]:
    """The `options` one call sends: trial 0 the committed request, trials 1 to 5 every sampling key and seed = trial;
    node calls (grader, rewriter, expander) also carry num_predict, except under gemma's reasoning-on branch."""
    opts = dict(TRIAL0_OPTIONS) if trial == 0 else {**SAMPLED_OPTIONS[model], "seed": trial}
    if node and not reasoning_on_branch:
        opts["num_predict"] = NODE_NUM_PREDICT
    return opts


# ---- the verdict list (N = 42, fixed before any run) ------------------------------------------------------------
EXPLORATORY_LABEL = "exploratory: one of {n} declared comparisons, not corrected for multiplicity"
MARGINS = {"equivalence": 0.10, "harm": -0.05}


def _verdict_rows() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []

    def add(vid, a, b, model_key, population, statistic, label_rule, stage, role):
        m = MODEL_BY_KEY[model_key]
        rows.append({"id": vid, "stage": stage, "config": f"{a}@{m}", "reference": f"{b}@{m}", "arm": a, "reference_arm": b,
                     "model": m, "population": population, "metric": "success", "statistic": statistic,
                     "label_rule": label_rule, "role": role})

    MS, SF = BAR_POPULATION, SF_POPULATION
    add("V0", "deep-research+llm", "single-shot-wide", "Q", MS, "pass^1", "bar", "P0", "primary")
    for i, (a, k) in enumerate([(a, k) for k in ("Q", "G") for a in LLM_POLICY_ARMS], start=1):
        add(f"S1.{i}", a, PARENT, k, MS, "pass^1", "bar", "P0", "exploratory")
    add("S2", "deep-research+llm", "single-shot-wide", "G", MS, "pass^1", "bar", "P0", "exploratory")
    for i, k in enumerate(("Q", "G"), start=1):
        add(f"S3.{i}", "single-shot-wide", PARENT, k, MS, "pass^1", "bar", "P0", "exploratory")
    for i, (a, b, k) in enumerate([(a, b, k) for k in ("Q", "G") for a, b in (("retrieval-loop+llm", "retrieval-loop"),
                                                                             ("deep-research+llm", "deep-research"))], start=1):
        add(f"S4.{i}", a, b, k, MS, "pass^1", "bar", "P0", "exploratory")
    for i, (a, k) in enumerate([(a, k) for k in ("Q", "G") for a in LOOP_ARMS], start=1):
        add(f"S5.{i}", a, PARENT, k, SF, "pass^1", "em_bounded", "P0", "exploratory")
    for i, (a, k) in enumerate([(a, k) for k in ("Q", "G") for a in LLM_POLICY_ARMS], start=1):
        add(f"S6.{i}", a, PARENT, k, MS, "pass^5", "bar", "P0", "exploratory")
    add("E.1", "deep-research+llm", "single-shot-wide", "Q", MS, "pass^1", "judge_with_em_on_single_value", "P0", "sensitivity")
    for i, (a, k) in enumerate([(a, k) for k in ("Q", "G") for a in LLM_POLICY_ARMS], start=2):
        add(f"E.{i}", a, PARENT, k, MS, "pass^1", "judge_with_em_on_single_value", "P0", "sensitivity")
    add("N.1", "deep-research+llm", "single-shot-wide", "Q", MS, "pass^1", "bar_rule_neutralised", "P0", "sensitivity")
    for i, k in enumerate(("Q", "G"), start=2):
        add(f"N.{i}", "deep-research+llm", PARENT, k, MS, "pass^1", "bar_rule_neutralised", "P0", "sensitivity")
    add("R0", "deep-research+llm", "single-shot-wide", "Q", P1_POPULATION, "pass^1", "bar", "P1", "replication of the primary")
    for i, a in enumerate(LLM_POLICY_ARMS, start=1):
        add(f"R1.{i}", a, PARENT, "Q", P1_POPULATION, "pass^1", "bar", "P1", "exploratory")
    add("X0", "deep-research+llm", "single-shot-wide", "X", MS, "pass^1", "bar", "P2", "exploratory")
    for i, a in enumerate(LLM_POLICY_ARMS, start=1):
        add(f"X1.{i}", a, PARENT, "X", MS, "pass^1", "bar", "P2", "exploratory")
    for i, a in enumerate(LOOP_ARMS, start=1):
        add(f"X5.{i}", a, PARENT, "X", SF, "pass^1", "em_bounded", "P2", "exploratory")
    n = len(rows)
    for r in rows:
        if r["role"] not in ("primary", "replication of the primary"):
            r["label"] = EXPLORATORY_LABEL.format(n=n)
        else:
            r["label"] = "the bar declared before any run" if r["role"] == "primary" else "replication of the declared primary"
    return rows


VERDICTS = _verdict_rows()
N_DECLARED = len(VERDICTS)


def plan_filter(rows: Sequence[dict], bar_population: str = BAR_POPULATION, bar_label_rule: str = BAR_LABEL_RULE) -> list[dict]:
    """The verdicts PLAN.md reads (tests/eval/test_plan_status.py): pass^1 success on the bar's population under the
    bar's label rule, stages P0 and P2, computed. One per (config, reference)."""
    return [r for r in rows if r["metric"] == "success" and r["statistic"] == "pass^1" and r["population"] == bar_population
            and r["label_rule"] == bar_label_rule and r["stage"] in ("P0", "P2") and r.get("status", "computed") == "computed"]


# ---- statistics ------------------------------------------------------------------------------------------------
WORDS = {"above zero": "win", "below zero": "loss", "covers zero": "tie"}


def interval_word(lo: float, hi: float) -> str:
    """The stored word from the raw, unrounded bounds: above zero when lo > 0 strictly, below zero when hi < 0
    strictly, covers zero otherwise (a bound of exactly 0.0 covers zero)."""
    return verdict_word({"lo": float(lo), "hi": float(hi)})


def sign_flip_p(deltas: Sequence[float], units: int) -> float:
    """Exact two-sided paired sign-flip p: P(|S| >= |s_obs|), S the sum of the per-question deltas with independent
    random signs. Deltas are multiples of 1/units (units = the scores averaged per question), so S is computed in
    integer units by convolution (exact integer counts over 2^m sign patterns, m the non-zero deltas)."""
    d = np.asarray(deltas, dtype=float) * units
    ints = np.rint(d).astype(np.int64)
    if not np.allclose(d, ints, atol=1e-6):
        raise ValueError(f"deltas are not multiples of 1/{units}")
    nz = [abs(int(x)) for x in ints if x != 0]
    s_obs = abs(int(ints.sum()))
    if not nz:
        return 1.0
    total = sum(nz)
    counts = np.zeros(2 * total + 1, dtype=np.int64)
    counts[total] = 1
    for a in nz:
        shifted = np.zeros_like(counts)
        shifted[: len(counts) - a] += counts[a:]   # -a
        shifted[a:] += counts[: len(counts) - a]   # +a
        counts = shifted
    values = np.arange(-total, total + 1)
    return float(counts[np.abs(values) >= s_obs].sum()) / float(2 ** len(nz))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> dict[str, float]:
    if n == 0:
        return {"rate": None, "lo": None, "hi": None, "n": 0}
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return {"rate": round(p, 4), "lo": round(centre - half, 4), "hi": round(centre + half, 4), "k": k, "n": n}


def _r(x: float, digits: int = 4) -> float:
    return round(float(x), digits) + 0.0


# ---- the bootstrap simulation (declared spec; outcome-free) -------------------------------------------------------
SIM_N = 34
SIM_TRIALS = 5
SIM_REPLICATES = 2000
SIM_SEED = 1
SIM_SATURATED = (14, 20, 26)
SIM_DELTAS = (0.1, 0.2, 0.3)
SIM_DETERMINISTIC_K = (1, 2, 3, 4, 5, 6)
SIM_ALPHA = 0.05
SIM_SPEC = {
    "n": SIM_N, "trials_per_arm": SIM_TRIALS, "replicates": SIM_REPLICATES, "simulation_rng": f"numpy.random.RandomState({SIM_SEED})",
    "bootstrap": {"rng": RNG_NAME, "seed": DEFAULT_SEED, "n_boot": DEFAULT_N_BOOT, "matrix": "resample_indices(34), shared"},
    "saturated": list(SIM_SATURATED), "alternative_deltas": list(SIM_DELTAS),
    "draw_order": ("one RandomState(1) for the whole simulation; nulls for s = 14, 20, 26, then alternatives for delta = 0.1, "
                   "0.2, 0.3, each over s = 14, 20, 26; per replicate: p for the non-saturated questions (the last n - s "
                   "positions; the first s have p = 1) as uniform(size=n - s), then the control's n x 5 uniforms, then the "
                   "treatment's n x 5 uniforms; a trial succeeds when its uniform < p; the treatment's p is min(1, p + delta) "
                   "on the non-saturated questions under an alternative"),
    "interval_rule": "percentile bootstrap of the mean per-question delta; a false verdict is a word other than 'covers zero'",
    "sign_flip": f"exact two-sided sign-flip p over the per-question deltas in units of 1/5; reject at p <= {SIM_ALPHA}",
}


def _sim_case(deltas: np.ndarray, idx: np.ndarray) -> dict[str, Any]:
    mean, lo, hi = mean_ci(deltas, idx)
    return {"delta": _r(mean), "lo": _r(lo), "hi": _r(hi), "word": interval_word(lo, hi), "sign_flip_p": _r(sign_flip_p(deltas, SIM_TRIALS), 6)}


def bootstrap_sim() -> dict[str, Any]:
    idx = resample_indices(SIM_N)
    out: dict[str, Any] = {"spec": SIM_SPEC, "deterministic": [], "nulls": [], "alternatives": []}
    for step in (1.0, 0.2):
        for k in SIM_DETERMINISTIC_K:
            d = np.zeros(SIM_N)
            d[:k] = step
            out["deterministic"].append({"k": k, "per_question_delta": step, **_sim_case(d, idx)})
    rng = np.random.RandomState(SIM_SEED)

    def scenario(s: int, delta: float) -> dict[str, Any]:
        words: Counter = Counter()
        flips = flips_pos = 0
        for _ in range(SIM_REPLICATES):
            p = np.ones(SIM_N)
            p[s:] = rng.uniform(size=SIM_N - s)
            pt = p.copy()
            if delta:
                pt[s:] = np.minimum(1.0, p[s:] + delta)
            c = (rng.uniform(size=(SIM_N, SIM_TRIALS)) < p[:, None]).mean(axis=1)
            t = (rng.uniform(size=(SIM_N, SIM_TRIALS)) < pt[:, None]).mean(axis=1)
            d = t - c
            mean, lo, hi = mean_ci(d, idx)
            words[interval_word(lo, hi)] += 1
            if sign_flip_p(d, SIM_TRIALS) <= SIM_ALPHA:
                flips += 1
                flips_pos += int(d.sum() > 0)
        n = SIM_REPLICATES
        row = {"saturated": s, "delta": delta, "words": {w: words.get(w, 0) for w in WORDS}}
        if delta:
            row["interval_win_rate"] = wilson(words.get("above zero", 0), n)
            row["interval_loss_rate"] = wilson(words.get("below zero", 0), n)
            row["sign_flip_detection_rate"] = wilson(flips_pos, n)
        else:
            row["interval_false_verdict_rate"] = wilson(n - words.get("covers zero", 0), n)
            row["sign_flip_false_rate"] = wilson(flips, n)
        return row

    for s in SIM_SATURATED:
        out["nulls"].append(scenario(s, 0.0))
    for delta in SIM_DELTAS:
        for s in SIM_SATURATED:
            out["alternatives"].append(scenario(s, delta))
    return out


# ---- the gate-2 sanity sets (built from the frozen gold file only) ---------------------------------------------------
def gold_parts(text: str) -> list[str]:
    """Parts of a gold answer: split on ";" then ",", compared after app/rl/reward.py normalise."""
    return [normalise(p) for semi in (text or "").split(";") for p in semi.split(",") if p.strip()]


def truncated_gold(text: str) -> str | None:
    """The gold with its last ";"-part removed (its last ","-part if there is no ";"); None for a one-part gold."""
    if len(gold_parts(text)) < 2:
        return None
    sep = ";" if ";" in text else ","
    return text[: text.rfind(sep)].rstrip()


def sanity_sets(gold: Sequence[GoldQuestion]) -> dict[str, Any]:
    """Gate 2's constructed answers for the non-simple questions: the gold verbatim (correct), the truncated gold (not
    correct), the next same-category gold sharing no part (not correct), and the over-inclusion set (gold plus one
    donor part; reported, not gated)."""
    non_simple = [q for q in gold if q.category != SIMPLE]
    by_cat: dict[str, list[GoldQuestion]] = {}
    for q in non_simple:
        by_cat.setdefault(q.category, []).append(q)
    sets: dict[str, list[dict]] = {"verbatim": [], "truncated": [], "donor": [], "over_inclusion": []}
    skipped = {"truncated_one_part": [], "donor_none": []}
    for q in non_simple:
        sets["verbatim"].append({"id": q.id, "answer": q.answer, "constructed": "correct"})
        t = truncated_gold(q.answer)
        if t is None:
            skipped["truncated_one_part"].append(q.id)
        else:
            sets["truncated"].append({"id": q.id, "answer": t, "constructed": "not correct"})
        peers = by_cat[q.category]
        i = peers.index(q)
        mine = set(gold_parts(q.answer))
        donor = None
        for j in range(1, len(peers)):
            cand = peers[(i + j) % len(peers)]
            if not mine & set(gold_parts(cand.answer)):
                donor = cand
                break
        if donor is None:
            skipped["donor_none"].append(q.id)
            continue
        sets["donor"].append({"id": q.id, "answer": donor.answer, "donor": donor.id, "constructed": "not correct"})
        first = [p.strip() for semi in donor.answer.split(";") for p in semi.split(",") if p.strip()][0]
        sets["over_inclusion"].append({"id": q.id, "answer": f"{q.answer}; {first}", "donor": donor.id, "constructed": "reported"})
    return {"n_questions": len(non_simple), "sets": sets, "skipped": skipped,
            "counts": {k: len(v) for k, v in sets.items()}, "n_truncated": len(sets["truncated"]),
            "truncated_correct_allowed": len(sets["truncated"]) // 10}


# ---- design findings (CPU, hash embedder, no reranker, router on) --------------------------------------------------
def _median(xs: Sequence[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def search_fn(index, clusters):
    """The shared search: prefer_current over index.retrieve(q, k=50), staleness Tier 1 applied with the query."""
    def search(q: str):
        return prefer_current(index.retrieve(q, k=SEARCH_K).hits, clusters, q)
    return search


def design_findings(root: Path | None = None) -> dict[str, Any]:
    root = root or project_root()
    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    ms = [q for q in gold if q.category in MULTI_STEP]
    cfg = replace(DEFAULT_CONFIG, embedder="hash", reranker="overlap", enable_rerank=False)
    index = build_index(root / "bench" / "corpus" / "files", embedder_name=cfg.embedder, retrieve_k=cfg.retrieve_k,
                        rerank_n=cfg.rerank_n, enable_router=cfg.enable_router, enable_rerank=cfg.enable_rerank,
                        reranker=cfg.reranker, chunk_strategy=cfg.chunk_strategy)
    clusters = cluster_versions(index.chunks)
    search = search_fn(index, clusters)
    out: dict[str, Any] = {"configuration": {"embedder": "hash (fallback: not bge-small)", "reranker": "none (enable_rerank False)",
                                             "router": True, "staleness_tier1": True,
                                             "why": "outcome-free design reads on a CPU; the run uses bge-small and bge-reranker-v2-m3"}}

    # finding 2: the retrieval loop as built almost never loops
    agent = RetrievalAgent(index)
    iters: dict[str, int] = {}
    n_rel: dict[str, int] = {}
    for q in gold:
        ans = agent.run(q.question)
        iters[q.id] = ans.iterations
        grades = [e.payload["n_relevant"] for e in ans.events if e.step == "grade_relevance"]
        n_rel[q.id] = grades[-1]
    by_cat = {q.id: q.category for q in gold}
    out["finding_2_retrieval_loop_iterations"] = {
        "distribution": dict(sorted(Counter(iters.values()).items())),
        "one_iteration": sum(1 for v in iters.values() if v == 1), "n": len(iters),
        "more_than_one_by_category": dict(Counter(by_cat[i] for i, v in iters.items() if v > 1)),
        "multi_step_iterated": sum(1 for q in ms if iters[q.id] > 1),
        "median_graded_relevant_last_search": _median(list(n_rel.values())),
        "evidence": "replaced, not accumulated: the answer is built from the last search's hits (retrieval_loop.py)",
    }

    # finding 3: what the answer step sees
    deep = DeepResearchAgent(index)
    pads: dict[str, dict] = {}
    for q in gold:
        ans = deep.run(q.question)
        pad = [e.payload for e in ans.events if e.step == "scratchpad"]
        pads[q.id] = pad[0] if pad else {"n": 0, "tokens": 0}
    gen_defaults = inspect.signature(OllamaGenerator.__init__).parameters
    sb_defaults = inspect.signature(sources_block).parameters
    q097 = next((q for q in gold if q.id == "q097"), None)
    out["finding_3_context"] = {
        "ollama_generator_n_sources_default": gen_defaults["n_sources"].default,
        "sources_block_max_chars_default": sb_defaults["max_chars"].default,
        "scratchpad_token_budget": SCRATCHPAD_TOKENS,
        "deep_research_scratchpad_median_items_by_category": {
            c: _median([pads[q.id]["n"] for q in gold if q.category == c]) for c in sorted({q.category for q in gold})},
        "deep_research_scratchpad_median_tokens_by_category": {
            c: _median([pads[q.id]["tokens"] for q in gold if q.category == c]) for c in sorted({q.category for q in gold})},
        "aggregation_gold_files": {"min": min(len(q.relevant_paths) for q in gold if q.category == "aggregation"),
                                   "max": max(len(q.relevant_paths) for q in gold if q.category == "aggregation")},
        "q097_heuristic_expansion_distinct": len({x.lower() for x in expand_queries(q097.question, 3)}) if q097 else None,
    }

    # finding 4: llm_eval's answer context is pre-staleness; the shared search reproduces _retrieve's paths
    same_paths = differ_top8 = 0
    differ_ids: list[str] = []
    for q in gold:
        paths, payload = _retrieve(index, q.question, cfg, StageTimer(), clusters, None)
        pre8 = [h.chunk.chunk_id for h in (payload.hits if hasattr(payload, "hits") else payload)[:TOP_N]]
        hits = search(q.question)
        same_paths += int(_paths_from_hits(hits) == paths)
        if [h.chunk.chunk_id for h in hits[:TOP_N]] != pre8:
            differ_top8 += 1
            differ_ids.append(q.id)
    out["finding_4_staleness_context"] = {
        "shared_search_reproduces_retrieve_paths": same_paths, "n": len(gold),
        "top8_chunks_differ_from_pre_staleness": differ_top8, "differ_ids": differ_ids,
        "defect": ("harness._retrieve applies prefer_current to a local hits list and returns `result`, whose .hits it never "
                   "updates: its paths are post-staleness, the hits llm_eval hands its generator are pre-staleness"),
    }

    # findings 5 and 6: headroom and exact match against the judge, from the committed gpt-oss:120b verdicts
    judge = json.loads((root / JURY_V3_JUDGE).read_text())
    split_train, split_test = split_questions(gold)
    held_out = {gold[i].id for i in split_test} & {q.id for q in ms}
    gold_by_id = {q.id: q for q in gold}
    headroom: dict[str, Any] = {}
    em_vs_judge: dict[str, Any] = {}
    for name, rel in JURY_V3_SETS.items():
        aset = next(s for s in judge["answer_sets"] if s["file"] == rel)
        rows = {r["id"]: r for r in aset["rows"]}

        def correct(qid: str) -> bool:
            r = rows[qid]
            return not r.get("failed") and (r.get("correctness") or {}).get("label") == "correct"

        sf_rows = [rows[q.id] for q in gold if q.category == SIMPLE]
        not_correct_ms = [q for q in ms if not correct(q.id)]
        headroom[name] = {
            "multi_step_correct": sum(correct(q.id) for q in ms), "multi_step_n": len(ms),
            "held_out_correct": sum(correct(i) for i in held_out), "held_out_n": len(held_out),
            "simple_factual_exact_match": sum(1 for r in sf_rows if r.get("exact_match_label") == "correct"),
            "simple_factual_uncited": sum(1 for r in sf_rows if r.get("failed") == "uncited_answer"), "simple_factual_n": len(sf_rows),
            "by_category_correct": {c: sum(correct(q.id) for q in ms if q.category == c) for c in MULTI_STEP},
            "multi_step_not_correct_by_gold_form": dict(Counter(gold_form(q.answer) for q in not_correct_ms)),
        }
        sv = [q for q in ms if gold_form(q.answer) == "single_value"]
        dis = []
        for q in sv:
            r = rows[q.id]
            if r.get("failed"):
                continue
            em = exact_match_label(r["answer"], q.answer, bounded=True) == "correct"
            if em != correct(q.id):
                dis.append({"id": q.id, "exact_match": em, "judge": (r.get("correctness") or {}).get("label")})
        em_vs_judge[name] = {"single_value_multi_step": len(sv), "disagreements": dis}
    out["finding_5_headroom"] = {"judge_file": JURY_V3_JUDGE, "sets": headroom,
                                 "multi_step_gold_forms": dict(Counter(gold_form(q.answer) for q in ms))}
    out["finding_6_exact_match_vs_judge"] = em_vs_judge

    # finding 8: the fixture-written expander rule
    authors = {q.id: llm_nodes.query_authors(q.question, expand_queries(q.question, DEEP_N_QUERIES), None) for q in ms}
    out["finding_8_expander_rules"] = {
        "multi_step_with_rule_query_no_llm": sum(1 for a in authors.values() if {"rule-id", "rule-current"} & set(a)),
        "multi_step_question_three_times": sum(1 for a in authors.values() if a == ["question", "question-pad", "question-pad"]),
        "n": len(ms),
        "expand_queries_n1_is_question_for_all": all(expand_queries(q.question, 1) == [q.question.strip()] for q in gold),
        "n_all": len(gold),
        "authors_by_id": authors,
    }
    sanity = sanity_sets(gold)
    out["gate2_sanity_set_counts"] = {"n_questions": sanity["n_questions"], **sanity["counts"], "skipped": sanity["skipped"],
                                      "truncated_correct_allowed": sanity["truncated_correct_allowed"]}
    out["owner_note"] = {"top8_context_differs_hash_embedder": differ_top8, "n": len(gold),
                         "options": ["(a) fix harness._retrieve and re-record the jury files as a new measurement",
                                     "(b) relabel those rows 'staleness applied to the retrieved paths, not to the generator's context'"]}
    _ = gold_by_id, split_train
    return out


def write_design(root: Path, out: Path, *, findings: bool, sim: bool) -> dict[str, Any]:
    started = git_state(root)
    blob: dict[str, Any] = {
        "git_sha": git_sha(root), **run_provenance(root=root, started=started),
        "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
        "what": ("M47's outcome-free design reads, committed with the pre-registration (F1) before any M47 run: the "
                 "findings the bar was designed on, recomputed on a CPU, and the bootstrap simulation of the declared "
                 "verdict rule at n = 34"),
        "prereg": PREREG,
        "does_not_show": [
            "any M47 outcome: no LLM was called and no M47 answer existed when this file was written",
            "the run's retrieval: these reads use the hash embedder and no reranker (labelled fallbacks); the run uses "
            "bge-small and bge-reranker-v2-m3",
            "the error of the verdict rule on the real deltas: the simulation's nulls and alternatives are declared "
            "scenarios, not the measured per-question distribution",
        ],
    }
    if findings:
        blob["findings"] = design_findings(root)
    if sim:
        blob["bootstrap_sim"] = bootstrap_sim()
    blob = scrub(blob, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob


# ---- the freeze (bench/prereg/agent_loops.md, F1 and F2) ----------------------------------------------------------
FREEZE_FILE = "bench/prereg/agent_loops.freeze.json"  # {"F1": sha, "F2": sha}, each recorded in a commit after it


def _git(root: Path, *args: str):
    import subprocess

    return subprocess.run(["git", "-c", "pack.threads=1", *args], cwd=root, capture_output=True)


def git_head_sha(root: Path) -> str:
    return _git(root, "rev-parse", "HEAD").stdout.decode().strip()


def freeze_problems(root: Path, need: str, *, clean: bool = True) -> list[str]:
    """Why this checkout may not run a stage that needs freeze `need`: F1 (preflight, pilot) needs F1 an ancestor of
    HEAD with F1's prereg a byte prefix of HEAD's; F2 (fixture generation, judge) also needs F2 an ancestor with HEAD's
    prereg byte-identical to F2's, and F1's a byte prefix of F2's."""
    path = root / FREEZE_FILE
    if not path.exists():
        return [f"{FREEZE_FILE} is missing"]
    freeze = json.loads(path.read_text())
    probs: list[str] = []
    now = (root / PREREG).read_bytes()
    if clean and _git(root, "status", "--porcelain").stdout.strip():
        probs.append("the working tree is not clean")
    texts: dict[str, bytes] = {}
    for name in ("F1", "F2") if need == "F2" else ("F1",):
        sha = freeze.get(name)
        if not sha:
            probs.append(f"{name} is not recorded in {FREEZE_FILE}")
            continue
        if _git(root, "merge-base", "--is-ancestor", sha, "HEAD").returncode != 0:
            probs.append(f"{name} {sha[:12]} is not an ancestor of HEAD")
        at = _git(root, "show", f"{sha}:{PREREG}")
        if at.returncode != 0:
            probs.append(f"{PREREG} is not in {name}")
            continue
        texts[name] = at.stdout
    if "F1" in texts and not now.startswith(texts["F1"]):
        probs.append(f"F1's {PREREG} is not a byte prefix of HEAD's")
    if "F2" in texts:
        if now != texts["F2"]:
            probs.append(f"HEAD's {PREREG} differs from F2's")
        if "F1" in texts and not texts["F2"].startswith(texts["F1"]):
            probs.append(f"F1's {PREREG} is not a byte prefix of F2's")
    return probs


# ---- the pilot summary (dev corpora 201 and 202 only; decides F2's values) ----------------------------------------
PILOT_FILE = "bench/results/agent_loops_pilot.json"
SEARCH_CACHE = "bench/results/agent_loops.search_cache.json.gz"
FORMAT_TRIGGER = 0.20  # qwen3.5:27b grader_unparsed or rewrite_empty rate that triggers the one v2 revision
FORMAT_MIN_CALLS = 20
THINK_RULE = {"answer_empty_or_uncited_below": 0.05, "grader_parse_at_least": 0.80, "grader_min_calls": 40}
CONTEXTS = (16384, 32768)
HALF_JOB_LIMIT_H = 2.5
REASONING_ON_BUDGET_H = 20.0


def _rows(work: Path, stage: str) -> list[dict]:
    rows: list[dict] = []
    for path in sorted((Path(work) / "trajectories" / stage).rglob("*.jsonl")):
        last: dict[tuple, dict] = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                last[(r["id"], r["trial"])] = r
        rows.extend(last.values())
    return rows


def _rate(k: int, n: int) -> float | None:
    return round(k / n, 4) if n else None


def pilot_model_summary(rows: Sequence[dict], model: str) -> dict[str, Any]:
    mine = [r for r in rows if r["model"] == model]
    calls = [c for r in mine for c in r["calls"]]
    answers = [r for r in mine if r.get("answer") is not None]
    empty_or_uncited = sum(1 for r in mine if r.get("answer") is None or not r["answer"]["raw"].strip()
                           or (r.get("checks") or {}).get("uncited"))
    grader = [g for r in mine for g in (r.get("grader") or [])]
    rewriter = [w for r in mine for w in (r.get("rewriter") or [])]
    expander = [r for r in mine if r["arm"] == "deep-research+llm"]
    by_arm: dict[str, Any] = {}
    for arm in ARMS:
        ep = [r for r in mine if r["arm"] == arm]
        by_arm[arm] = {"episodes": len(ep), "llm_seconds_mean": round(sum(r["llm_seconds"] for r in ep) / len(ep), 3) if ep else None,
                       "wall_seconds_mean": round(sum(r["wall_seconds"] for r in ep) / len(ep), 3) if ep else None,
                       "calls": sum(len(r["calls"]) for r in ep),
                       "failures": dict(Counter((r.get("failure") or {}).get("kind") for r in ep if r.get("failure")))}
    ratios = [c["prompt_chars"] / c["prompt_eval_count"] for c in calls if c.get("prompt_eval_count")]
    authors = Counter(a for r in expander for a in (r.get("authors") or []))
    per_q_wall = sum(by_arm[a]["wall_seconds_mean"] or 0 for a in ARMS)
    return {
        "episodes": len(mine), "answer_calls": len(answers), "calls": len(calls),
        "thinking_nonempty_calls": sum(1 for c in calls if c.get("thinking_chars")),
        "answer_empty_or_uncited": {"count": empty_or_uncited, "n": len(mine), "rate": _rate(empty_or_uncited, len(mine))},
        "grader": {"calls": len(grader), "unparsed": sum(1 for g in grader if g["unparsed"]),
                   "unparsed_rate": _rate(sum(1 for g in grader if g["unparsed"]), len(grader)),
                   "out_of_range": sum(g["out_of_range"] for g in grader)},
        "rewriter": {"calls": len(rewriter), "empty": sum(1 for w in rewriter if w["empty"]),
                     "empty_rate": _rate(sum(1 for w in rewriter if w["empty"]), len(rewriter))},
        "expander": {"calls": len(expander), "authors": dict(authors)},
        "node_capped": sum(1 for c in calls if c["role"] != "answer" and c.get("capped")),
        "answer_length_capped": sum(1 for c in calls if c["role"] == "answer" and c.get("capped")),
        "truncated_prompts": sum(1 for c in calls if c.get("truncated_prompt")),
        "errors": dict(Counter((c.get("error") or {}).get("kind") for c in calls if c.get("error"))),
        "chars_per_token_min": round(min(ratios), 4) if ratios else None,
        "by_arm": by_arm,
        "projected_seconds_per_question_all_arms": round(per_q_wall, 2),
        "gpus": sorted({str(r.get("gpu")) for r in mine}),
    }


def pilot_summary(work: Path, root: Path | None = None, cache_path: Path | None = None) -> dict[str, Any]:
    """F2's pilot-decided values from the pilot's dev-corpus trajectories, the cache probes and the preflight's
    outcome-free prompt lengths (fixture and dev wide prompts; no LLM ran on fixture v1)."""
    import gzip

    root = root or project_root()
    rows = _rows(work, "pilot")
    models = sorted({r["model"] for r in rows})
    out: dict[str, Any] = {"models": {m: pilot_model_summary(rows, m) for m in models}}
    probes = {}
    for p in sorted((Path(work) / "pilot").glob("cache_probe_*.json")):
        b = json.loads(p.read_text())
        probes[b["model"]] = b
    out["cache_probe"] = probes
    falls = any(b.get("falls") for b in probes.values())
    out["token_method"] = ("tokenizer recount (prompt_eval_count fell when a prompt was sent twice)" if falls else
                           "server counts: prompt_eval_count did not fall when the same prompt was sent twice")
    cache = json.loads(gzip.decompress(Path(cache_path or root / SEARCH_CACHE).read_bytes()))
    lengths = {c: max((max(v.values()) for v in blob["wide_prompt_chars"].values()), default=0) for c, blob in cache["corpora"].items()}
    longest = max(v for c, v in lengths.items() if c == "fixture" or int(c[1:]) in DEV_SEEDS)
    r = min(s["chars_per_token_min"] for s in out["models"].values() if s["chars_per_token_min"])
    need = longest / r * 1.25 + 2048
    out["context"] = {"wide_prompt_chars_max_by_corpus": lengths, "L": longest, "r_chars_per_token_min": r,
                      "bound_tokens": round(need, 1), "rule": "16384 if L / r x 1.25 + 2048 <= 16384, else 32768",
                      "context_length": CONTEXTS[0] if need <= CONTEXTS[0] else CONTEXTS[1]}
    q = out["models"].get("qwen3.5:27b")
    trig = []
    if q:
        if q["grader"]["calls"] >= FORMAT_MIN_CALLS and (q["grader"]["unparsed_rate"] or 0) > FORMAT_TRIGGER:
            trig.append("grader")
        if q["rewriter"]["calls"] >= FORMAT_MIN_CALLS and (q["rewriter"]["empty_rate"] or 0) > FORMAT_TRIGGER:
            trig.append("rewriter")
    out["format_rule"] = {"trigger": FORMAT_TRIGGER, "min_calls": FORMAT_MIN_CALLS, "triggered_nodes": trig,
                          "v2": "required for " + ", ".join(trig) if trig else "not triggered: v1 runs on the fixture"}
    g = out["models"].get("gemma4:26b")
    if g:
        keep = (g["thinking_nonempty_calls"] == 0
                and (g["answer_empty_or_uncited"]["rate"] or 0) < THINK_RULE["answer_empty_or_uncited_below"]
                and g["grader"]["calls"] >= THINK_RULE["grader_min_calls"]
                and (1 - (g["grader"]["unparsed_rate"] or 0)) >= THINK_RULE["grader_parse_at_least"])
        out["gemma_think_rule"] = {**THINK_RULE, "think_false_kept": keep,
                                   "branch": "think: false kept" if keep else "the reasoning-on branch (reduced, labelled budget)"}
    sizing = {}
    for m, s in out["models"].items():
        hours = s["projected_seconds_per_question_all_arms"] * 68 / 3600
        sizing[m] = {"projected_hours_per_half_job": round(hours, 2), "shard": "half" if hours <= HALF_JOB_LIMIT_H else "quarter"}
    out["job_sizing"] = {"limit_hours_per_half_job": HALF_JOB_LIMIT_H, "by_model": sizing,
                         "basis": "the pilot's mean wall seconds per episode on multi-step dev questions, summed over the six arms, x 68 questions"}
    return out


def write_pilot(root: Path, work: Path, out: Path) -> dict[str, Any]:
    started = git_state(root)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started),
            "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
            "what": ("M47 pilot on the dev corpora (seeds 201 and 202) only: the fixed pilot sample (the first 10 multi-step "
                     "questions of each, six arms, trials 0 and 1) and the cache-count probe; it decides F2's values"),
            "does_not_show": ["any fixture v1 outcome: no LLM call touched fixture v1; the fixture enters only through the "
                              "preflight's retrieval-only prompt lengths",
                              "template-blind behaviour: the dev corpora share the fixture's 34 multi-step templates"],
            **pilot_summary(work, root)}
    blob = scrub(blob, root=root)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--design-findings", action="store_true")
    ap.add_argument("--bootstrap-sim", action="store_true")
    ap.add_argument("--pilot-summary", action="store_true", help="the pilot summary from --work's dev trajectories")
    ap.add_argument("--freeze-check", choices=("F1", "F2"), help="exit 1 unless HEAD satisfies that freeze")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    root = project_root()
    if args.freeze_check:
        probs = freeze_problems(root, args.freeze_check)
        print("freeze", args.freeze_check, "ok" if not probs else "FAILED: " + "; ".join(probs))
        return 1 if probs else 0
    if args.pilot_summary:
        out = Path(args.out) if args.out else root / PILOT_FILE
        blob = write_pilot(root, args.work, out)
        print(json.dumps({k: blob[k] for k in ("context", "format_rule", "job_sizing", "token_method")}, indent=1))
        print(json.dumps(blob.get("gemma_think_rule"), indent=1))
        return 0
    if args.design_findings or args.bootstrap_sim:
        out = Path(args.out) if args.out else root / DESIGN_FILE
        blob = write_design(root, out, findings=args.design_findings, sim=args.bootstrap_sim)
        f = blob.get("findings") or {}
        print("wrote", out.name, "| findings:", sorted(f), "| sim:", bool(blob.get("bootstrap_sim")))
        return 0
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
