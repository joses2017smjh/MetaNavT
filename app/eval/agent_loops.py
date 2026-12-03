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
import re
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
from app.agent.generate import OllamaGenerator, sources_block, strip_citations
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
from app.eval.agent_injection import pass_hat_k
from app.eval.stats import DEFAULT_N_BOOT, DEFAULT_SEED, RNG_NAME, mean_ci, paired_delta_ci, resample_indices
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
# gemma's reasoning-on branch (Protocol, think-mode rule): four arms on the 34 multi-step questions, trials 1 to 5, no
# num_predict on any call; configs <arm>@gemma4:26b-think, every row labelled "reasoning on"; S4 and S5 for gemma not run.
BRANCH_MODEL = "gemma4:26b"
BRANCH_ARMS = ("single-shot", "single-shot-wide", "retrieval-loop+llm", "deep-research+llm")
BRANCH_SUFFIX = "-think"
BRANCH_LABEL = "reasoning on"
BRANCH_NOT_RUN = ("S4", "S5")
BRANCH_NOT_RUN_REASON = ("not run: under gemma's reasoning-on branch it runs four arms on the multi-step questions only, "
                         "so S4 and S5 for gemma are not run (declared)")


def reasoning_on_models(rows: Sequence[dict]) -> set[str]:
    """The models whose fixture and replication episodes ran under the reasoning-on branch, read off the stored calls
    (every call sent `think` true and no num_predict). A model with calls of both kinds is refused: one configuration
    per model."""
    kinds: dict[str, set[bool]] = {}
    for r in rows:
        if r.get("stage") == "pilot":
            continue
        for c in r.get("calls") or []:
            kinds.setdefault(r["model"], set()).add(c.get("think") is True and "num_predict" not in (c.get("options") or {}))
    mixed = sorted(m for m, k in kinds.items() if len(k) > 1)
    if mixed:
        raise ValueError(f"episodes with and without the reasoning-on branch for {', '.join(mixed)}")
    return {m for m, k in kinds.items() if k == {True}}


def model_label(model: str, branch: set[str] | frozenset[str] = frozenset()) -> str:
    """The name configs carry: the Ollama tag, with -think under the reasoning-on branch."""
    return model + BRANCH_SUFFIX if model in branch else model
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
# A prompt cut by the server, as Ollama 0.40.16 logs it: Ollama's own warning when it cuts an input to the context
# (msg="truncating input prompt"; llama-server then reports `truncated = 0` for that task), or llama-server's release
# line with a non-zero `truncated` (the context filled during generation). llama-server prints `truncated = 0` on
# every request, so a bare "truncat" match flags every call: the detector the pilot ran with at ef7a587.
TRUNCATION_RE = re.compile(r"truncating input prompt|truncated = [1-9]")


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
    integer units by convolution (exact integer counts over 2^m sign patterns, m the non-zero deltas). The counts are
    Python integers: they sum to 2^m, and the int64 counts used before could overflow from m = 63 on (the p was wrong
    when p * 2^m >= 2^63; M53 saw p = -0.114 where the exact p is 0.886). Up to m = 62 the float returned is
    bit-identical to the int64 counts' (the same integer, rounded once to a double), so no committed p moved."""
    d = np.asarray(deltas, dtype=float) * units
    ints = np.rint(d).astype(np.int64)
    if not np.allclose(d, ints, atol=1e-6):
        raise ValueError(f"deltas are not multiples of 1/{units}")
    nz = [abs(int(x)) for x in ints if x != 0]
    s_obs = abs(int(ints.sum()))
    if not nz:
        return 1.0
    total = sum(nz)
    counts = np.zeros(2 * total + 1, dtype=object)  # Python ints, unbounded
    counts[total] = 1
    for a in nz:
        shifted = np.zeros_like(counts)
        shifted[: len(counts) - a] += counts[a:]   # -a
        shifted[a:] += counts[: len(counts) - a]   # +a
        counts = shifted
    values = np.arange(-total, total + 1)
    return int(counts[np.abs(values) >= s_obs].sum()) / 2 ** len(nz)  # int / int: one correctly rounded division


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


def staleness_context_finding(gold: Sequence[GoldQuestion], index, cfg, clusters, search) -> dict[str, Any]:
    """Finding 4: on how many questions the old answer context of the jury configuration (the top 8 that
    harness._retrieve returned before Tier 1, as every committed jury file was generated) differs from the shared
    search's top 8, and whether the shared search reproduces _retrieve's paths. It measures the old context on purpose,
    so it runs without staleness_on_hits, the switch that fixed it after M47 (harnessfix)."""
    legacy = replace(cfg, staleness_on_hits=False)
    same_paths = differ_top8 = 0
    differ_ids: list[str] = []
    for q in gold:
        paths, payload = _retrieve(index, q.question, legacy, StageTimer(), clusters, None)
        pre8 = [h.chunk.chunk_id for h in (payload.hits if hasattr(payload, "hits") else payload)[:TOP_N]]
        hits = search(q.question)
        same_paths += int(_paths_from_hits(hits) == paths)
        if [h.chunk.chunk_id for h in hits[:TOP_N]] != pre8:
            differ_top8 += 1
            differ_ids.append(q.id)
    return {
        "shared_search_reproduces_retrieve_paths": same_paths, "n": len(gold),
        "top8_chunks_differ_from_pre_staleness": differ_top8, "differ_ids": differ_ids,
        "defect": ("harness._retrieve applies prefer_current to a local hits list and returns `result`, whose .hits it never "
                   "updates: its paths are post-staleness, the hits llm_eval hands its generator are pre-staleness"),
    }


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

    # finding 4: llm_eval's answer context was pre-staleness; the shared search reproduces _retrieve's paths
    out["finding_4_staleness_context"] = staleness_context_finding(gold, index, cfg, clusters, search)
    differ_top8 = out["finding_4_staleness_context"]["top8_chunks_differ_from_pre_staleness"]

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
        "truncated_prompts_flagged_in_rows": sum(1 for c in calls if c.get("truncated_prompt")),  # see "truncation"
        "max_prompt_plus_output_tokens": max(((c.get("prompt_eval_count") or 0) + (c.get("eval_count") or 0) for c in calls), default=None),
        "errors": dict(Counter((c.get("error") or {}).get("kind") for c in calls if c.get("error"))),
        "chars_per_token_min": round(min(ratios), 4) if ratios else None,
        "by_arm": by_arm,
        "projected_seconds_per_question_all_arms": round(per_q_wall, 2),
        "gpus": sorted({str(r.get("gpu")) for r in mine}),
    }


def pilot_truncation(work: Path, rows: Sequence[dict], server_logs: Path) -> dict[str, Any]:
    """The pilot's truncated calls, recounted per job: the job's kept server log read with TRUNCATION_RE, and every
    call's prompt and output tokens against the job's context. The rows' own `truncated_prompt` flags were written by
    the runner's own detector: before 53cb7ff it was a bare "truncat" match, which every request's `truncated = 0` line
    set, so each job's runner commit is recorded beside its stored flags."""
    segs = [json.loads(p.read_text()) for p in sorted((Path(work) / "segments").glob("pilot-*.json"))]
    ctx = {str(s.get("job")): int(s["context_length_env"]) for s in segs if s.get("context_length_env")}
    commits = {str(s.get("job")): (s.get("commit") or "")[:7] or None for s in segs}
    by_job: dict[str, Any] = {}
    for job in sorted({str(r.get("job")) for r in rows}):
        calls = [c for r in rows if str(r.get("job")) == job for c in r["calls"]]
        tokens = [(c.get("prompt_eval_count") or 0) + (c.get("eval_count") or 0) for c in calls]
        log = Path(server_logs) / f"ollama-{job}.log"
        n_log = sum(1 for line in open(log, errors="replace") if TRUNCATION_RE.search(line)) if log.exists() else None
        c = ctx.get(job)
        by_job[job] = {"models": sorted({r["model"] for r in rows if str(r.get("job")) == job}), "calls": len(calls),
                       "runner_commit": commits.get(job), "flagged_in_rows": sum(1 for x in calls if x.get("truncated_prompt")),
                       "server_log": log.name if log.exists() else "missing", "server_log_truncations": n_log,
                       "context_length": c, "max_prompt_plus_output_tokens": max(tokens, default=None),
                       "context_filled_calls": sum(1 for t in tokens if t >= c - 1) if c else None}
    return {"rule": TRUNCATION_RE.pattern, "by_job": by_job,
            # a cut input shows in both counts, so they are not summed; None where a log or a context is missing
            "jobs_with_a_truncation": (sorted(j for j, v in by_job.items() if v["server_log_truncations"] or v["context_filled_calls"])
                                       if all(v["server_log_truncations"] is not None and v["context_filled_calls"] is not None
                                              for v in by_job.values()) else None),
            "note": ("flagged_in_rows counts the rows' own truncated_prompt flags. A runner before the detector fix (53cb7ff) "
                     "matched llama-server's `truncated = 0` release line and so flagged every call, so where runner_commit "
                     "predates the fix (the pilot jobs, ef7a587) they are not truncations. server_log_truncations re-reads each "
                     "job's kept server log with the corrected rule, and context_filled_calls compares every call's prompt and "
                     "output tokens with the job's context; the fixture runs record both per call")}


M42_GEMMA_REASONING = "bench/results/jury_v3_answers_gemma4-26b.json"  # the brief's cost basis for the branch


def branch_projection(probe_work: Path, root: Path, server_logs: Path | None = None) -> dict[str, Any]:
    """The reasoning-on branch's budget from the dev-only branch probe (gemma, the four branch arms, `think` true, no
    num_predict, its own WORK): the mean wall seconds per episode of each arm, summed over the arms, x the multi-step
    questions x the sampled trials; the drop rule compares it with REASONING_ON_BUDGET_H. Beside it, the brief's cost
    basis: the probe's calls per question x the mean seconds per answer of the committed reasoning-on single-shot
    answers (M42), node calls charged as answers. The probe's success or citation rates decide nothing."""
    from app.eval.agent_loops_run import BLOCK

    rows = [r for r in _rows(probe_work, "pilot") if r["model"] == BRANCH_MODEL]
    if not rows:
        return {"status": "not run", "reason": f"no branch-probe episodes in {probe_work.name}"}
    if reasoning_on_models([{**r, "stage": "probe"} for r in rows]) != {BRANCH_MODEL}:
        raise ValueError("the branch probe's calls are not all think true without num_predict")
    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    n_q = sum(1 for q in gold if q.category in MULTI_STEP)
    by_arm: dict[str, Any] = {}
    for arm in BRANCH_ARMS:
        ep = [r for r in rows if r["arm"] == arm]
        calls = [c for r in ep for c in r["calls"]]
        by_arm[arm] = {"episodes": len(ep), "calls_per_episode": _r(len(calls) / len(ep), 3) if ep else None,
                       "wall_seconds_mean": _r(sum(r["wall_seconds"] for r in ep) / len(ep), 3) if ep else None,
                       "llm_seconds_mean": _r(sum(r["llm_seconds"] for r in ep) / len(ep), 3) if ep else None,
                       "output_tokens_per_call": _r(_tokens(calls, "eval_count") / len(calls), 1) if calls else None,
                       "thinking_nonempty_calls": sum(1 for c in calls if c.get("thinking_chars")), "calls": len(calls)}
    if any(b["episodes"] == 0 for b in by_arm.values()):
        return {"status": "incomplete", "by_arm": by_arm}
    per_qt = sum(b["wall_seconds_mean"] for b in by_arm.values())
    hours = per_qt * n_q * len(SAMPLED_TRIALS) / 3600
    m42 = json.loads((root / M42_GEMMA_REASONING).read_text())["rows"]
    m42_s = sum(x["generation"]["seconds"] for x in m42) / len(m42)
    calls_q = sum(b["calls_per_episode"] for b in by_arm.values())
    return {"status": "computed", "episodes": len(rows), "corpora": sorted({r["corpus"] for r in rows}),
            "trials": sorted({r["trial"] for r in rows}), "gpus": sorted({str(r.get("gpu")) for r in rows}), "by_arm": by_arm,
            "seconds_per_question_trial": _r(per_qt, 2), "questions": n_q, "sampled_trials": len(SAMPLED_TRIALS),
            "projected_gpu_hours": _r(hours, 2), "budget_hours": REASONING_ON_BUDGET_H, "drops": hours > REASONING_ON_BUDGET_H,
            "per_block_job_hours": _r(per_qt * BLOCK / 3600, 2),
            "m42_basis": {"file": M42_GEMMA_REASONING, "seconds_per_answer_mean": _r(m42_s, 2), "calls_per_question": _r(calls_q, 3),
                          "projected_gpu_hours": _r(calls_q * m42_s * n_q * len(SAMPLED_TRIALS) / 3600, 2),
                          "note": "M42's committed reasoning-on single-shot answers (fixture v1, seconds only), node calls charged as answers"},
            "truncation": pilot_truncation(probe_work, rows, Path(server_logs) if server_logs else Path(probe_work).parent / "logs")}


def pilot_summary(work: Path, root: Path | None = None, cache_path: Path | None = None,
                  server_logs: Path | None = None, branch_probe: Path | None = None) -> dict[str, Any]:
    """F2's pilot-decided values from the pilot's dev-corpus trajectories, the cache probes and the preflight's
    outcome-free prompt lengths (fixture and dev wide prompts; no LLM ran on fixture v1). server_logs: the pilot jobs'
    kept Ollama logs (ollama-<job>.log; default WORK/../logs, where m47_common.sh keeps them)."""
    import gzip

    root = root or project_root()
    rows = _rows(work, "pilot")
    models = sorted({r["model"] for r in rows})
    out: dict[str, Any] = {"models": {m: pilot_model_summary(rows, m) for m in models}}
    out["truncation"] = pilot_truncation(work, rows, Path(server_logs) if server_logs else Path(work).parent / "logs")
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
        if not keep:
            out["gemma_think_rule"]["branch_projection"] = (branch_projection(Path(branch_probe), root, server_logs) if branch_probe
                                                            else {"status": "not run", "reason": "no branch probe given"})
    sizing = {}
    for m, s in out["models"].items():
        hours = s["projected_seconds_per_question_all_arms"] * 68 / 3600
        sizing[m] = {"projected_hours_per_half_job": round(hours, 2), "shard": "half" if hours <= HALF_JOB_LIMIT_H else "quarter"}
    bp = (out.get("gemma_think_rule") or {}).get("branch_projection") or {}
    if bp.get("status") == "computed":  # the branch runs 34 questions (two blocks) per trial: one block per job
        sizing[BRANCH_MODEL] = {"projected_hours_per_block_job": bp["per_block_job_hours"], "shard": "block",
                                "basis": "the branch probe's mean wall seconds per episode, summed over the four branch arms, x 17 questions"}
    out["job_sizing"] = {"limit_hours_per_half_job": HALF_JOB_LIMIT_H, "by_model": sizing,
                         "basis": "the pilot's mean wall seconds per episode on multi-step dev questions, summed over the six arms, x 68 questions"}
    return out


def write_pilot(root: Path, work: Path, out: Path, server_logs: Path | None = None, branch_probe: Path | None = None) -> dict[str, Any]:
    started = git_state(root)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started),
            "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
            "what": ("M47 pilot on the dev corpora (seeds 201 and 202) only: the fixed pilot sample (the first 10 multi-step "
                     "questions of each, six arms, trials 0 and 1) and the cache-count probe; it decides F2's values"),
            "does_not_show": ["any fixture v1 outcome: no LLM call touched fixture v1; the fixture enters only through the "
                              "preflight's retrieval-only prompt lengths",
                              "template-blind behaviour: the dev corpora share the fixture's 34 multi-step templates"],
            **pilot_summary(work, root, server_logs=server_logs, branch_probe=branch_probe)}
    blob = scrub(blob, root=root)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob


# ---- the pilot's inputs in git (so F2's values recompute from a clone on a CPU) ---------------------------------------
PILOT_TRAJECTORIES = "bench/results/agent_loops_pilot.trajectories.jsonl.gz"
PROBE_TRAJECTORIES = "bench/results/agent_loops_branch_probe.trajectories.jsonl.gz"
PILOT_INPUTS = "bench/results/agent_loops_pilot.inputs.json.gz"
PILOT_LOG_RE = re.compile(r"stop processing|truncating input prompt")  # llama-server's release line (every request), Ollama's cut warning


def pack_pilot(root: Path, pilot_work: Path, probe_work: Path, server_logs: Path) -> dict[str, Any]:
    """The pilot's and the dev-only branch probe's inputs as committed sidecars (gzip mtime 0): every trajectory line
    of each run verbatim, in its own file (the two share stage, model, corpus, arm, trial and ids, so one file would
    collapse them), and one gzip JSON with each run's trajectory-file index, job segments (digests, Ollama version,
    context, threads, commit), cache-count probes and the server-log lines the truncation recount reads (llama-server's
    release line and Ollama's cut warning; every other log line is left out)."""
    from app.eval.provenance import scrub_names

    inputs: dict[str, Any] = {}
    for name, work, out in (("pilot", pilot_work, PILOT_TRAJECTORIES), ("branch_probe", probe_work, PROBE_TRAJECTORIES)):
        files = [(str(p.relative_to(work)), p.read_bytes()) for p in sorted((Path(work) / "trajectories").rglob("*.jsonl"))]
        jobs: set[str] = set()
        for rel, data in files:
            if not data.endswith(b"\n"):
                raise SystemExit(f"{rel} does not end with a complete line")
            for line in data.decode("utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    if scrub_names(row) != row:
                        raise SystemExit(f"{rel}: a row carries a user or host name")
                    jobs.add(str(row["job"]))
        write_gz(root / out, b"".join(data for _, data in files))
        logs = {}
        for job in sorted(jobs):
            log = Path(server_logs) / f"ollama-{job}.log"
            logs[log.name] = [ln for ln in log.read_text(errors="replace").splitlines() if PILOT_LOG_RE.search(ln)] if log.exists() else None
        inputs[name] = {"trajectories": out, "trajectory_files": [{"path": rel, "lines": data.count(b"\n")} for rel, data in files],
                        "segments": {p.name: json.loads(p.read_text()) for p in sorted((Path(work) / "segments").glob("*.json"))},
                        "cache_probes": {p.name: json.loads(p.read_text()) for p in sorted((Path(work) / "pilot").glob("cache_probe_*.json"))},
                        "server_logs": logs}
    write_gz(root / PILOT_INPUTS, json.dumps(scrub(inputs, root=root), sort_keys=True, indent=1).encode())
    return {name: {"files": len(v["trajectory_files"]), "lines": sum(f["lines"] for f in v["trajectory_files"]),
                   "segments": len(v["segments"]), "logs": sorted(v["server_logs"])} for name, v in inputs.items()}


def unpack_pilot(root: Path, out: Path) -> tuple[Path, Path, Path]:
    """The pilot's and the branch probe's WORK directories and kept server logs, rebuilt from the committed sidecars
    (out/pilot-work, out/branch-probe-work, out/logs), as pilot_summary reads them."""
    inputs = json.loads(read_gz(root / PILOT_INPUTS))
    logs = Path(out) / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    works = {"pilot": Path(out) / "pilot-work", "branch_probe": Path(out) / "branch-probe-work"}
    for name, work in works.items():
        v = inputs[name]
        lines = [x + b"\n" for x in read_gz(root / v["trajectories"]).split(b"\n")[:-1]]
        i = 0
        for f in v["trajectory_files"]:
            path = work / f["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"".join(lines[i: i + f["lines"]]))
            i += f["lines"]
        if i != len(lines):
            raise SystemExit(f"{v['trajectories']}: {len(lines)} lines, the index lists {i}")
        for sub, blobs in (("segments", v["segments"]), ("pilot", v["cache_probes"])):
            for fname, blob in blobs.items():
                (work / sub).mkdir(parents=True, exist_ok=True)
                (work / sub / fname).write_text(json.dumps(blob, indent=1) + "\n")
        for fname, kept in v["server_logs"].items():
            if kept is not None:
                (logs / fname).write_text("".join(ln + "\n" for ln in kept))
    return works["pilot"], works["branch_probe"], logs


def pilot_check(root: Path) -> list[str]:
    """Recompute the committed pilot file's decided values from the committed pilot inputs (CPU, no model)."""
    import tempfile

    committed = json.loads((root / PILOT_FILE).read_text())
    with tempfile.TemporaryDirectory(prefix="m47-pilot-") as tmp:
        pilot_work, probe_work, _ = unpack_pilot(root, Path(tmp))
        fresh = json.loads(json.dumps(scrub(pilot_summary(pilot_work, root, branch_probe=probe_work), root=root)))
    return [f"{k} differs from the recomputation" for k in fresh if fresh[k] != committed.get(k)]


def pilot_answer_forms(root: Path) -> dict[str, Any] | None:
    """Per model, the pilot's answers the think-mode rule counts as empty or uncited (pilot_model_summary's rule, on the
    rows pilot_summary reads: the last line per (id, trial) of each trajectory file, from the committed sidecars), and
    how many of them are empty or hold a bracket with several citation tags (multi_tag_brackets). Descriptive: the
    pilot file and the rule's outcome are not recomputed or changed. None without the pilot sidecars."""
    if not (root / PILOT_INPUTS).exists():
        return None
    v = json.loads(read_gz(root / PILOT_INPUTS))["pilot"]
    lines = read_gz(root / v["trajectories"]).decode("utf-8").split("\n")[:-1]
    rows, i = [], 0
    for f in v["trajectory_files"]:
        last: dict[tuple, dict] = {}
        for line in lines[i: i + f["lines"]]:
            if line.strip():
                r = json.loads(line)
                last[(r["id"], r["trial"])] = r
        rows.extend(last.values())
        i += f["lines"]
    out: dict[str, Any] = {}
    for model in sorted({r["model"] for r in rows}):
        mine = [r for r in rows if r["model"] == model]
        empty = [r for r in mine if r.get("answer") is None or not r["answer"]["raw"].strip()]
        uncited = [r for r in mine if r not in empty and (r.get("checks") or {}).get("uncited")]
        out[model] = {"answers": len(mine), "empty_or_uncited": len(empty) + len(uncited), "empty": len(empty),
                      "uncited_with_a_multi_tag_bracket": sum(1 for r in uncited if multi_tag_brackets(r["answer"]["raw"]))}
    return {"source": PILOT_TRAJECTORIES, "by_model": out,
            "note": ("the pilot's think-false answers counted by the think-mode rule as empty or uncited; the rule and its "
                     "outcome (bench/results/agent_loops_pilot.json) are as committed at F2")}


# ---- the export to the judge (app/eval/judge_stored.py JSONL) -----------------------------------------------------
ANSWERS_DIR = "bench/results/agent_loops_answers"
SANITY_SETS = ("verbatim", "truncated", "donor", "over_inclusion")
STAGE_ORDER = ("P0", "P1", "P2")
MODEL_ORDER = ("qwen3.5:27b", "gemma4:26b", "qwen3.5:122b")


def slug(model: str) -> str:
    return model.replace(":", "-")


def export_id(corpus: str, qid: str) -> str:
    return qid if corpus == "fixture" else f"{corpus}/{qid}"


TRUNCATION_READINGS = {
    "bar": ("the pre-registration's (F1): a truncated call is a prompt the server cut (on any call) or an answer call "
            "that ended at its length limit or filled the context; a grader, rewriter or expander call whose generation "
            "filled the context is parsed as it is and counted as node_capped, not a failure"),
    "53cb7ff": ("sensitivity, the runner commit 53cb7ff's reading: a server-log truncation flag or a filled context on any "
                "call of the episode, node calls included, fails it as a truncated call"),
}


def call_truncation(call: dict, context: int | None) -> str | None:
    """How one stored call was truncated, read from what every runner stores (its token counts, the server-log flag
    `truncated_prompt`) and the job's context: "input_cut" (the prompt alone reached the context, so the server cut
    it: Ollama logs "truncating input prompt" and reports the cut length), "generation_filled" (the prompt fit and the
    prompt and output tokens reached the context), "log_only" (the server log flagged the call and its counts show
    neither), or None. done_reason is not used: no kept record shows what a call whose generation filled the context
    reports. Without a known context, the runner's own context_filled flag reads as generation_filled."""
    pe, ec = call.get("prompt_eval_count"), call.get("eval_count")
    if context and pe is not None:
        if pe >= context - 1:
            return "input_cut"
        if ec is not None and pe + ec >= context - 1:
            return "generation_filled"
    elif call.get("context_filled"):
        return "generation_filled"
    return "log_only" if call.get("truncated_prompt") else None


def truncated_call(row: dict, context: int | None, reading: str = "bar") -> bool:
    """Whether an episode has a truncated call (a model-side failure row) under `reading` (TRUNCATION_READINGS)."""
    if reading == "53cb7ff":
        return (any(c.get("truncated_prompt") or c.get("context_filled") for c in row["calls"])
                or any(c.get("done_reason") == "length" for c in row["calls"] if c["role"] == "answer"))
    for c in row["calls"]:
        kind = call_truncation(c, context)
        if c["role"] == "answer":
            if kind or c.get("done_reason") == "length":
                return True
        elif kind in ("input_cut", "log_only"):
            return True
    return False


def node_capped_calls(row: dict, context: int | None) -> tuple[int, int]:
    """(node_capped, of which the context filled): grader, rewriter and expander calls that ended at num_predict
    (done_reason "length") or whose generation filled the context; parsed as they are, not failures."""
    capped = filled = 0
    for c in row["calls"]:
        if c["role"] == "answer":
            continue
        f = call_truncation(c, context) == "generation_filled"
        capped += int(bool(c.get("capped")) or f)
        filled += int(f)
    return capped, filled


def truncation_count(eps: Sequence[dict]) -> int:
    """Episodes with a truncated call under the bar's reading (truncated_call), whatever failure kind scored_answer
    reports first: an answer call that ended at its length limit with an empty reply is scored empty_reply, and is a
    truncated call all the same (the pre-registration's failure taxonomy)."""
    return sum(1 for e in eps if truncated_call(e, e.get("context"), "bar"))


BRACKET_RE = re.compile(r"\[([^\[\]]*)\]")
BRACKET_TAG_RE = re.compile(r"([^\[\]\s,;]+):(\d+)-(\d+)")


def multi_tag_brackets(text: str) -> list[list[tuple[str, int, int]]]:
    """The brackets of `text` that hold several path:start-end tags, such as "[results/a.csv:0-85, configs/b.yaml:3-7]",
    each as its tags. The committed citation parser (generate.CITE_RE) reads one tag per bracket, so such a bracket gives
    no valid citation, and an answer whose only citations are in one is uncited under the declared rule. Counted
    descriptively, per arm and for the pilot; it never labels an episode."""
    out = []
    for m in BRACKET_RE.finditer(text or ""):
        tags = [(p, int(a), int(b)) for p, a, b in BRACKET_TAG_RE.findall(m.group(1))]
        if len(tags) >= 2:
            out.append(tags)
    return out


def job_contexts(root: Path, run_log: dict) -> tuple[dict[str, int], int | None]:
    """The server context of each job (its segment's OLLAMA_CONTEXT_LENGTH), and the frozen one (the run log) for a
    row whose job has no segment."""
    segs = json.loads((root / SEGMENTS).read_text()) if (root / SEGMENTS).exists() else []
    by_job = {str(s["job"]): int(s["context_length_env"]) for s in segs if s.get("job") and s.get("context_length_env")}
    return by_job, run_log.get("context_length")


def row_context(row: dict, contexts: tuple[dict[str, int], int | None] | None) -> int | None:
    if not contexts:
        return None
    return contexts[0].get(str(row.get("job"))) or contexts[1]


def scored_answer(row: dict, chunks: Sequence[dict], context: int | None = None, reading: str = "bar") -> dict[str, Any]:
    """M47's rules on one episode's raw answer reply (the scored text): whether it failed, and its valid citations
    against the context the answer call was shown (cited_answer). chunks: the corpus's chunk table; context: the
    job's server context (call_truncation); reading: which truncation reading (TRUNCATION_READINGS; the bar's is F1's)."""
    from app.agent.generate import cited_answer
    from app.retrieval.types import Chunk, RetrievalHit

    fail = row.get("failure")
    if fail:
        return {"failed": fail["kind"], "class": fail["class"]}
    ans = row["answer"]
    shown = [RetrievalHit(chunk=Chunk(chunk_id=chunks[i]["id"], path=chunks[i]["path"], text=chunks[i]["text"],
                                      start_byte=chunks[i]["start"], end_byte=chunks[i]["end"]), score=0.0, rank=k + 1)
             for k, i in enumerate(ans["shown"])]
    raw = ans["raw"]
    if not raw.strip():
        return {"failed": "empty_reply", "class": "model"}
    if truncated_call(row, context, reading):
        return {"failed": "truncated_call", "class": "model"}
    info = cited_answer(raw, shown)
    out = {"failed": None, "citations": info["citations"], "abstained": info["abstained"], "uncited": info["uncited"],
           "cited_paths": list(dict.fromkeys(c["path"] for c in info["citations"])),
           "shown_paths": list(dict.fromkeys(h.chunk.path for h in shown)), "judged_text": strip_citations(raw)}
    if info["uncited"]:
        out.update(failed="uncited_answer", **{"class": "model"})
    return out


def export_plan(rows: Sequence[dict]) -> list[tuple[str, str, str, int, str]]:
    """The fixed export order: stage, then multi-step before the other non-simple sets, then model, trial, arm."""
    keys = sorted({(r["stage"], r["model"], r["arm"], r["trial"]) for r in rows},
                  key=lambda k: (STAGE_ORDER.index(k[0]), MODEL_ORDER.index(k[1]), k[3], ARMS.index(k[2])))
    plan = []
    for stage in STAGE_ORDER:
        for part in ("ms", "other"):
            plan += [(s, m, a, t, part) for s, m, a, t in keys if s == stage]
    return plan


def _jsonl(rows: Sequence[dict]) -> str:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)


def sanity_files(root: Path) -> dict[str, str]:
    """Gate 2's constructed answer sets as JSONL text (ids unique per set; cited paths = the question's relevant
    paths, so none is uncited)."""
    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    by_id = {q.id: q for q in gold}
    sets = sanity_sets(gold)["sets"]
    out = {}
    for name in SANITY_SETS:
        rows = [{"id": r["id"], "category": by_id[r["id"]].category, "question": by_id[r["id"]].question, "gold": by_id[r["id"]].answer,
                 "answer": r["answer"], "cited_paths": list(by_id[r["id"]].relevant_paths)} for r in sets[name]]
        out[f"sanity_{name}.jsonl"] = _jsonl(rows)
    return out


def export_sets(rows: Sequence[dict], chunk_tables: dict[str, list[dict]], gold_by_corpus: dict[str, dict[str, GoldQuestion]],
                contexts: tuple[dict[str, int], int | None] | None = None) -> tuple[dict[str, str], dict[str, Any]]:
    """(file name -> JSONL text, the mapping). Only rows whose success needs the judge are exported: non-simple
    questions, not failed by M47's rules (the bar's truncation reading, which fails the fewest episodes, so every
    episode either reading needs is judged), with at least one valid citation; the answer is the raw reply
    (judge_stored strips the citations), cited_paths the paths of cited_answer's valid citations on the shown context.
    Deduplication key (export id, strip_citations(raw)); first exported wins in export_plan's order; a later set dedupes
    only against earlier sets. mapping[(stage, model, arm, trial, export id)] = (file, export id) of the row that
    carries the verdict, or the reason no verdict is needed. contexts: job_contexts()."""
    by_key: dict[tuple, list[dict]] = {}
    for r in rows:
        by_key.setdefault((r["stage"], r["model"], r["arm"], r["trial"]), []).append(r)
    branch = reasoning_on_models(rows)  # a reasoning-on model's files carry its -think label
    seen: dict[tuple[str, str], str] = {}
    files: dict[str, str] = {}
    mapping: dict[str, Any] = {}
    groups: Counter = Counter()
    for stage, model, arm, trial, part in export_plan(rows):
        name = f"{stage}_{slug(model_label(model, branch))}_{arm}_t{trial}_{part}.jsonl"
        out = []
        for r in sorted(by_key[(stage, model, arm, trial)], key=lambda x: (x["corpus"], x["id"])):
            q = gold_by_corpus[r["corpus"]][r["id"]]
            if q.category == SIMPLE or (part == "ms") != (q.category in MULTI_STEP):
                continue
            eid = export_id(r["corpus"], r["id"])
            key = f"{stage}|{model}|{arm}|{trial}|{eid}"
            s = scored_answer(r, chunk_tables[r["corpus"]], row_context(r, contexts))
            if s["failed"]:
                mapping[key] = {"verdict": None, "reason": s["failed"]}
                continue
            if not s["citations"]:  # an abstention alone: wrong by rule, no judge
                mapping[key] = {"verdict": None, "reason": "abstention_only"}
                continue
            dkey = (eid, s["judged_text"])
            groups[dkey] += 1
            if dkey in seen:
                mapping[key] = {"verdict": seen[dkey], "reason": "deduplicated"}
                continue
            seen[dkey] = name
            mapping[key] = {"verdict": name, "reason": "exported"}
            out.append({"id": eid, "category": q.category, "question": q.question, "gold": q.answer, "answer": r["answer"]["raw"],
                        "cited_paths": s["cited_paths"], "retrieved_paths": s["shown_paths"]})
        if out:
            files[name] = _jsonl(out)
    return files, {"mapping": mapping, "group_sizes": Counter(groups.values())}


# ---- labels: the bar's rule on one episode ----------------------------------------------------------------------
LABEL_SCORE = {"correct": 1.0, "partial": 0.5, "wrong": 0.0}


def episode_label(q: GoldQuestion, s: dict, verdict: str | None, rule: str) -> dict[str, Any]:
    """success (1 correct, else 0), the 1/0.5/0 score and where the label came from, under `rule`: bar (bounded exact
    match on simple_factual, the judge elsewhere), em_bounded, or judge_with_em_on_single_value (E rows). A failed
    episode, an abstention alone and a missing verdict are distinguished; only a missing verdict is not a label."""
    if s["failed"]:
        return {"success": 0, "score": 0.0, "label": "wrong", "by": f"failure:{s['failed']}"}
    em = exact_match_label(s["judged_text"], q.answer, bounded=True)
    use_em = q.category == SIMPLE or rule == "em_bounded" or (
        rule == "judge_with_em_on_single_value" and q.category in MULTI_STEP and gold_form(q.answer) == "single_value")
    if use_em:
        return {"success": int(em == "correct"), "score": LABEL_SCORE[em], "label": em, "by": "exact_match_bounded"}
    if not s["citations"]:
        return {"success": 0, "score": 0.0, "label": "wrong", "by": "rule:abstention_only"}
    if verdict is None:
        return {"success": None, "score": None, "label": None, "by": "missing_verdict"}
    return {"success": int(verdict == "correct"), "score": LABEL_SCORE.get(verdict, 0.5), "label": verdict, "by": "judge"}


def load_verdicts(judge_files: Sequence[Path], root: Path) -> tuple[dict[tuple[str, str], str], list[dict]]:
    """{(answers file name, id): correctness label} from judge_stored files (first file wins), and each file's gate
    block. compute() reads each file on its own (load_judges); this merged view is for a quick look."""
    verdicts: dict[tuple[str, str], str] = {}
    info = []
    for j in load_judges(judge_files, root):
        info.append({k: v for k, v in j.items() if k != "verdicts"})
        for key, label in j["verdicts"].items():
            verdicts.setdefault(key, label)
    return verdicts, info


# ---- the judge: each file gated on its own, the declared fallback order, no judge of the policy's family -------------
FALLBACK_JUDGES = {"qwen": "gemma4:26b", "gemma": "qwen2.5:7b"}  # fallback (2), by the policy model's family


def family(model: str | None) -> str:
    """A model's family (leakage risk 5): qwen, gemma, gpt-oss, llama, else the tag's name."""
    name = (model or "").split(":")[0].lower()
    return next((f for f in ("gpt-oss", "qwen", "gemma", "llama") if name.startswith(f)), name)


def load_judges(judge_files: Sequence[Path], root: Path) -> list[dict[str, Any]]:
    """Each judge_stored file on its own: its judge and family, gate 1 (its calibration block), gate 2 computed from its
    own sanity-set verdicts, whether it passes both, and its verdicts {(answers file name, id): label}."""
    out = []
    for path in judge_files:
        blob = json.loads(Path(path).read_text())
        verdicts: dict[tuple[str, str], str] = {}
        for aset in blob.get("answer_sets", []):
            name = Path(aset["file"]).name
            for r in aset["rows"]:
                label = (r.get("correctness") or {}).get("label")
                if label is not None and (name, r["id"]) not in verdicts:
                    verdicts[(name, r["id"])] = label
        judge = blob["judge"].get("model")
        g1 = {k: (blob.get("gate") or {}).get(k) for k in ("kappa", "interval", "n", "complete", "passes")}
        g2 = gate2(verdicts, root)
        out.append({"file": str(Path(path).name), "judge": judge, "family": family(judge), "status": blob.get("status"),
                    "gate": g1, "gate2": g2, "passes": bool(g1.get("passes")) and bool(g2["passes"]),
                    "segments": len(blob.get("segments") or []), "verdicts": verdicts})
    return out


def judge_plan(judges: Sequence[dict], policy_families: Sequence[str]) -> dict[str, Any]:
    """The declared fallback order (leakage risk 5), each judge used only if it passes both gates in its own file:
    (1) gpt-oss:120b (several gpt-oss:120b files are the 24-hour queue contingency, each gated on its own); (2) if none
    passes, gemma4:26b for the qwen3.5 sets and qwen2.5:7b for the gemma4:26b sets, only within-model verdicts published;
    (3) otherwise no judge label: bounded exact match on the single-value multi-step golds. One judge level for every
    model, so a model's rows never mix judges. by_family: the files whose verdicts a policy family's episodes read."""
    primary = [j["file"] for j in judges if j["judge"] == JUDGE_MODEL and j["passes"]]
    if primary:
        return {"level": 1, "by_family": {f: primary for f in policy_families}}
    fallback = {f: [j["file"] for j in judges if j["judge"] == FALLBACK_JUDGES.get(f) and j["passes"]] for f in policy_families}
    if policy_families and all(fallback.values()):
        return {"level": 2, "by_family": fallback}
    return {"level": 3, "by_family": {f: [] for f in policy_families}}


def judged_verdict(model: str, key: tuple[str, str] | None, judges: dict[str, dict], plan: dict, refused: Counter
                   ) -> tuple[str | None, str | None]:
    """(verdict, judge file) an episode of `model` reads for its exported row `key` (the row that carries it, possibly
    another model's after deduplication): from the first file the plan gives the model's family that has it, never
    from a judge of the model's own family (counted in `refused`; the cell is then missing, never filled otherwise)."""
    if key is None:
        return None, None
    fam = family(model)
    for name in plan["by_family"].get(fam, []):
        j = judges[name]
        if key in j["verdicts"]:
            if j["family"] == fam:
                refused[f"{j['judge']} on {model}"] += 1
                continue
            return j["verdicts"][key], name
    return None, None


def gate2(verdicts: dict[tuple[str, str], str], root: Path) -> dict[str, Any]:
    """The model-free sanity gate: binary kappa of the judge's correct / not correct against the constructed labels
    (gold verbatim correct; truncated gold and the donor gold not correct) >= KAPPA_GATE, and at most
    floor(n_truncated / 10) truncated golds labelled correct. Also the 3-class kappa (verbatim correct, truncated
    partial, donor wrong), each set's label rates and the over-inclusion set's rate labelled correct."""
    from app.eval.jury import KAPPA_GATE, cohens_kappa
    from app.eval.llm_eval import kappa_interval

    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    sets = sanity_sets(gold)["sets"]
    constructed = {"verbatim": ("correct", "correct"), "truncated": ("not correct", "partial"), "donor": ("not correct", "wrong")}
    pairs, pairs3, ids, missing = [], [], [], 0
    rates: dict[str, Any] = {}
    for name in SANITY_SETS:
        labels = [verdicts.get((f"sanity_{name}.jsonl", r["id"])) for r in sets[name]]
        missing += sum(1 for x in labels if x is None) if name != "over_inclusion" else 0
        rates[name] = {"n": len(labels), "labelled": dict(Counter(x for x in labels if x))}
        if name in constructed:
            for r, x in zip(sets[name], labels):
                if x is None:
                    continue
                pairs.append((constructed[name][0], "correct" if x == "correct" else "not correct"))
                pairs3.append((constructed[name][1], x))
                ids.append(r["id"])
    n_trunc = len(sets["truncated"])
    trunc_correct = rates["truncated"]["labelled"].get("correct", 0)
    k = cohens_kappa([a for a, _ in pairs], [b for _, b in pairs]) if pairs else 0.0
    oi = rates["over_inclusion"]
    return {"kappa_binary": round(k, 4), "interval": kappa_interval(pairs, ids) if pairs else None, "n": len(pairs),
            "kappa_3class": round(cohens_kappa([a for a, _ in pairs3], [b for _, b in pairs3]), 4) if pairs3 else None,
            "truncated_labelled_correct": trunc_correct, "truncated_correct_allowed": n_trunc // 10, "n_truncated": n_trunc,
            "complete": missing == 0 and bool(pairs), "missing": missing, "set_rates": rates,
            "over_inclusion_rate_correct": _rate(oi["labelled"].get("correct", 0), sum(oi["labelled"].values())),
            "passes": missing == 0 and bool(pairs) and k >= KAPPA_GATE and trunc_correct <= n_trunc // 10}


# ---- per-question success tables --------------------------------------------------------------------------------------
def question_key(stage: str, corpus: str, qid: str, templates: dict[str, dict[str, str]]) -> str:
    return templates[corpus][qid] if stage == "P1" else qid


def success_tables(labelled: Sequence[dict], templates: dict[str, dict[str, str]], labels: str = "labels"
                   ) -> dict[tuple, dict[str, dict[tuple, int | None]]]:
    """{(stage, model, arm, rule): {question key: {(corpus, trial): success}}}; labels: which labels (the bar's
    truncation reading, or labels_53cb7ff for the sensitivity)."""
    out: dict[tuple, dict[str, dict[tuple, int | None]]] = {}
    for e in labelled:
        for rule, lab in e[labels].items():
            key = (e["stage"], e["model"], e["arm"], rule)
            qk = question_key(e["stage"], e["corpus"], e["id"], templates)
            out.setdefault(key, {}).setdefault(qk, {})[(e["corpus"], e["trial"])] = lab["success"]
    return out


def _pop_keys(population: str, stage: str, gold: Sequence[GoldQuestion], templates: dict[str, dict[str, str]]) -> list[str]:
    if population == P1_POPULATION:
        return sorted({t for corpus in templates for t in templates[corpus].values()})
    if population == SF_POPULATION:
        return [q.id for q in gold if q.category == SIMPLE]
    if population == FALLBACK_POPULATION:
        return [q.id for q in gold if q.category in MULTI_STEP and gold_form(q.answer) == "single_value"]
    return [q.id for q in gold if q.category in MULTI_STEP]


def _cells(stage: str, templates: dict[str, dict[str, str]], trials: Sequence[int]) -> list[tuple]:
    corpora = sorted(templates) if stage == "P1" else ["fixture"]
    return [(c, t) for c in corpora for t in trials]


def per_question(table: dict[str, dict[tuple, int | None]], keys: Sequence[str], cells: Sequence[tuple], statistic: str
                 ) -> tuple[list[float] | None, list[str]]:
    """Per-question pass^1 (mean success over the cells) or pass^5 (all five sampled trials succeed), or None with the
    missing (question, cell) ids. A missing cell is never imputed."""
    missing = [f"{k}@{c[0]}/t{c[1]}" for k in keys for c in cells if (table.get(k) or {}).get(c) is None]
    if missing:
        return None, missing
    vals = []
    for k in keys:
        xs = [table[k][c] for c in cells]
        if statistic == "pass^1":
            vals.append(sum(xs) / len(xs))
        else:
            n, c = len(xs), sum(xs)
            vals.append(pass_hat_k(c, n, int(statistic.split("^")[1])))
    return vals, []




# ---- verdicts -------------------------------------------------------------------------------------------------------
def compute_verdict(spec: dict, tables: dict, ctx: dict) -> dict[str, Any]:
    """One declared verdict: the paired percentile bootstrap over the population's questions (P1: templates), the
    stored word from the raw bounds, and beside it the sign counts, the structural ties, the exact sign-flip p and the
    truncation / node_capped / infrastructure re-run counts of both arms."""
    row = {**{k: spec[k] for k in ("id", "stage", "config", "reference", "model", "population", "metric", "statistic", "label_rule", "role", "label")}}
    stage, model = spec["stage"], spec["model"]
    rule = "bar" if spec["label_rule"] in ("bar", "bar_rule_neutralised") else spec["label_rule"]
    if ctx["bar_label_rule"] == FALLBACK_LABEL_RULE and rule == "bar":
        rule = FALLBACK_LABEL_RULE
    if spec.get("not_run_reason"):
        return {**row, "status": "not run", "reason": spec["not_run_reason"]}
    if stage in ctx["not_run"]:
        return {**row, "status": "not run", "reason": ctx["not_run"][stage]}
    if model in ctx.get("not_run_models", {}):
        return {**row, "status": "not run", "reason": ctx["not_run_models"][model]}
    if rule == "judge_with_em_on_single_value" and ctx["bar_label_rule"] == FALLBACK_LABEL_RULE:
        return {**row, "status": "not computed", "reason": "the judge failed its gates: no judge label to replace"}
    ta = tables.get((stage, model, spec["arm"], rule))
    tb = tables.get((stage, model, spec["reference_arm"], rule))
    keys = _pop_keys(spec["population"], stage, ctx["gold"], ctx["templates"])
    trials = ctx["trials"][stage]
    cells = _cells(stage, ctx["templates"], trials)
    statistic = spec["statistic"]
    if statistic == "pass^5" and len(trials) < 5:
        return {**row, "status": "not computed", "reason": f"pass^5 needs five sampled trials; {len(trials)} ran"}
    if ta is None or tb is None:
        return {**row, "status": "incomplete", "reason": "incomplete: not computed", "missing": ["no episodes of " + (spec["config"] if ta is None else spec["reference"])]}
    if spec["label_rule"] == "bar_rule_neutralised":
        ta = {k: dict(v) for k, v in ta.items()}
        authored = ctx["rule_authored"].get((stage, model, spec["arm"]), set())
        n_neutral = 0
        for k in keys:
            for c in cells:
                if (k, c) in authored and (tb.get(k) or {}).get(c) is not None:
                    ta.setdefault(k, {})[c] = tb[k][c]
                    n_neutral += 1
        row["neutralised_share"] = _rate(n_neutral, len(keys) * len(cells))
    a, miss_a = per_question(ta, keys, cells, statistic)
    b, miss_b = per_question(tb, keys, cells, statistic)
    if a is None or b is None:
        return {**row, "status": "incomplete", "reason": "incomplete: not computed", "missing": sorted(set(miss_a + miss_b))[:50],
                "n_missing": len(set(miss_a + miss_b))}
    idx = resample_indices(len(keys))
    delta, lo, hi = paired_delta_ci(a, b, idx)
    d = np.asarray(a) - np.asarray(b)
    units = len(cells) if statistic == "pass^1" else 1
    ties = ctx["structural_ties"].get((stage, model, spec["arm"], spec["reference_arm"]), set())
    counts = ctx["arm_counts"]
    row.update({
        "status": "computed", "n": len(keys), "trials": list(trials), "a": _r(float(np.mean(a))), "b": _r(float(np.mean(b))),
        "delta": _r(delta), "lo": _r(lo), "hi": _r(hi), "word": interval_word(lo, hi),
        "raw_bounds": {"lo": float(lo), "hi": float(hi)},
        "per_question_deltas": {"positive": int((d > 1e-12).sum()), "negative": int((d < -1e-12).sum()), "zero": int((abs(d) <= 1e-12).sum())},
        "structural_ties": sum(1 for k in keys if k in ties),
        "sign_flip_p": _r(sign_flip_p(d, units), 6),
        "arms": {spec["arm"]: counts.get((stage, model, spec["arm"]), {}), spec["reference_arm"]: counts.get((stage, model, spec["reference_arm"]), {})},
    })
    if (row["sign_flip_p"] <= SIM_ALPHA) != (row["word"] != "covers zero") and spec["id"] in ("V0", "R0"):
        row["interval_and_sign_flip_disagree"] = True
    return row


def _iv(v: dict) -> str:
    return f"{v['delta']:+.3f} [{v['lo']:+.3f}, {v['hi']:+.3f}]"


def reading_sentences(verdicts: dict[str, dict], costs: dict, branch: set[str] | frozenset[str] = frozenset()) -> list[dict[str, str]]:
    """The declared reading rules (first match wins), for the LLM-policy arms only, with the harm clause. Each
    sentence names which of its inputs is the primary and which are exploratory."""
    out = []
    margin, harm = MARGINS["equivalence"], MARGINS["harm"]

    def by(cfg: str, ref_arm: str, pop: str, stat: str = "pass^1", rule: str = "bar") -> dict | None:
        for v in verdicts.values():
            if v["config"] == cfg and v["reference"].split("@")[0] == ref_arm and v["population"] == pop and v["statistic"] == stat \
                    and v["label_rule"] == rule and v.get("status") == "computed":
                return v
        return None

    for model in (model_label(m, branch) for m in MODEL_ORDER):
        for arm in LLM_POLICY_ARMS:
            cfg = f"{arm}@{model}"
            ms = next((v["population"] for v in verdicts.values() if v["config"] == cfg and v["label_rule"] == "bar"
                       and v["population"] != SF_POPULATION and v["stage"] != "P1"), BAR_POPULATION)
            ap = by(cfg, PARENT, ms)
            ac = by(cfg, "single-shot-wide", ms) if arm == "deep-research+llm" else None
            cp = by(f"single-shot-wide@{model}", PARENT, ms) if arm == "deep-research+llm" else None
            hv = by(cfg, PARENT, SF_POPULATION, rule="em_bounded")
            if ap is None and ac is None:
                continue
            cost = costs.get(model, {}).get(arm) or {}
            mult_p = cost.get("tokens_ratio_to_parent")

            def multipliers(ref: str, cost: dict = cost) -> str:
                """The declared cost multipliers against ref ("control" or "parent"): tokens per question, LLM calls and
                LLM wall time within job (rules 1 and 4)."""
                got = [f"x{cost[k]} the {what}" for k, what in ((f"tokens_ratio_to_{ref}", "tokens"), (f"llm_calls_ratio_to_{ref}", "LLM calls"),
                                                                (f"llm_seconds_ratio_to_{ref}", "LLM wall time within job"))
                       if cost.get(k) is not None]
                return "at " + (", ".join(got[:-1]) + " and " + got[-1] if len(got) > 1 else "".join(got))
            ids = [v["id"] for v in (ac, ap, cp, hv) if v]
            roles = "; ".join(f"{v['id']}: {'the declared primary' if v['role'] == 'primary' else 'exploratory'}" for v in (ac, ap, cp, hv) if v)
            s = None
            if ac and ac["lo"] > 0:
                s = (f"the loop's searching adds correctness that the same context budget from one search does not: Δ [{ac['lo']:+.3f}, {ac['hi']:+.3f}], "
                     f"{multipliers('control')} of single-shot-wide" + (f"; vs single-shot: {_iv(ap)}, {ap['word']}" if ap else ""))
            elif ac and ac["hi"] < 0:
                s = (f"the loop's searching costs correctness against one search with the same context budget: Δ [{ac['lo']:+.3f}, {ac['hi']:+.3f}]"
                     + (f"; vs single-shot: {_iv(ap)}, {ap['word']}" if ap else ""))
            elif ac and ap and cp and ap["lo"] > 0 and cp["lo"] > 0 and ac["hi"] < margin:
                s = (f"the gain over single-shot is a context gain: one wider retrieval gets it with one call; any extra gain from the "
                     f"loop's searching is below +{margin:.2f} at 95%")
            elif ap and ap["lo"] > 0:
                if arm == "deep-research+llm":
                    s = (f"beats single-shot: Δ [{ap['lo']:+.3f}, {ap['hi']:+.3f}]; this design cannot separate searching from context"
                         + (f" (vs single-shot-wide: Δ [{ac['lo']:+.3f}, {ac['hi']:+.3f}])" if ac else ""))
                else:
                    s = f"beats single-shot while showing at most single-shot's eight chunks: Δ [{ap['lo']:+.3f}, {ap['hi']:+.3f}], {multipliers('parent')}"
            elif ap and ap["hi"] < 0:
                s = f"costs correctness against single-shot as well as tokens: Δ [{ap['lo']:+.3f}, {ap['hi']:+.3f}]"
            elif ap and ap["hi"] < margin:
                s = (f"not worth its tokens on these questions: any gain over single-shot is below +{margin:.2f} at 95% "
                     f"(Δ [{ap['lo']:+.3f}, {ap['hi']:+.3f}]), at x{mult_p} the tokens")
            elif ap:
                s = f"no difference detected at n = {ap['n']}: Δ [{ap['lo']:+.3f}, {ap['hi']:+.3f}] vs single-shot; a gain up to {ap['hi']:+.3f} is not excluded"
            if s is None:
                continue
            if hv:
                if hv["lo"] >= harm:
                    s += f"; no harm to simple lookups beyond {harm:.2f} at 95%"
                elif hv["hi"] < 0:
                    s += f"; harms simple lookups: Δ [{hv['lo']:+.3f}, {hv['hi']:+.3f}]"
                else:
                    s += f"; harm to simple lookups not excluded: Δ [{hv['lo']:+.3f}, {hv['hi']:+.3f}]"
            elif any(v["config"] == cfg and v["population"] == SF_POPULATION and v.get("status") == "not run" for v in verdicts.values()):
                s += "; harm to simple lookups not measured (not run under the reasoning-on branch)"
            out.append({"config": cfg, "sentence": f"{cfg}: {s} ({roles})", "inputs": ids})
    return out


def replication_reading(fixture: dict | None, variants: dict | None) -> str | None:
    if not fixture or not variants or fixture.get("status") != "computed" or variants.get("status") != "computed":
        return None
    fw, vw = fixture["word"], variants["word"]
    if fw == vw == "above zero":
        return "replicated: a win on fixture v1 and on the variant corpora"
    if fw == vw == "below zero":
        return "replicated: a loss on both"
    if fw == vw == "covers zero":
        return "consistent: no effect detected in either"
    if "covers zero" in (fw, vw):
        return f"not replicated: fixture {fw}, variants {vw}"
    return f"contradicted: fixture {fw}, variants {vw}"


# ---- the sidecars -----------------------------------------------------------------------------------------------------
RESULTS_FILE = "bench/results/agent_loops.json"
TRAJECTORIES = "bench/results/agent_loops.trajectories.jsonl.gz"
CHUNKS = "bench/results/agent_loops.chunks.json.gz"


def write_gz(path: Path, data: bytes) -> None:
    import gzip

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0, filename="") as gz:
        gz.write(data)


def read_gz(path: Path) -> bytes:
    import gzip

    return gzip.decompress(Path(path).read_bytes())


def chunk_table(corpus: str, corpora_dir: Path | None, root: Path) -> list[dict]:
    """Every chunk of a corpus in index order (the trajectories' integer chunk references), from the chunker alone."""
    from app.eval.agent_loops_run import corpus_paths

    files_root, _ = corpus_paths(corpus, corpora_dir, root)
    index = build_index(files_root, embedder_name="hash", enable_rerank=False)
    return [{"id": c.chunk_id, "path": c.path, "start": c.start_byte, "end": c.end_byte, "text": c.text,
             "sha256": llm_nodes.sha256_text(c.text)} for c in index.chunks]


def _row_line(r: dict) -> str:
    return json.dumps(r, ensure_ascii=False, sort_keys=True)


def pack(work: Path, corpora_dir: Path | None, root: Path, stages: Sequence[str]) -> dict[str, Any]:
    """Collect every trajectory line of `stages` (every attempt, in a fixed order) and the chunk tables of their
    corpora into the two gzip sidecars (gzip mtime 0, level 9: a re-run is byte-identical). The rows of every other
    stage already in the sidecar are kept, as the segments of other stages are, so packing one stage never drops
    another; and a re-packed stage must keep every row the sidecar already holds for it (trajectories are append-only),
    so a pack from the wrong work directory is refused."""
    lines: list[str] = []
    for stage in stages:
        for path in sorted((Path(work) / "trajectories" / stage).rglob("*.jsonl")):
            lines += [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    rows = [json.loads(ln) for ln in lines]
    old_rows: list[dict] = []
    old_tables: dict[str, list[dict]] = {}
    if (root / TRAJECTORIES).exists():
        old_rows, old_tables = load_sidecars(root) if (root / CHUNKS).exists() else (
            [json.loads(ln) for ln in read_gz(root / TRAJECTORIES).decode("utf-8").splitlines() if ln.strip()], {})
        new = {_row_line(r) for r in rows}
        lost = [r for r in old_rows if r["stage"] in stages and _row_line(r) not in new]
        if lost:
            raise SystemExit(f"packing {','.join(stages)} from {Path(work).name} would drop {len(lost)} rows the sidecar holds "
                             f"(e.g. {lost[0]['stage']} {lost[0]['model']} {lost[0]['arm']} t{lost[0]['trial']} {lost[0]['id']})")
        rows = [r for r in old_rows if r["stage"] not in stages] + rows
    rows.sort(key=lambda r: (STAGE_ORDER.index(r["stage"]) if r["stage"] in STAGE_ORDER else 9, MODEL_ORDER.index(r["model"]),
                             r["corpus"], ARMS.index(r["arm"]), r["trial"], r["id"], r["attempt"]))
    write_gz(root / TRAJECTORIES, "".join(_row_line(r) + "\n" for r in rows).encode())
    corpora = sorted({r["corpus"] for r in rows})
    tables = {c: old_tables[c] if c in old_tables else chunk_table(c, corpora_dir, root) for c in corpora}
    write_gz(root / CHUNKS, json.dumps(tables, sort_keys=True, ensure_ascii=False).encode())
    segs = [json.loads(p.read_text()) for p in sorted((Path(work) / "segments").glob("*.json"))]
    segs = [s for s in segs if s.get("stage") in stages]
    old = json.loads((root / SEGMENTS).read_text()) if (root / SEGMENTS).exists() else []
    keep = [s for s in old if s.get("stage") not in stages]
    (root / SEGMENTS).write_text(json.dumps(scrub(keep + segs, root=root), indent=1, sort_keys=True) + "\n")
    return {"rows": len(rows), "corpora": corpora, "segments": len(segs)}


def load_sidecars(root: Path) -> tuple[list[dict], dict[str, list[dict]]]:
    rows = [json.loads(ln) for ln in read_gz(root / TRAJECTORIES).decode("utf-8").splitlines() if ln.strip()]
    return rows, json.loads(read_gz(root / CHUNKS))


def last_attempts(rows: Sequence[dict]) -> list[dict]:
    last: dict[tuple, dict] = {}
    for r in rows:
        last[(r["stage"], r["model"], r["corpus"], r["arm"], r["trial"], r["id"])] = r
    return list(last.values())


# ---- the prompt rebuild (declared infrastructure defect 3) --------------------------------------------------------------
def _hits(ids: Sequence[int], chunks: Sequence[dict]):
    from app.retrieval.types import Chunk, RetrievalHit

    return [RetrievalHit(chunk=Chunk(chunk_id=chunks[i]["id"], path=chunks[i]["path"], text=chunks[i]["text"],
                                     start_byte=chunks[i]["start"], end_byte=chunks[i]["end"]), score=0.0, rank=k + 1)
            for k, i in enumerate(ids)]


def prompt_of(call: dict, chunks: Sequence[dict]) -> str:
    """The exact prompt of a stored call, rebuilt from its reference and the chunk table."""
    from app.agent.generate import build_prompt

    ref, t = call["ref"], call["template"]
    if t == "answer.build_prompt":
        return build_prompt(ref["question"], _hits(ref["shown"], chunks), n=ref["n"])
    if t.startswith("grader."):
        return llm_nodes.grader_prompt(ref["question"], _hits(ref["shown"], chunks), llm_nodes.TEMPLATES[t])
    if t.startswith("rewrite."):
        return llm_nodes.rewrite_prompt(ref["question"], ref["queries"], _hits(ref["hits"], chunks), llm_nodes.TEMPLATES[t])
    if t == "expander.as_built":
        q = (ref["question"] or "").strip()
        return f"Write {ref['n'] - 1} short alternative search queries for: {q}\nOne per line, no numbering."
    raise ValueError(f"unknown template {t}")


SEGMENTS = "bench/results/agent_loops.segments.json"
RULES = ("bar", "em_bounded", "judge_with_em_on_single_value")


def _mean_ci(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    m, lo, hi = mean_ci(values, resample_indices(len(values)))
    return {"mean": _r(m), "lo": _r(lo), "hi": _r(hi), "n": len(values)}


def _tokens(calls: Sequence[dict], key: str) -> int:
    return sum(int(c.get(key) or 0) for c in calls)


def cost_block(eps: Sequence[dict], search_median: float | None = None) -> dict[str, Any]:
    """Cost per episode (a question x trial) over `eps`: LLM calls, searches, prompt, output and cached tokens (server
    counts), LLM wall seconds within the job, search time charged at the preflight's median (search_median, seconds per
    search on the episodes' corpus; searches served from the cache cost no job time), the answer call's prompt tokens,
    the chunks shown and the scratchpad tokens used (the wide and Deep Research arms)."""
    calls = [c for e in eps for c in e["calls"]]
    answered = [e for e in eps if not e["scored"]["failed"]]
    pads = [e["scratchpad"] for e in eps if isinstance(e.get("scratchpad"), dict)]
    n = max(1, len(eps))
    searches = sum(len(e["searches"]) for e in eps) / n
    return {
        "episodes": len(eps),
        "llm_calls": _r(len(calls) / n, 3), "searches": _r(searches, 3),
        "search_seconds_charged": _r(searches * search_median, 3) if search_median is not None else None,
        "prompt_tokens": _r(_tokens(calls, "prompt_eval_count") / n, 1), "output_tokens": _r(_tokens(calls, "eval_count") / n, 1),
        "cached_tokens": _r(sum(sum(int(v or 0) for v in (c.get("cache_fields") or {}).values() if isinstance(v, (int, float))) for c in calls) / n, 1),
        "llm_seconds": _r(sum(e["llm_seconds"] for e in eps) / n, 3),
        "answer_prompt_tokens": _r(_tokens([c for c in calls if c["role"] == "answer"], "prompt_eval_count") / n, 1),
        "shown_chunks": _r(sum(len(e["answer"]["shown"]) for e in answered) / max(1, len(answered)), 2),
        "scratchpad_tokens_used": _r(sum(int(p.get("tokens") or 0) for p in pads) / len(pads), 1) if pads else None,
        "scratchpad_items": _r(sum(int(p.get("n") or 0) for p in pads) / len(pads), 2) if pads else None,
    }


GUARD_NOTE = ("the deterministic guard columns (reported, not in the bar), over the sampled multi-step episodes the judge "
              "labelled (failures and abstentions alone carry no judge label): bounded exact match "
              "(exact_match_label(..., bounded=True)) on the single-value golds against the judge's correct / not correct, "
              "with every disagreement by question id; and, for the composite golds, whether every ';'- or ','-part of the "
              "gold appears in the answer under the same bounded matching, against the judge")
JUDGE_STORED_STYLE_NOTE = ("judge_stored's mean_correctness (correct 1, partial 0.5, wrong 0) over the sampled multi-step "
                           "episodes with failure rows left out (uncited, empty, truncated, loop refusals); abstentions alone "
                           "stay in as wrong. Descriptive, for comparison with M42's committed means; not the bar, whose "
                           "failures score 0 in the denominator")


def raw_gold_parts(text: str) -> list[str]:
    """A gold's parts as written: split on ";" then ",", stripped (gold_parts normalises them for comparing golds)."""
    return [p.strip() for semi in (text or "").split(";") for p in semi.split(",") if p.strip()]


def guard_columns(eps: Sequence[dict]) -> dict[str, Any]:
    """GUARD_NOTE, over `eps` (one arm's sampled episodes)."""
    from app.eval.jury import cohens_kappa

    single: list[tuple[bool, bool]] = []
    comp: list[tuple[bool, bool]] = []
    disagree: dict[str, Counter] = {}
    for e in eps:
        q, lab = e["q"], e["labels"]["bar"]
        if q.category not in MULTI_STEP or lab["by"] != "judge":
            continue
        judge, text = lab["label"] == "correct", e["scored"]["judged_text"]
        if gold_form(q.answer) == "single_value":
            em = exact_match_label(text, q.answer, bounded=True) == "correct"
            single.append((em, judge))
            if em != judge:
                disagree.setdefault(q.id, Counter())["exact_match_only" if em else "judge_only"] += 1
        else:
            parts = raw_gold_parts(q.answer)
            comp.append((bool(parts) and all(exact_match_label(text, p, bounded=True) == "correct" for p in parts), judge))

    def agreement(pairs: list[tuple[bool, bool]]) -> dict[str, Any]:
        word = lambda x: "correct" if x else "not correct"  # noqa: E731
        return {"n": len(pairs), "agree": sum(1 for a, b in pairs if a == b),
                "kappa": round(cohens_kappa([word(a) for a, _ in pairs], [word(b) for _, b in pairs]), 4) if pairs else None,
                "guard_correct": sum(1 for a, _ in pairs if a), "judge_correct": sum(1 for _, b in pairs if b)}

    return {"single_value_exact_match": {**agreement(single),
                                         "disagreements_by_id": {k: dict(sorted(v.items())) for k, v in sorted(disagree.items())}},
            "composite_every_part": agreement(comp)}


def arm_metrics(eps: Sequence[dict], gold: Sequence[GoldQuestion], trials: Sequence[int], held_out: set[str],
                search_median: float | None = None) -> dict[str, Any]:
    """Descriptive per-(model, arm) block on fixture v1 (P0, P2): success by population (pass^1 over the sampled trials,
    and pass^2..5), the 1/0.5/0 score, trial 0, failures, grounding, over-inclusion, the guard columns, the
    judge_stored-style mean without failures, cost and loop behaviour."""
    from app.eval.llm_eval import deterministic_checks

    by_q: dict[str, dict[int, dict]] = {}
    for e in eps:
        by_q.setdefault(e["id"], {})[e["trial"]] = e
    pops = {"multi_step": [q for q in gold if q.category in MULTI_STEP], "multi_step_held_out": [q for q in gold if q.id in held_out],
            "simple_factual": [q for q in gold if q.category == SIMPLE], "all": list(gold)}
    out: dict[str, Any] = {}
    for name, qs in pops.items():
        complete = all(t in by_q.get(q.id, {}) and by_q[q.id][t]["labels"]["bar"]["success"] is not None for q in qs for t in trials)
        if not complete or not trials:
            out[name] = {"status": "incomplete"}
            continue
        succ = [[by_q[q.id][t]["labels"]["bar"]["success"] for t in trials] for q in qs]
        block = {"success_pass1": _mean_ci([sum(x) / len(x) for x in succ]),
                 "score_1_05_0": _mean_ci([sum(by_q[q.id][t]["labels"]["bar"]["score"] for t in trials) / len(trials) for q in qs])}
        for k in range(2, len(trials) + 1):
            block[f"pass^{k}"] = _r(sum(pass_hat_k(sum(x), len(x), k) for x in succ) / len(succ))
        t0 = [by_q.get(q.id, {}).get(0) for q in qs]
        if all(e and e["labels"]["bar"]["success"] is not None for e in t0):
            block["trial0_success"] = _r(sum(e["labels"]["bar"]["success"] for e in t0) / len(t0))
        out[name] = block
    sampled = [e for e in eps if e["trial"] in trials]
    fails = Counter(e["scored"]["failed"] for e in sampled if e["scored"]["failed"])
    answered = [e for e in sampled if not e["scored"]["failed"]]
    checks = []
    for e in answered:
        q = e["q"]
        checks.append(deterministic_checks(q, e["answer"]["raw"], e["shown_hits"]))
    calls = [c for e in sampled for c in e["calls"]]
    n = max(1, len(sampled))
    out["failures"] = dict(sorted(fails.items()))
    out["low_confidence_rate"] = _rate(sum(1 for e in sampled if e.get("confidence") == "low"), len(sampled))
    uncited = [e for e in sampled if e["scored"]["failed"] == "uncited_answer"]
    multi = [(e, m) for e in uncited for m in [multi_tag_brackets(e["answer"]["raw"])] if m]
    in_shown = sum(1 for e, m in multi for shown in [{(h.chunk.path, h.chunk.start_byte, h.chunk.end_byte) for h in e["shown_hits"]}]
                   if all(tag in shown for tags in m for tag in tags))
    out["grounding"] = {
        "uncited_rate": _rate(fails.get("uncited_answer", 0), len(sampled)),
        "uncited_multi_tag_bracket": {
            "uncited": len(uncited), "with_a_multi_tag_bracket": len(multi), "every_split_tag_in_the_shown_context": in_shown,
            "note": ("uncited answers whose reply holds a bracket with several path:start-end tags, a form the committed "
                     "citation parser (one tag per bracket) does not read; and of those, the ones whose tags, taken one by "
                     "one, are all tags of the context the answer call was shown. Counted, not relabelled: the declared rule "
                     "scores these answers uncited, and they were not judged")},
        "cited_in_retrieved": _rate(sum(1 for c in checks if c["cited_in_retrieved"]), sum(1 for c in checks if c["cited_in_retrieved"] is not None)),
        "values_in_cited_bytes": _rate(sum(1 for c in checks if c["values_in_cited_bytes"] and c["n_values"]), sum(1 for c in checks if c["n_values"])),
        "abstention_only_rate": _rate(sum(1 for c in checks if c["abstention_only"]), len(sampled)),
    }
    out["over_inclusion"] = {
        "answer_chars_mean": _r(sum(len(e["scored"]["judged_text"]) for e in answered) / max(1, len(answered)), 1),
        "values_stated_mean": _r(sum(c["n_values"] for c in checks) / max(1, len(checks)), 3),
        "gold_parts_mean": _r(sum(len(gold_parts(e["q"].answer)) for e in answered) / max(1, len(answered)), 3),
        "cited_paths_mean": _r(sum(len(e["scored"]["cited_paths"]) for e in answered) / max(1, len(answered)), 3),
        "gold_paths_mean": _r(sum(len(e["q"].relevant_paths) for e in answered) / max(1, len(answered)), 3),
    }
    ms_eps = [e for e in sampled if e["q"].category in MULTI_STEP]
    out["guard_columns"] = {"note": GUARD_NOTE, **guard_columns(ms_eps)}
    kept = [e for e in ms_eps if not e["scored"]["failed"] and e["labels"]["bar"]["score"] is not None]
    out["judge_stored_style_multi_step"] = {
        "note": JUDGE_STORED_STYLE_NOTE, "mean_correctness": _mean_ci([e["labels"]["bar"]["score"] for e in kept]),
        "correct_rate": _rate(sum(1 for e in kept if e["labels"]["bar"]["success"]), len(kept)),
        "failure_rows_left_out": sum(1 for e in ms_eps if e["scored"]["failed"])}
    out["cost_per_question"] = {"population": "every question the arm ran (all 136, or the 34 multi-step under the reasoning-on branch)",
                                **cost_block(sampled, search_median)}
    # the bar's population: success and cost on the same questions (the chart, the README cost columns, the multipliers)
    out["cost_per_question_multi_step"] = {"population": "the 34 multi-step questions", **cost_block(ms_eps, search_median)}
    out["loop"] = {
        "iterations": dict(sorted(Counter(e.get("iterations") for e in sampled).items(), key=lambda kv: str(kv[0]))),
        "stop": dict(Counter(e.get("stop") for e in sampled if e.get("stop"))),
        "authors": dict(Counter(a for e in sampled for a in (e.get("authors") or []))),
        "distinct_queries_mean": _r(sum(len({x.lower() for x in (e.get("queries") or [])}) for e in sampled) / n, 3),
        "grader_calls": sum(len(e.get("grader") or []) for e in sampled),
        "grader_unparsed": sum(1 for e in sampled for g in (e.get("grader") or []) if g["unparsed"]),
        "grader_out_of_range": sum(g["out_of_range"] for e in sampled for g in (e.get("grader") or [])),
        "rewriter_calls": sum(len(e.get("rewriter") or []) for e in sampled),
        "rewrite_empty": sum(1 for e in sampled for w in (e.get("rewriter") or []) if w["empty"]),
        "node_capped": sum(node_capped_calls(e, e.get("context"))[0] for e in sampled),
        "node_context_filled": sum(node_capped_calls(e, e.get("context"))[1] for e in sampled),
        "truncated_calls": truncation_count(sampled),
        "truncation_readings_differ": sum(1 for e in sampled if e.get("truncation_readings_differ")),
        "truncation_kinds": dict(sorted(Counter(f"{'answer' if c['role'] == 'answer' else 'node'}:{k}" for e in sampled for c in e["calls"]
                                                for k in [call_truncation(c, e.get("context"))] if k).items())),
        "infrastructure_reruns": sum(1 for e in sampled if e["attempt"] > 1),
    }
    return out


def compute(root: Path, judge_files: Sequence[Path], run_log: dict) -> dict[str, Any]:
    """Every value of the results file that is computed (no header): from the sidecars, the judge files and the gold."""
    from app.eval.agent_loops_run import corpus_gold, p1_template_meta

    rows_all, chunks = load_sidecars(root)
    rows = last_attempts(rows_all)
    branch = reasoning_on_models(rows)
    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    gold_by_corpus: dict[str, dict[str, GoldQuestion]] = {"fixture": {q.id: q for q in gold}}
    templates: dict[str, dict[str, str]] = {}
    for corpus in sorted({r["corpus"] for r in rows} - {"fixture"}):
        gold_by_corpus[corpus] = {q.id: q for q in corpus_gold(corpus, root)}
        templates[corpus] = {m["id"]: m["template"] for m in p1_template_meta(int(corpus[1:]))
                             if not m["constant_answer"] and gold_by_corpus[corpus][m["id"]].category in MULTI_STEP}
    contexts = job_contexts(root, run_log)
    files, exp = export_sets(rows, chunks, gold_by_corpus, contexts)
    judges = load_judges(judge_files, root)
    by_name = {j["file"]: j for j in judges}
    plan = judge_plan(judges, sorted({family(r["model"]) for r in rows}))
    judge_ok = plan["level"] in (1, 2)
    bar_population = BAR_POPULATION if judge_ok else FALLBACK_POPULATION
    bar_label_rule = BAR_LABEL_RULE if judge_ok else FALLBACK_LABEL_RULE
    refused: Counter = Counter()
    used: Counter = Counter()
    labelled = []
    for r in rows:
        q = gold_by_corpus[r["corpus"]][r["id"]]
        context = row_context(r, contexts)
        s = scored_answer(r, chunks[r["corpus"]], context)
        strict = scored_answer(r, chunks[r["corpus"]], context, reading="53cb7ff")
        m = exp["mapping"].get(f"{r['stage']}|{r['model']}|{r['arm']}|{r['trial']}|{export_id(r['corpus'], r['id'])}") or {}
        verdict, by_file = judged_verdict(r["model"], (m["verdict"], export_id(r["corpus"], r["id"])) if m.get("verdict") else None,
                                          by_name, plan, refused)
        if by_file:
            used[f"{by_name[by_file]['judge']} on {r['model']}"] += 1
        e = dict(r)
        e.update(q=q, scored=s, context=context, labels={rule: episode_label(q, s, verdict, rule) for rule in RULES},
                 labels_53cb7ff={rule: episode_label(q, strict, verdict, rule) for rule in RULES},
                 truncation_readings_differ=s["failed"] != strict["failed"],
                 shown_hits=_hits(r["answer"]["shown"], chunks[r["corpus"]]) if r.get("answer") else [])
        labelled.append(e)
    tables = success_tables(labelled, templates)
    tables_strict = success_tables(labelled, templates, labels="labels_53cb7ff")
    trials = {st: list(run_log.get("trials", {}).get(st, SAMPLED_TRIALS)) for st in STAGE_ORDER}
    rule_authored: dict[tuple, set] = {}
    prompts: dict[tuple, dict] = {}
    counts: dict[tuple, Counter] = {}
    for e in labelled:
        qk = question_key(e["stage"], e["corpus"], e["id"], templates)
        if e["arm"] == "deep-research+llm" and {"rule-id", "rule-current"} & set(e.get("authors") or []):
            rule_authored.setdefault((e["stage"], e["model"], e["arm"]), set()).add((qk, (e["corpus"], e["trial"])))
        ans = [c for c in e["calls"] if c["role"] == "answer"]
        prompts.setdefault((e["stage"], e["model"], e["arm"]), {}).setdefault(qk, {})[(e["corpus"], e["trial"])] = ans[-1]["prompt_sha256"] if ans else None
        if e["trial"] in trials[e["stage"]]:
            c = counts.setdefault((e["stage"], e["model"], e["arm"]), Counter())
            c["truncated_calls"] += truncation_count([e])
            capped, filled = node_capped_calls(e, e["context"])
            c["node_capped"] += capped
            c["node_context_filled"] += filled
            c["truncation_readings_differ"] += int(e["truncation_readings_differ"])
            c["infrastructure_reruns"] += int(e["attempt"] > 1)
    ties: dict[tuple, set] = {}
    for spec in VERDICTS:
        st, m, a, b = spec["stage"], spec["model"], spec["arm"], spec["reference_arm"]
        pa, pb = prompts.get((st, m, a), {}), prompts.get((st, m, b), {})
        ties[(st, m, a, b)] = {k for k in pa if k in pb and all(pa[k].get(c) is not None and pa[k].get(c) == pb[k].get(c)
                                                                    for c in _cells(st, templates, trials[st]))}
    ctx = {"gold": gold, "templates": templates, "trials": trials, "not_run": run_log.get("not_run", {}),
           "not_run_models": run_log.get("not_run_models", {}), "bar_label_rule": bar_label_rule, "rule_authored": rule_authored,
           "structural_ties": ties, "arm_counts": {k: dict(v) for k, v in counts.items()}}
    specs = []
    for spec in VERDICTS:
        s = dict(spec)
        if s["population"] == BAR_POPULATION:
            s["population"] = bar_population
        if s["label_rule"] == "bar":
            s["label_rule"] = bar_label_rule
        if s["model"] in branch:
            lab = model_label(s["model"], branch)
            s.update(config=f"{s['arm']}@{lab}", reference=f"{s['reference_arm']}@{lab}", label=f"{s['label']}; {BRANCH_LABEL}")
            if s["id"].split(".")[0] in BRANCH_NOT_RUN:
                s["not_run_reason"] = BRANCH_NOT_RUN_REASON
        specs.append(s)
    computed = {s["id"]: compute_verdict(s, tables, ctx) for s in specs}
    for s in specs:  # the truncation-reading sensitivity, beside every computed verdict
        v = computed[s["id"]]
        if v.get("status") != "computed":
            continue
        differ = sum(int(((v.get("arms") or {}).get(a) or {}).get("truncation_readings_differ", 0)) for a in (s["arm"], s["reference_arm"]))
        sens: dict[str, Any] = {"reading": "53cb7ff", "episodes_differ": differ}
        if differ:
            w = compute_verdict(s, tables_strict, ctx)
            sens.update({k: w.get(k) for k in ("status", "a", "b", "delta", "lo", "hi", "word")})
            sens["verdict_changes"] = w.get("word") != v.get("word")
        v["truncation_sensitivity"] = sens
    split_train, split_test = split_questions(gold)
    held_out = {gold[i].id for i in split_test} & {q.id for q in gold if q.category in MULTI_STEP}
    cache = json.loads(read_gz(root / SEARCH_CACHE)) if (root / SEARCH_CACHE).exists() else {}
    search_median = {c: v.get("search_seconds_median") for c, v in (cache.get("corpora") or {}).items()}
    per_arm: dict[str, Any] = {}
    for stage in ("P0", "P2"):
        for model in MODEL_ORDER:
            for arm in ARMS:
                eps = [e for e in labelled if (e["stage"], e["model"], e["arm"]) == (stage, model, arm)]
                if eps:
                    block = {"stage": stage, "model": model, "arm": arm,
                             **arm_metrics(eps, gold, trials[stage], held_out, search_median.get("fixture"))}
                    if model in branch:
                        block["label"] = BRANCH_LABEL
                        for pop in ("simple_factual", "all"):
                            block[pop] = {"status": "not run", "reason": BRANCH_NOT_RUN_REASON}
                    per_arm[f"{arm}@{model_label(model, branch)}"] = block
    per_category: dict[str, Any] = {}
    for cfg, block in per_arm.items():
        arm, model = block["arm"], block["model"]
        eps = [e for e in labelled if e["model"] == model and e["arm"] == arm and e["stage"] in ("P0", "P2") and e["trial"] in trials["P0"]]
        per_category[cfg] = {}
        for cat in MULTI_STEP:
            qs = [q.id for q in gold if q.category == cat]
            vals = [[e["labels"]["bar"]["success"] for e in eps if e["id"] == qid] for qid in qs]
            if all(len(v) == len(trials["P0"]) and None not in v for v in vals):
                per_category[cfg][cat] = _mean_ci([sum(v) / len(v) for v in vals])
    device = ((cache.get("device") or {}).get("device_name")) or "the preflight's GPU"
    costs: dict[str, dict] = {"population": "the 34 multi-step questions (the bar's), sampled trials: cost_per_question_multi_step",
                              "wall_time": ("LLM wall seconds are the sum of an episode's client-measured call durations. Every arm of "
                                            "a question ran in the same job (same node, GPU and threads), so the ratios compare arms "
                                            "within a model; the models ran on different GPUs (segments[].gpu), so LLM seconds do "
                                            "not compare models"),
                              "search_time": (f"search_seconds_charged: searches per question x the preflight's median search time on "
                                              f"the corpus ({device}, one search at a time; {SEARCH_CACHE} "
                                              "corpora.<corpus>.search_seconds_median), labelled, not measured: searches served from "
                                              "the cache cost no time in the job, and LLM-written queries searched in the job are "
                                              "charged the same median")}
    for cfg, block in per_arm.items():
        arm, model = block["arm"], model_label(block["model"], branch)
        ref = per_arm.get(f"{CONTROL.get(arm, PARENT)}@{model}", {})
        par = per_arm.get(f"{PARENT}@{model}", {})
        tok = lambda b: (b.get("cost_per_question_multi_step") or {}).get("prompt_tokens", 0) + (b.get("cost_per_question_multi_step") or {}).get("output_tokens", 0)  # noqa: E731
        cq = lambda b, k: (b.get("cost_per_question_multi_step") or {}).get(k)  # noqa: E731
        ratio = lambda k, b: _r(cq(block, k) / cq(b, k), 2) if cq(block, k) is not None and cq(b, k) else None  # noqa: E731
        costs.setdefault(model, {})[arm] = {"tokens_per_question": _r(tok(block), 1),
                                            "tokens_ratio_to_control": _r(tok(block) / tok(ref), 2) if tok(ref) else None,
                                            "tokens_ratio_to_parent": _r(tok(block) / tok(par), 2) if tok(par) else None,
                                            "llm_calls_per_question": cq(block, "llm_calls"),
                                            "llm_calls_ratio_to_control": ratio("llm_calls", ref),
                                            "llm_calls_ratio_to_parent": ratio("llm_calls", par),
                                            "llm_seconds_per_question": cq(block, "llm_seconds"),
                                            "llm_seconds_ratio_to_control": ratio("llm_seconds", ref),
                                            "llm_seconds_ratio_to_parent": ratio("llm_seconds", par),
                                            "searches_per_question": cq(block, "searches"),
                                            "search_seconds_charged_per_question": cq(block, "search_seconds_charged")}
    context_match: dict[str, Any] = {
        "note": ("the declared primary's comparison and its gemma (S2) and 122B (X0) analogues are context-matched by design; "
                 "per arm, over the sampled multi-step episodes: the answer call's prompt tokens (the shown context, server "
                 "counts), the scratchpad tokens used (tokenize() counts of the full chunks, budget 2048) and items, and the "
                 "chunks shown")}
    for vid in ("V0", "S2", "X0"):
        v = computed.get(vid) or {}
        context_match[vid] = {"status": v.get("status"), "arms": {
            cfg: {k: ((per_arm.get(cfg) or {}).get("cost_per_question_multi_step") or {}).get(k)
                  for k in ("answer_prompt_tokens", "scratchpad_tokens_used", "scratchpad_items", "shown_chunks")}
            for cfg in (v.get("config"), v.get("reference")) if cfg}}
    return {
        "bar_population": bar_population, "bar_label_rule": bar_label_rule,
        "judge": {"files": [{k: v for k, v in j.items() if k != "verdicts"} for j in judges], "level": plan["level"],
                  "files_by_policy_family": plan["by_family"], "judge_label_used": judge_ok,
                  "family_check": {"verdicts_used_by_judge_and_policy": dict(sorted(used.items())),
                                   "refused_same_family": dict(sorted(refused.items())),
                                   "passes": not refused and all(family(k.split(" on ")[0]) != family(k.split(" on ")[1]) for k in used),
                                   "rule": "no verdict is read from a judge of the episode's own policy family (qwen, gemma, gpt-oss), "
                                           "deduplicated rows included"},
                  **({"published": ("fallback judges (2): each model's sets were judged by another family's judge; only "
                                    "within-model verdicts are published, no cross-model comparison or pooled number, and "
                                    "P2's rows are not placed beside the 27B's")} if plan["level"] == 2 else {}),
                  **({} if judge_ok else {"fallback": FALLBACK_LABEL})},
        "export": {"files": {k: llm_nodes.sha256_text(v) for k, v in sorted(files.items())},
                   "dedup_group_sizes": {str(k): v for k, v in sorted(exp["group_sizes"].items())},
                   "reasons": dict(Counter(v["reason"] for v in exp["mapping"].values()))},
        "verdicts": list(computed.values()),
        "reading": reading_sentences(computed, costs, branch),
        "replication": {"R0_vs_V0": replication_reading(computed.get("V0"), computed.get("R0")),
                        **{f"{r}_vs_{s}": replication_reading(computed.get(s), computed.get(r)) for r, s in (("R1.1", "S1.1"), ("R1.2", "S1.2"))}},
        "per_arm": per_arm, "per_category": per_category, "costs": costs, "context_match": context_match,
        "truncation": {"readings": TRUNCATION_READINGS, "bar_reading": "bar",
                       "episodes_differ_by_arm": {f"{st}|{model_label(m, branch)}|{a}": c.get("truncation_readings_differ", 0)
                                                  for (st, m, a), c in sorted(counts.items(), key=lambda kv: (STAGE_ORDER.index(kv[0][0]), MODEL_ORDER.index(kv[0][1]), ARMS.index(kv[0][2])))},
                       "note": ("episodes_differ_by_arm counts, over the sampled trials, the episodes that fail under the 53cb7ff "
                                "reading and not under the bar's: an episode whose only truncation is a grader, rewriter or "
                                "expander call whose generation filled the context. Every verdict carries "
                                "truncation_sensitivity, recomputed under the 53cb7ff reading where that count is non-zero. "
                                "A call the server log flagged whose own counts show neither a cut nor a filled context "
                                "(log_only) fails under both readings; per_arm.<config>.loop.truncation_kinds counts every kind, "
                                "by role. truncated_calls (per arm, and in each verdict's arms block) counts the episodes with a "
                                "truncated call under the bar's reading whatever failure kind the episode is scored under: an "
                                "answer call that ended at its length limit with an empty reply is scored empty_reply and "
                                "counted here")},
        "m42_comparison": m42_comparison(labelled, root),
        "episodes": {"rows": len(rows_all), "last_attempts": len(rows),
                     "by_stage_model": dict(Counter(f"{r['stage']}|{r['model']}" for r in rows))},
        "reasoning_on": {"models": sorted(branch), **({"think_rule": think_rule_reading(root),
                                                       "pilot_answer_forms": pilot_answer_forms(root)} if branch else {})},
        "configuration": configuration_check(rows_all, root, run_log, branch),
        "p1": p1_block(root, rows),
        "disclosures": run_log.get("disclosures") or [],
    }


def group_missing(rows: Sequence[dict], stage: str, model: str, branch: set[str], root: Path, run_log: dict) -> list[str]:
    """The cells of one (stage, model) group with no usable episode: its declared population (the reasoning-on
    branch's for a branch model), every arm, every trial (trial 0 too, except under the branch and in P1). A last
    attempt that is an infrastructure failure counts as missing: it is re-run."""
    from app.eval.agent_loops_run import corpus_gold, stage_arms, stage_questions

    on = model in branch
    sampled = list(run_log.get("trials", {}).get(stage, SAMPLED_TRIALS))
    trials = sampled if (on or stage == "P1") else [0, *sampled]
    corpora = [f"v0{seed}" for seed in REPLICATION_SEEDS] if stage == "P1" else ["fixture"]
    have = {(r["corpus"], r["arm"], r["trial"], r["id"]) for r in rows if (r["stage"], r["model"]) == (stage, model)
            and (r.get("failure") or {}).get("class") != "infrastructure"}
    missing = []
    for c in corpora:
        qs = stage_questions(stage, c, corpus_gold(c, root), on)
        for arm in stage_arms(stage, on):
            for t in trials:
                missing += [f"{c}/{q.id}/{arm}/t{t}" for q in qs if (c, arm, t, q.id) not in have]
    return missing


def export(root: Path, groups: Sequence[str]) -> dict[str, Any]:
    """Write the judge's input sets for the complete (stage, model) `groups` ("P0:qwen3.5:27b") and the sanity sets,
    from the committed sidecars. An exported file is never rewritten: an existing file must come out byte-identical.
    With no group, only the sanity sets (built from the gold file alone) are written, so the judge's first segment
    (both gates) can run before any fixture episode exists."""
    from app.eval.agent_loops_run import corpus_gold

    wanted = [tuple(g.split(":", 1)) for g in groups]
    if not wanted and not (root / TRAJECTORIES).exists():
        rows_all, chunks = [], {}
    else:
        rows_all, chunks = load_sidecars(root)
    rows = last_attempts(rows_all)
    gold_by_corpus = {c: {q.id: q for q in corpus_gold(c, root)} for c in sorted({r["corpus"] for r in rows})}
    order = [(s, m) for s in STAGE_ORDER for m in MODEL_ORDER]
    last = max(order.index(w) for w in wanted) if wanted else -1
    # The declared order, enforced: a later set dedupes against every earlier one and an exported file is never
    # rewritten, so a group is exported only together with every earlier group that has episodes, and only complete.
    present = sorted({(r["stage"], r["model"]) for r in rows}, key=order.index)
    skipped = [f"{s}:{m}" for s, m in present if order.index((s, m)) <= last and (s, m) not in wanted]
    if skipped:
        raise SystemExit(f"export the groups in the declared order: include {', '.join(skipped)} (later sets dedupe against them)")
    run_log = json.loads((root / RUN_LOG).read_text()) if (root / RUN_LOG).exists() else {}
    branch_all = reasoning_on_models(rows)
    for s, m in wanted:
        miss = group_missing(rows, s, m, branch_all, root, run_log)
        if miss:
            raise SystemExit(f"{s}:{m} is incomplete ({len(miss)} cells missing, e.g. {', '.join(miss[:3])}): "
                             "a group is exported only when every shard of it is complete")
    upto = [r for r in rows if (r["stage"], r["model"]) in order[: last + 1]]
    files, _ = export_sets(upto, chunks, gold_by_corpus, job_contexts(root, run_log))
    out_dir = root / ANSWERS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    written, same = [], []
    branch = reasoning_on_models(upto)
    labels = {(s, slug(model_label(m, branch))) for s, m in wanted}
    targets = {**sanity_files(root), **{k: v for k, v in files.items() if tuple(k.split("_")[:2]) in labels}}
    for name, text in sorted(targets.items()):
        path = out_dir / name
        if path.exists():
            if path.read_text(encoding="utf-8") != text:
                raise SystemExit(f"{name} exists and would change: an exported set is never rewritten")
            same.append(name)
            continue
        path.write_text(text, encoding="utf-8")
        written.append(name)
    return {"written": written, "unchanged": same}


def _answer_file_key(p: Path) -> tuple[int, int, int]:
    _, model_slug, rest = p.stem.split("_", 2)
    arm, trial, _part = rest.rsplit("_", 2)
    base = model_slug.removesuffix(BRANCH_SUFFIX)
    return (next(i for i, m in enumerate(MODEL_ORDER) if slug(m) == base), int(trial[1:]), ARMS.index(arm))


def judge_answer_files(root: Path) -> list[Path]:
    """The judge's answer files in the fixed order: the sanity sets, then each stage's multi-step sets, then its others."""
    d = root / ANSWERS_DIR
    sanity = [d / f"sanity_{n}.jsonl" for n in SANITY_SETS if (d / f"sanity_{n}.jsonl").exists()]
    rest = []
    for stage in STAGE_ORDER:
        for part in ("ms", "other"):
            names = [p for p in d.glob(f"{stage}_*_{part}.jsonl")]
            rest += sorted(names, key=_answer_file_key)
    return sanity + rest


M42_ANSWERS = "bench/results/jury_v3_answers_qwen3.5-27b_think-off.json"


def m42_comparison(labelled: Sequence[dict], root: Path) -> dict[str, Any]:
    """Trial 0 of single-shot with qwen3.5:27b against M42's committed answers (same prompt, request, digest and
    server; descriptive, not a reproduction). M42's generator was shown the pre-staleness top 8, so equal answers are
    expected only where the pre- and post-staleness top 8 coincide; the two groups are reported apart."""
    m42 = {r["id"]: r for r in json.loads((root / M42_ANSWERS).read_text())["rows"]}
    judge = json.loads((root / JURY_V3_JUDGE).read_text())
    m42_labels = {}
    for aset in judge["answer_sets"]:
        if aset["file"] == M42_ANSWERS:
            m42_labels = {r["id"]: (r.get("correctness") or {}).get("label") for r in aset["rows"]}
    groups = {"top8_coincide": Counter(), "top8_differ": Counter()}
    gpus = set()
    for e in labelled:
        if (e["stage"], e["model"], e["arm"], e["trial"], e["corpus"]) != ("P0", "qwen3.5:27b", "single-shot", 0, "fixture"):
            continue
        gpus.add(str(e.get("gpu")))
        pre8 = e["searches"][0]["top50"][:TOP_N] if e.get("searches") else None
        post8 = (e.get("answer") or {}).get("shown")
        g = groups["top8_coincide" if pre8 is not None and pre8 == post8 else "top8_differ"]
        old = m42.get(e["id"])
        if not old:
            continue
        g["n"] += 1
        g["byte_identical_answers"] += int(e.get("answer") is not None and e["answer"]["raw"].strip() == old["answer"].strip())
        mine = e["labels"]["bar"]["label"]
        theirs = old["checks"].get("exact_match_label") if e["q"].category == SIMPLE else m42_labels.get(e["id"])
        if mine is not None and theirs is not None:
            g["labelled_both"] += 1
            g["labels_agree"] += int((mine == "correct") == (theirs == "correct"))
    return {"m42_file": M42_ANSWERS, "m42_card": "Quadro RTX 8000 (its device.device_name)", "trial0_gpus": sorted(gpus),
            "same_card": sorted(gpus) == ["Quadro RTX 8000"],
            "groups": {k: dict(v) for k, v in groups.items()},
            "note": ("M42's labels: bounded exact match on simple_factual, gpt-oss:120b's verdict elsewhere; equal answers are not "
                     "expected where the top 8 differ, and Ollama on different GPUs is not bitwise deterministic")}


RUN_LOG = "bench/prereg/agent_loops.freeze.json"  # F1, F2, the first fixture job, drops recorded before any verdict
COMPUTED_KEYS = ("bar_population", "bar_label_rule", "judge", "export", "verdicts", "reading", "replication", "per_arm",
                 "per_category", "costs", "context_match", "truncation", "m42_comparison", "episodes", "reasoning_on",
                 "configuration", "p1", "disclosures")
GEN_THREADS = 8  # LLAMA_ARG_THREADS of every generation job (-c 8: P0 and P1 on RTX 8000 or A40, P2 on an H200)
RETRIEVAL_MODELS = ("BAAI/bge-small-en-v1.5", "BAAI/bge-reranker-v2-m3")


def think_rule_reading(root: Path) -> dict[str, Any] | None:
    """Why gemma4:26b ran the reasoning-on branch, read off the committed pilot file: each criterion of the declared
    think-mode rule with its value, and the ones that failed."""
    path = root / PILOT_FILE
    if not path.exists():
        return None
    pilot = json.loads(path.read_text())
    g, rule = pilot["models"][BRANCH_MODEL], pilot["gemma_think_rule"]
    eu, gr = g["answer_empty_or_uncited"], g["grader"]
    parse = 1 - (gr["unparsed_rate"] or 0)
    crit = {
        "thinking_empty_on_every_call": {"calls_with_thinking": g["thinking_nonempty_calls"], "calls": g["calls"],
                                         "holds": g["thinking_nonempty_calls"] == 0},
        "answers_empty_or_uncited_below": {"count": eu["count"], "n": eu["n"], "rate": eu["rate"],
                                           "threshold": rule["answer_empty_or_uncited_below"],
                                           "holds": (eu["rate"] or 0) < rule["answer_empty_or_uncited_below"]},
        "grader_parse_at_least": {"calls": gr["calls"], "unparsed": gr["unparsed"], "parse_rate": _r(parse),
                                  "threshold": rule["grader_parse_at_least"], "min_calls": rule["grader_min_calls"],
                                  "holds": gr["calls"] >= rule["grader_min_calls"] and parse >= rule["grader_parse_at_least"]},
    }
    return {"source": PILOT_FILE, "think_false_kept": rule["think_false_kept"], "criteria": crit,
            "failed": [k for k, v in crit.items() if not v["holds"]]}


def configuration_check(rows_all: Sequence[dict], root: Path, run_log: dict, branch: set[str]) -> dict[str, Any]:
    """Declared infrastructure defects 1 and 2, checked mechanically on every fixture and replication job and call:
    each job's context, server threads, Ollama version, model digest and search cache against the frozen values, and
    every call's options and `think` against request_options() for its model, trial, role and branch. Offenders are
    listed (a declared defect allows a recorded re-run); rows whose job left no segment (a job killed before its end)
    are counted, since their server settings are not on record."""
    from app.eval.provenance import sha256_file

    segs = json.loads((root / SEGMENTS).read_text()) if (root / SEGMENTS).exists() else []
    segs = [s for s in segs if s.get("stage") in STAGE_ORDER]
    cache = sha256_file(root / SEARCH_CACHE) if (root / SEARCH_CACHE).exists() else None
    frozen_ctx = run_log.get("context_length")
    seg_bad = []
    for s in segs:
        m = s.get("model")
        want = {"context_length_env": str(frozen_ctx), "threads": str(GEN_THREADS), "ollama_version": OLLAMA_VERSION,
                "digest_prefix": MODELS.get(m, {}).get("digest_prefix"), "search_cache_sha256": cache,
                "reasoning_on_branch": m in branch}
        got = {"context_length_env": str(s.get("context_length_env")), "threads": str(s.get("threads")),
               "ollama_version": (s.get("ollama") or {}).get("version"),
               "digest_prefix": ((s.get("ollama") or {}).get("digest") or "")[:12], "search_cache_sha256": s.get("search_cache_sha256"),
               "reasoning_on_branch": bool(s.get("reasoning_on_branch"))}
        for k in want:
            if want[k] != got[k]:
                seg_bad.append({"job": s.get("job"), "stage": s.get("stage"), "model": m, "shard": s.get("shard"),
                                "field": k, "value": got[k], "frozen": want[k]})
    jobs = {str(s.get("job")) for s in segs}
    fixture_rows = [r for r in rows_all if r.get("stage") in STAGE_ORDER]
    calls_bad: Counter = Counter()
    n_calls = 0
    for r in fixture_rows:
        on = r["model"] in branch
        think = True if on else MODELS[r["model"]]["think"]
        for c in r["calls"]:
            n_calls += 1
            want = request_options(r["model"], r["trial"], node=c["role"] != "answer", reasoning_on_branch=on)
            if c.get("options") != want:
                calls_bad[f"{r['stage']}|{r['model']}|{c['role']}|options"] += 1
            if c.get("think") is not think:
                calls_bad[f"{r['stage']}|{r['model']}|{c['role']}|think"] += 1
    no_seg = Counter(str(r.get("job")) for r in fixture_rows if str(r.get("job")) not in jobs)
    return {"segments_checked": len(segs), "segments_differ": seg_bad, "calls_checked": n_calls,
            "calls_differ": dict(sorted(calls_bad.items())), "rows_without_a_segment_by_job": dict(sorted(no_seg.items())),
            "frozen": {"context_length": frozen_ctx, "threads": GEN_THREADS, "ollama": OLLAMA_VERSION,
                       "digest_prefix": {m: v["digest_prefix"] for m, v in MODELS.items()}, "search_cache_sha256": cache},
            "passes": not seg_bad and not calls_bad}


def p1_block(root: Path, rows: Sequence[dict]) -> dict[str, Any]:
    """P1's population and the variant corpora's identities, recomputed from the seeds (pure functions of the seed):
    each corpus rebuilt and verified against its own manifest (app/rl/corpora.py write_variants), the multi-step
    templates run, the constant-answer templates left out (rule (b)) and the questions whose text equals a fixture
    question (leakage risk 7)."""
    from app.eval.agent_loops_run import corpus_gold, p1_template_meta
    from app.rl.corpora import corpus_identities

    if not any(r["stage"] == "P1" for r in rows):
        return {"status": "no P1 episodes"}
    fixture = {q.question for q in load_gold(root / "bench" / "gold" / "questions.jsonl")}
    by_corpus = {}
    for seed in REPLICATION_SEEDS:
        corpus = f"v0{seed}"
        gold = {q.id: q for q in corpus_gold(corpus, root)}
        ms = [m for m in p1_template_meta(seed) if gold[m["id"]].category in MULTI_STEP]
        run = [m for m in ms if not m["constant_answer"]]
        by_corpus[corpus] = {"questions_run": len(run), "templates_run": len({m["template"] for m in run}),
                             "excluded_constant_answer_templates": sorted({m["template"] for m in ms if m["constant_answer"]}),
                             "same_text_as_a_fixture_question": sorted(m["id"] for m in run if gold[m["id"]].question in fixture),
                             "same_text_constant_not_run": sorted(m["id"] for m in ms if m["constant_answer"] and gold[m["id"]].question in fixture)}
    return {"seeds": list(REPLICATION_SEEDS), "corpora": corpus_identities(REPLICATION_SEEDS), "by_corpus": by_corpus,
            "excluded_reason": ("app/rl/corpora.py rule (b): the answer is a constant of the builder, the same string for every "
                                "corpus, so it repeats a fixture gold; not run"),
            "same_text_note": ("listed, not removed: harmless for evaluation since nothing is trained (leakage risk 7); these "
                               "questions keep the fixture's wording over other run ids, names and values")}


def bar_text(root: Path) -> str:
    text = (root / PREREG).read_text(encoding="utf-8")
    start = text.index("## The declared bar")
    return text[start: text.index("\n## ", start + 1)].strip()


def not_blind(root: Path) -> dict[str, Any]:
    design = json.loads((root / DESIGN_FILE).read_text())
    f = design["findings"]
    return {"read_during_design": ("findings 1 to 9 of the brief, including the committed gpt-oss:120b verdicts used to size "
                                   "headroom and the four exact-match / judge disagreements; recomputed outcome-free in "
                                   f"{DESIGN_FILE}"),
            "headroom": f["finding_5_headroom"]["sets"], "exact_match_vs_judge": f["finding_6_exact_match_vs_judge"],
            "retrieval_loop_as_built": {k: v for k, v in f["finding_2_retrieval_loop_iterations"].items() if k != "evidence"},
            "expander_rules": {k: v for k, v in f["finding_8_expander_rules"].items() if k != "authors_by_id"},
            "staleness_context": {k: v for k, v in f["finding_4_staleness_context"].items() if k != "differ_ids"},
            "nothing_in_the_bar_was_set_from_m47_outputs": True}


def models_sentence(root: Path, branch: set[str] | frozenset[str], models: Sequence[str] | None = None) -> str:
    """The does_not_show item on models and settings, generated from how each model ran (the stored calls)."""
    ran = [m for m in (models or MODEL_ORDER)]
    off = [m for m in ran if m not in branch]
    s = ("other models or settings: open models at Q4_K_M through Ollama, one sampling setting each"
         + ("; " + ", ".join(off) + " with reasoning off" if off else ""))
    if branch:
        t = think_rule_reading(root) or {}
        crit = t.get("criteria") or {}
        eu, th = crit.get("answers_empty_or_uncited_below") or {}, crit.get("thinking_empty_on_every_call") or {}
        why = (f"because on the pilot's development sample its think-false answers were empty or uncited in {eu.get('count')} of "
               f"{eu.get('n')} (the rule keeps think false below {eu.get('threshold')}), while thinking was empty on "
               f"{th.get('calls', 0) - th.get('calls_with_thinking', 0)} of {th.get('calls')} think-false calls, so it did not "
               f"ignore think false") if crit else "by the pilot's think-mode rule"
        s += (f"; {', '.join(sorted(branch))} under the declared reasoning-on branch ({', '.join(BRANCH_ARMS)}; the 34 multi-step "
              f"questions; sampled trials only; no output cap), {why}. Reasoning-on loops for the other models, the as-built "
              "loops and simple lookups with reasoning on, larger contexts and other quantisations are not measured")
    else:
        s += ". Reasoning-on loops, larger contexts and other quantisations are not measured"
    return s


def citation_form_sentence(computed: dict | None) -> str | None:
    """The does_not_show item on answers that put several citation tags in one bracket, generated from the per-arm
    counts (fixture stages) and the pilot's; None when no such answer was counted."""
    if not computed:
        return None
    by_model: dict[str, list[int]] = {}
    for cfg, block in (computed.get("per_arm") or {}).items():
        c = (block.get("grounding") or {}).get("uncited_multi_tag_bracket") or {}
        tot = by_model.setdefault(cfg.split("@", 1)[1], [0, 0])
        tot[0] += c.get("with_a_multi_tag_bracket", 0)
        tot[1] += c.get("uncited", 0)
    parts = [f"{k} of the {n} uncited sampled answers of {m}" for m, (k, n) in by_model.items() if k]
    pilot = (((computed.get("reasoning_on") or {}).get("pilot_answer_forms") or {}).get("by_model") or {})
    parts += [f"{p['uncited_with_a_multi_tag_bracket']} of the {p['empty_or_uncited']} empty-or-uncited think-false pilot answers "
              f"of {m}, the count its think-mode rule read" for m, p in pilot.items() if p.get("uncited_with_a_multi_tag_bracket")]
    if not parts:
        return None
    return ("citation form: the declared uncited rule reads one citation tag per bracket (generate.cited_answer), so an answer "
            "that puts several tags in one bracket is uncited and scores 0; that form is "
            + ("; ".join(parts[:-1]) + "; and " + parts[-1] if len(parts) > 1 else parts[0])
            + "; such answers were not judged, and every verdict over those configurations counts them as failures, as declared "
            "(per arm: per_arm.<config>.grounding.uncited_multi_tag_bracket)")


def does_not_show(root: Path, branch: set[str] | frozenset[str] = frozenset(), models: Sequence[str] | None = None,
                  computed: dict | None = None) -> list[str]:
    sim = json.loads((root / DESIGN_FILE).read_text())["bootstrap_sim"]
    rates = ", ".join(f"{100 * n['interval_false_verdict_rate']['rate']:.1f}% (s = {n['saturated']})" for n in sim["nulls"])
    four = next(d for d in sim["deterministic"] if d["k"] == 4 and d["per_question_delta"] == 1.0)
    return [
        "agents in general: the two loops as built with an LLM at the named nodes; the retrieval loop replaces evidence instead of "
        "accumulating it, neither loop has an LLM verifier or critic, and no ReAct or Search-R1 tool loop ran; a loss is a loss of these loops",
        "a treatment free of fixture rules: deep-research+llm keeps the as-built expander's identifier and 'current' additions whenever "
        "the LLM yields too few lines; the N rows bound their effect and do not remove it from the main rows",
        "prompt sensitivity: one frozen prompt per node",
        "template-level generalisation: the dev and replication corpora share the fixture's multi-step templates; development was "
        "not template-blind and P1 replicates across corpora, not templates",
        "any corpus but a synthetic one: fixture v1 has 61 files and 34 multi-step questions, 8 to 10 per category",
        f"small-n error control: at n = 34 with mostly-zero deltas the percentile bootstrap is anti-conservative; the committed "
        f"simulation's false-verdict rates under the declared nulls are {rates} against a nominal 5%, and 4 questions at +1 "
        f"(the rest 0) read '{four['word']}' while the exact sign-flip p is {four['sign_flip_p']}; "
        f"{N_DECLARED} comparisons are declared and the secondaries are not corrected for multiplicity",
        "another retrieval stack: one, the jury configuration with bge-small and bge-reranker-v2-m3",
        models_sentence(root, branch, models),
        "judge correctness beyond its gates: the judge is gated on single values (calibration) and constructed composite strings "
        "(the sanity sets), not on paraphrased real composite answers; it and bounded matching can credit an answer that lists the "
        "gold among extra values (over-inclusion is measured, not removed)",
        "production cost: server token counts and LLM wall time on one GPU per job, one request at a time, searches charged at the "
        "preflight median; not production latency, dollar cost or the served Claude path",
        "semantic support: grounding is literal (paths in the shown context, values in the cited bytes), not entailment",
        "long-run reliability: pass^k from five trials per question",
        "a fully neutral answer prompt: the committed answer prompt's example citation names configs/run_047.yaml, behind several "
        "multi-step golds (q091, q107, q109, q111); it is the same in every arm and absent from the replication corpora",
        "the committed jury rows: the single-shot rows here show post-staleness chunks; M42's answers were generated from "
        "pre-staleness chunks (harness._retrieve), so the two are not the same measurement",
        "a comparison with M44: a 1.5B model under strict exact match; its numbers are not placed beside these",
        "memorisation: whether a policy model saw the synthetic corpus in training cannot be checked; the replication corpora are "
        "generated fresh from unused seeds",
        "cited_in_corpus for P1 rows: judge_stored computes it against fixture v1's MANIFEST, so it is meaningless there and not published",
    ] + [x for x in [citation_form_sentence(computed)] if x]


def retrieval_settings() -> dict[str, Any]:
    """The header's `retrieval` block: the jury configuration's settings as M47 recorded them, before
    staleness_on_hits existed. M47's arms never call harness._retrieve: search_fn applies Tier 1 to the hits itself."""
    from app.eval.harness import bench_settings

    return bench_settings(replace(DEFAULT_CONFIG, staleness_on_hits=False))


def header(root: Path, run_log: dict, judge_files: Sequence[Path], computed: dict | None = None) -> dict[str, Any]:
    """The results file's header. How each model ran (think, the node calls' cap, the trials) is read off the job
    segments, so the reasoning-on branch is recorded as it ran, not as the static table declares the model."""
    from app.eval.corpus import load_manifest
    from app.eval.provenance import sha256_file

    segs = json.loads((root / SEGMENTS).read_text()) if (root / SEGMENTS).exists() else []
    branch = set((computed or {}).get("reasoning_on", {}).get("models") or [])

    def as_run(m: str, v: dict) -> dict[str, Any]:
        ss = [s for s in segs if s.get("model") == m and s.get("stage") in STAGE_ORDER]
        on = m in branch or any(s.get("reasoning_on_branch") for s in ss)
        trials = sorted({int(t) for s in ss for t in s.get("trials") or []})
        thinks = sorted({json.dumps(s.get("think")) for s in ss})
        return {"ran": bool(ss), "label": model_label(m, {m} if on else set()), "reasoning_on_branch": on,
                "think_declared": v["think"], "think_sent": [json.loads(x) for x in thinks],
                "node_num_predict": None if on else NODE_NUM_PREDICT, "answer_num_predict": None,
                "trials_run": trials, "sampled_options": SAMPLED_OPTIONS[m],
                "trial0_options": TRIAL0_OPTIONS if (0 in trials or not ss) and not on else None}

    revs = run_log.get("retrieval_model_revisions") or {}
    return {
        "freeze": {"F1": run_log.get("F1"), "F2": run_log.get("F2"), "prereg_sha256": sha256_file(root / PREREG),
                   "first_fixture_job": run_log.get("first_fixture_job")},
        "models": {m: {"digest": sorted({(s.get("ollama") or {}).get("digest") for s in segs if s.get("model") == m} - {None}),
                       "params_blob": v["params_blob"], "params": v["params"], "hf_repo": v["hf_repo"], "hf_revision": v["hf_revision"],
                       **as_run(m, v)} for m, v in MODELS.items()},
        "judge_model": JUDGE_MODEL, "judge_files": [Path(p).name for p in judge_files],
        "server": {"ollama": OLLAMA_VERSION, "num_parallel": 1, "context_length": run_log.get("context_length"),
                   "context_length_by_segment": sorted({str(s.get("context_length_env")) for s in segs if s.get("stage") in STAGE_ORDER}),
                   "threads_by_segment": sorted({str(s.get("threads")) for s in segs if s.get("stage") in STAGE_ORDER}),
                   "node_num_predict": {m: (None if m in branch else NODE_NUM_PREDICT) for m in MODELS}},
        "segments": [{k: s.get(k) for k in ("job", "array_task", "stage", "model", "corpus", "trials", "shard", "commit",
                                            "episodes_written", "stopped", "server_log_truncations", "threads",
                                            "context_length_env", "think", "reasoning_on_branch", "search_cache_sha256")}
                     | {"gpu": (s.get("device") or {}).get("device_name"), "ollama": (s.get("ollama") or {}).get("version")} for s in segs],
        "retrieval": retrieval_settings(),
        "retrieval_models": {m: revs.get(m) for m in RETRIEVAL_MODELS} | (
            {"source": revs.get("source")} if revs.get("source") else {}),
        "search_cache_sha256": sha256_file(root / SEARCH_CACHE) if (root / SEARCH_CACHE).exists() else None,
        "prompt_sha256": {k: llm_nodes.sha256_text(v) for k, v in llm_nodes.TEMPLATES.items()},
        "corpus_sha256": load_manifest(root / "bench" / "corpus" / "MANIFEST.json")["aggregate_sha256"],
        "gold_sha256": sha256_file(root / "bench" / "gold" / "questions.jsonl"),
        "variant_corpora": ((computed or {}).get("p1") or {}).get("corpora"),
        "sidecars": {p: sha256_file(root / p) for p in (TRAJECTORIES, CHUNKS) if (root / p).exists()},
        "slurm_jobs": run_log.get("slurm_jobs"),
    }


def assemble(root: Path, judge_files: Sequence[Path]) -> dict[str, Any]:
    started = git_state(root)
    run_log = json.loads((root / RUN_LOG).read_text())
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started),
            "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
            "what": ("M47: agent loops against single-shot RAG with open LLMs as the policy, on fixture v1's multi-step questions "
                     "(P0), the variant corpora (P1) and a larger model (P2); the bar and the 42 comparisons were declared in "
                     f"{PREREG} before any run"),
            "n_declared": N_DECLARED, "exploratory_label": EXPLORATORY_LABEL.format(n=N_DECLARED)}
    computed = compute(root, judge_files, run_log)
    ran = [m for m in MODEL_ORDER if any(k.split("|")[1] == m for k in computed["episodes"]["by_stage_model"])]
    blob.update({**header(root, run_log, judge_files, computed), "bar": bar_text(root), "not_blind": not_blind(root),
                 **computed, "does_not_show": does_not_show(root, set(computed["reasoning_on"]["models"]), ran, computed)})
    return json.loads(json.dumps(scrub(blob, root=root)))


def check(root: Path) -> list[str]:
    """The CPU re-score path: the freeze, every prompt rebuilt from the chunk table, every computed value of the
    committed results file recomputed, the design file, and judge_stored --check on each judge file."""
    from app.eval import judge_stored

    probs = [f"freeze: {p}" for p in freeze_problems(root, "F2", clean=False)]
    committed = json.loads((root / RESULTS_FILE).read_text())
    if committed["freeze"]["prereg_sha256"] != llm_nodes.hashlib.sha256((root / PREREG).read_bytes()).hexdigest():
        probs.append("the prereg file does not hash to the header's value")
    rows, chunks = load_sidecars(root)
    bad = [i for i, r in enumerate(rows) for c in r["calls"] if llm_nodes.sha256_text(prompt_of(c, chunks[r["corpus"]])) != c["prompt_sha256"]]
    if bad:
        probs.append(f"{len(bad)} stored prompts do not rebuild from the chunk table (first row {bad[0]})")
    judge_files = [root / "bench" / "results" / f for f in committed["judge_files"]]
    fresh = json.loads(json.dumps(scrub(compute(root, judge_files, json.loads((root / RUN_LOG).read_text())), root=root)))
    for k in COMPUTED_KEYS:
        if fresh.get(k) != committed.get(k):
            probs.append(f"{k} differs from the recomputation")
    design = json.loads((root / DESIGN_FILE).read_text())
    if json.loads(json.dumps(bootstrap_sim())) != design["bootstrap_sim"]:
        probs.append("the bootstrap simulation does not recompute")
    for jf in judge_files:
        probs += [f"{jf.name}: {p}" for p in judge_stored.check(jf, root)]
    probs += [f"pilot: {p}" for p in pilot_check(root)]
    return probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--design-findings", action="store_true")
    ap.add_argument("--bootstrap-sim", action="store_true")
    ap.add_argument("--pilot-summary", action="store_true", help="the pilot summary from --work's dev trajectories")
    ap.add_argument("--freeze-check", choices=("F1", "F2"), help="exit 1 unless HEAD satisfies that freeze")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--server-logs", type=Path, default=None, help="--pilot-summary: the pilot jobs' kept Ollama logs")
    ap.add_argument("--branch-probe", type=Path, default=None, help="--pilot-summary: the reasoning-on branch probe's WORK")
    ap.add_argument("--pack-pilot", action="store_true", help="the pilot's and branch probe's inputs (--work, --branch-probe, --server-logs) into sidecars")
    ap.add_argument("--pilot-check", action="store_true", help="recompute the pilot file from its committed inputs; exit 1 on any difference")
    ap.add_argument("--corpora-dir", type=Path, default=None)
    ap.add_argument("--pack", default=None, help="comma-separated stages: collect --work's trajectories into the sidecars")
    ap.add_argument("--export", default=None, help="comma-separated complete groups, e.g. P0:qwen3.5:27b (sanity sets always)")
    ap.add_argument("--answer-files", action="store_true", help="print the judge's answer files in the fixed order")
    ap.add_argument("--assemble", action="store_true", help="write bench/results/agent_loops.json from the sidecars and judge files")
    ap.add_argument("--check", action="store_true", help="recompute the committed results file on a CPU; exit 1 on any difference")
    ap.add_argument("--judge-files", default=None, help="comma-separated judge files (default: every agent_loops_judge_*.json)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    root = project_root()
    judge_files = ([Path(p) for p in args.judge_files.split(",")] if args.judge_files
                   else sorted((root / "bench" / "results").glob("agent_loops_judge_*.json")))
    if args.pack:
        print(json.dumps(pack(args.work, args.corpora_dir, root, args.pack.split(","))))
        return 0
    if args.pack_pilot:
        print(json.dumps(pack_pilot(root, args.work, args.branch_probe, args.server_logs or Path(args.work).parent / "logs")))
        return 0
    if args.pilot_check:
        probs = pilot_check(root)
        print("pilot check:", "OK" if not probs else "\n".join(probs))
        return 1 if probs else 0
    if args.export:
        print(json.dumps(export(root, [g for g in args.export.split(",") if g and g != "sanity"])))
        return 0
    if args.answer_files:
        print(" ".join(str(p.relative_to(root)) for p in judge_answer_files(root)))
        return 0
    if args.assemble:
        blob = assemble(root, judge_files)
        out = Path(args.out) if args.out else root / RESULTS_FILE
        out.write_text(json.dumps(blob, indent=1) + "\n")
        for x in blob["verdicts"]:
            if x["id"] in ("V0", "R0"):
                print(x["id"], x.get("status"), x.get("delta"), x.get("lo"), x.get("hi"), x.get("word"))
        return 0
    if args.check:
        probs = check(root)
        print("check:", "OK" if not probs else "\n".join(probs))
        return 1 if probs else 0
    if args.freeze_check:
        probs = freeze_problems(root, args.freeze_check)
        print("freeze", args.freeze_check, "ok" if not probs else "FAILED: " + "; ".join(probs))
        return 1 if probs else 0
    if args.pilot_summary:
        out = Path(args.out) if args.out else root / PILOT_FILE
        blob = write_pilot(root, args.work, out, args.server_logs, args.branch_probe)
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
