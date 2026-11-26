"""M54, part (a): every value pinned before any LLM call, and every prompt the model receives.

Hierarchical summaries, measured or retired: the module app/graph/hierarchy.py as built (extractive summaries over a
path tree) and RAPTOR-style abstractive summaries over a cluster tree (app/graph/raptor.py, qwen3.5:27b), both wired as
extra retrievable units of the plain hybrid index (RAPTOR's "collapsed tree"), measured in two roles: the ranked file
list (routing, nDCG@10 over gold files) and the reader's context (bounded exact match), on the 24 seeded variant
corpora 501-524 (primary) and fixture v1. milestones2/briefs/M54.md is the design. Nothing here calls a model.

The code is in five parts, by what may change between the pre-probe commit D0 and the declaration commit D1:

  (a) this file: BAR, BAR_CHANCES, ROWS, TARGET_CATEGORIES, CONSTANT_TEMPLATES, PROMPTS, RAPTOR, NUM_PREDICT,
      PRESENCE_PENALTY, PRESENCE_RULE, REQUEST, SEEDS, OUTCOME, ATTEMPT, MODELS, VARIANT_SCORING, `overflowed` and
      the prompt construction. Between D0 and D1 only the NUM_PREDICT and PRESENCE_PENALTY assignments may change
      (compared by syntax tree), the latter only by PRESENCE_RULE; after D1 nothing.
  (b) app/eval/hier_parse.py: summary cleaning (a fault the probe shows may be fixed before D1).
  (c) app/eval/hier_bar.py: the answer scorers, the per-query metrics, the populations, both bootstraps, the verdict
      word, `passes`, `plan_outcome` and --rescore (byte-identical from D0).
  (d) app/graph/raptor.py and app/eval/hier_arms.py: the trees, the bodies, the collapsed index, the node-to-file rule,
      H0's routed wiring, the gate, the reader contexts (P0b included), the guarded leaf loader, the rankings (before
      D1, only a bug the probe exposes, fixed with a failing test first that quotes the brief's sentence).
  (e) app/eval/hier_gen.py and the rest: plumbing.

tests/eval/test_hier_summaries.py pins every value here, so a later change has to be made on purpose; any change to
(a)-(d) after D1 is attempt 2 (ATTEMPT), whether or not a number was seen.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from app.eval.llm_query_spec import MODELS as M46_MODELS

ATTEMPT = 1  # a change to parts (a)-(d) after D1 makes the rows that follow attempt 2; attempt 1's rows stay

# ---------------------------------------------------------------- models (a run whose /api/tags digest differs stops)
MODEL_TAG = "qwen3.5-27b"
MODELS: dict[str, dict[str, Any]] = {MODEL_TAG: dict(M46_MODELS[MODEL_TAG])}  # digest 64ae5b1d..., Q4_K_M, Apache-2.0
SERVER = {"ollama": "0.40.16", "binary": "mnt_work/ollama-2026/bin/ollama", "store": "mnt_work/ollama/models-2026"}
EMBEDDER = {"model": "BAAI/bge-small-en-v1.5", "revision": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
            "role": "the dense leg of every row and the clustering embeddings"}

# ---------------------------------------------------------------- the request (POST /api/generate, one call at a time)
# The generated-token cap per kind of call. May be raised once, to 512, between D0 and D1, only if more than 5% of the
# dev summaries of some level (file; or folder, cluster and root together) are truncated, or more than 5% of the dev
# answers are (Held-out discipline). 256 tokens is roughly the reader's 1,200-character cut.
NUM_PREDICT = {"summary": 256, "answer": 256}
KINDS = ("summary", "answer")
# presence_penalty: None sends no option (the params blob's value, 1.5, applies if the engine honours it); the dev rule
# PRESENCE_RULE may set it to 0 between D0 and D1, for every summary and reader call of the milestone.
PRESENCE_PENALTY: float | None = None
PRESENCE_RULE = {
    "probe": ("the cluster-tree nodes and the path tree's folder and corpus nodes of both dev corpora (seeds 1001, 1002), "
              "summarised twice: with the option omitted (the params blob's value) and with presence_penalty 0"),
    "rule": ("0 is chosen if, over those summaries, its truncated count is not higher AND its mean digit-token coverage is "
             "higher; otherwise the blob's value stays (the option is not sent)"),
    "gold_free": True,
    "applies_to": "every summary and reader call of the milestone; written in NOTES before D1",
}
CONTEXT_LENGTH = 8192  # OLLAMA_CONTEXT_LENGTH at server launch; num_ctx is not sent
OPTIONS_BASE = {"temperature": 0, "seed": 0}
_UNSET = object()
REQUEST: dict[str, Any] = {
    "endpoint": "/api/generate",
    "stream": False,
    "think": False,
    "keep_alive": "60m",
    "options": "OPTIONS_BASE plus num_predict = NUM_PREDICT[kind], plus presence_penalty only if PRESENCE_PENALTY is not None",
    "system": "summary calls send the top-level `system` field (PROMPTS['summary_system']); reader calls send none",
    "num_ctx": "not sent (the server's OLLAMA_CONTEXT_LENGTH)",
    "server": {"OLLAMA_CONTEXT_LENGTH": CONTEXT_LENGTH, "OLLAMA_NUM_PARALLEL": 1, "OLLAMA_NOPRUNE": 1, "OLLAMA_NO_CLOUD": 1,
               "LLAMA_ARG_THREADS": 4, "LLAMA_ARG_THREADS_BATCH": 4, "cpus": 4, "mem": "48G"},
    "overflow_guard": ("a call is prompt-overflowed when prompt_eval_count + NUM_PREDICT[kind] > OLLAMA_CONTEXT_LENGTH; the server "
                       "log's `truncated = [1-9]` lines are counted too; an overflowed call is a failed call"),
    "retries": "a transport error is retried at most twice; there is no retry for content (temperature 0 repeats itself)",
    "load_check": "the job exits 5 unless /api/ps reports size == size_vram and the server log reports every layer offloaded",
    "system_check": ("the probe sends one dev summary prompt with and without `system` and compares prompt_eval_count; equal counts "
                     "(the string silently dropped) stop the probe"),
    "think_check": "any call with non-empty `thinking` is counted; on the probe a non-zero count stops it",
}


def options(kind: str, presence: Any = _UNSET) -> dict[str, Any]:
    """The `options` of a call of `kind`. `presence` overrides PRESENCE_PENALTY (the probe's pair only)."""
    value = PRESENCE_PENALTY if presence is _UNSET else presence
    out = {**OPTIONS_BASE, "num_predict": NUM_PREDICT[kind]}
    if value is not None:
        out["presence_penalty"] = value
    return out


def overflowed(prompt_eval_count: int | None, kind: str) -> bool:
    """M54's prompt-overflow guard: the prompt plus the generated-token cap of `kind` does not fit the server's context."""
    return prompt_eval_count is not None and prompt_eval_count + NUM_PREDICT[kind] > CONTEXT_LENGTH


# ---------------------------------------------------------------- prompts (constants pinned by test)
# RAPTOR's GPT3TurboSummarizationModel.summarize (parthsarthi03/raptor 7da1d48, raptor/SummarizationModels.py), byte-verified
# against the file before D0 (NOTES): the system message and the user message.
PROMPTS: dict[str, str] = {
    "summary_system": "You are a helpful assistant.",
    "summary": "Write a summary of the following, including as many key details as possible: {context}:",
    "reader": "app.agent.generate.build_prompt(question, hits, n), byte-identical, n passed explicitly; no system message",
}
PROMPT_SOURCE = {"repository": "parthsarthi03/raptor", "commit": "7da1d48a7e1d7dec61a63c9d9aae84e2dfaa5767",
                 "file": "raptor/SummarizationModels.py", "check": "read byte for byte at that commit before D0 (milestones2/m54/NOTES.md)"}
READER_N = 8  # the served RERANK_TOP_N default; every row gets the same n and the same 1,200-character cut
READER_CUT = 1200  # generate.sources_block's max_chars


def get_text(texts: Sequence[str]) -> str:
    """RAPTOR's utils.get_text: each member's lines joined by single spaces, then a blank line, after every member."""
    return "".join(" ".join(t.splitlines()) + "\n\n" for t in texts)


def summary_prompt(member_texts: Sequence[str]) -> str:
    """The user prompt of a summary call: RAPTOR's template filled with get_text of the members' texts (corpus text only:
    leaf texts, or summary bodies without their labels). No question, field, run, encoder or metric is a parameter."""
    return PROMPTS["summary"].format(context=get_text(member_texts))


def reader_prompt(question: str, hits: Sequence[Any], n: int) -> str:
    """The reader's prompt: generate.build_prompt with n passed explicitly (byte-identical)."""
    from app.agent.generate import build_prompt

    return build_prompt(question, hits, n=n)


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def system_for(kind: str) -> str | None:
    return PROMPTS["summary_system"] if kind == "summary" else None


def cache_key(digest: str, kind: str, prompt: str, presence: Any = _UNSET) -> str:
    """A cache entry's key: sha256 of the model digest, the options (the presence value included), the system string
    and the prompt. A summary entry (system set) cannot answer a reader call (no system) with the same prompt text; the
    kind and the corpus are stored beside the key."""
    blob = [digest, options(kind, presence), system_for(kind), prompt]
    return hashlib.sha256(json.dumps(blob, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the trees
RAPTOR: dict[str, Any] = {
    "embedder": EMBEDDER["model"],
    "unit_normalise": True,
    "reduction_dimension": 10,  # PCA to d = min(10, n - 2) dimensions, sklearn PCA(svd_solver="full")
    "covariance_type": "full",
    "reg_covar": 1e-6,  # sklearn's default, which RAPTOR leaves in force; pinned
    "n_init": 1,
    "k_cap": 50,  # K_max = max(1, min(50, floor(n / (d + 1))))
    "eligibility": ("a fitted k is eligible when every one of its k hard clusters (argmax posterior) holds at least d + 1 "
                    "members; k is the eligible k with minimum BIC (ties: the smaller k); k = 1 is always eligible; a fit "
                    "that raises or does not converge is skipped and recorded; only a failure at k = 1 stops the job"),
    "threshold": 0.1,  # soft membership: posterior >= 0.1, and always the argmax cluster
    "cap_chars": 14000,  # on the summary prompt's {context} (get_text of the members), not RAPTOR's 3,500 cl100k tokens
    "cap_rule": ("a cluster over the cap is clustered once more on its members with k forced to at least 2 (the eligible k of "
                 "2..max(2, K_max) with minimum BIC); a resulting cluster still over the cap, a re-clustering that leaves all "
                 "members in one component, or one with no eligible k >= 2, is split into the fewest contiguous groups (in "
                 "member order) that each fit within the cap; each group becomes one node; every event is counted"),
    "layer_stop_nodes": 11,  # a layer with at most reduction_dimension + 1 nodes is not clustered again
    "num_layers": 5,
    "root": ("if the top layer has more than one node, one root node ('corpus') summarises it; a layer that ends with one "
             "node makes it the root"),
    "labels": {"cluster": "cluster", "root": "corpus"},
    "gmm_seed": 0,
}
RAPTOR_DEPARTURES = (
    "PCA in place of UMAP (umap-learn is in neither venv)",
    "no global-then-local two-stage clustering",
    "the K_max identifiability cap and the cluster-size eligibility rule (RAPTOR takes the unconstrained BIC minimum over 1..49)",
    "GMM random_state 0 for every fit (RAPTOR's BIC search uses RANDOM_SEED 224 and its final fit 0)",
    "soft membership at posterior >= 0.1 (RAPTOR keeps prob > 0.1)",
    "a character cap of 14,000 on {context} in place of 3,500 cl100k tokens, and a contiguous split as the terminating step",
    "num_predict 256 for a summary (RAPTOR passes summarization_length 100 as max_tokens)",
    "an added root node over the top layer",
    "the leaves are the repository's chunks, not RAPTOR's 100-token chunks",
)
GMM_SENSITIVITY_SEEDS = (1, 2)  # S1, S2: the fixture only

# ---------------------------------------------------------------- the rows (names pinned; P0 is the committed row on purpose)
P0 = "hybrid@bge-small"
ROWS: dict[str, dict[str, Any]] = {
    "P0": {"name": P0, "tree": None, "body": None, "wiring": "leaves", "role": "parent", "reader": True},
    "P0b(H1)": {"name": "hybrid+leaf-fill[hier-extractive]@bge-small", "tree": None, "body": None, "wiring": "fill:H1",
                "role": "context-volume control for H1 (role A)", "reader": True},
    "P0b(H2)": {"name": "hybrid+leaf-fill[raptor-qwen3.5-27b]@bge-small", "tree": None, "body": None, "wiring": "fill:H2",
                "role": "context-volume control for H2 (role A)", "reader": True},
    "H0": {"name": "hybrid+hier-routed[extractive]@bge-small", "tree": "path", "body": "extractive", "wiring": "routed",
           "role": "the module's own route_level wiring: fired count (an interval only if it fires)", "reader": True},
    "H1": {"name": "hybrid+hier[extractive]@bge-small", "tree": "path", "body": "extractive", "wiring": "collapsed",
           "role": "bar arm (as built)", "reader": True},
    "H2": {"name": "hybrid+raptor[qwen3.5-27b]@bge-small", "tree": "cluster", "body": "llm", "wiring": "collapsed",
           "role": "bar arm (abstractive)", "reader": True},
    "H3": {"name": "hybrid+hier[qwen3.5-27b]@bge-small", "tree": "path", "body": "llm", "wiring": "collapsed",
           "role": "secondary: the as-built slot with an LLM", "reader": True},
    "H4": {"name": "hybrid+raptor[extractive]@bge-small", "tree": "cluster", "body": "extractive", "wiring": "collapsed",
           "role": "secondary", "reader": True},
    "K1": {"name": "hybrid+hier[paths]@bge-small", "tree": "path", "body": "paths", "wiring": "collapsed",
           "role": "control for H1 (retrieval only)", "reader": False},
    "K2": {"name": "hybrid+raptor[paths]@bge-small", "tree": "cluster", "body": "paths", "wiring": "collapsed",
           "role": "control for H2 (retrieval only)", "reader": False},
    "G1": {"name": "hybrid+hier[extractive]+agg-gate@bge-small", "tree": "path", "body": "extractive", "wiring": "gate:H1",
           "role": "secondary (gate: rule-based router written with fixture v1's questions in view)", "reader": True},
    "G2": {"name": "hybrid+raptor[qwen3.5-27b]+agg-gate@bge-small", "tree": "cluster", "body": "llm", "wiring": "gate:H2",
           "role": "secondary (gate: rule-based router written with fixture v1's questions in view)", "reader": True},
    "S1": {"name": "hybrid+raptor[qwen3.5-27b]/gmm-seed1@bge-small", "tree": "cluster-s1", "body": "llm", "wiring": "collapsed",
           "role": "sensitivity: GMM seed 1 (fixture only)", "reader": True},
    "S2": {"name": "hybrid+raptor[qwen3.5-27b]/gmm-seed2@bge-small", "tree": "cluster-s2", "body": "llm", "wiring": "collapsed",
           "role": "sensitivity: GMM seed 2 (fixture only)", "reader": True},
    "W": {"name": "whole-corpus", "tree": None, "body": None, "wiring": "whole", "role": "reference (answers only)", "reader": True},
}
FIXTURE_ONLY = ("S1", "S2")
RANKED_ROWS = ("P0", "H0", "H1", "H2", "H3", "H4", "K1", "K2", "G1", "G2", "S1", "S2")  # rows with a node ranking (role R)
READER_ROWS = ("P0", "H0", "H1", "H2", "H3", "H4", "G1", "G2", "S1", "S2", "P0b(H1)", "P0b(H2)", "W")  # rows with answers (role A)
SIMPLE_FACTUAL_READER_ROWS = ("P0", "H1", "H2")  # fixture-sf (role A's no-harm leg): the fixture's 80 simple_factual questions
TREE_OF = {"H1": "path", "H3": "path", "K1": "path", "H0": "path", "G1": "path",
           "H2": "cluster", "H4": "cluster", "K2": "cluster", "G2": "cluster", "S1": "cluster-s1", "S2": "cluster-s2"}
TREES = ("path", "cluster", "cluster-s1", "cluster-s2")
GATE_LABEL = "gate: rule-based router written with fixture v1's questions in view"


def row_name(row_id: str) -> str:
    return ROWS[row_id]["name"]


def rows_for(dataset: str) -> list[str]:
    return [r for r in ROWS if dataset == "fixture" or r not in FIXTURE_ONLY]


# ---------------------------------------------------------------- datasets, populations and the bar
TARGET_CATEGORIES = ("aggregation", "comparative", "conditional", "multi_hop")
SIMPLE_FACTUAL = "simple_factual"
# Builder constants (bench/corpus/build.py marks them constant_answer): the same gold on every corpus and the fixture.
CONSTANT_TEMPLATES: dict[str, dict[str, str]] = {
    "aggregation.ablations_listed": {"fixture_id": "q104", "form": "single_value",
                                     "rule": "excluded from role A's `variants` population (memorisable); kept in role R; "
                                             "role A on `variants` with it included is a labelled sensitivity"},
    "multi_hop.fusion_module_in_headline_run": {"fixture_id": "q110", "form": "composite",
                                                "rule": "never in role A's primary population (composite on every corpus); "
                                                        "excluded from the composite all-parts row on `variants`; kept in role R"},
}
ROLE_A_EXCLUDED_ON_VARIANTS = ("aggregation.ablations_listed",)
ALL_PARTS_EXCLUDED_ON_VARIANTS = ("multi_hop.fusion_module_in_headline_run",)
DEV_SEEDS = (1001, 1002)
TEST_SEEDS = tuple(range(501, 525))
SEEDS: dict[str, Any] = {"llm": 0, "gmm": RAPTOR["gmm_seed"], "gmm_sensitivity": GMM_SENSITIVITY_SEEDS, "bootstrap": 0,
                         "dev": DEV_SEEDS, "test": TEST_SEEDS,
                         "other_milestones": {"M44": "1-32", "M47": "101-104, 201-202", "M53": "201-202"},
                         "determinism": "20 cached calls per shard re-issued on the same node (RandomState(0) choice), logged apart"}
SCOPES: dict[str, dict[str, Any]] = {
    "fixture": {"dataset": "fixture", "questions": "the 34 target questions (aggregation, comparative, conditional, multi_hop)",
                "roles": ("R", "A")},
    "fixture-other": {"dataset": "fixture", "questions": "the 102 other questions", "roles": ("R",)},
    "fixture-sf": {"dataset": "fixture", "questions": "the 80 simple_factual questions (all single-value)", "roles": ("A",)},
    "fixture-held-out": {"dataset": "fixture", "questions": "the target questions of rerank_arms.split_questions' held-out half",
                         "roles": ("R", "A"), "decides": False},
    "fixture-tune": {"dataset": "fixture", "questions": "the target questions of the tune half", "roles": ("R", "A"), "decides": False},
    "variants": {"dataset": "variants", "questions": "the 34 target templates x the merged test corpora", "roles": ("R", "A")},
    "variants-other": {"dataset": "variants", "questions": "the 102 other questions x the merged test corpora", "roles": ("R",)},
}
METRIC = {"R": "ndcg@10", "A": "em"}
ROLE_NAMES = {"R": "routing", "A": "answer"}
RETRIEVAL_METRICS = ("ndcg@10", "recall@10", "mrr@10", "recall@50")
ANSWER_LABELS = ("em", "e0", "e1", "e2")  # em = bounded match (the label); E0 strict, E1 number words, E2 first new number
INTERVAL: dict[str, Any] = {"level": 0.95, "percentiles": (2.5, 97.5), "bonferroni4_percentiles": (0.625, 99.375), "n_boot": 2000,
                            "seed": 0, "rng": "numpy.random.RandomState",
                            "fixture": "paired bootstrap over questions (stats.resample_indices), one index matrix per scope and population",
                            "variants": ("two-way bootstrap over template units and corpora: a fresh RandomState(0) per (dataset, scope, "
                                         "population); the whole randint(0, U, (2000, U)) matrix, then randint(0, K, (2000, K)); a cell "
                                         "weighs (draws of its template unit) x (draws of its corpus); the statistic is the weighted "
                                         "mean of the paired delta over the cells present; a zero-weight replicate is dropped and "
                                         "counted; point estimate: the unweighted mean over all present cells")}
BAR_ARMS = ("H1", "H2")
BAR_CHANCES = 4  # (H1, H2) x (role R, role A)
CONTROL = {("H1", "R"): "K1", ("H2", "R"): "K2", ("H1", "A"): "P0b(H1)", ("H2", "A"): "P0b(H2)"}
# The four conditions of each (arm, role): (scope, reference, requirement); reference "P0" or "control".
BAR_CONDITIONS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "R": (("variants", "P0", "above zero"), ("variants", "control", "above zero"), ("fixture", "P0", "not below zero"),
          ("variants-other", "P0", "not below zero")),
    "A": (("variants", "P0", "above zero"), ("variants", "control", "above zero"), ("fixture", "P0", "not below zero"),
          ("fixture-sf", "P0", "not below zero")),
}
NO_HARM = (("fixture-other", "P0", "R"),)  # stated outside the pass, always; a below-zero one triggers the loss clause
BAR: dict[str, Any] = {
    "name": "M54's declared bar",
    "roles": {"R": "routing: nDCG@10 over gold files, a ranked summary node crediting its descendant files (score_query against relevant_paths)",
              "A": ("answer: bounded exact match, app.rl.reward.bounded_match(reply, gold), on questions whose gold is single-value by "
                    "gold_form, except the builder-constant template on `variants`; an abstention, an empty reply, a failed call or an "
                    "overflowed call scores 0")},
    "comparison": "each bar arm (H1, H2) minus P0: same corpus, questions, index but for the summary nodes, reader, n and cut",
    "conditions": {r: [f"{s}: arm minus {'P0' if ref == 'P0' else 'its control'}, {METRIC[r]}, {req}" for s, ref, req in c]
                   for r, c in BAR_CONDITIONS.items()},
    "controls": {f"{a}/{r}": ROWS[c]["name"] for (a, r), c in CONTROL.items()},
    "no_harm_outside": "fixture-other: arm minus P0, nDCG@10 (kind no-harm), always stated",
    "word": ("from the RAW bounds: 'above zero' when lo_raw > 0, 'below zero' when hi_raw < 0, otherwise 'covers zero' (a bound of "
             "exactly 0.0 covers zero); stored in each comparison block and read back by every reader"),
    "states": ("a chance passes when all four of its cells are present and hold; it fails when any present cell does not hold; "
               "otherwise it is open (no present cell fails, at least one missing at the cut)"),
    "bar_chances": BAR_CHANCES,
    "multiplicity": "no correction in the pass; 'k of 4 declared (arm, role) chances pass' is stated, and word_bonferroni4 is stored",
}
VERDICTS = ("above zero", "covers zero", "below zero")
TIE_DISPLAY = "covers zero: not shown at this n"
STRUCTURAL_TIE = "structural tie (k = 1)"

# One look at the variant results (Pipeline, step 3): bench-hier-variants refuses to run unless every test corpus is
# merged, or the date is the cut date or later (then it scores the completed seed prefix).
VARIANT_SCORING: dict[str, Any] = {"n_corpora": len(TEST_SEEDS), "cut_date": "2026-12-10", "min_corpora": 12,
                                   "rule": ("score only when all 24 test corpora are merged, or on/after the cut date on the completed "
                                            "seed prefix; every scoring run is appended to bench/hier/declaration.json; the first "
                                            "qualifying run of an attempt is the record; a later run on a larger prefix is a labelled "
                                            "sensitivity ('corpora finished after the cut')"),
                                   "gpu_deadline": "2026-12-15"}

# ---------------------------------------------------------------- the outcome (PLAN.md row 3.3; computed by hier_bar.plan_outcome)
WHAT_MEASURED = {"H1": ("extractive summaries as built, in M54's collapsed-tree wiring; the module's own `route_level` wiring is a "
                        "separate row and fires as the router clause says"),
                 "H2": "qwen3.5:27b RAPTOR-style cluster-tree summaries, in M54's collapsed-tree wiring"}
WHAT_MEASURED_SHORT = {"H1": "extractive summaries as built, in M54's collapsed-tree wiring",
                       "H2": "qwen3.5:27b RAPTOR-style cluster-tree summaries, in M54's collapsed-tree wiring"}
PARENT_PHRASE = "plain `hybrid@bge-small` (no reranker, no router, no staleness)"
PROVENANCE_QUALIFIER = "(file credit by provenance: a ranked summary node credits its descendant files)"
OUTCOME: dict[str, str] = {
    "pass": ("measured: {passing} against " + PARENT_PHRASE + " ({claims}); {k} of {four} declared (arm, role) chances pass{open}; "
             "not on any served path: adopting it is an owner decision"),
    "pass_item": "`{arm}` ({what}) passes the declared bar in role {role}{qualifier}",
    "not_adopted": ("measured, not adopted, labelled a demo: no hierarchy arm passes the declared bar in either role ({none} of "
                    "{four} declared chances) ({claims}); app/graph/hierarchy.py stays a tested demo off every served path"),
    "open": ("measured in part, bar open: no hierarchy arm passes the declared bar on the cells measured; {j} of {four} declared "
             "chances are open ({claims}); app/graph/hierarchy.py stays a tested demo off every served path until the open cells "
             "are measured"),
    "not_measured": "labelled a demo, not measured: {reason}",
    "router_none": "the as-built keyword router (`route_level`) fires on none of these questions",
    "router_some": "the as-built keyword router (`route_level`) fires on some of these questions; see the table",
    "open_cell": "the bar is open for `{arm}` in role {role}: {scope} not measured ({reason})",
    "no_harm_leg": "`{arm}` fails role {role} on its no-harm condition",
    "outside": "outside its role: {claims}",
    "outside_loss": "with a recorded loss outside its role: {claims}",
    "sensitivity": "under {label} the word for `{row}` vs `{reference}` in {scope} would be {word}",
    "bonferroni": "at the Bonferroni width over the four chances, `{row}` vs `{reference}` in {scope} is {word}",
    "attempt": "`{row}` vs `{reference}` in {scope}: {word} (attempt {attempt}; attempt {first}: {first_word})",
    "structural_tie": "routing by the cluster tree is a structural tie ({shape} on every corpus)",
}
STRUCTURAL_SHAPE = {"plan": "a single-cluster tree", "readme": "k = 1"}
SENSITIVITY_LABELS = {"e0": "strict exact match", "e1": "number words read as digits", "e2": "the first-new-number rule",
                      "em_q104": "the builder-constant template included"}
NUMBER_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine",
                10: "ten", 11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen", 15: "fifteen", 16: "sixteen",
                17: "seventeen", 18: "eighteen", 19: "nineteen", 20: "twenty"}

# ---------------------------------------------------------------- what the result does not show (stated in every results file)
DOES_NOT_SHOW = (
    "Not RAPTOR's setting: the whole corpus fits in one reader prompt (about 6.5k qwen tokens), while RAPTOR targets documents far "
    "beyond the context window, so a tie here does not say RAPTOR fails at scale and a win does not say it scales. The whole-corpus "
    "row W shows the reader's headroom; M53, not M54, measures long context against RAG.",
    "Only the collapsed tree: RAPTOR's tree-traversal mode (top-down selection per layer) is not tested.",
    "No corpus-level question: neither fixture v1 nor the variant templates has one, so the corpus node is tested only as a "
    "retrievable unit. Adding such questions is a fixture v2 decision for the owner.",
    "Synthetic, templated corpora, not unseen text: the variants share the fixture's 34 target templates and builder, and many "
    "variant questions repeat a fixture question's text, some with its answer (not_blind). The two-way bootstrap covers corpus and "
    "template sampling within this family, not other domains, and its width is set mostly by the 34 (role R) or about 17 (role A) "
    "template units, not by the cells.",
    "Role A is mostly counts and single-value comparatives; composite golds have no primary metric (the all-parts rule is descriptive).",
    "RAPTOR-style, not RAPTOR's code: PCA instead of UMAP, one-stage GMM with a K_max cap and a cluster-size eligibility rule, a "
    "character cap, an added root, the repository's chunks as leaves. Tree variance across clustering seeds is measured on the "
    "fixture only (S1, S2).",
    "One open model, qwen3.5:27b Q4_K_M, temperature 0, reasoning off, as summariser and reader: no second reader, no API model, no "
    "reasoning-on run, one RAPTOR prompt, untuned. One generation per prompt on one GPU type per corpus, so the intervals cover "
    "question, template and corpus sampling, not LLM or prompt variability.",
    "Exact match only, bounded: bounded matching credits containment (E2 guards numeric over-inclusion only and falls back to "
    "bounded match for non-numeric golds); number words are a sensitivity (E1); no LLM judge is used.",
    "Citations are not scored: a reply citing a `__hier__/...` source cannot be checked against a file, and citation validity is "
    "not scored for any row.",
    "The served shape is approximated, not reproduced: the parent is plain hybrid@bge-small (no reranker, no router, no staleness); "
    "the served differences are listed from served_stack.COMPOSE_API_ENV in the results file. No reranker scores summary nodes. "
    "P0b matches rendered characters, not tokens.",
    "Routing credit is provenance: a ranked summary node credits its descendant files. The paths controls and role A bound this; "
    "they do not remove it.",
    "The gate rows use a router written with fixture v1's questions in view.",
    "Latency is on HPC GPUs, one request at a time, Q4 weights; the cost is in tokens and GPU seconds; nothing was measured on the "
    "demo host.",
    "No multiplicity correction in the pass: four (arm, role) chances, stated as 'k of 4', with a Bonferroni-width sensitivity per "
    "variant bar cell. Memorisation of fixture v1 cannot be excluded; the audit is descriptive.",
    "SciFact and FiQA are excluded with the reason (hier_design.json): single-document lookups with short documents, where a summary "
    "node can at best tie; RAPTOR's NarrativeQA, QASPER and QuALITY are not on disk and out of scope.",
)
