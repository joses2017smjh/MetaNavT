"""M52, part (a): every value pinned before any LLM call, and every prompt the models receive.

Prompted open LLMs as rerankers (listwise, and pointwise yes/no) against fine-tuned rerankers at the same depth: three
LLM arms rerank exactly the 20 units the fine-tuned rerankers rerank (P0's fused top 20, the tail in fused order), on
fixture v1's held-out half, BEIR SciFact test and BEIR FiQA test (milestones2/briefs/M52.md is the design). Nothing here
calls a model.

The code is in five parts, by what may change between the pre-probe commit D0 and the declaration commit D1:

  (a) this file. Between D0 and D1 only the assignments named in MUTABLE may change, each by its probe rule
      (llm_rerank_gen.probe_rules); after D1 nothing.
  (b) app/eval/llm_rerank_parse.py: normalise, FORMAT_FAULTS, NORMALISE_STEPS (the one assignment probe rule v may
      change), the strict and repaired readers, the pointwise score.
  (c) app/eval/llm_rerank_bar.py: the outcome and answer rules, the families and BH at read time, the sentences,
      --bar and --rescore (byte-identical from D0).
  (d) app/eval/llm_rerank.py: applying an order or scores to P0's 20, then scoring (before D1 only a wiring bug, with a
      failing test first).
  (e) app/eval/llm_rerank_gen.py and the rest: plumbing.

tests/eval/test_llm_rerank.py pins every value here. Any change to (a)-(d) after D1 is attempt 2 (ATTEMPT), whether or
not a number was seen.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from app.eval import llm_query_spec as m46
from app.retrieval import rankgpt

ATTEMPT = 1  # a change to parts (a)-(d) after D1 makes the rows that follow attempt 2; attempt 1's rows stay

# ---------------------------------------------------------------- the assignments that may change between D0 and D1
# Each is a single named assignment; the D0-to-D1 check (llm_rerank_gen.d0_d1_problems) blanks exactly these and asserts
# the rest of this file is unchanged. Their values appear nowhere else in parts (a)-(d).
MUTABLE = ("NUM_PREDICT", "GPT_OSS_THINK", "POINTWISE_MODE", "NUM_CTX_SENT")
# The generated-token cap per (model, method). Probe rule (ii) raises one cap once (NUM_PREDICT_RAISE).
NUM_PREDICT: dict[str, dict[str, int]] = {
    "qwen3.5-27b": {"listwise": 200, "pointwise": 16},
    "gpt-oss-120b": {"listwise": 4096},
    "qwen3.5-122b": {"listwise": 200},
    "qwen2.5-7b": {"listwise": 200},
}
# gpt-oss's reasoning effort, sent as `think`; None sends no think key (probe rule iii).
GPT_OSS_THINK: str | None = "low"
# "logprob" or "binary" (probe rule iv).
POINTWISE_MODE = "logprob"
# num_ctx sent in the options, per model; empty: never sent (probe rule vi may set it for qwen2.5:7b only).
NUM_CTX_SENT: dict[str, int] = {}

NUM_PREDICT_RAISE = {200: 400, 4096: 6144}  # probe rule (ii): the one raise allowed per (model, method)
TRUNCATION_LIMIT = 0.05  # probe rule (ii): more than this share of a (model, method)'s dev calls truncated
LOGPROB_COVERAGE = 0.95  # probe rule (iv): share of dev pointwise calls whose scored position holds a yes or no token
PROBE_B_DEADLINE_HOURS = 48

# ---------------------------------------------------------------- models (pinned by Ollama digest; a run whose /api/tags
# digest differs stops). Licences and repository dates read from the Hugging Face API on 2026-11-26.
SERVERS = {
    "0.40.16": {"binary": "mnt_work/ollama-2026/bin/ollama", "store": "mnt_work/ollama/models-2026"},
    "0.34.3": {"binary": "mnt_work/ollama/bin/bin/ollama", "store": "mnt_work/ollama/models"},
}
MODELS: dict[str, dict[str, Any]] = {
    "qwen3.5-27b": {"name": "qwen3.5:27b", "digest": "64ae5b1d651fb2709d5928ccb8dcfb4bb2cc9c2c8001ac34497e36a6cf905b59",
                    "server": "0.40.16", "role": "main", "licence": "apache-2.0", "hf_repo": "Qwen/Qwen3.5-27B",
                    "hf_created": "2026-02-24", "gpu": "Quadro RTX 8000", "cpus": 4},
    "gpt-oss-120b": {"name": "gpt-oss:120b", "digest": "714d86958b6e870a9320e78126ac1ce3477727a1cd9bf7194b8ace0d84c62fd8",
                     "server": "0.40.16", "role": "second family", "licence": "apache-2.0", "hf_repo": "openai/gpt-oss-120b",
                     "hf_created": "2025-08-04", "gpu": "H100 80GB (dgxh vram80g)", "cpus": 16},
    "qwen3.5-122b": {"name": "qwen3.5:122b", "digest": "8b9d11d807c57feb1e2ecb0d6cbf40334c37dcc3523bed5540af4f927f112a37",
                     "server": "0.40.16", "role": "stretch", "licence": "apache-2.0", "hf_repo": "Qwen/Qwen3.5-122B-A10B",
                     "hf_created": "2026-02-24", "gpu": "H100 80GB (dgxh vram80g)", "cpus": 16},
    "qwen2.5-7b": {"name": "qwen2.5:7b", "digest": "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",
                   "server": "0.34.3", "role": "continuity", "licence": "apache-2.0", "hf_repo": "Qwen/Qwen2.5-7B-Instruct",
                   "hf_created": "2024-09-16", "gpu": "Quadro RTX 8000", "cpus": 4},
}
MAIN, SECOND, STRETCH, CONTINUITY = "qwen3.5-27b", "gpt-oss-120b", "qwen3.5-122b", "qwen2.5-7b"
# `think` per model: False is sent as false (honoured by qwen3.5); None sends no key (qwen2.5:7b; gpt-oss by rule iii).
THINK: dict[str, Any] = {MAIN: False, SECOND: GPT_OSS_THINK, STRETCH: False, CONTINUITY: None}
METHODS = ("listwise", "pointwise")
MODEL_METHODS = {MAIN: ("listwise", "pointwise"), SECOND: ("listwise",), STRETCH: ("listwise",), CONTINUITY: ("listwise",)}

# ---------------------------------------------------------------- the request (POST /api/generate, one call at a time)
CONTEXT_LENGTH = 16384  # OLLAMA_CONTEXT_LENGTH at server launch, every model and method
OPTIONS_BASE = {"temperature": 0, "seed": 0}
LOGPROB_FIELDS = {"logprobs": True, "top_logprobs": 10}  # pointwise only
KEEP_ALIVE = "60m"
REQUEST: dict[str, Any] = {
    "endpoint": "/api/generate",
    "stream": False,
    "keep_alive": KEEP_ALIVE,
    "options": "OPTIONS_BASE plus num_predict = NUM_PREDICT[model][method] (plus num_ctx = NUM_CTX_SENT[model] where set)",
    "think": "THINK[model]: sent as given; None sends no think key",
    "pointwise_extra": "LOGPROB_FIELDS at the top level of the body",
    "server": {"OLLAMA_CONTEXT_LENGTH": CONTEXT_LENGTH, "OLLAMA_NUM_PARALLEL": 1, "OLLAMA_NOPRUNE": 1, "OLLAMA_NO_CLOUD": 1,
               "LLAMA_ARG_THREADS": "the job's CPUs (MODELS[model]['cpus'])"},
    "overflow_guard": "prompt_eval_count + num_predict > OLLAMA_CONTEXT_LENGTH, or a server-log 'truncated' line, counts the call as failed",
    "retries": "a transport error is retried at most twice; there is no content retry",
    "load_check": "the job exits 5 unless /api/ps reports size == size_vram and every 'offloaded N/N layers' line is full",
}


def options(model: str, method: str) -> dict[str, Any]:
    """The `options` of a call."""
    out: dict[str, Any] = {**OPTIONS_BASE, "num_predict": NUM_PREDICT[model][method]}
    if model in NUM_CTX_SENT:
        out["num_ctx"] = NUM_CTX_SENT[model]
    return out


def request_fields(model: str, method: str) -> dict[str, Any]:
    """Every field of the /api/generate body except `model` and `prompt`."""
    body: dict[str, Any] = {"stream": REQUEST["stream"], "keep_alive": KEEP_ALIVE, "options": options(model, method)}
    if THINK[model] is not None:
        body["think"] = THINK[model]
    if method == "pointwise":
        body.update(LOGPROB_FIELDS)
    return body


def cache_key(model: str, method: str, prompt: str) -> str:
    """sha256 of (digest, think, options, logprob fields, prompt): one model's entry cannot answer another's call."""
    think = THINK[model] if THINK[model] is not None else "absent"
    fields = LOGPROB_FIELDS if method == "pointwise" else None
    body = json.dumps([MODELS[model]["digest"], think, options(model, method), fields, prompt], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def overflowed(prompt_eval_count: int | None, model: str, method: str) -> bool:
    """The prompt-overflow guard: the prompt plus the generated-token cap does not fit the server's context."""
    return prompt_eval_count is not None and prompt_eval_count + NUM_PREDICT[model][method] > CONTEXT_LENGTH


# ---------------------------------------------------------------- the same input for every reranker
DEPTH = 20  # every reranker here reorders P0's fused top 20; the tail keeps fused order
K = dict(m46.K)  # the output is truncated to k: 50 chunks on the fixture, 100 documents on BEIR
UNIT = dict(m46.UNIT)
PASSAGE_VARIANTS = ("bar", "path")  # "path": fixture only, path shown to the LLM only (a labelled secondary)


def fixture_bar_passage(path: str, chunk_text: str) -> str:
    """A fixture unit as every bar arm reads it: the chunk text, uncut, with no path; the string X1 and X2 score
    (llm_query_arms.score_fixture passes index.by_id[u].text, rerank.py scores chunk.text)."""
    del path
    return chunk_text


FIXTURE_BAR_PASSAGE = fixture_bar_passage
FIXTURE_PATH_PASSAGE = m46.fixture_passage  # "File: {path}\n{text}", uncut: the path variants only
BEIR_PASSAGE = m46.beir_passage  # title + text, cut at 2,000 characters (M46's grader passage)
BEIR_PASSAGE_CHARS = m46.GRADER_PASSAGE_CHARS


def passage(dataset: str, variant: str, path: str | None, text: str) -> str:
    """The passage of one unit in a prompt."""
    if dataset == "fixture":
        return FIXTURE_BAR_PASSAGE(path or "", text) if variant == "bar" else FIXTURE_PATH_PASSAGE(path or "", text)
    if variant != "bar":
        raise ValueError("the path variant is fixture only")
    return BEIR_PASSAGE(text)


# ---------------------------------------------------------------- prompts (only the query text and the passages)


def listwise_prompt(query: str, passages: list[str]) -> str:
    """rankgpt.listwise_prompt verbatim, over P0's fused top 20 numbered [1]..[20] in fused order."""
    if len(passages) != DEPTH:
        raise ValueError(f"a listwise prompt takes {DEPTH} passages, got {len(passages)}")
    return rankgpt.listwise_prompt(query, passages)


def pointwise_prompt(query: str, unit_passage: str) -> str:
    """M46's GRADE_PROMPT verbatim, one unit."""
    return m46.GRADE_PROMPT.format(query=query, passage=unit_passage)


def build_prompt(method: str, query: str, passages: list[str]) -> str:
    """The prompt of a call: listwise takes the 20 passages, pointwise one. Nothing else is a parameter."""
    if method == "listwise":
        return listwise_prompt(query, passages)
    if method == "pointwise":
        if len(passages) != 1:
            raise ValueError("a pointwise prompt takes one passage")
        return pointwise_prompt(query, passages[0])
    raise KeyError(method)


def template_sha256(method: str) -> str:
    """sha256 of the template rendered with placeholders."""
    if method == "listwise":
        text = rankgpt.listwise_prompt("{query}", [f"{{passage_{i}}}" for i in range(1, DEPTH + 1)])
    else:
        text = m46.GRADE_PROMPT
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def prompt_sha256(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the rows
SUFFIX = "/fp32-512/top20"
P0 = "hybrid@bge-small"  # BM25 + bge-small, RRF k 60, no reranker
X1 = "hybrid+bge-rerank@bge-small" + SUFFIX  # bge-reranker-v2-m3: an XLMRobertaForSequenceClassification encoder cross-encoder
X2 = "hybrid+mxbai-rerank-large-v2@bge-small" + SUFFIX  # a 1.54B Qwen2 decoder fine-tuned for pointwise reranking
REFERENCES = {"P0": P0, "X1": X1, "X2": X2}
REFERENCE_KEYS = ("X2", "X1", "P0")
RERANKER_MODELS = {"X1": "BAAI/bge-reranker-v2-m3", "X2": "mixedbread-ai/mxbai-rerank-large-v2"}
RERANKER_REVISIONS = {"bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
                      "mxbai-rerank-large-v2": "ca7e1ee484c37c0ddd8d178a9a5c33cec575c5e6",
                      "bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"}
RERANK_SHAPE = {"top": DEPTH, "max_length": 512, "precision": "fp32"}
X2_ARCHITECTURE = {"architectures": ["Qwen2ForCausalLM"], "num_hidden_layers": 28, "hidden_size": 1536, "parameters": 1543714304}
QWEN3_RERANK_8B = "hybrid+qwen3-rerank-8b@bge-small/bf16-512/top20"  # M41, A40, bf16, no sidecar: printed, not in the bar
X2_M41 = X2  # its M41 row in beir_*_models_2026.json has the same name
M41_FILES = {"scifact": "bench/results/beir_scifact_models_2026.json", "fiqa": "bench/results/beir_fiqa_models_2026.json"}
M41_LABEL = "fine-tuned LLM reranker, M41, A40, bf16, unpaired, no per-query sidecar; not in the bar"


def row_name(method: str, tag: str, *, path: bool = False, repaired: bool = False) -> str:
    flags = (",path" if path else "") + (",repaired" if repaired else "")
    return f"hybrid+{method}[{tag}{flags}]@bge-small/top{DEPTH}"


L27 = row_name("listwise", MAIN)
G120 = row_name("listwise", SECOND)
P27 = row_name("pointwise", MAIN)
ARMS = {"L27": L27, "G120": G120, "P27": P27}
ARM_SPECS = {"L27": ("listwise", MAIN), "G120": ("listwise", SECOND), "P27": ("pointwise", MAIN)}
HEADLINE_ARMS = ("L27", "G120")  # each gets an answer; P27 gets outcomes only
L27_PATH = row_name("listwise", MAIN, path=True)
G120_PATH = row_name("listwise", SECOND, path=True)
P27_PATH = row_name("pointwise", MAIN, path=True)
L27_REPAIRED = row_name("listwise", MAIN, repaired=True)
G120_REPAIRED = row_name("listwise", SECOND, repaired=True)
S122 = row_name("listwise", STRETCH)
P3 = row_name("listwise", CONTINUITY)
M16_TAG = "qwen2.5-7b-m16"
M16_ANCHOR = row_name("listwise", M16_TAG)
M16_FILE = "bench/results/rerank_arms.json"
M16_ROWS = ("hybrid@bge-small", "hybrid+listwise(qwen2.5:7b)@bge-small")  # their means over all 136 must re-derive from P0
M16_LABEL = ("M16's stored qwen2.5:7b completions re-read (no new call): Ollama 0.34.3, num_ctx 8192, passages path\\ntext[:280], "
             "all 136 questions in M16, M16's prompt")
P27_LABEL = "prompt and model already scored on these test queries in M46"
PATH_LABEL = "path shown to the LLM only"
REPAIRED_LABEL = "repaired parse, secondary"

# (row, method, model tag, passage variant, reading) of every LLM row; reading "strict" or "repaired" (listwise) or
# "pointwise"; "fixture_only" rows exist on the fixture alone.
LLM_ROWS: tuple[dict[str, Any], ...] = (
    {"row": L27, "method": "listwise", "model": MAIN, "variant": "bar", "reading": "strict", "role": "bar"},
    {"row": L27_REPAIRED, "method": "listwise", "model": MAIN, "variant": "bar", "reading": "repaired", "role": "repaired"},
    {"row": L27_PATH, "method": "listwise", "model": MAIN, "variant": "path", "reading": "strict", "role": "path", "fixture_only": True},
    {"row": P27, "method": "pointwise", "model": MAIN, "variant": "bar", "reading": "pointwise", "role": "bar"},
    {"row": P27_PATH, "method": "pointwise", "model": MAIN, "variant": "path", "reading": "pointwise", "role": "path", "fixture_only": True},
    {"row": G120, "method": "listwise", "model": SECOND, "variant": "bar", "reading": "strict", "role": "bar"},
    {"row": G120_REPAIRED, "method": "listwise", "model": SECOND, "variant": "bar", "reading": "repaired", "role": "repaired"},
    {"row": G120_PATH, "method": "listwise", "model": SECOND, "variant": "path", "reading": "strict", "role": "path", "fixture_only": True},
    {"row": S122, "method": "listwise", "model": STRETCH, "variant": "bar", "reading": "strict", "role": "stretch"},
    {"row": P3, "method": "listwise", "model": CONTINUITY, "variant": "bar", "reading": "strict", "role": "continuity"},
)
LLM_ROW = {r["row"]: r for r in LLM_ROWS}

# ---------------------------------------------------------------- the bar (declared before any run)
DATASETS = ("fixture", "scifact", "fiqa")  # the fixture's bar cell is its held-out half
BAR_SCOPE = {"fixture": "held_out", "scifact": "test", "fiqa": "test"}
FIXTURE_SCOPES = ("held_out", "tune", "all_questions")
REPRO_ABS_TOL = 1e-12  # per-query equality; Python 3.12's compensated sum() moves nDCG@10 by up to 2.2e-16 (M46, df32f39)
VERDICTS = ("above zero", "covers zero", "below zero")
LETTER = {"above zero": "A", "covers zero": "C", "below zero": "B"}

BAR: dict[str, Any] = {
    "name": "M52's declared bar",
    "metric": "nDCG@10 (BEIR: graded qrels, beir.graded_ndcg_at_k; fixture: file-level gold paths, aggregate_retrieval)",
    "judge": "none: the labels are qrels and gold paths; no LLM grades anything, so judge gating does not apply",
    "same_input": ("every LLM arm and both fine-tuned rerankers reorder exactly the 20 units head_rerank gives (the first 20 of P0's raw "
                   "first-stage list, before BEIR's identical-id filter); the tail keeps fused order; the output is truncated to k"),
    "same_text": ("fixture: the chunk text, uncut, no path (FIXTURE_BAR_PASSAGE), as X1 and X2 score it; BEIR: title + text, the LLMs "
                  "cut at 2,000 characters (BEIR_PASSAGE), the fine-tuned rerankers at their 512-token cap"),
    "arms": {"L27": L27, "G120": G120 + " (reasoning effort GPT_OSS_THINK: its lowest level, or no think key by probe rule iii)", "P27": P27 + " (" + P27_LABEL + ")"},
    "references": {"P0": P0 + " (no reranker)", "X1": X1 + ": bge-reranker-v2-m3, the served encoder cross-encoder",
                   "X2": X2 + ": mxbai-rerank-large-v2, a 1.54B Qwen2 decoder fine-tuned for pointwise reranking; the strongest "
                         "committed fine-tuned reranker at fp32-512/top20 with per-query sidecars"},
    "better_than_a_fine_tuned_reranker": "means better than X2; X1 is reported beside it",
    "interval": ("paired percentile bootstrap over queries: 2000 resamples, seed 0, 95%, one index matrix per dataset scope "
                 "(app/eval/stats.py through llm_query_bar.paired); stored rounded (delta, lo, hi) and raw (delta_raw, lo_raw, hi_raw)"),
    "verdict": ("from the RAW bounds: 'above zero' when lo_raw > 0, 'below zero' when hi_raw < 0, otherwise 'covers zero' (a bound "
                "exactly 0.0 covers zero); stored in the comparison block, and every reader uses the stored word"),
    "datasets": {"fixture": "fixture v1, held-out half: the test half of rerank_arms.split_questions (68); the tune half and all 136 "
                            "reported beside it, no choice made on either",
                 "scifact": "BEIR SciFact test: 300 queries, corpus 5,183", "fiqa": "BEIR FiQA test: 648 queries, corpus 57,638",
                 "never_scored": "no BEIR train or dev query is scored for the record"},
    "cells": "per (arm, reference, dataset): above zero a win, covers zero a tie, below zero a loss",
    "fixture_needs_only_not_the_opposite": ("on its held-out half X1 and X2 are near the ceiling with 68 questions "
                                            "(small_rerankers.json); declared before any number"),
    "multiplicity": ("two families fixed at D0: the 27 bar intervals; every other nDCG@10 interval in M52's files (declared pair list "
                     "below, the fixture's tune and all_questions scopes included). A cut, not-run or withheld cell enters with p = 1. "
                     "The decision uses the uncorrected stored words with the conjunction of both BEIR sets; BH q-values (from "
                     "permutation_p) are computed at read time and printed beside each word"),
    "stored": "outcomes, answers and q-values are computed at read time (make llm-rerank-bar) and never stored in a results file",
    "minimum_detectable": ("per dataset, llm_query_bar.minimum_detectable of the X2 minus X1 per-query nDCG@10 differences in M43's "
                           "committed sidecars (68 held-out questions, SciFact test, FiQA test), written into declaration.json"),
    "attempts": "ATTEMPT = 1; a change to parts (a)-(d), a regeneration of parents.json.gz or lifting a withheld dataset after D1 is attempt 2",
}

REPRODUCTION_GATES: dict[str, Any] = {
    "p0_x1": ("per dataset, per-query scores of every metric against M43's sidecars (|difference| <= REPRO_ABS_TOL) and per-query "
              "ranking hashes against bench/llm_query/parents.json.gz: all equal 'reproduces'; a hash differs but every score is "
              "equal 'reproduces in every metric; near-tied units ordered differently in N queries'; any score differs: the "
              "dataset is withheld for every reference and every attempt-1 row"),
    "x2": ("per dataset, every rounded mean of M43's X2 row (every field of its retrieval block, in every fixture scope), the "
           "whole-run ranking hash where M43 recorded one, and the count of queries whose nDCG@10 differs from M43's sidecar: all "
           "equal 'reproduces'; every rounded mean equal but the hash or some per-query scores differ: labelled, not withheld; any "
           "rounded mean differs: X2's cells on that dataset are withheld"),
    "final": "withheld is final for attempt 1; the readings are committed in bench/llm_rerank/reproduction.json before D1",
}
X2_LABEL = ("X2 re-measured on {gpu} (M43's row: {m43_gpu}): ranking differs, per-query nDCG@10 differs in {n} queries, every "
            "rounded mean equal")

# The outcome per (arm, reference) over the three cells (F fixture held-out, S SciFact, Q FiQA), first match wins.
OUTCOMES = ("withheld", "open", "better", "worse", "split on BEIR", "better on SciFact and FiQA, fixture opposite",
            "worse on SciFact and FiQA, fixture opposite", "mixed", "not separated")
OUTCOME: tuple[str, ...] = (
    "1. 'withheld' if any of the three datasets is withheld for this reference; otherwise 'open' if any cell is missing",
    "2. 'better': S = A and Q = A and F is not B",
    "3. 'worse': S = B and Q = B and F is not A",
    "4. 'split on BEIR': one of S and Q is A and the other is B, whatever F is",
    "5. 'better on SciFact and FiQA, fixture opposite': S = A, Q = A, F = B",
    "6. 'worse on SciFact and FiQA, fixture opposite': S = B, Q = B, F = A",
    "7. 'mixed': any other triple with at least one A and at least one B",
    "8. 'not separated': otherwise; no two cells are clearly in opposite directions (the only tie, never read as equivalence)",
)
OUTCOME_COUNTS = {"better": 2, "worse": 2, "split on BEIR": 6, "better on SciFact and FiQA, fixture opposite": 1,
                  "worse on SciFact and FiQA, fixture opposite": 1, "mixed": 4, "not separated": 11}
RULE5, RULE6 = OUTCOMES[5], OUTCOMES[6]

# The answer per headline arm from o2 (vs X2) and o1 (vs X1), first match wins.
SUFFIX_FIXTURE = " ON SCIFACT AND FIQA; THE FIXTURE DISAGREES"
ANSWERS = ("withheld", "open", "YES", "YES" + SUFFIX_FIXTURE, "ONLY AGAINST THE SERVED CROSS-ENCODER",
           "ONLY AGAINST THE SERVED CROSS-ENCODER," + SUFFIX_FIXTURE, "NO", "NO" + SUFFIX_FIXTURE, "NO, NOT AGAINST THE STRONGEST",
           "NO, NOT AGAINST THE STRONGEST," + SUFFIX_FIXTURE, "THE BEIR SETS DISAGREE", "THE DATASETS DISAGREE", "NOT SHOWN AT THIS N")
ANSWER: tuple[str, ...] = (
    "(a) 'withheld' if o2 or o1 is withheld; otherwise 'open' if o2 or o1 is open",
    "(b) YES if o2 is 'better' and o1 is neither 'worse' nor rule 6",
    "(b') YES ON SCIFACT AND FIQA; THE FIXTURE DISAGREES if o2 is rule 5 and o1 is neither 'worse' nor rule 6",
    "(c) ONLY AGAINST THE SERVED CROSS-ENCODER if o1 is 'better'",
    "(c') ONLY AGAINST THE SERVED CROSS-ENCODER, ON SCIFACT AND FIQA; THE FIXTURE DISAGREES if o1 is rule 5",
    "(d) NO if o1 is 'worse', i.e. worse than even the served cross-encoder",
    "(d') NO ON SCIFACT AND FIQA; THE FIXTURE DISAGREES if o1 is rule 6",
    "(e) NO, NOT AGAINST THE STRONGEST if o2 is 'worse'",
    "(e') NO, NOT AGAINST THE STRONGEST, ON SCIFACT AND FIQA; THE FIXTURE DISAGREES if o2 is rule 6",
    "(e2) THE BEIR SETS DISAGREE if o2 or o1 is 'split on BEIR'",
    "(e3) THE DATASETS DISAGREE if o2 or o1 is 'mixed'",
    "(f) NOT SHOWN AT THIS N otherwise, i.e. both are 'not separated'",
)
EVIDENCE_OUTCOMES = ("better", "worse", RULE5, RULE6)  # an outcome with an evidence row
EVIDENCE_ANSWERS = ANSWERS[2:10]  # (b) to (e'), suffixes included
SENTENCE = ("{model}, prompted zero-shot, listwise vs mxbai-rerank-large-v2: {o2}; vs bge-reranker-v2-m3: {o1}; vs no reranker: "
            "{o0}. Answer: {answer}.")
BANNED_WORDS = ("replaces", "should", "earns", "belongs")

# ---------------------------------------------------------------- the files, their rows and comparisons (declared)
FAMILIES = ("main", "g120", "extra")
RESULTS = {
    "main": {"fixture": "bench/results/llm_rerank.json", "scifact": "bench/results/beir_scifact_llm_rerank.json",
             "fiqa": "bench/results/beir_fiqa_llm_rerank.json"},
    "g120": {"fixture": "bench/results/llm_rerank_g120.json", "scifact": "bench/results/beir_scifact_llm_rerank_g120.json",
             "fiqa": "bench/results/beir_fiqa_llm_rerank_g120.json"},
    "extra": {"fixture": "bench/results/llm_rerank_extra.json", "scifact": "bench/results/beir_scifact_llm_rerank_extra.json",
              "fiqa": "bench/results/beir_fiqa_llm_rerank_extra.json"},
}
REFS = (P0, X1, X2)


def family_rows(family: str, dataset: str) -> list[str]:
    """Every row of one results file, in table order (references first; rows held for pairing only included)."""
    fixture = dataset == "fixture"
    if family == "main":
        rows = [*REFS, L27, P27, L27_REPAIRED]
        if fixture:
            rows += [L27_PATH, P27_PATH, M16_ANCHOR]
        return rows
    if family == "g120":
        return [*REFS, L27, G120, G120_REPAIRED, *([G120_PATH] if fixture else [])]
    if family == "extra":
        return [*REFS, L27, S122, P3]
    raise KeyError(family)


def family_pairs(family: str, dataset: str) -> list[tuple[str, str, str]]:
    """Every comparison (row, other, kind) of one results file. kind "bar" is a bar interval in the bar scope; every other
    interval (and a bar-kind interval in the fixture's tune and all_questions scopes) is in the secondary family."""
    fixture = dataset == "fixture"
    vs_refs = lambda row, kind: [(row, ref, kind) for ref in (X2, X1, P0)]  # noqa: E731
    if family == "main":
        pairs = [*vs_refs(L27, "bar"), *vs_refs(P27, "bar"), (L27, P27, "between-arms"), *vs_refs(L27_REPAIRED, "repaired"),
                 (X2, X1, "references")]
        if fixture:
            pairs += [(L27_PATH, L27, "path"), *vs_refs(L27_PATH, "path"), (P27_PATH, P27, "path"), *vs_refs(P27_PATH, "path"),
                      (L27, M16_ANCHOR, "anchor"), *vs_refs(M16_ANCHOR, "continuity")]
        return pairs
    if family == "g120":
        pairs = [*vs_refs(G120, "bar"), (G120, L27, "between-arms"), *vs_refs(G120_REPAIRED, "repaired")]
        if fixture:
            pairs += [(G120_PATH, G120, "path"), *vs_refs(G120_PATH, "path")]
        return pairs
    if family == "extra":
        return [*vs_refs(S122, "stretch"), *vs_refs(P3, "continuity"), (S122, L27, "stretch"), (L27, P3, "continuity")]
    raise KeyError(family)


def scopes_of(dataset: str) -> tuple[str, ...]:
    return FIXTURE_SCOPES if dataset == "fixture" else ("test",)


def bar_cells() -> list[dict[str, str]]:
    """The 27 bar intervals: 3 arms x 3 references x 3 datasets."""
    out = []
    for arm in ("L27", "G120", "P27"):
        family = "g120" if arm == "G120" else "main"
        for ref in REFERENCE_KEYS:
            for d in DATASETS:
                out.append({"arm": arm, "row": ARMS[arm], "other": REFERENCES[ref], "ref": ref, "dataset": d, "scope": BAR_SCOPE[d],
                            "family": family, "file": RESULTS[family][d]})
    return out


def declared_intervals() -> list[dict[str, str]]:
    """Every nDCG@10 interval M52's files will hold, from the declared pair lists: (family file, dataset, scope, row,
    other, kind, test family). Its counts go into declaration.json at D1."""
    out = []
    for family in FAMILIES:
        for d in DATASETS:
            for scope in scopes_of(d):
                for row, other, kind in family_pairs(family, d):
                    test_family = "bar" if (kind == "bar" and scope == BAR_SCOPE[d]) else "secondary"
                    out.append({"file": RESULTS[family][d], "dataset": d, "scope": scope, "row": row, "other": other, "kind": kind,
                                "test_family": test_family})
    return out


def family_counts() -> dict[str, int]:
    out = {"bar": 0, "secondary": 0}
    for c in declared_intervals():
        out[c["test_family"]] += 1
    return out


# ---------------------------------------------------------------- seeds, ids, metrics
DEV_IDS = "bench/llm_query/query_ids.json"  # M46's test ids and seeded dev ids (20 per dataset); read, never re-derived
M46_PARENTS = "bench/llm_query/parents.json.gz"  # p0_sha256 / p1_sha256 per test query: the hash target for P0 and X1
M43_FILES = {"fixture": "bench/results/small_rerankers.json", "scifact": "bench/results/beir_scifact_small_rerankers.json",
             "fiqa": "bench/results/beir_fiqa_small_rerankers.json"}
FIXTURE_METRICS = ("ndcg@10", "recall@10", "recall@50", "mrr@10", "input_recall@20")
BEIR_METRICS = ("ndcg@10", "recall@10", "recall@100", "mrr@10", "input_recall@20")
DETERMINISM_N = 20  # cached calls re-issued at the end of each generation shard (never replaces a cached output)

DOES_NOT_SHOW = (
    "Ranking quality only: no answer quality, and no latency on the demo host (t3.small, no GPU).",
    "The intervals cover query sampling only. There is one temperature-0 output per prompt on one GPU type. Variability across "
    "prompts, seeds, input orders and hardware is in no interval.",
    "One prompt per method, untuned and shared by all datasets. SciFact's queries are claims and are used as written.",
    "Prompted, zero-shot LLMs only: these rows are a lower bound for prompt-engineered or fine-tuned LLM rerankers. RankZephyr and "
    "Qwen3-Reranker-8B are trained for the task; M41 measured Qwen3-Reranker-8B above X2 (unpaired, bf16) and it is not in this bar.",
    "X2 is itself a 1.54B Qwen2 decoder fine-tuned for pointwise reranking, so 'better than X2' means better than a small fine-tuned "
    "LLM reranker, not better than an encoder cross-encoder only.",
    "X2 was chosen as the best of the rerankers M41 and M43 measured on these same test sets, so its lead is optimistic, and "
    "'better than X2' is a conservative bar.",
    "Depth 20, one window. Listwise over the top 100 with sliding windows is not measured, because the parents rerank 20.",
    "The input order is P0's fused order. Order sensitivity (shuffled or reversed input) is not measured.",
    "Q4 open models served by Ollama, one request at a time: not API frontier models, and the latency is not vLLM or batched "
    "serving. Pointwise calls run in sequence where a server could batch them, and prompt-prefix caching makes their latency "
    "depend on call order. Cost is in tokens and GPU-seconds, not dollars.",
    "gpt-oss:120b runs with reasoning on (its lowest level, or its default if probe rule iii fired), the qwen models with it off. "
    "'Reasoning on for qwen' is not measured.",
    "gpt-oss writes the date into its system prompt, so a re-run on another day may differ. The committed cache is the record.",
    "Pointwise runs on qwen3.5:27b only; its score mode (logprob or binary) is the probe's rule, not a choice. P27's yes/no score is "
    "an uncalibrated, ungated component, seen only through the rankings it produces. P27 is not blind: M46 already scored this "
    "prompt and model on these test queries.",
    "Pretraining or fine-tuning exposure of either side to BEIR cannot be excluded. A listwise reply is ids only, so no text-copy "
    "audit applies.",
    "Fixture v1 is synthetic, small (68 held-out questions) and near its ceiling; a tie there is not evidence of no effect. Its bar "
    "cells give every reranker the chunk text only; the path variants show what a file path adds for the LLM alone.",
    "bge-small hybrid is the only first stage. A stronger first stage, such as M41's Qwen3-Embedding-8B, may leave less room.",
    "No multiplicity correction in the decision. BH q-values within the declared families are printed beside each word.",
)
