"""M53: long context against RAG, and context rot with off-topic distractors (the CPU side).

    python -m app.eval.long_context --design --beir-data-dir DIR      # outcome-free design reads -> long_context_design.json
    python -m app.eval.long_context --gguf-extract --model-store DIR  # GGUF fields read from the model store -> long_context_gguf.json
    python -m app.eval.long_context --layouts --beir-data-dir DIR     # the fixture layouts at F2's budgets -> long_context_layouts.json
    python -m app.eval.long_context --freeze-check F1|F2

The pre-registration is bench/prereg/long_context.md. Its section "The declared bar" was written before any M53 code
or run existed, and its sha256 is BAR_SHA256 below (a test compares them byte for byte).

One source unit everywhere: every prompt is build_prompt(question, shown, n=len(shown)) from app/agent/generate.py,
where a unit of `shown` is a fixture chunk (one of fixture v1's 71, with the text M47's chunk table holds) or a
distractor document (one BEIR SciFact or FiQA document written as a `.md` file that is exactly one chunk). The fixture
block is all 71 fixture chunks in index order; a padded cell moves the whole block among the distractors, never a gold
source on its own, so every question of a cell shares one context prefix and only the question line differs.

The GPU side (the runner, the flush, the pilot and the preflight) is app/eval/long_context_run.py.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from app.agent.generate import build_prompt
from app.eval import agent_loops as al
from app.eval.gold import GoldQuestion, load_gold
from app.eval.harness import project_root
from app.eval.ingest import file_chunks
from app.eval.llm_query_bar import verdict_word
from app.eval.provenance import command_line, git_sha, git_state, run_provenance, scrub
from app.eval.stats import resample_indices
from app.retrieval.types import Chunk, RetrievalHit

# ---- the declared bar ----------------------------------------------------------------------------------------------
# sha256 of the brief's section "The declared bar" (from the line `## The declared bar` up to, not including, the line
# `## Protocol`; UTF-8, LF line ends), recorded in milestones2/m53/NOTES.md on 2026-11-26 before any M53 code existed.
BAR_SHA256 = "31bd0dff4e7d85f42e6783af8718a71ee26ad350016aaa3a9f41f377b54d5ae8"
BAR_HEADING = "## The declared bar"
BAR_END = "## Protocol"

PREREG = "bench/prereg/long_context.md"
FREEZE_FILE = "bench/prereg/long_context.freeze.json"
DECISIONS_FILE = "bench/prereg/long_context.decisions.json"
DESIGN_FILE = "bench/results/long_context_design.json"
GGUF_FILE = "bench/results/long_context_gguf.json"
PILOT_FILE = "bench/results/long_context_pilot.json"
LAYOUTS_FILE = "bench/results/long_context_layouts.json"
SEARCH_CACHE = "bench/results/long_context.search_cache.json.gz"
CALLS_FILE = "bench/results/long_context.calls.jsonl.gz"
CHUNKS_FILE = "bench/results/long_context.chunks.json.gz"
ANSWERS_DIR = "bench/results/long_context_answers"
RESULTS_FILE = "bench/results/long_context.json"
JUDGE_FILE = "bench/results/long_context_judge_gpt-oss-120b.json"
M47_CHUNKS = "bench/results/agent_loops.chunks.json.gz"
M47_TRAJECTORIES = "bench/results/agent_loops.trajectories.jsonl.gz"
M47_PILOT = "bench/results/agent_loops_pilot.json"
M47_SHA = "e163d3cfcd68de0b4fab33080f9573e09ebd0696"  # the m47-agent-loops tip merged on day 1 (milestones2/m53/NOTES.md)

# ---- models and the request (Protocol) -----------------------------------------------------------------------------
MODELS = {"Q": "qwen3.5:27b", "G": "gemma4:26b", "X": "qwen3.5:122b"}
MODEL_KEY = {v: k for k, v in MODELS.items()}
JUDGE_MODEL = al.JUDGE_MODEL
OLLAMA_VERSION = al.OLLAMA_VERSION
GGUF_TAGS = {"qwen3.5:27b": "qwen3.5/27b", "gemma4:26b": "gemma4/26b", "qwen3.5:122b": "qwen3.5/122b", "gpt-oss:120b": "gpt-oss/120b"}
CONTEXT = 163_840  # OLLAMA_CONTEXT_LENGTH, the same for every cell of every model
ANSWER_OPTIONS = dict(al.TRIAL0_OPTIONS)  # {temperature: 0, seed: 0}: the committed request
ANSWER_EXTRA_OPTIONS = {"num_predict": 1024}  # the answer cap, added by long_context_run.Client (M47's files are read-only)
THINK = False
KEEP_ALIVE = "60m"
TIMEOUT_S = 1800.0
RETRY_TIMEOUT_S = 3600.0  # a client timeout is re-run once at this timeout; a second one is a configuration defect
MAX_ERRORS_IN_A_ROW = 5
COLD_MAX_CACHED = 16  # a call is cold when prompt_eval_cached_count <= 16 (the chat-template tokens it shares with the flush)
FLUSH_PROMPT = "Reply with the single word OK."
FLUSH_OPTIONS = {"temperature": 0, "seed": 0, "num_predict": 4}
FLUSH_SHA256 = hashlib.sha256(FLUSH_PROMPT.encode("utf-8")).hexdigest()
CACHE_RAM_ENV = {"LLAMA_ARG_CACHE_RAM": "0"}
CACHE_RAM_LINE = "prompt cache is enabled"
OFFLOAD_RE = re.compile(r"offloaded (\d+)/(\d+) layers to GPU")
EXAMPLE_TAG = "[configs/run_047.yaml:0-255]"  # the prompt's example tag; the real chunk is 0-256, so it is invalid everywhere

# ---- lengths, cells, positions (The conditions) ---------------------------------------------------------------------
LENGTHS = {"8k": 8192, "32k": 32768, "64k": 65536, "128k": 131072}  # nominal prompt length in qwen3.5:27b's tokens
POSITIONS = ("start", "mid", "end")
BUDGET_FRACTION = 0.98  # B_L = floor(0.98 x L x r_Q,L)
RESIZE_FACTOR = 0.9  # the re-size formula, B_L <- floor(0.9 x B_L)
PILOT_R0 = 3.6  # the pilot's provisional characters per token
PADDED_CELLS = tuple(f"pad-{L}-{p}" for L in LENGTHS for p in POSITIONS) + ("pad-128k-mid-seedB", "pad-128k-mid-fiqa")
RAG_L_CELLS = tuple(f"rag-{L}" for L in LENGTHS)
CELLS = ("rag", "full", "full-cold") + PADDED_CELLS[:12] + RAG_L_CELLS + PADDED_CELLS[12:]
NEVER_DROPPED = ("rag", "full", "full-cold") + RAG_L_CELLS + tuple(f"pad-{L}-{p}" for L in ("32k", "128k") for p in POSITIONS)
DROP_LADDER = (("pad-128k-mid-fiqa",), ("pad-128k-mid-seedB",), tuple(f"pad-64k-{p}" for p in POSITIONS),
               tuple(f"pad-8k-{p}" for p in POSITIONS))
BUDGET_GPU_HOURS = {"Q": 20.0, "G": 10.0, "X": 8.0}
X_CELLS = ("rag", "full") + tuple(f"pad-{L}-{p}" for L in LENGTHS for p in POSITIONS)  # the 14 cells of X (P2)

# ---- the distractor pool (Protocol, "Distractors") -----------------------------------------------------------------
POOL_MIN_CHARS, POOL_MAX_CHARS = 200, 1200
FILTER_WORDS = ("dinov2", "resnet50", "stereo", "bark", "sbatch", "slurm", "rmse", "learning rate", "ablation", "checkpoint")
RUN_RE = re.compile(r"\brun[_ ]?0?[4-9]\d\b", re.I)
SEEDS = {"scifact": 53, "seedB": 5301, "fiqa": 53, "dev": 253}
DISTRACTOR_MTIME = 1_600_000_000
DEV_CORPUS = "v0201"
DEV_SPARE = "v0202"
PILOT_A_PER_KIND = 20  # pilot A: the first 20 simple_factual and the first 20 other questions of dev corpus 201
PILOT_B_QUESTIONS = 3  # pilot B: the first three questions of dev corpus 201 in gold order (declared at F1)
PILOT_FULL_REISSUES = 3  # pilot A re-issues 3 dev `full` questions after it, each after a flush
REISSUE_BASE_SEED = 5310
NON_SIMPLE = ("aggregation", "comparative", "conditional", "multi_hop", "staleness", "exact_path", "semantic")
SIMPLE = "simple_factual"
MEMORY_PROBE_CONTEXTS = (8192, 16384, 40960, 73728, 139264, CONTEXT)
COLD_PREFILL_LIMIT_S = 900.0  # a lane is ineligible if the pilot's cold 128k prefill takes longer (half the timeout)
REUSE_SLACK_TOKENS = 2048  # the absolute reuse rule: uncached <= n_ubatch + question-line tokens + 2,048

# ---- statistics and the verdict list (The declared bar) ------------------------------------------------------------
MARGIN = 0.05
N_BOOT, BOOT_SEED = 2000, 0
SIGN_FLIP_ALPHA = 0.05
NOT_ESTABLISHED = "the interval excludes zero but the exact sign-flip test does not (p = {p}): not established"
EXPLORATORY = "exploratory: one of {n} declared comparisons, not corrected for multiplicity"
SENSITIVITY = "sensitivity: one of {n} declared comparisons, not corrected for multiplicity"
BANNED_PHRASES = ("can replace", "context rot detected", "no decay beyond", "answers fewer", "answers more", "padding raised",
                  "a win", "a loss")
BANNED_EVERYWHERE = ("lost in the middle",)


def _avg(L: str) -> str:
    return f"pad-{L}-avg"


def _verdict_rows() -> list[dict[str, Any]]:
    """The 49 declared comparisons (the bar's verdict table), in its order. `a` and `b` are cells; a `pad-L-avg` side
    is each question's mean over the three positions of L. units: 3 when either side is a mean of three positions."""
    rows: list[dict[str, Any]] = []

    def add(id_, a, b, model, population, role, kind, units, metric="success"):
        rows.append({"id": id_, "a": a, "b": b, "model": MODELS[model], "population": population, "role": role,
                     "kind": kind, "units": units, "metric": metric})

    add("V0", "full", "rag", "Q", 136, "primary", "V0", 1)
    add("V1", _avg("128k"), "full", "Q", 136, "primary", "V1", 3)
    add("S0", "full-cold", "rag", "Q", 136, "sensitivity", "V0", 1)
    for m in ("Q", "G"):
        for L in ("8k", "32k", "64k"):
            add(f"D-{m}-{L}", _avg(L), "full", m, 136, "exploratory", "D", 3)
    for m in ("Q", "G"):
        for L in LENGTHS:
            add(f"R-{m}-{L}", _avg(L), f"rag-{L}", m, 136, "exploratory", "R", 3)
    for m in ("Q", "G"):
        for L in ("32k", "64k", "128k"):
            add(f"P-{m}-{L}-start", f"pad-{L}-start", f"pad-{L}-end", m, 136, "exploratory", "P", 1)
            add(f"P-{m}-{L}-mid", f"pad-{L}-mid", f"pad-{L}-end", m, 136, "exploratory", "P", 1)
    for m in ("Q", "G"):
        add(f"B-{m}", "rag-128k", "rag", m, 136, "exploratory", "B", 1)
    add("T-seedB", "pad-128k-mid-seedB", "pad-128k-mid", "Q", 136, "sensitivity", "T", 1)
    add("T-fiqa", "pad-128k-mid-fiqa", "pad-128k-mid", "Q", 136, "sensitivity", "T", 1)
    for m in ("Q", "G"):
        add(f"C0-{m}", "full", "rag", m, 80, "sensitivity", "C", 1, metric="content_only")
        add(f"C1-{m}", _avg("128k"), "full", m, 80, "sensitivity", "C", 3, metric="content_only")
    add("G0", "full", "rag", "G", 136, "exploratory", "V0", 1)
    add("G1", _avg("128k"), "full", "G", 136, "exploratory", "V1", 3)
    add("X0", "full", "rag", "X", 136, "exploratory", "V0", 1)
    add("X1", _avg("128k"), "full", "X", 136, "exploratory", "V1", 3)
    for L in ("8k", "32k", "64k"):
        add(f"XD-{L}", _avg(L), "full", "X", 136, "exploratory", "D", 3)
    add("XP-start", "pad-128k-start", "pad-128k-end", "X", 136, "exploratory", "P", 1)
    add("XP-mid", "pad-128k-mid", "pad-128k-end", "X", 136, "exploratory", "P", 1)
    add("XC0", "full", "rag", "X", 80, "sensitivity", "C", 1, metric="content_only")
    add("XC1", _avg("128k"), "full", "X", 80, "sensitivity", "C", 3, metric="content_only")
    add("XR", _avg("128k"), "rag", "X", 136, "exploratory", "R", 3)
    for r in rows:
        r["config"], r["reference"] = f"{r['a']}@{r['model']}", f"{r['b']}@{r['model']}"
    return rows


VERDICTS = _verdict_rows()
N_DECLARED = len(VERDICTS)
PRIMARY_IDS = ("V0", "V1")
PLAN_IDS = ("V0", "V1", "G0", "G1", "X0", "X1")  # the PLAN row's pairs (computed ones only)
READING_IDS = {"V0": "V0", "S0": "V0", "G0": "V0", "X0": "V0", "V1": "V1", "G1": "V1", "X1": "V1"}  # rows with a reading column


def bar_section(text: str) -> str:
    """The section "The declared bar" of a brief or a pre-registration: from the line that starts with
    `## The declared bar` up to, not including, the line `## Protocol` (LF line ends)."""
    start = text.index("\n" + BAR_HEADING) + 1
    end = text.index("\n" + BAR_END + "\n", start) + 1
    return text[start:end]


def bar_sha256(text: str) -> str:
    return hashlib.sha256(bar_section(text).encode("utf-8")).hexdigest()


# ---- small helpers ---------------------------------------------------------------------------------------------------
def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _r(x: float | None, digits: int = 4) -> float | None:
    return None if x is None else round(float(x), digits) + 0.0


def _median(xs: Sequence[float]) -> float | None:
    return float(statistics.median(xs)) if xs else None


def fixture_gold(root: Path | None = None) -> list[GoldQuestion]:
    return load_gold((root or project_root()) / "bench" / "gold" / "questions.jsonl")


def longest_question(gold: Sequence[GoldQuestion]) -> GoldQuestion:
    """The longest question by characters (the first such in gold order): the one every layout is sized with."""
    return max(gold, key=lambda q: len(q.question))


def hits_of(chunks: Sequence[Chunk]) -> list[RetrievalHit]:
    return [RetrievalHit(chunk=c, score=0.0, rank=i + 1) for i, c in enumerate(chunks)]


def prompt_for(question: str, units: Sequence[Chunk]) -> str:
    """The one prompt: build_prompt(question, shown, n=len(shown)), byte for byte."""
    return build_prompt(question, hits_of(units), n=len(units))


def m47_fixture_chunks(root: Path | None = None) -> list[Chunk]:
    """Fixture v1's 71 chunks with the text M47's chunk table holds (the text RAG shows), in index order (path, then
    start byte): the fixture block."""
    root = root or project_root()
    table = json.loads(al.read_gz(root / M47_CHUNKS))["fixture"]
    rows = sorted(table, key=lambda c: (c["path"], c["start"]))
    return [Chunk(chunk_id=c["id"], path=c["path"], text=c["text"], start_byte=c["start"], end_byte=c["end"]) for c in rows]


def corpus_block(files_root: Path) -> list[Chunk]:
    """A corpus's chunks from the chunker (a dev corpus's block), in index order (path, then start byte)."""
    from app.eval.index_loader import load_chunks

    return sorted(load_chunks(files_root), key=lambda c: (c.path, c.start_byte))


def rag_units(root: Path, gold: Sequence[GoldQuestion], cache_path: Path | None = None, corpus: str = "fixture",
              files_root: Path | None = None, block: Sequence[Chunk] | None = None) -> dict[str, list[Chunk]]:
    """The `rag` cell's shown units per question: the top 8 of search(question) = prefer_current(index.retrieve(q,
    k=50).hits, clusters, q), served from M47's committed search cache (no model; a query the cache lacks raises).
    Each unit is the block's chunk of the same id (M47's chunk table text)."""
    from types import SimpleNamespace

    from app.eval.agent_loops_run import SearchProxy, load_cache, shared_search
    from app.eval.index_loader import load_chunks
    from app.graph.staleness import cluster_versions

    files_root = files_root or root / "bench" / "corpus" / "files"
    chunks = load_chunks(files_root)
    cache, _ = load_cache(cache_path or root / al.SEARCH_CACHE, corpus)
    proxy = SearchProxy(SimpleNamespace(chunks=chunks), cache)
    clusters = cluster_versions(chunks)
    by_id = {c.chunk_id: c for c in (block if block is not None else m47_fixture_chunks(root))}
    out = {}
    for q in gold:
        if q.question not in cache:
            raise KeyError(f"{q.id}: the search cache has no entry for its question")
        out[q.id] = [by_id[h.chunk.chunk_id] for h in shared_search(proxy, clusters, q.question)[: al.TOP_N]]
    return out


# ---- distractors ----------------------------------------------------------------------------------------------------
def render(source: str, row: dict) -> str:
    """A BEIR document as the `.md` file a padded corpus holds: SciFact `# {title}\\n\\n{text}\\n`, FiQA `{text}\\n`."""
    if source == "fiqa":
        return f"{row.get('text', '')}\n"
    return f"# {row.get('title', '')}\n\n{row.get('text', '')}\n"


def distractor_path(source: str, docid: str) -> str:
    return f"library/{source}-{docid}.md"


def beir_rows(data_dir: Path, source: str) -> Iterable[dict]:
    """corpus.jsonl of the pinned zip's extraction (no query or qrel file is opened)."""
    with (Path(data_dir) / source / "corpus.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def one_chunk(path: str, text: str) -> Chunk | None:
    """The document as the app's chunker sees it at `path`, when it is exactly one chunk covering the whole file."""
    pieces = file_chunks(path, text)
    if len(pieces) != 1 or pieces[0].start_byte != 0 or pieces[0].end_byte != len(text.encode("utf-8")):
        return None
    p = pieces[0]
    return Chunk(chunk_id=p.chunk_id, path=path, text=p.text, start_byte=p.start_byte, end_byte=p.end_byte, mtime=DISTRACTOR_MTIME,
                 metadata={"raw": text})


def gold_values(answer: str) -> list[str]:
    """A gold answer and its parts (split on ";" then ","), stripped, unique, in order."""
    out = [answer.strip()] + [p.strip() for semi in (answer or "").split(";") for p in semi.split(",")]
    return list(dict.fromkeys(v for v in out if v))


def filterable(value: str) -> bool:
    """A gold value the lexical filter removes: at least 4 characters with a digit, "_" or "/"."""
    return len(value) >= 4 and bool(re.search(r"[0-9_/]", value))


class LexicalFilter:
    """The declared filter: a document is dropped if, case-insensitively, it contains any corpus path, the run-number
    pattern, one of FILTER_WORDS, or a filterable gold value (a whole gold answer or one of its parts)."""

    def __init__(self, paths: Iterable[str], gold: Sequence[GoldQuestion]):
        self.paths = sorted({p.lower() for p in paths})
        self.golds = sorted({v.lower() for q in gold for v in gold_values(q.answer) if filterable(v)})

    def rules(self, text: str) -> list[str]:
        t = text.lower()
        out = []
        if any(p in t for p in self.paths):
            out.append("corpus_path")
        if RUN_RE.search(text):
            out.append("run_number")
        out += [f"word:{w}" for w in FILTER_WORDS if w in t]
        if any(g in t for g in self.golds):
            out.append("gold_answer")
        return out


def short_golds(gold: Sequence[GoldQuestion]) -> list[str]:
    """Gold values the filter cannot remove (shorter than 4 characters, or without a digit, "_" or "/")."""
    return sorted({v for q in gold for v in gold_values(q.answer) if not filterable(v)}, key=lambda v: (len(v), v))


def short_gold_counts(texts: Iterable[str], values: Sequence[str]) -> dict[str, int]:
    """Documents holding each short gold value (case-insensitive, word boundaries); values with no hit are listed at 0."""
    pats = {v: re.compile(r"(?<!\w)" + re.escape(v) + r"(?!\w)", re.I) for v in values}
    counts = Counter()
    for t in texts:
        for v, p in pats.items():
            if p.search(t):
                counts[v] += 1
    return {v: counts.get(v, 0) for v in values}


def eligible_pool(data_dir: Path, source: str, filt: LexicalFilter, *, keep_text: bool = False) -> dict[str, Any]:
    """The eligible documents of a BEIR corpus: rendered 200 to 1,200 characters, exactly one chunk covering the whole
    `.md` file, and no lexical-filter rule matched. Drops are counted per rule (the first failing step, and every
    filter rule a dropped document matched). Docids come back sorted in string order."""
    docs: dict[str, dict] = {}
    texts: dict[str, Chunk] = {}
    drops = Counter()
    rule_hits = Counter()
    length_ok_texts: list[str] = []
    non_ascii = 0
    max_bytes = 0
    seen = 0
    for row in beir_rows(data_dir, source):
        seen += 1
        docid = str(row["_id"])
        text = render(source, row)
        if not POOL_MIN_CHARS <= len(text) <= POOL_MAX_CHARS:
            drops["length"] += 1
            continue
        length_ok_texts.append(text)
        path = distractor_path(source, docid)
        chunk = one_chunk(path, text)
        if chunk is None:
            drops["not_one_chunk"] += 1
            continue
        rules = filt.rules(text)
        if rules:
            drops["filter"] += 1
            rule_hits.update(rules)
            continue
        raw = text.encode("utf-8")
        if len(raw) != len(text):
            non_ascii += 1
            max_bytes = max(max_bytes, len(raw))
        docs[docid] = {"source": source, "docid": docid, "path": path, "bytes": len(raw), "chars": len(text),
                       "sha256": hashlib.sha256(raw).hexdigest()}
        if keep_text:
            texts[docid] = chunk
    ids = sorted(docs)
    out = {"source": source, "documents_seen": seen, "eligible": len(ids), "eligible_chars": sum(docs[i]["chars"] for i in ids),
           "drops": {k: drops.get(k, 0) for k in ("length", "not_one_chunk", "filter")}, "filter_rule_matches": dict(sorted(rule_hits.items())),
           "length_eligible": seen - drops.get("length", 0), "eligible_non_ascii": non_ascii, "eligible_non_ascii_max_bytes": max_bytes,
           "sorted_docids": ids, "docs": docs}
    if keep_text:
        out["chunks"] = texts
        out["length_eligible_texts"] = length_ok_texts
    return out


def seeded_order(docids: Sequence[str], seed: int) -> list[str]:
    """The pool sorted by docid (string order), then permuted by numpy.random.RandomState(seed).permutation."""
    ids = sorted(docids)
    return [ids[i] for i in np.random.RandomState(seed).permutation(len(ids))]


# ---- layouts --------------------------------------------------------------------------------------------------------
def budget(L: str, r: float) -> int:
    """B_L = floor(0.98 x L x r) characters."""
    return int(math.floor(BUDGET_FRACTION * LENGTHS[L] * r))


def resized(b: int) -> int:
    """The re-size formula, declared at F1: B_L <- floor(0.9 x B_L)."""
    return int(math.floor(RESIZE_FACTOR * b))


def fit_k(block: Sequence[Chunk], order: Sequence[Chunk], question: str, b: int) -> int:
    """k: the largest prefix of `order` whose prompt (the block, the prefix, `question`) is at most b characters. The
    prompt's length does not depend on where the block sits (the Source numbers are 1..n in every position)."""
    if len(prompt_for(question, list(block))) > b:
        raise ValueError(f"the block alone is longer than the budget {b}")
    lo, hi = 0, len(order)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(prompt_for(question, list(block) + list(order[:mid]))) <= b:
            lo = mid
        else:
            hi = mid - 1
    return lo


def mid_index(chars: Sequence[int], k: int) -> int:
    """j_L: the first index at which the characters before the block (documents' rendered characters) reach half of
    the k distractors' characters."""
    half = sum(chars[:k]) / 2.0
    acc = 0
    for j in range(k + 1):
        if acc >= half:
            return j
        acc += chars[j] if j < k else 0
    return k


def arrange(block: Sequence[Chunk], dist: Sequence[Chunk], position: str, j: int | None = None) -> list[Chunk]:
    if position == "start":
        return list(block) + list(dist)
    if position == "end":
        return list(dist) + list(block)
    if position == "mid":
        return list(dist[:j]) + list(block) + list(dist[j:])
    raise ValueError(position)


def block_span(units: Sequence[Chunk], block: Sequence[Chunk]) -> tuple[int, int]:
    """(first, last + 1) of the block inside `units`; raises unless its chunks are contiguous and in index order."""
    ids = [c.chunk_id for c in block]
    first = next(i for i, c in enumerate(units) if c.chunk_id == ids[0])
    if [c.chunk_id for c in units[first:first + len(ids)]] != ids:
        raise ValueError("the block is not contiguous and in index order")
    return first, first + len(ids)


def gold_depths(prompt: str, units: Sequence[Chunk], gold: Sequence[GoldQuestion], asked: str | None = None) -> dict[str, dict[str, float]]:
    """Each question's gold depth: the character offset of its first and last relevant_paths source (the tag's
    position in the prompt) over the length of that question's own prompt (`prompt` was built with the question
    `asked`; the sources precede the question line, so only the length changes). Computed after the layout, from it;
    layouts never read gold."""
    pos: dict[str, list[int]] = {}
    at = 0
    for i, c in enumerate(units, start=1):
        line = f"Source {i} [{c.path}:{c.start_byte}-{c.end_byte}]"
        at = prompt.index(line, at)
        pos.setdefault(c.path, []).append(at)
    out = {}
    for q in gold:
        n = len(prompt) - (len(asked) - len(q.question) if asked is not None else 0)
        offs = [o for p in q.relevant_paths for o in pos.get(p, [])]
        if offs:
            out[q.id] = {"first": _r(min(offs) / n), "last": _r(max(offs) / n)}
    return out


def build_layouts(block: Sequence[Chunk], orders: dict[str, list[Chunk]], budgets: dict[str, int], question: str,
                  *, extra: bool = True) -> dict[str, dict[str, Any]]:
    """The padded layouts for every (L, position), plus (extra) seedB and FiQA at 128k mid. orders: "scifact" (the
    primary order D), "seedB" (already over the pool minus D[0:k_128k]) and "fiqa". The lengths nest: one k_L per L."""
    out: dict[str, dict[str, Any]] = {}
    primary = orders["scifact"]
    for L in LENGTHS:
        k = fit_k(block, primary, question, budgets[L])
        dist = primary[:k]
        j = mid_index([len(c.text) for c in dist], k)
        for p in POSITIONS:
            out[f"pad-{L}-{p}"] = {"L": L, "position": p, "source": "scifact", "k": k, "j": j if p == "mid" else None,
                                   "units": arrange(block, dist, p, j)}
    if extra:
        for name in ("seedB", "fiqa"):
            order = orders.get(name)
            if order is None:
                continue
            k = fit_k(block, order, question, budgets["128k"])
            dist = order[:k]
            j = mid_index([len(c.text) for c in dist], k)
            out[f"pad-128k-mid-{name}"] = {"L": "128k", "position": "mid", "source": name, "k": k, "j": j,
                                           "units": arrange(block, dist, "mid", j)}
    return out


def seedb_order(scifact_ids: Sequence[str], primary_order: Sequence[str], k128: int) -> list[str]:
    """seedB's order: the eligible SciFact pool minus the 128k layout's documents D[0:k_128k], sorted, then
    RandomState(5301).permutation."""
    used = set(primary_order[:k128])
    return seeded_order([d for d in scifact_ids if d not in used], SEEDS["seedB"])


# ---- the re-issue draws (Protocol, "Order and caching inside a job") ------------------------------------------------
def reissue_draw(cell: str, gold: Sequence[GoldQuestion]) -> list[str]:
    """The 3 questions re-issued cold after a padded cell: RandomState(5310 + i), i the cell's 0-based index in
    PADDED_CELLS; two of the 7 non-simple categories (NON_SIMPLE order) without replacement, then one question of each
    drawn category (in gold order), then one of the 80 simple_factual. The same draw for every model."""
    i = PADDED_CELLS.index(cell)
    rng = np.random.RandomState(REISSUE_BASE_SEED + i)
    cats = [NON_SIMPLE[c] for c in rng.choice(len(NON_SIMPLE), 2, replace=False)]
    out = []
    for c in cats:
        qs = [q.id for q in gold if q.category == c]
        out.append(qs[int(rng.choice(len(qs)))])
    sf = [q.id for q in gold if q.category == SIMPLE]
    out.append(sf[int(rng.choice(len(sf)))])
    return out


# ---- statistics -----------------------------------------------------------------------------------------------------
SIGN_FLIP_INT64_NONZERO = 62  # M47's int64 counts (before its overflow fix) held every sign pattern while 2^m < 2^63


def sign_flip_p(deltas: Sequence[float], units: int) -> float:
    """M47's exact two-sided sign-flip p (agent_loops.sign_flip_p, used read-only). Its counts were int64 when M53 ran,
    which can overflow once a row has 63 or more non-zero deltas (2^63 sign patterns; the p is wrong when
    p * 2^m >= 2^63; found in the first assemble, D24 in the milestone notes); such a row gets the same exact count in
    Python integers. M47's function has counted in Python
    integers since (a later fix that moved no committed p) and now returns this float for every m (a test pins it);
    this branch stays as committed because the results file's header (its deviations, recomputed by --check)
    describes it."""
    d = np.asarray(deltas, dtype=float) * units
    ints = np.rint(d).astype(np.int64)
    nonzero = [abs(int(x)) for x in ints if x != 0]
    if len(nonzero) <= SIGN_FLIP_INT64_NONZERO:
        return al.sign_flip_p(deltas, units)
    if not np.allclose(d, ints, atol=1e-6):
        raise ValueError(f"deltas are not multiples of 1/{units}")
    s_obs = abs(int(ints.sum()))
    sums: dict[int, int] = {0: 1}  # the sum of the signed deltas -> how many sign patterns give it
    for a in nonzero:
        step: dict[int, int] = {}
        for k, c in sums.items():
            step[k + a] = step.get(k + a, 0) + c
            step[k - a] = step.get(k - a, 0) + c
        sums = step
    return float(Fraction(sum(c for k, c in sums.items() if abs(k) >= s_obs), 2 ** len(nonzero)))


def wilson(k: int, n: int) -> dict[str, float]:
    return al.wilson(k, n)


def _wilson_bounds(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return centre - half, centre + half


def newcombe_paired(a: int, b: int, c: int, d: int) -> dict[str, float]:
    """Newcombe's (1998, Stat Med 17:2635-2650) paired score interval for p1 - p2, method 10, from the 2x2 table of two
    binary scores per question: a both 1 (his e), b first only (f), c second only (g), d neither (h). Method 10 is
    method 8 (Wilson score intervals for the two marginal proportions, combined with the phi coefficient; no continuity
    correction in the score intervals) with phi's numerator replaced by max(ad - bc - n/2, 0) when ad > bc; phi is 0
    when any marginal is zero. Pinned to the paper's Table III by a test."""
    n = a + b + c + d
    if n == 0:
        return {"delta": None, "lo": None, "hi": None}
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = _wilson_bounds(a + b, n)
    l2, u2 = _wilson_bounds(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    num = max(a * d - b * c - n / 2, 0.0) if a * d > b * c else float(a * d - b * c)
    phi = num / math.sqrt(den) if den > 0 else 0.0
    delta = p1 - p2
    lo = delta - math.sqrt(max((p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2, 0.0))
    hi = delta + math.sqrt(max((p2 - l2) ** 2 - 2 * phi * (p2 - l2) * (u1 - p1) + (u1 - p1) ** 2, 0.0))
    return {"delta": delta, "lo": max(lo, -1.0), "hi": min(hi, 1.0), "method": "Newcombe 1998 method 10", "table": [a, b, c, d]}


def boot_interval(deltas: Sequence[float], idx: np.ndarray) -> tuple[float, float, float]:
    d = np.asarray(deltas, dtype=float)
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def power_example(n: int = 136, flips: int = 4) -> dict[str, Any]:
    """The worked example of why both tests are needed: `flips` questions with a -1 delta and the rest 0."""
    deltas = [-1.0] * flips + [0.0] * (n - flips)
    delta, lo, hi = boot_interval(deltas, resample_indices(n, N_BOOT, BOOT_SEED))
    p = sign_flip_p(deltas, 1)
    word = verdict_word(lo, hi)
    return {"n": n, "deltas": f"{flips} x -1, {n - flips} x 0", "delta": _r(delta), "lo": _r(lo), "hi": _r(hi), "word": word,
            "sign_flip_p": _r(p), "established": established(word, p, delta),
            "reading": ("the percentile bootstrap's interval excludes zero while the exact sign-flip p is above 0.05, so the "
                        "bar's rule reads it 'not established'")}


def established(word: str, p: float, delta: float) -> bool:
    """A difference is established only when the word is directional AND sign_flip_p <= 0.05 with the observed mean
    delta in the word's direction."""
    if word == "above zero":
        return p <= SIGN_FLIP_ALPHA and delta > 0
    if word == "below zero":
        return p <= SIGN_FLIP_ALPHA and delta < 0
    return False


# ---- the GGUF extract (finding 2) -----------------------------------------------------------------------------------
def gguf_extract(store: Path) -> dict[str, Any]:
    """The GGUF fields M53 reads, from the model store's manifests and metadata (outside the repository): each model's
    blob sha256, context length, layer count, which layers keep a full-length KV cache and its shape, and the estimate
    of f16 KV bytes per token over those layers."""
    store = Path(store)
    out: dict[str, Any] = {}
    for model, tag in GGUF_TAGS.items():
        manifest_path = store / "manifests" / "registry.ollama.ai" / "library" / tag
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        layers = {layer["mediaType"].rsplit(".", 1)[-1]: layer for layer in manifest["layers"]}
        blob = layers["model"]["digest"].split(":", 1)[1]
        meta_path = store / "metadata" / f"sha256-{blob}.json"
        meta = json.loads(meta_path.read_text())
        kv = meta["kv"]
        arch = kv["general.architecture"]

        def g(key, kv=kv, arch=arch):
            return kv.get(f"{arch}.{key}")

        n_layers = g("block_count")
        heads_kv = g("attention.head_count_kv")
        heads_kv = heads_kv if isinstance(heads_kv, list) else [heads_kv] * n_layers
        k_len, v_len = g("attention.key_length"), g("attention.value_length")
        if g("attention.recurrent_layers") is not None:
            full = [i for i, rec in enumerate(g("attention.recurrent_layers")) if not rec]
            rule = "recurrent_layers false"
        elif g("attention.sliding_window_pattern") is not None:
            full = [i for i, swa in enumerate(g("attention.sliding_window_pattern")) if not swa]
            rule = "sliding_window_pattern false (global layers)"
        elif isinstance(g("attention.head_count_kv"), list):
            full = [i for i, h in enumerate(heads_kv) if h]
            rule = "head_count_kv > 0"
        else:
            full = list(range(n_layers))
            rule = "every layer"
        if g("attention.sliding_window") and g("attention.sliding_window_pattern") is None and arch.startswith("gpt"):
            rule += " (gpt-oss: alternating sliding-window layers not separated here)"
        kv_heads_full = sorted({heads_kv[i] for i in full})
        per_token = sum(heads_kv[i] * (k_len + v_len) * 2 for i in full)
        entry = {"tag": model, "architecture": arch, "manifest_sha256": hashlib.sha256(raw).hexdigest(),
                 "model_blob_sha256": blob, "model_blob_bytes": layers["model"]["size"],
                 "draft_blob_sha256": layers["draft"]["digest"].split(":", 1)[1] if "draft" in layers else None,
                 "draft_blob_bytes": layers["draft"]["size"] if "draft" in layers else None,
                 "metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                 "ollama_version": meta.get("ollama_version"), "context_length": g("context_length"), "block_count": n_layers,
                 "full_kv_layers": len(full), "full_kv_rule": rule, "kv_heads_on_full_layers": kv_heads_full,
                 "key_length": k_len, "value_length": v_len, "sliding_window": g("attention.sliding_window"),
                 "f16_kv_bytes_per_token_full_layers": per_token,
                 "f16_kv_gib_at_context": _r(per_token * CONTEXT / 2 ** 30, 2)}
        out[model] = entry
    return out


def write_gguf(root: Path, store: Path, out: Path) -> dict[str, Any]:
    started = git_state(root)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started),
            "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
            "what": ("M53 finding 2: the GGUF fields read from the Ollama model store's metadata (outside the repository), "
                     "with each blob's sha256, and the f16 KV-cache estimate per token over the layers that keep a full-length "
                     "cache. Estimates from metadata; the pilot measures memory."),
            "re_derivable_from_a_clone": False,
            "does_not_show": ["measured GPU memory: the pilot's memory probe measures it",
                              "the sliding-window layers' own KV (bounded by the window, not by the context)"],
            "context": CONTEXT, "models": gguf_extract(store)}
    blob = scrub(blob, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob


# ---- the design reads (findings 1 to 9; outcome-free) ----------------------------------------------------------------
def _m47_rates(root: Path) -> dict[str, Any]:
    """Finding 3 from M47's committed trajectories: timing and cache fields only (no reply, no label)."""
    rows = [json.loads(line) for line in al.read_gz(root / M47_TRAJECTORIES).decode("utf-8").splitlines() if line.strip()]
    rows = [r for r in rows if r.get("stage") == "P0"]  # the fixture episodes at e163d3c; M47's later stages do not move this finding
    calls = [(r["model"], c) for r in rows for c in r["calls"] if "prompt_eval_count" in c]
    out: dict[str, Any] = {"source": M47_TRAJECTORIES, "episodes": len(rows), "calls": len(calls), "models": {}}
    cached_pos = 0
    for model in sorted({m for m, _ in calls}):
        mine = [c for m, c in calls if m == model]
        ans = [c for c in mine if c["role"] == "answer"]
        cached = [(c.get("cache_fields") or {}).get("prompt_eval_cached_count") or 0 for c in mine]
        cached_pos += sum(1 for x in cached if x > 0)
        prefill = [c["prompt_eval_count"] / (c["durations_ns"]["prompt_eval_duration"] / 1e9) for c in ans
                   if not (c.get("cache_fields") or {}).get("prompt_eval_cached_count") and (c["durations_ns"].get("prompt_eval_duration") or 0) > 0]
        decode = [c["eval_count"] / (c["durations_ns"]["eval_duration"] / 1e9) for c in ans
                  if c.get("eval_count") and (c["durations_ns"].get("eval_duration") or 0) > 0]
        cpt = [c["prompt_chars"] / c["prompt_eval_count"] for c in mine if c.get("prompt_eval_count")]
        cpt_ans = [c["prompt_chars"] / c["prompt_eval_count"] for c in ans if c.get("prompt_eval_count")]
        top = sorted(((c.get("cache_fields") or {}).get("prompt_eval_cached_count") or 0, c["prompt_eval_count"] or 0,
                      (c["durations_ns"].get("prompt_eval_duration") or 0) / 1e9) for c in mine)[-3:][::-1]
        out["models"][model] = {
            "calls": len(mine), "answer_calls": len(ans), "max_prompt_tokens": max(c["prompt_eval_count"] or 0 for c in mine),
            "median_prefill_tokens_per_s_uncached_answers": _r(_median(prefill), 1), "n_prefill": len(prefill),
            "median_decode_tokens_per_s_answers": _r(_median(decode), 1), "n_decode": len(decode),
            "median_chars_per_token_all_calls": _r(_median(cpt), 3), "median_chars_per_token_answers": _r(_median(cpt_ans), 3),
            "calls_with_cached_tokens": sum(1 for x in cached if x > 0), "max_cached_tokens": max(cached),
            "largest_restores": [{"cached": a, "prompt_tokens": b, "prompt_eval_seconds": _r(s, 3)} for a, b, s in top],
            "gpus": sorted({r["gpu"] for r in rows if r["model"] == model and r.get("gpu")}),
        }
    out["calls_with_cached_tokens"] = cached_pos
    return out


def _headroom(root: Path, gold: Sequence[GoldQuestion]) -> dict[str, Any]:
    """Finding 6 from the committed jury_v3 gpt-oss:120b verdicts on qwen3.5:27b reasoning-off single-shot answers
    (jury_v3's pre-staleness contexts, not this milestone's `rag` cell)."""
    judge = json.loads((root / al.JURY_V3_JUDGE).read_text())
    rel = al.JURY_V3_SETS["qwen3.5:27b reasoning off"]
    aset = next(s for s in judge["answer_sets"] if s["file"] == rel)
    rows = {r["id"]: r for r in aset["rows"]}

    def correct(qid):
        r = rows[qid]
        return not r.get("failed") and (r.get("correctness") or {}).get("label") == "correct"

    sf = [q for q in gold if q.category == SIMPLE]
    ms = [q for q in gold if q.category in al.MULTI_STEP]
    agg = [q for q in gold if q.category == "aggregation"]
    return {"judge_file": al.JURY_V3_JUDGE, "answers": rel,
            "simple_factual_judge_correct": sum(correct(q.id) for q in sf), "simple_factual_n": len(sf),
            "simple_factual_exact_match": sum(1 for q in sf if rows[q.id].get("exact_match_label") == "correct"),
            "multi_step_judge_correct": sum(correct(q.id) for q in ms), "multi_step_n": len(ms),
            "aggregation_gold_files_max": max(len(q.relevant_paths) for q in agg), "rag_shows": al.TOP_N,
            "note": "jury_v3's pre-staleness contexts (M47 finding 4), not the `rag` cell, which applies staleness Tier 1"}


def design_findings(root: Path, data_dir: Path) -> dict[str, Any]:
    gold = fixture_gold(root)
    files = root / "bench" / "corpus" / "files"
    paths = sorted(p.relative_to(files).as_posix() for p in files.rglob("*") if p.is_file())
    sizes = {p: (files / p).stat().st_size for p in paths}
    block = m47_fixture_chunks(root)
    chunker = corpus_block(files)
    longest = longest_question(gold)
    full_chars = len(prompt_for(longest.question, block))
    per_file = Counter(c.path for c in block)
    rates = _m47_rates(root)
    q_cpt = rates["models"]["qwen3.5:27b"]["median_chars_per_token_all_calls"]
    gguf_path = root / GGUF_FILE
    gguf = json.loads(gguf_path.read_text())["models"] if gguf_path.exists() else None
    f: dict[str, Any] = {}
    b8_illustrative = budget("8k", q_cpt)
    f["1_corpus"] = {
        "source": "bench/corpus/files, load_chunks, build_prompt, bench/gold/questions.jsonl, " + M47_CHUNKS, "re_derivable": True,
        "files": len(paths), "bytes": sum(sizes.values()), "largest_file_bytes": max(sizes.values()),
        "chunks": len(block), "multi_chunk_files": sorted(p for p, n in per_file.items() if n > 1),
        "m47_table_equals_load_chunks": [(c.chunk_id, c.text) for c in block] == [(c.chunk_id, c.text) for c in chunker],
        "longest_question_id": longest.id, "longest_question_chars": len(longest.question),
        "full_prompt_chars_longest_question": full_chars,
        "qwen_chars_per_token_m47": q_cpt, "full_prompt_tokens_estimate": int(round(full_chars / q_cpt)),
        "illustrative_8k": {"r": q_cpt, "budget_chars": b8_illustrative, "block_fraction": _r(full_chars / b8_illustrative, 3),
                            "note": "at M47's median characters per token; the pilot measures r per length and F2 fixes B_L"},
    }
    if gguf:
        f["2_context_limits"] = {"source": GGUF_FILE + " (a committed extract of the model store's metadata)", "re_derivable": False,
                                 "label": "not re-derivable from a clone: the extract re-derives only with the model store",
                                 "models": {m: {k: e[k] for k in ("model_blob_sha256", "context_length", "block_count", "full_kv_layers",
                                                                  "kv_heads_on_full_layers", "key_length", "f16_kv_bytes_per_token_full_layers",
                                                                  "f16_kv_gib_at_context", "model_blob_bytes")} for m, e in gguf.items()}}
    q = rates["models"]["qwen3.5:27b"]
    no_reuse_tokens = len(gold) * len(POSITIONS) * sum(LENGTHS.values())
    f["3_prefill_decode_reuse"] = {
        **rates, "re_derivable": True,
        "no_reuse_prompt_tokens_one_model": no_reuse_tokens,
        "no_reuse_hours_at_qwen_short_prompt_rate": _r(no_reuse_tokens / q["median_prefill_tokens_per_s_uncached_answers"] / 3600, 1),
        "prompt_eval_count_includes_cached": True,
        "note": "rates from prompts of at most the max_prompt_tokens shown; 32k to 128k rates are extrapolations the pilot replaces",
    }
    f["4_server_behaviour"] = {
        "source": "M47's kept server logs (outside the repository)", "re_derivable": False,
        "label": "the pilot re-records every line it relies on into " + PILOT_FILE,
        "lines_relied_on": ["prompt cache is enabled, size limit: 8192 MiB", "idle slots will be saved to prompt cache upon starting a new task",
                            "created context checkpoint", "common_fit_a: fitting params to device memory", "offloaded N/N layers to GPU",
                            "--spec-type draft-mtp --spec-draft-n-max 3"],
    }
    pilot = json.loads((root / M47_PILOT).read_text())
    gm = pilot["models"]["gemma4:26b"]
    f["5_gemma_reasoning_off"] = {"source": M47_PILOT, "re_derivable": True, "answer_empty_or_uncited": gm["answer_empty_or_uncited"],
                                  "thinking_nonempty_calls": gm["thinking_nonempty_calls"], "calls": gm["calls"]}
    f["6_headroom"] = {**_headroom(root, gold), "re_derivable": True}
    f["7_distractor_pool"] = design_pools(root, data_dir, gold, block)
    f["8_m47_pieces"] = {"m47_sha_merged": M47_SHA, "re_derivable": True,
                         "present": {p: (root / p).exists() for p in ("app/eval/agent_loops.py", "app/eval/agent_loops_run.py", al.SEARCH_CACHE,
                                                                      M47_CHUNKS, al.ANSWERS_DIR + "/sanity_verbatim.jsonl")}}
    f["9_twin_rows_disclosure"] = {
        "source": M47_TRAJECTORIES, "re_derivable": True,
        "twin_rows": "qwen3.5:27b single-shot trial-0 rows for all 136 fixture questions (temperature 0, seed 0, reasoning off, the top 8 "
                     "of the same search cache, n = 8): the twin of the `rag` cell, differing only in the server context and the answer cap",
        "read": "timing and cache statistics only, by the design, review and finalization sessions; one row's citation checks printed "
                "(q001); M47's NOTES (failure-kind and export counts, judge gate figures); this command reads timing and cache fields only",
        "labels_computed": "none: no exact-match or judge label of the twin rows was computed before the bar's hash was recorded or by this command",
    }
    return f


def design_pools(root: Path, data_dir: Path, gold: Sequence[GoldQuestion], block: Sequence[Chunk]) -> dict[str, Any]:
    """Finding 7: the eligible pools (fixture filter for SciFact and FiQA; the dev corpus's own filter for the pilot's
    SciFact pool), drops per rule, sorted docids, and the short golds' document counts."""
    files_paths = sorted({c.path for c in block})
    filt = LexicalFilter(files_paths, gold)
    out: dict[str, Any] = {"source": "the pinned BEIR zips' corpus.jsonl (" + ", ".join(f"{s} {al_sha(s)}" for s in ("scifact", "fiqa")) + ")",
                           "re_derivable": "with the pinned zips (BEIR_DATA_DIR)", "rules": {
                               "render": {"scifact": "# {title}\\n\\n{text}\\n", "fiqa": "{text}\\n"},
                               "chars": [POOL_MIN_CHARS, POOL_MAX_CHARS], "one_chunk": "file_chunks(library/<source>-<docid>.md) is one chunk covering the file",
                               "filter_words": list(FILTER_WORDS), "run_re": RUN_RE.pattern, "gold_rule": ">= 4 characters with a digit, _ or /",
                               "fixture_paths": len(files_paths), "filterable_gold_values": len(filt.golds)}}
    sci = eligible_pool(data_dir, "scifact", filt, keep_text=True)
    values = short_golds(gold)
    out["scifact"] = {k: v for k, v in sci.items() if k not in ("docs", "chunks", "length_eligible_texts")}
    out["scifact"]["short_gold_documents_length_eligible_prefilter"] = short_gold_counts(sci["length_eligible_texts"], values)
    out["scifact"]["short_gold_documents_eligible"] = short_gold_counts((c.text for c in sci["chunks"].values()), values)
    fiqa = eligible_pool(data_dir, "fiqa", filt)
    out["fiqa"] = {k: v for k, v in fiqa.items() if k not in ("docs",)}
    from app.eval.agent_loops_run import corpus_gold

    import tempfile

    dev_gold = corpus_gold(DEV_CORPUS, root)
    with tempfile.TemporaryDirectory() as tmp:
        dev_paths = dev_corpus_paths(Path(tmp))
    dev_filt = LexicalFilter(dev_paths, dev_gold)
    dev = eligible_pool(data_dir, "scifact", dev_filt)
    out["dev_scifact"] = {k: v for k, v in dev.items() if k not in ("docs", "sorted_docids")}
    out["dev_scifact"]["corpus"] = DEV_CORPUS
    out["dev_scifact"]["sorted_docids"] = dev["sorted_docids"]
    for k in ("scifact", "fiqa", "dev_scifact"):
        out[k]["sorted_docids_sha256"] = sha256_text(json.dumps(out[k]["sorted_docids"]))
    out["short_golds"] = values
    return out


def al_sha(source: str) -> str:
    from app.eval.beir import DATASETS

    return DATASETS[source]["sha256"][:12]


def dev_files_root(corpora_dir: Path, corpus: str = DEV_CORPUS) -> Path:
    """The dev corpus's files directory under `corpora_dir`, written by app.rl.corpora (a pure function of its seed)
    when it is not there yet."""
    from app.eval.agent_loops_run import corpus_paths
    from app.rl.corpora import write_variants

    files_root, _ = corpus_paths(corpus, Path(corpora_dir))
    if not files_root.exists():
        write_variants([int(corpus[1:])], Path(corpora_dir))
    return files_root


def dev_corpus_paths(corpora_dir: Path, corpus: str = DEV_CORPUS) -> list[str]:
    files_root = dev_files_root(corpora_dir, corpus)
    return sorted(p.relative_to(files_root).as_posix() for p in files_root.rglob("*") if p.is_file())


def write_design(root: Path, data_dir: Path, out: Path) -> dict[str, Any]:
    started = git_state(root)
    gold = fixture_gold(root)
    blob: dict[str, Any] = {
        "git_sha": git_sha(root), **run_provenance(root=root, started=started),
        "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
        "what": ("M53's outcome-free design reads, committed with the pre-registration (F1) before any M53 model call: the "
                 "findings the bar was designed on, recomputed from named sources on a CPU; the distractor pools and their "
                 "sorted docids; the re-issue draws; the power example; the declared verdict list"),
        "prereg": PREREG, "bar_sha256": BAR_SHA256,
        "not_blind": "every finding below was read during design and review, before the bar's hash was recorded (finding 9)",
        "does_not_show": ["any M53 outcome: no M53 model call existed when this file was written",
                          "the layouts: they depend on B_L, fixed at F2 from the dev pilot (bench/results/long_context_layouts.json)",
                          "rates at 32k to 128k tokens: finding 3's rates come from prompts of at most about 6k tokens"],
        "findings": design_findings(root, data_dir),
        "reissue_draws": {cell: reissue_draw(cell, gold) for cell in PADDED_CELLS},
        "power_example": power_example(),
        "verdicts": [{k: v[k] for k in ("id", "config", "reference", "model", "population", "role", "units", "metric")} for v in VERDICTS],
        "n_declared": N_DECLARED, "flush": {"prompt": FLUSH_PROMPT, "sha256": FLUSH_SHA256, "options": FLUSH_OPTIONS},
    }
    blob = scrub(blob, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob


# ---- the freeze ------------------------------------------------------------------------------------------------------
def _git(root: Path, *args: str):
    import subprocess

    return subprocess.run(["git", "-c", "pack.threads=1", *args], cwd=root, capture_output=True)


def freeze_problems(root: Path, need: str, *, clean: bool = True) -> list[str]:
    """Why this checkout may not run a stage that needs freeze `need` (the brief's declared M53-local check; M47's files
    are used read-only). "F1" (the pilot): F1 is recorded in long_context.freeze.json, is an ancestor of HEAD, and its
    prereg is a byte prefix of HEAD's. "F2" (fixture generation, the preflight, the judge): also F2 recorded and an
    ancestor, HEAD's prereg byte-identical to F2's, and F1's a byte prefix of F2's. `clean`: the tree must be clean."""
    root = Path(root)
    path = root / FREEZE_FILE
    if not path.exists():
        return [f"{FREEZE_FILE} is missing"]
    recorded = json.loads(path.read_text())
    out: list[str] = []
    if clean and _git(root, "status", "--porcelain").stdout.strip():
        out.append("the working tree is not clean")
    head_text = (root / PREREG).read_bytes() if (root / PREREG).exists() else b""
    at: dict[str, bytes] = {}
    for name in ("F1", "F2")[: 2 if need == "F2" else 1]:
        sha = recorded.get(name)
        if not sha:
            out.append(f"{name} is not recorded in {FREEZE_FILE}")
            continue
        if _git(root, "merge-base", "--is-ancestor", sha, "HEAD").returncode != 0:
            out.append(f"{name} {sha[:12]} is not an ancestor of HEAD")
        shown = _git(root, "show", f"{sha}:{PREREG}")
        if shown.returncode != 0:
            out.append(f"{PREREG} is not in {name}")
        else:
            at[name] = shown.stdout
    if "F1" in at and not head_text.startswith(at["F1"]):
        out.append(f"F1's {PREREG} is not a byte prefix of HEAD's")
    if "F2" in at:
        if head_text != at["F2"]:
            out.append(f"HEAD's {PREREG} is not F2's")
        if "F1" in at and not at["F2"].startswith(at["F1"]):
            out.append(f"F1's {PREREG} is not a byte prefix of F2's")
    return out


# ---- the pilot summary (dev corpus only; decides F2's values) --------------------------------------------------------
N_UBATCH_RE = re.compile(r"n_ubatch\s*=\s*(\d+)")
LANES = {"rtx8000": "-p gpu --constraint=rtx8000", "a40": "-p ampere --constraint=a40", "dgxh": "-p dgxh --constraint=vram80g",
         "h200": "-p dgxh --constraint=h200"}
GPU_LANE = {"Quadro RTX 8000": "rtx8000", "NVIDIA A40": "a40", "NVIDIA H100 80GB HBM3": "dgxh", "NVIDIA H200": "h200"}


def _pilot_rows(work: Path, model: str) -> dict[str, list[dict]]:
    d = Path(work) / "calls" / DEV_CORPUS / model.replace(":", "-")
    out = {}
    for p in sorted(d.glob("*.jsonl")) if d.exists() else []:
        out[p.stem] = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    return out


def _answers(rows: Sequence[dict], *, reissue: bool | None = None) -> list[dict]:
    """The last attempt of every answer (slot, reissue) of a cell's rows."""
    last: dict[tuple, dict] = {}
    for r in rows:
        if r.get("kind") == "answer" and (reissue is None or bool(r.get("reissue")) == reissue):
            last[(r["id"], r.get("slot", 0), bool(r.get("reissue")))] = r
    return list(last.values())


def usable(r: dict) -> bool:
    """A row whose call completed with no failure and no trigger (an input cut, a configuration mismatch, a timeout)."""
    return bool(r.get("calls")) and not r.get("failure") and not r.get("trigger") and r["calls"][-1].get("prompt_eval_count") is not None


def _call(r: dict) -> dict | None:
    return r["calls"][-1] if r.get("calls") else None


def _secs(c: dict, key: str) -> float | None:
    v = (c.get("durations_ns") or {}).get(key)
    return None if v is None else v / 1e9


def _after_flush(rows: Sequence[dict]) -> list[dict]:
    """Every answer row whose previous row in the file is a flush (in file order)."""
    out = []
    for prev, r in zip(rows, rows[1:]):
        if prev.get("kind") == "flush" and r.get("kind") == "answer" and r.get("calls") and usable(r):
            out.append(r)
    return out


def question_line_chars(question: str) -> int:
    return len(f"Question: {question}\nAnswer:")


def pilot_model_summary(work: Path, model: str, chunks: Sequence[dict], log_text: str, gold_by_id: dict[str, GoldQuestion]) -> dict[str, Any]:
    from app.agent.generate import cited_answer

    cells = _pilot_rows(work, model)
    n_ubatch = [int(x) for x in N_UBATCH_RE.findall(log_text)]
    ub = n_ubatch[-1] if n_ubatch else None
    out: dict[str, Any] = {"cells_present": sorted(cells), "n_ubatch": ub}
    # A: format rates
    fmt = {}
    for cell in ("rag", "full"):
        ans = [r for r in _answers(cells.get(cell, []), reissue=False)]
        empty = uncited = abst = 0
        for r in ans:
            raw = r["answer"]["raw"]
            shown = hits_of([Chunk(chunk_id=chunks[i]["id"], path=chunks[i]["path"], text=chunks[i]["text"], start_byte=chunks[i]["start"],
                                   end_byte=chunks[i]["end"]) for i in r["answer"]["shown"]])
            if not raw.strip():
                empty += 1
                continue
            info = cited_answer(raw, shown)
            uncited += int(info["uncited"])
            abst += int(info["abstained"])
        fmt[cell] = {"n": len(ans), "empty": empty, "uncited": uncited, "abstained": abst,
                     "empty_or_uncited_rate": _r((empty + uncited) / len(ans)) if ans else None}
    both = [fmt[c] for c in fmt if fmt[c]["n"]]
    out["format"] = {**fmt, "empty_or_uncited_rate_all": _r(sum(f["empty"] + f["uncited"] for f in both) / sum(f["n"] for f in both)) if both else None}
    # B: tokens, cold gate, reuse, timings, determinism
    by_L: dict[str, Any] = {}
    cold_gate_fail = []
    for cell, rows in cells.items():
        for r in _after_flush(rows):
            c = _call(r)
            if c and not is_cold_call(c):
                cold_gate_fail.append({"cell": cell, "id": r["id"], "reissue": bool(r.get("reissue")), "cached": cached(c)})
    for L in LENGTHS:
        calls, cold_s, warm_s, decode_s, reuse_ok, det, cold_total, warm_total = [], [], [], [], [], [], [], []
        for p in POSITIONS:
            rows = cells.get(f"pad-{L}-{p}", [])
            first = [r for r in _answers(rows, reissue=False) if usable(r)]
            re_ = [r for r in _answers(rows, reissue=True) if usable(r)]
            for r in first + re_:
                c = _call(r)
                calls.append({"chars": c["prompt_chars"], "tokens": c.get("prompt_eval_count")})
                if c.get("eval_count") and _secs(c, "eval_duration"):
                    decode_s.append(_secs(c, "eval_duration"))
                if is_cold_call(c):
                    cold_s.append(_secs(c, "prompt_eval_duration"))
                    cold_total.append(_secs(c, "total_duration"))
                else:
                    warm_s.append(_secs(c, "prompt_eval_duration"))
                    warm_total.append(_secs(c, "total_duration"))
            for r in sorted(first, key=lambda r: r.get("slot", 0))[1:]:
                c = _call(r)
                if c.get("prompt_eval_count") is None:
                    continue
                uncached = c["prompt_eval_count"] - (cached(c) or 0)
                cpt = c["prompt_chars"] / c["prompt_eval_count"]
                q = gold_by_id[r["id"]].question
                allow = (ub or 0) + question_line_chars(q) / cpt + REUSE_SLACK_TOKENS
                reuse_ok.append({"cell": f"pad-{L}-{p}", "id": r["id"], "uncached": uncached, "allowed": _r(allow, 1), "ok": ub is not None and uncached <= allow})
            for r in re_:
                orig = next((x for x in first if x["id"] == r["id"]), None)
                if orig:
                    det.append(orig["answer"]["raw"] == r["answer"]["raw"])
        ratios = [x["chars"] / x["tokens"] for x in calls if x["tokens"]]
        by_L[L] = {"calls": len(calls), "chars_per_token_median": _r(_median(ratios), 4), "chars_per_token": [_r(x, 4) for x in ratios],
                   "tokens_per_char_max": _r(max((x["tokens"] / x["chars"] for x in calls if x["tokens"]), default=None) or 0, 6) if calls else None,
                   "max_prompt_tokens": max((x["tokens"] or 0 for x in calls), default=None),
                   "cold_prefill_s": {"median": _r(_median([x for x in cold_s if x is not None]), 2),
                                      "max": _r(max([x for x in cold_s if x is not None], default=None), 2), "n": len(cold_s)},
                   "warm_prefill_s": {"median": _r(_median([x for x in warm_s if x is not None]), 2), "n": len(warm_s)},
                   "cold_total_s_mean": _r(statistics.fmean([x for x in cold_total if x is not None]), 2) if cold_total else None,
                   "warm_total_s_mean": _r(statistics.fmean([x for x in warm_total if x is not None]), 2) if warm_total else None,
                   "decode_s_median": _r(_median(decode_s), 2), "reuse": reuse_ok,
                   "reuse_works": bool(reuse_ok) and all(x["ok"] for x in reuse_ok),
                   "determinism_identical": sum(det), "determinism_n": len(det)}
    out["by_length"] = by_L
    out["cold_gate"] = {"post_flush_calls": sum(len(_after_flush(rows)) for rows in cells.values()), "not_cold": cold_gate_fail,
                        "passes": not cold_gate_fail}
    # rates for rag, rag-L, full, full-cold from pilot A
    ra = [_call(r) for r in _answers(cells.get("rag", []), reissue=False) if r.get("calls")]
    fa = [r for r in _answers(cells.get("full", []), reissue=False) if r.get("calls")]
    fa_cold = [_call(r) for r in _after_flush(cells.get("full", []))]
    fa_warm = [_call(r) for r in fa if not is_cold_call(_call(r))]
    out["pilot_a_seconds"] = {"rag_mean": _r(statistics.fmean([_secs(c, "total_duration") for c in ra]), 3) if ra else None,
                              "full_cold_mean": _r(statistics.fmean([_secs(c, "total_duration") for c in fa_cold]), 3) if fa_cold else None,
                              "full_warm_mean": _r(statistics.fmean([_secs(c, "total_duration") for c in fa_warm]), 3) if fa_warm else None,
                              "flush_mean": None}
    fl = [r["calls"][0] for rows in cells.values() for r in rows if r.get("kind") == "flush" and r.get("calls") and r["calls"][0].get("durations_ns")]
    out["pilot_a_seconds"]["flush_mean"] = _r(statistics.fmean([_secs(c, "total_duration") or 0 for c in fl]), 3) if fl else None
    return out


def is_cold_call(c: dict) -> bool:
    v = cached(c)
    return v is not None and v <= COLD_MAX_CACHED


def cached(c: dict) -> int | None:
    v = (c.get("cache_fields") or {}).get("prompt_eval_cached_count")
    return None if v is None else int(v)


def projection_hours(s: dict, cells: Sequence[str], n_q: int = 136) -> dict[str, float]:
    """GPU-hours per cell on the lane where the pilot ran: padded cells cold x 4 + mean warm x 135 (cold x 136 where reuse
    fails), with 4 flushes; rag and rag-L from pilot A's rag mean; full from its cold and warm means; full-cold 136 cold
    calls and 136 flushes."""
    a = s["pilot_a_seconds"]
    fl = a.get("flush_mean") or 0.0
    out = {}
    for cell in cells:
        if cell in ("rag",) or cell.startswith("rag-"):
            sec = n_q * (a["rag_mean"] or 0) + fl
        elif cell == "full":
            sec = (a["full_cold_mean"] or 0) + (n_q - 1) * (a["full_warm_mean"] or a["full_cold_mean"] or 0) + fl
        elif cell == "full-cold":
            sec = n_q * ((a["full_cold_mean"] or 0) + fl)
        else:
            L = cell.split("-")[1]
            b = s["by_length"][L]
            cold = b["cold_total_s_mean"] or 0
            warm = b["warm_total_s_mean"] if b["reuse_works"] and b["warm_total_s_mean"] else cold
            sec = 4 * cold + (n_q - 1) * warm + 4 * fl
        out[cell] = sec / 3600.0
    return out


# ---- the layouts file (F2; recomputable on a CPU without BEIR text) ---------------------------------------------------
def unit_meta(c: Chunk, block_ids: set[str]) -> dict[str, Any]:
    """A layout entry: a fixture chunk by its id; a distractor as {source, docid, path, bytes, chars, text_chars, sha256}
    (never its text). text_chars is the stripped length sources_block shows, so prompt lengths recompute without text."""
    if c.chunk_id in block_ids:
        return {"fixture": c.chunk_id}
    source, docid = c.path[len("library/"):-len(".md")].split("-", 1)
    text = (c.metadata or {}).get("raw", c.text)  # the file as written (the chunk covers it whole)
    return {"source": source, "docid": docid, "path": c.path, "bytes": c.end_byte, "chars": len(text), "text_chars": len(c.text.strip()),
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}


PROMPT_HEAD_CHARS = len(build_prompt("", [], n=0)) - len("\n\nQuestion: \nAnswer:") - len("\n\n")


def prompt_length(question: str, metas: Sequence[dict], block_lengths: dict[str, tuple[str, int]]) -> int:
    """len(build_prompt(question, units, n=len(units))) from the units' tags and stripped text lengths alone.
    block_lengths: fixture chunk id -> (tag, stripped text length)."""
    total = 0
    for i, m in enumerate(metas, start=1):
        if "fixture" in m:
            tag, n = block_lengths[m["fixture"]]
        else:
            tag, n = f"[{m['path']}:0-{m['bytes']}]", min(m["text_chars"], 1200) + (4 if m["text_chars"] > 1200 else 0)
        total += len(f"Source {i} {tag}\n") + n
    total += 2 * max(len(metas) - 1, 0)
    return PROMPT_HEAD_CHARS + len("\n\n") + total + len(f"\n\nQuestion: {question}\nAnswer:")


def fit_budgets(r_by_L: dict[str, float], t_by_model: dict[str, dict[str, float]]) -> dict[str, Any]:
    """B_L = floor(0.98 x L x r_Q,L), then the F2 fit check for every piloted model M and L: ceil(B_L x t_M,L) + 1,024 < C;
    a failing L is re-sized (B_L <- floor(0.9 x B_L)) until it holds for every model. One B_L serves every model."""
    out: dict[str, Any] = {}
    for L in LENGTHS:
        b = budget(L, r_by_L[L])
        steps = [b]
        while any(t.get(L) and math.ceil(b * t[L]) + ANSWER_EXTRA_OPTIONS["num_predict"] >= CONTEXT for t in t_by_model.values()):
            b = resized(b)
            steps.append(b)
        out[L] = {"r": r_by_L[L], "initial": steps[0], "budget": b, "resizes": len(steps) - 1,
                  "fit": {m: {"t": t.get(L), "tokens": math.ceil(b * t[L]) + ANSWER_EXTRA_OPTIONS["num_predict"] if t.get(L) else None}
                          for m, t in t_by_model.items()}}
    return out


def lane_decision(key: str, lane: str, eligible: bool, hours: dict[str, float]) -> dict[str, Any]:
    """The drop ladder and the terminal rule for one model on its chosen lane (the lane choice itself needs every lane's
    pilot, so F2 records it). hours: the projection per planned cell."""
    budget_h = BUDGET_GPU_HOURS[key]
    cells = [c for c in (X_CELLS if key == "X" else CELLS) if c in hours]
    drops: list[str] = []
    total = sum(hours[c] for c in cells)
    for step in DROP_LADDER:
        if total <= budget_h:
            break
        for c in step:
            if c in cells:
                cells.remove(c)
                drops.append(c)
        total = sum(hours[c] for c in cells)
    terminal = None
    if total > budget_h:
        if key == "Q":
            terminal = f"over budget by {total - budget_h:.1f} GPU-hours (F2 projection)"
        elif key == "G":
            keep = [c for c in cells if c in ("rag", "full", "full-cold") or c.startswith("pad-128k")]
            drops += [c for c in cells if c not in keep]
            cells = keep
            total = sum(hours[c] for c in cells)
            terminal = "G kept rag, full, full-cold and the 128k cells"
            if total > budget_h:
                drops += cells
                cells, terminal = [], "not run: budget (F2 projection)"
    return {"lane": lane, "eligible": eligible, "budget_hours": budget_h, "cells": cells, "drops": drops,
            "projected_hours": _r(total, 2), "terminal_rule": terminal}


def pilot_summary(root: Path, works: Sequence[Path] | Path, server_logs: Path | None = None) -> dict[str, Any]:
    """The pilot file's values (dev corpus only), per (model, lane): the format rates (A), tokens, cold gate, reuse,
    timings and determinism per length (B), the memory probe (C) and the server-log lines relied on. A lane is the
    name of its pilot directory (pilot-work/<lane>, the LANE the job was submitted with); its GPU is recorded."""
    from app.eval.agent_loops_run import corpus_gold

    gold_by_id = {q.id: q for q in corpus_gold(DEV_CORPUS, root)}
    out: dict[str, Any] = {}
    for work in [works] if isinstance(works, (str, Path)) else works:
        pw = Path(work) / "pilot"
        lane = Path(work).name
        chunks = json.loads((pw / "chunks.json").read_text())["chunks"]
        segs = [json.loads(p.read_text()) for p in sorted((pw / "segments").glob("*.json"))]
        logs_dir = Path(server_logs) if server_logs else Path(work) / "logs"
        for model in sorted({s["model"] for s in segs}):
            mine = [s for s in segs if s["model"] == model]
            texts = []
            for s in mine:
                lp = logs_dir / f"ollama-{s.get('jobtag') or s.get('job')}.log"
                texts.append(lp.read_text(errors="replace") if lp.exists() else "")
            log = "\n".join(texts)
            summ = pilot_model_summary(pw, model, chunks, log, gold_by_id)
            lines = [scrub(x, root=root) for x in log.splitlines()]  # scrubbed before any tail is cut, so the sidecar's lines give the same tails
            summ["log_lines"] = {"cache_ram": [x[-160:] for x in lines if CACHE_RAM_LINE in x][:4],
                                 "checkpoints": sum(1 for x in lines if "created context checkpoint" in x),
                                 "checkpoint_examples": [x[-160:] for x in lines if "created context checkpoint" in x][:4],
                                 "fit": [x[-200:] for x in lines if "fitting params to device memory" in x][:6],
                                 "offloaded": sorted({m.group(0) for x in lines for m in [OFFLOAD_RE.search(x)] if m}),
                                 "draft": [x[-200:] for x in lines if "draft" in x.lower() and ("spec" in x.lower() or "accept" in x.lower())][:8],
                                 "server_logs": [f"ollama-{s.get('jobtag') or s.get('job')}.log" for s in mine]}
            peaks = []
            for s in mine:
                sp = logs_dir / f"smi-{s.get('jobtag') or s.get('job')}.csv"
                if sp.exists():
                    vals = [int(r.split(",")[-1]) for r in sp.read_text().splitlines() if r.strip() and r.split(",")[-1].strip().isdigit()]
                    peaks.append(max(vals) if vals else None)
            summ["nvidia_smi_peak_mib"] = max((x for x in peaks if x is not None), default=None)
            summ["segments"] = [{k: s.get(k) for k in ("job", "commit", "stopped", "cell_stops", "unload_before_cold", "budgets", "layouts",
                                                        "server_gates_at_start", "server_gates_at_end", "cache_ram_env", "threads", "context_length_env")}
                                | {"gpu": (s.get("device") or {}).get("device_name"), "memory_probe": s.get("memory_probe")} for s in mine]
            out[f"{model}|{lane}"] = {"model": model, "lane": lane, **summ}
    return out


def offload_at_c(entry: dict) -> bool | str:
    """D14: the memory probe's C entry's own offload lines; else the job's initial load at C; else "incomplete"."""
    seg = entry["segments"][-1] if entry["segments"] else {}
    at_c = next((x for x in seg.get("memory_probe") or [] if x["num_ctx"] == CONTEXT), None)
    pairs = (at_c or {}).get("gates", {}).get("offloaded") or (seg.get("server_gates_at_start") or {}).get("offloaded") or []
    return "incomplete" if not pairs else all(a == b for a, b in pairs)


def planned_cells(key: str) -> tuple[str, ...]:
    """The cells a model's generation tasks run (long_context_run.TASKS), in the declared cell order: Q all 20, G the 18
    without the Q-only T rows (seedB, FiQA), X its 14."""
    from app.eval.long_context_run import TASKS

    mine = {c for (k, _), cells in TASKS.items() if k == key for c in cells}
    return tuple(c for c in (X_CELLS if key == "X" else CELLS) if c in mine)


def lane_entry(entry: dict, fit: dict, *, planned: bool = False) -> dict[str, Any]:
    """One (model, lane): eligibility (a full offload at C, the pilot's cold 128k prefill at most 900 s, the fit check),
    "incomplete" when an input is missing (no usable call at some length, a stopped segment or a cell stop, no offload
    line), the projection of every planned cell and whether it fits the model's budget.

    planned=False is F2 as committed: the projection covers every cell of CELLS (X: X_CELLS), so gemma's counts the two
    Q-only T cells it never runs (disclosed in the results header; F2's lane step (a) holds either way). Any lane
    decision made after F2 (a re-pilot after a second timeout) uses planned=True: the model's own planned_cells."""
    m, key = entry["model"], MODEL_KEY[entry["model"]]
    seg = entry["segments"][-1] if entry["segments"] else {}
    missing = [L for L in LENGTHS if not entry["by_length"][L]["calls"]]
    stops = bool(seg.get("stopped") or seg.get("cell_stops"))
    full = offload_at_c(entry)
    cold128 = entry["by_length"]["128k"]["cold_prefill_s"]["max"]
    fits = None if any((fit[L]["fit"].get(m) or {}).get("tokens") is None for L in LENGTHS) else all(fit[L]["fit"][m]["tokens"] < CONTEXT for L in LENGTHS)
    if missing or stops or full == "incomplete" or cold128 is None or fits is None:
        eligible: bool | str = "incomplete"
    else:
        eligible = bool(full and cold128 <= COLD_PREFILL_LIMIT_S and fits)
    hours = projection_hours(entry, planned_cells(key) if planned else (X_CELLS if key == "X" else CELLS))
    total = sum(hours.values())
    return {"model": m, "lane": entry["lane"], "gpu": seg.get("gpu"),
            "eligibility": {"full_offload_at_C": full, "cold_128k_prefill_s_max": cold128, "fit_check": fits, "lengths_missing": missing,
                            "stopped": seg.get("stopped"), "cell_stops": seg.get("cell_stops"), "eligible": eligible},
            "projection_hours": {c: _r(h, 3) for c, h in hours.items()}, "projected_total_hours": _r(total, 2),
            "within_budget": total <= BUDGET_GPU_HOURS[key], "_hours": hours}


def choose_lane(key: str, lanes: dict[str, dict]) -> dict[str, Any]:
    """The brief's lane order for Q and G: (a) rtx8000 if eligible and its projection of every planned cell fits the
    budget; (b) else a40 likewise; (c) else the eligible one of rtx8000 and a40 with the lower projection, with drops;
    (d) else dgxh, with drops. X runs on its h200 lane, with drops. A lane the rule needs without its pilot, or with an
    incomplete eligibility, leaves the choice "incomplete"."""
    def need(lane):
        e = lanes.get(lane)
        if e is None:
            return f"incomplete: the lane rule needs the {lane} pilot"
        return "incomplete: an eligibility input is missing on " + lane if e["eligibility"]["eligible"] == "incomplete" else None

    def decide(e, step):
        d = lane_decision(key, e["lane"], True, e["_hours"])
        return {**d, "rule_step": step}

    if key == "X":
        e = lanes.get("h200")
        if need("h200"):
            return {"status": need("h200")}
        return decide(e, "X: h200") if e["eligibility"]["eligible"] else {"status": "not run: X does not fit its h200 lane"}
    if need("rtx8000"):
        return {"status": need("rtx8000")}
    r = lanes["rtx8000"]
    if r["eligibility"]["eligible"] and r["within_budget"]:
        return decide(r, "a")
    if need("a40"):
        return {"status": need("a40")}
    a = lanes["a40"]
    if a["eligibility"]["eligible"] and a["within_budget"]:
        return decide(a, "b")
    eligible = [e for e in (r, a) if e["eligibility"]["eligible"]]
    if eligible:
        return decide(min(eligible, key=lambda e: e["projected_total_hours"]), "c")
    if need("dgxh"):
        return {"status": need("dgxh")}
    d = lanes["dgxh"]
    return decide(d, "d") if d["eligibility"]["eligible"] else {"status": "not run: no eligible lane"}


def f2_values(entries: dict[str, Any]) -> dict[str, Any]:
    """F2's mechanical values from the pilot summary: r_Q,L pooled over qwen3.5:27b's pilot rows on every lane, t_M,L
    the largest over a model's rows, B_L after the fit check, each (model, lane)'s eligibility and projection, and each
    model's lane by the brief's order, with its drops and the terminal rule."""
    by_model: dict[str, list[dict]] = {}
    for e in entries.values():
        by_model.setdefault(e["model"], []).append(e)
    q = by_model.get(MODELS["Q"])
    if not q:
        return {"status": "incomplete: qwen3.5:27b's pilot is missing"}
    r_by_L = {L: _r(_median([x for e in q for x in e["by_length"][L].get("chars_per_token", [])]), 4) for L in LENGTHS}
    if any(v is None for v in r_by_L.values()):
        return {"status": "incomplete: qwen3.5:27b's pilot B lacks a length", "r": r_by_L}
    t_by = {m: {L: max((e["by_length"][L]["tokens_per_char_max"] for e in es if e["by_length"][L]["tokens_per_char_max"]), default=None)
                for L in LENGTHS} for m, es in by_model.items()}
    fit = fit_budgets(r_by_L, t_by)
    out: dict[str, Any] = {"status": "computed", "r_Q_L": r_by_L, "budgets": fit, "lanes": {}, "models": {}}
    for m, es in by_model.items():
        lanes = {e["lane"]: lane_entry(e, fit) for e in es}
        out["lanes"].update({f"{m}|{k}": {kk: vv for kk, vv in v.items() if kk != "_hours"} for k, v in lanes.items()})
        first = es[0]
        out["models"][m] = {"cold_gate": all(e["cold_gate"]["passes"] for e in es),
                            "cache_ram_line": any(e["log_lines"]["cache_ram"] for e in es),
                            "reuse": {L: all(e["by_length"][L]["reuse_works"] for e in es) for L in LENGTHS},
                            "format_empty_or_uncited": first["format"]["empty_or_uncited_rate_all"],
                            "lane_choice": choose_lane(MODEL_KEY[m], lanes)}
    qf = [e["format"]["empty_or_uncited_rate_all"] for e in q if e["format"]["empty_or_uncited_rate_all"] is not None]
    out["qwen_format_stop"] = bool(qf) and max(qf) > 0.20
    return out


def pilot_ratios_exact(root: Path, model: str = MODELS["Q"]) -> dict[str, dict[str, float | None]]:
    """Per L, from the committed pilot calls sidecar (every lane), with no rounding before the median: the median
    characters per token and the largest tokens per character over the same calls pilot_model_summary reads (the usable
    last attempts of the padded cells' answers and re-issues). F2 (f2_values) took the median of per-call ratios already
    rounded to 4 decimals, then rounded it; this is the exact value any later F2-type computation uses (X's fit check
    against the fixed B_L), and what the results header's disclosure of that rounding quotes."""
    by_cell: dict[tuple[str, str], list[dict]] = {}
    for x in al.read_gz(root / PILOT_CALLS).decode("utf-8").splitlines():
        if x.strip():
            r = json.loads(x)
            if r.get("model") == model:
                by_cell.setdefault((r["_lane"], r.get("cell", "")), []).append(r)
    return _exact_ratios([(cell, rows) for (_, cell), rows in by_cell.items()])


def _exact_ratios(cells: Sequence[tuple[str, list[dict]]]) -> dict[str, dict[str, float | None]]:
    """pilot_ratios_exact's per-L values over (cell, rows) pairs."""
    out: dict[str, dict[str, float | None]] = {}
    for L in LENGTHS:
        ratios, tpc = [], []
        for cell, rows in cells:
            if cell not in {f"pad-{L}-{p}" for p in POSITIONS}:
                continue
            for r in [r for r in _answers(rows, reissue=False) if usable(r)] + [r for r in _answers(rows, reissue=True) if usable(r)]:
                c = _call(r)
                if c.get("prompt_eval_count"):
                    ratios.append(c["prompt_chars"] / c["prompt_eval_count"])
                    tpc.append(c["prompt_eval_count"] / c["prompt_chars"])
        out[L] = {"chars_per_token_median": _median(ratios), "tokens_per_char_max": max(tpc) if tpc else None, "calls": len(ratios)}
    return out


# ---- X after F2 (D20): the brief's "a model piloted after F2" rule ------------------------------------------------
X_PILOT_FILE = "bench/results/long_context_pilot_x.json"
X_PILOT_CALLS = "bench/results/long_context_pilot_x.calls.jsonl.gz"
X_PILOT_INPUTS = "bench/results/long_context_pilot_x.inputs.json.gz"
X_LANE = "h200"
NOT_FIT = "not run: does not fit B_L"
X_BUDGET_DROP = "not run: budget (post-F2 projection)"


def x_ratios_exact(pilot_dir: Path, model: str = MODELS["X"]) -> dict[str, dict[str, float | None]]:
    """pilot_ratios_exact over one pilot directory's rows (X's, which F2 never read)."""
    return _exact_ratios(list(_pilot_rows(pilot_dir, model).items()))


def x_check(entry: dict | None, t_exact: dict[str, dict[str, float | None]], budgets: dict[str, int]) -> dict[str, Any]:
    """D20 (NOTES, declared before X's pilot was read): X, piloted after F2, checked against the fixed B_L and never
    re-sizing it. Per L, the fit ceil(B_L x t_X,L) + 1,024 < C with t the exact largest tokens per character; a failing
    L's cells read "not run: does not fit B_L". Eligibility on h200, X's one lane: a full offload at C and the pilot's
    cold 128k prefill at most 900 s (the fit is per L, not lane-wide). The projection over X's planned cells that fit
    (lane_entry(planned=True)), the drop ladder to X's 8 GPU-hours, then X's terminal rule (as G's): keep rag, full and
    the 128k cells; if those alone exceed the budget, X does not run."""
    m, key = MODELS["X"], "X"
    planned = list(planned_cells(key))
    if entry is None:
        status = f"not run: X's {X_LANE} pilot is incomplete"
        return {"model": m, "lane": X_LANE, "status": status, "cells": [], "not_run": dict.fromkeys(planned, status)}
    fit: dict[str, dict[str, Any]] = {}
    for L in LENGTHS:
        t = t_exact[L]["tokens_per_char_max"]
        tokens = math.ceil(budgets[L] * t) + ANSWER_EXTRA_OPTIONS["num_predict"] if t else None
        fit[L] = {"budget": budgets[L], "t": t, "calls": t_exact[L]["calls"], "tokens": tokens, "fits": None if tokens is None else tokens < CONTEXT}
    not_fit = [L for L in LENGTHS if fit[L]["fits"] is False]
    le = lane_entry(entry, {L: {"fit": {m: {"tokens": fit[L]["tokens"]}}} for L in LENGTHS}, planned=True)
    el = dict(le["eligibility"])
    el.pop("fit_check", None)
    full, cold128 = el["full_offload_at_C"], el["cold_128k_prefill_s_max"]
    if el["lengths_missing"] or el["stopped"] or el["cell_stops"] or full == "incomplete" or cold128 is None or any(f["fits"] is None for f in fit.values()):
        eligible: bool | str = "incomplete"
    else:
        eligible = bool(full is True and cold128 <= COLD_PREFILL_LIMIT_S)
    el["eligible"] = eligible
    hours = {c: h for c, h in le["_hours"].items() if not (c.startswith("pad-") and c.split("-")[1] in not_fit)}
    budget_h = BUDGET_GPU_HOURS[key]
    not_run = {c: NOT_FIT for c in planned if c.startswith("pad-") and c.split("-")[1] in not_fit}
    cells: list[str] = []
    drops: list[str] = []
    terminal = None
    if eligible is True:
        d = lane_decision(key, X_LANE, True, hours)
        cells, drops = list(d["cells"]), list(d["drops"])
        if sum(hours[c] for c in cells) > budget_h:
            keep = [c for c in cells if c in ("rag", "full") or c.startswith("pad-128k")]
            drops += [c for c in cells if c not in keep]
            cells, terminal = keep, "X kept rag, full and the 128k cells"
            if sum(hours[c] for c in cells) > budget_h:
                drops += cells
                cells, terminal = [], X_BUDGET_DROP
        not_run.update(dict.fromkeys(drops, X_BUDGET_DROP))
        status = "run" if cells else X_BUDGET_DROP
    else:
        status = f"not run: X's {X_LANE} pilot is incomplete" if eligible == "incomplete" else f"not run: X is not eligible on its {X_LANE} lane"
        not_run.update({c: status for c in planned if c not in not_run})
    return {"model": m, "lane": X_LANE, "gpu": le["gpu"], "budgets": budgets, "fit": fit, "not_fit": not_fit, "eligibility": el,
            "projection_hours": le["projection_hours"], "budget_hours": budget_h, "cells": cells, "drops": drops,
            "projected_hours": _r(sum(hours[c] for c in cells), 2), "terminal_rule": terminal, "status": status, "not_run": not_run}


def x_values(root: Path, works: Sequence[Path], server_logs: Path | None) -> dict[str, Any]:
    entries = pilot_summary(root, works, server_logs)
    pw = next((Path(w) / "pilot" for w in works if Path(w).name == X_LANE), None)
    entry = entries.get(f"{MODELS['X']}|{X_LANE}")
    t = x_ratios_exact(pw) if pw is not None else {L: {"tokens_per_char_max": None, "calls": 0} for L in LENGTHS}
    return {"models": entries, "x_check": x_check(entry, t, effective_budgets(root))}


def write_x_pilot(root: Path, works: Sequence[Path], out: Path, server_logs: Path | None = None) -> dict[str, Any]:
    started = git_state(root)
    vals = x_values(root, works, server_logs)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started), "timestamp": datetime.now(timezone.utc).isoformat(),
            "command": command_line(),
            "what": ("M53's X pilot (qwen3.5:122b on its h200 lane; dev corpus 201 only, never fixture v1), run after F2: the same "
                     "summary as the F2 pilot file, then X's check against F2's fixed budgets (D20 in the milestone notes): the "
                     "fit per length, eligibility, the projection, drops and X's terminal rule. F2's file and B_L are unchanged"),
            "does_not_show": ["any fixture outcome: the pilot ran on dev corpus 201 only",
                              "rates on the fixture's own layouts: the pilot's padded prompts use the provisional budgets (r0 = 3.6)",
                              "a re-sized B_L: a model piloted after F2 never re-sizes the shared budgets"],
            **vals}
    blob = scrub(blob, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob


def x_pilot_check(root: Path) -> list[str]:
    """The committed X pilot file's models and check recomputed from its sidecars."""
    import tempfile

    blob = json.loads((root / X_PILOT_FILE).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        works, logs = unpack_pilot(root, Path(tmp), calls=X_PILOT_CALLS, inputs=X_PILOT_INPUTS)
        vals = x_values(root, works, logs)
    want = json.loads(json.dumps(scrub(vals, root=root), default=str))
    return [f"{k} differs from a recomputation" for k in ("models", "x_check") if want[k] != blob[k]]


def x_decisions(root: Path) -> list[dict[str, Any]]:
    """The decisions file's not_run entries the committed X check implies, one per reason, in X's cell order."""
    xc = json.loads((root / X_PILOT_FILE).read_text())["x_check"]
    by_reason: dict[str, list[str]] = {}
    for c in planned_cells("X"):
        if c in xc["not_run"]:
            by_reason.setdefault(xc["not_run"][c], []).append(c)
    return [{"kind": "not_run", "model": MODELS["X"], "cells": cells, "reason": reason, "source": X_PILOT_FILE} for reason, cells in by_reason.items()]


def write_pilot(root: Path, works: Sequence[Path], out: Path, server_logs: Path | None = None) -> dict[str, Any]:
    started = git_state(root)
    entries = pilot_summary(root, works, server_logs)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started), "timestamp": datetime.now(timezone.utc).isoformat(),
            "command": command_line(),
            "what": ("M53's pilot (dev corpus 201 only, never fixture v1): format rates, tokens per length, the cold gate, prefix reuse, "
                     "timings, determinism, the memory probe and the server-log lines relied on, per model and lane; then F2's "
                     "mechanical values"),
            "does_not_show": ["any fixture outcome: the pilot ran on dev corpus 201 only",
                              "rates on the fixture's own layouts: the pilot's padded prompts use the provisional budgets (r0 = 3.6)"],
            "models": entries, "f2": f2_values(entries)}
    blob = scrub(blob, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob


def fixture_orders(root: Path, data_dir: Path, k128_budget: int | None = None) -> dict[str, Any]:
    """The fixture's distractor orders: SciFact (seed 53, the primary D), FiQA (seed 53) and, given the 128k budget,
    seedB (seed 5301, over the SciFact pool minus D[0:k_128k])."""
    gold = fixture_gold(root)
    block = m47_fixture_chunks(root)
    filt = LexicalFilter(sorted({c.path for c in block}), gold)
    sci = eligible_pool(data_dir, "scifact", filt, keep_text=True)
    fiqa = eligible_pool(data_dir, "fiqa", filt, keep_text=True)
    order_ids = seeded_order(sci["sorted_docids"], SEEDS["scifact"])
    orders = {"scifact": [sci["chunks"][d] for d in order_ids], "fiqa": [fiqa["chunks"][d] for d in seeded_order(fiqa["sorted_docids"], SEEDS["fiqa"])]}
    q = longest_question(gold).question
    out = {"gold": gold, "block": block, "orders": orders, "question": q,
           "pools": {"scifact": sha256_text(json.dumps(sci["sorted_docids"])), "fiqa": sha256_text(json.dumps(fiqa["sorted_docids"]))}}
    if k128_budget is not None:
        k128 = fit_k(block, orders["scifact"], q, k128_budget)
        orders["seedB"] = [sci["chunks"][d] for d in seedb_order(sci["sorted_docids"], order_ids, k128)]
    return out


def layouts_blob(root: Path, data_dir: Path, budgets: dict[str, int]) -> dict[str, Any]:
    """Per padded cell the ordered source list (fixture chunk ids; distractors by docid, path, bytes, characters and
    sha256, never their text), k_L, j_L, the prompt's characters with the longest question, each question's gold depth
    and the short golds' document counts; plus the seeds and the budgets. Recomputes on a CPU without BEIR text."""
    fx = fixture_orders(root, data_dir, budgets["128k"])
    block, gold, q = fx["block"], fx["gold"], fx["question"]
    ids = {c.chunk_id for c in block}
    lay = build_layouts(block, fx["orders"], budgets, q)
    values = short_golds(gold)
    cells = {}
    for cell, v in lay.items():
        units = v["units"]
        prompt = prompt_for(q, units)
        dist_texts = [c.text for c in units if c.chunk_id not in ids]
        depths = gold_depths(prompt, units, gold, q)
        cells[cell] = {"L": v["L"], "position": v["position"], "source": v["source"], "k": v["k"], "j": v["j"],
                       "prompt_chars_longest_question": len(prompt), "block_span": list(block_span(units, block)),
                       "units": [unit_meta(c, ids) for c in units], "gold_depth": depths,
                       "short_gold_documents": short_gold_counts(dist_texts, values)}
    full_prompt = prompt_for(q, block)
    return {"seeds": SEEDS, "budgets": budgets, "longest_question": longest_question(gold).id, "pools_sorted_docids_sha256": fx["pools"],
            "full": {"prompt_chars_longest_question": len(full_prompt), "gold_depth": gold_depths(full_prompt, block, gold, q)},
            "cells": cells}


# ---- the pilot's sidecars (so the pilot file re-derives from a clone) --------------------------------------------------
PILOT_CALLS = "bench/results/long_context_pilot.calls.jsonl.gz"
PILOT_INPUTS = "bench/results/long_context_pilot.inputs.json.gz"
PILOT_LOG_RE = re.compile(r"n_ubatch|prompt cache is enabled|created context checkpoint|fitting params to device memory|offloaded \d+/\d+ layers|draft")


def pack_pilot(root: Path, works: Sequence[Path], server_logs: Path, *, calls: str = PILOT_CALLS, inputs: str = PILOT_INPUTS) -> dict[str, Any]:
    """Every lane's pilot rows (every model, every attempt), chunk table, prep and segments, the server-log lines the
    summary reads (PILOT_LOG_RE) and each job's nvidia-smi peak, into two gzip sidecars (mtime 0)."""
    rows, lanes, logs, peaks = [], {}, {}, {}
    for work in works:
        lane, pw = Path(work).name, Path(work) / "pilot"
        for p in sorted((pw / "calls" / DEV_CORPUS).glob("*/*.jsonl")):
            rows += [dict(json.loads(x), _lane=lane, _file=f"{p.parent.name}/{p.name}") for x in p.read_text().splitlines() if x.strip()]
        segs = {p.name: json.loads(p.read_text()) for p in sorted((pw / "segments").glob("*.json"))}
        lanes[lane] = {"chunks": json.loads((pw / "chunks.json").read_text()),
                       "prep": json.loads((pw / "prep.json").read_text()) if (pw / "prep.json").exists() else None, "segments": segs}
        for sgm in segs.values():
            tag = sgm.get("jobtag") or sgm.get("job")
            lp, sp = Path(server_logs) / f"ollama-{tag}.log", Path(server_logs) / f"smi-{tag}.csv"
            if lp.exists():
                logs[f"ollama-{tag}.log"] = [x for x in lp.read_text(errors="replace").splitlines() if PILOT_LOG_RE.search(x)]
            if sp.exists():
                vals = [int(r.split(",")[-1]) for r in sp.read_text().splitlines() if r.strip() and r.split(",")[-1].strip().isdigit()]
                peaks[f"smi-{tag}.csv"] = max(vals) if vals else None
    al.write_gz(root / calls, "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    al.write_gz(root / inputs, json.dumps(scrub({"lanes": lanes, "log_lines": logs, "smi_peaks": peaks}, root=root), sort_keys=True).encode("utf-8"))
    return {"rows": len(rows), "lanes": sorted(lanes), "logs": len(logs)}


def unpack_pilot(root: Path, out: Path, *, calls: str = PILOT_CALLS, inputs: str = PILOT_INPUTS) -> tuple[list[Path], Path]:
    """Every lane's pilot directory and the log directory rebuilt from the sidecars (for --pilot-check)."""
    meta = json.loads(al.read_gz(root / inputs))
    for x in al.read_gz(root / calls).decode("utf-8").splitlines():
        if not x.strip():
            continue
        r = json.loads(x)
        p = Path(out) / r.pop("_lane") / "pilot" / "calls" / DEV_CORPUS / r.pop("_file")
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    works = []
    for lane, v in meta["lanes"].items():
        pw = Path(out) / lane / "pilot"
        (pw / "segments").mkdir(parents=True, exist_ok=True)
        (pw / "chunks.json").write_text(json.dumps(v["chunks"]))
        for name, seg in v["segments"].items():
            (pw / "segments" / name).write_text(json.dumps(seg))
        works.append(Path(out) / lane)
    logs = Path(out) / "_logs"
    logs.mkdir(parents=True, exist_ok=True)
    for name, lines in meta["log_lines"].items():
        (logs / name).write_text("\n".join(lines) + "\n")
    for name, peak in meta["smi_peaks"].items():
        if peak is not None:
            (logs / name).write_text(f"0,{peak}\n")
    return sorted(works), logs


def pilot_check(root: Path) -> list[str]:
    """The committed pilot file's models and F2 values recomputed from its sidecars."""
    import tempfile

    blob = json.loads((root / PILOT_FILE).read_text())
    with tempfile.TemporaryDirectory() as tmp:
        works, logs = unpack_pilot(root, Path(tmp))
        entries = pilot_summary(root, works, logs)
    want = json.loads(json.dumps({"models": entries, "f2": f2_values(entries)}, default=str))
    return [f"{k} differs from a recomputation" for k in ("models", "f2") if want[k] != blob[k]]


def effective_budgets(root: Path) -> dict[str, int]:
    """B_L as F2 fixed it in the pilot file, after any recorded re-size in the decisions file."""
    pilot = json.loads((root / PILOT_FILE).read_text())
    b = {L: pilot["f2"]["budgets"][L]["budget"] for L in LENGTHS}
    dpath = root / DECISIONS_FILE
    if dpath.exists():
        for d in json.loads(dpath.read_text()).get("decisions", []):
            if d.get("kind") == "resize":
                assert d["from"] == b[d["L"]] and d["to"] == resized(d["from"]), d
                b[d["L"]] = d["to"]
    return b


def layouts_problems(layouts: dict, sorted_ids: dict[str, list[str]], block: Sequence[Chunk], question: str) -> list[str]:
    """The layouts' structure recomputed without BEIR text: each cell's distractors are the seeded order's prefix of
    length k (seedB over the pool minus D[0:k_128k]); the lengths nest; the block is contiguous, in index order, at the
    declared position, and mid's j is the first index whose preceding characters reach half; the prompt's length,
    recomputed from tags and stored text lengths, equals the stored one and is within the budget. (k_L's maximality
    needs the next document's text: --verify-prompts with the pinned zips.)"""
    out: list[str] = []
    ids = [c.chunk_id for c in block]
    lengths = {c.chunk_id: (f"[{c.path}:{c.start_byte}-{c.end_byte}]", len(c.text.strip())) for c in block}
    orders = {"scifact": seeded_order(sorted_ids["scifact"], SEEDS["scifact"]), "fiqa": seeded_order(sorted_ids["fiqa"], SEEDS["fiqa"])}
    k128 = layouts["cells"]["pad-128k-start"]["k"]
    orders["seedB"] = seedb_order(sorted_ids["scifact"], orders["scifact"], k128)
    prev_k = 0
    for cell, v in layouts["cells"].items():
        units = v["units"]
        dist = [m for m in units if "fixture" not in m]
        if [m["docid"] for m in dist] != orders[v["source"]][: v["k"]] and v["position"] != "mid":
            out.append(f"{cell}: distractors are not the seeded order's prefix")
        if v["position"] == "mid":
            seq = [m["docid"] for m in dist]
            if seq != orders[v["source"]][: v["k"]]:
                out.append(f"{cell}: distractors are not the seeded order's prefix")
            chars = [m["chars"] for m in dist]
            if v["j"] != mid_index(chars, v["k"]):
                out.append(f"{cell}: j is not the half-characters index")
        first = next((i for i, m in enumerate(units) if "fixture" in m), None)
        if first is None or [m.get("fixture") for m in units[first:first + len(ids)]] != ids:
            out.append(f"{cell}: the block is not contiguous and in index order")
        elif first != {"start": 0, "end": len(dist), "mid": v["j"]}[v["position"]]:
            out.append(f"{cell}: the block is not at its declared position")
        n = prompt_length(question, units, lengths)
        if n != v["prompt_chars_longest_question"] or n > layouts["budgets"][v["L"]]:
            out.append(f"{cell}: the prompt length {n} is not the stored one or exceeds the budget")
        if v["source"] == "scifact" and v["position"] == "start":
            if v["k"] < prev_k:
                out.append(f"{cell}: the lengths do not nest")
            prev_k = v["k"]
    return out


def write_layouts(root: Path, data_dir: Path, budgets: dict[str, int], out: Path) -> dict[str, Any]:
    started = git_state(root)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started), "timestamp": datetime.now(timezone.utc).isoformat(),
            "command": command_line(),
            "what": ("M53's fixture layouts at the effective budgets B_L, computed on a CPU from the seeds before any fixture call: per "
                     "padded cell the ordered source list (fixture chunk ids; distractors by docid, never their text)"),
            "does_not_show": ["distractor text: SciFact and FiQA carry their own terms; the pinned zips rebuild it (--verify-prompts)"],
            **layouts_blob(root, data_dir, budgets)}
    blob = scrub(blob, root=root)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=1) + "\n")
    return blob

# ---- command line ----------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--design", action="store_true", help="the outcome-free design reads -> " + DESIGN_FILE)
    ap.add_argument("--gguf-extract", action="store_true", help="the GGUF fields from --model-store -> " + GGUF_FILE)
    ap.add_argument("--model-store", type=Path, default=None)
    ap.add_argument("--beir-data-dir", type=Path, default=Path("bench/external"))
    ap.add_argument("--freeze-check", choices=("F1", "F2"), default=None)
    ap.add_argument("--pilot-summary", action="store_true", help="the pilot file from --work's rows -> " + PILOT_FILE)
    ap.add_argument("--work", type=Path, action="append", default=None, help="a lane's pilot directory (repeatable)")
    ap.add_argument("--server-logs", type=Path, default=None)
    ap.add_argument("--layouts", action="store_true", help="the fixture layouts at the effective budgets -> " + LAYOUTS_FILE)
    ap.add_argument("--pack-pilot", action="store_true", help="the pilot's rows and inputs -> " + PILOT_CALLS + ", " + PILOT_INPUTS)
    ap.add_argument("--pilot-check", action="store_true", help="the pilot file recomputed from its sidecars; exit 1 on any difference")
    ap.add_argument("--x-pilot", action="store_true", help="X's pilot (after F2) and its check against F2's budgets -> " + X_PILOT_FILE)
    ap.add_argument("--pack-x-pilot", action="store_true", help="X's pilot rows and inputs -> " + X_PILOT_CALLS + ", " + X_PILOT_INPUTS)
    ap.add_argument("--x-pilot-check", action="store_true", help="X's pilot file recomputed from its sidecars; exit 1 on any difference")
    ap.add_argument("--x-decisions", action="store_true", help="add the not_run entries X's committed check implies -> " + DECISIONS_FILE)
    args = ap.parse_args(argv)
    root = project_root()
    if args.freeze_check:
        probs = freeze_problems(root, args.freeze_check)
        print("freeze", args.freeze_check, "ok" if not probs else "; ".join(probs))
        return 1 if probs else 0
    if args.gguf_extract:
        if not args.model_store:
            raise SystemExit("--gguf-extract needs --model-store")
        blob = write_gguf(root, args.model_store, root / GGUF_FILE)
        print(json.dumps({m: {k: e[k] for k in ("context_length", "full_kv_layers", "f16_kv_bytes_per_token_full_layers")} for m, e in blob["models"].items()}))
    if args.pack_pilot:
        print(json.dumps(pack_pilot(root, args.work, args.server_logs)))
    if args.pilot_check:
        probs = pilot_check(root)
        print("pilot check:", "OK" if not probs else "; ".join(probs))
        return 1 if probs else 0
    if args.pack_x_pilot:
        print(json.dumps(pack_pilot(root, args.work, args.server_logs, calls=X_PILOT_CALLS, inputs=X_PILOT_INPUTS)))
    if args.x_pilot_check:
        probs = x_pilot_check(root)
        print("x pilot check:", "OK" if not probs else "; ".join(probs))
        return 1 if probs else 0
    if args.x_pilot:
        if not args.work:
            raise SystemExit("--x-pilot needs --work")
        blob = write_x_pilot(root, args.work, root / X_PILOT_FILE, args.server_logs)
        print(json.dumps({k: v for k, v in blob["x_check"].items() if k != "not_run"})[:3000])
    if args.x_decisions:
        path = root / DECISIONS_FILE
        blob = json.loads(path.read_text()) if path.exists() else {"decisions": []}
        new = [d for d in x_decisions(root) if d not in blob["decisions"]]
        blob["decisions"] += new
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(blob, indent=1) + "\n")
        print(json.dumps({"added": new}))
    if args.pilot_summary:
        if not args.work:
            raise SystemExit("--pilot-summary needs --work")
        blob = write_pilot(root, args.work, root / PILOT_FILE, args.server_logs)
        print(json.dumps(blob["f2"])[:3000])
    if args.layouts:
        budgets = effective_budgets(root)
        blob = write_layouts(root, args.beir_data_dir, budgets, root / LAYOUTS_FILE)
        print(json.dumps({c: {k: v[k] for k in ("k", "j", "prompt_chars_longest_question")} for c, v in blob["cells"].items()}))
    if args.design:
        blob = write_design(root, args.beir_data_dir, root / DESIGN_FILE)
        f = blob["findings"]
        print(json.dumps({"1": {k: f["1_corpus"][k] for k in ("files", "chunks", "full_prompt_chars_longest_question")},
                          "7": {s: {k: f["7_distractor_pool"][s][k] for k in ("eligible", "drops")} for s in ("scifact", "fiqa", "dev_scifact")},
                          "power": blob["power_example"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
