"""M54, part (e): the plumbing. Corpora, the build-and-generate driver, the merge into bench/hier, the probe report,
--design-findings, --audit, --check, --bar (hier_spec.py says what may change when; this part may change freely).

    python -m app.eval.hier_gen corpora --seeds 501-524 --out DIR      (make hier-corpora; CPU; outside the repository)
    python -m app.eval.hier_gen build --dataset fixture|variants|dev ...  (make hier-build / hier-probe; GPU; Ollama)
    python -m app.eval.hier_gen merge --work DIR                         (make hier-merge; CPU)
    python -m app.eval.hier_gen probe-report --work DIR                  (the probe at D0: dev seeds, no gold metric)
    python -m app.eval.hier_gen design-findings [--data-dir DIR]         (make hier-design-findings; CPU; DIR: BEIR_DATA_DIR)
    python -m app.eval.hier_gen audit | check | bar | declare            (make hier-audit, hier-check, hier-bar)

The build runs per corpus, in seed order, every row of that corpus in one job: the guarded leaves, P0 for every question
(the fixture's P0 checked against the committed per-query scores before any LLM call), the path tree and its LLM bodies,
the cluster tree(s) layer by layer, every row's collapsed index and ranking to depth 50, then the readers. Every LLM call
goes through one append-only cache per corpus (key: hier_spec.cache_key; flushed per call); a killed job resumes and
replays cached calls without a call. A key that failed in two jobs is final (the fallback rule).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from app.eval import hier_spec as spec
from app.eval.hier_parse import clean_summary

ROOT = Path(__file__).resolve().parents[2]
HIER_DIR = "bench/hier"
DECLARATION = "bench/hier/declaration.json"
RETRIES = 2
DETERMINISM_N = 20
MAX_CONSECUTIVE_FAILURES = 10
PARTS = {"a": "app/eval/hier_spec.py", "b": "app/eval/hier_parse.py", "c": "app/eval/hier_bar.py",
         "d": ("app/graph/raptor.py", "app/eval/hier_arms.py")}


class DeadlineReached(RuntimeError):
    pass


class RetryLater(RuntimeError):
    """A call failed (transport) in this job and is not final yet: the corpus is incomplete; the next job re-issues it."""


# ---------------------------------------------------------------- questions (ids, text, category, template; no answer here)


@dataclass
class Q:
    id: str
    text: str
    category: str
    template: str


def fixture_questions(root: Path = ROOT) -> list[Q]:
    """Fixture v1's questions with their template names (build_gold(V1) reproduces bench/gold, checked)."""
    from app.eval.gold import load_gold
    from bench.corpus.build import V1, build_gold

    meta: list[dict] = []
    built = build_gold(V1, meta)
    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    if [(q.id, q.question) for q in gold] != [(q.id, q.question) for q in built]:
        raise RuntimeError("build_gold(V1) does not reproduce bench/gold/questions.jsonl")
    return [Q(q.id, q.question, q.category, m["template"]) for q, m in zip(gold, meta)]


def variant_questions(seed: int) -> list[Q]:
    """A variant's questions from build_gold(variant_spec(seed)), a pure function; answers and paths are not kept."""
    from app.rl.corpora import variant_spec
    from bench.corpus.build import build_gold

    meta: list[dict] = []
    built = build_gold(variant_spec(seed), meta)
    return [Q(q.id, q.question, q.category, m["template"]) for q, m in zip(built, meta)]


def reader_questions(qs: Sequence[Q], dataset: str) -> dict[str, list[str]]:
    """row id -> the question ids whose answers it needs: the target questions for every reader row; on the fixture also
    the simple_factual questions for P0, H1 and H2 (fixture-sf)."""
    target = [q.id for q in qs if q.category in spec.TARGET_CATEGORIES]
    sf = [q.id for q in qs if q.category == spec.SIMPLE_FACTUAL]
    out = {}
    for row in spec.READER_ROWS:
        if row in spec.FIXTURE_ONLY and dataset != "fixture":
            continue
        out[row] = list(target) + (sf if dataset == "fixture" and row in spec.SIMPLE_FACTUAL_READER_ROWS else [])
    return out


# ---------------------------------------------------------------- corpora (make hier-corpora)


def write_corpora(seeds: Sequence[int], out: Path) -> list[dict[str, Any]]:
    """write_variants into `out` (refuses the repository), each checked against its own MANIFEST; identities and the
    time each was written (hier-check item 4 compares test-seed times with D1)."""
    from app.rl.corpora import write_variants

    rows = []
    for seed in seeds:
        row = write_variants([seed], out)[0]
        row["written"] = datetime.now(timezone.utc).isoformat()
        rows.append(row)
    path = Path(out) / "corpora.json"
    old = json.loads(path.read_text()) if path.exists() else []
    keep = [r for r in old if r["seed"] not in {x["seed"] for x in rows}]
    path.write_text(json.dumps(sorted(keep + rows, key=lambda r: r["seed"]), indent=1) + "\n")
    return rows


# ---------------------------------------------------------------- the request (one at a time; (payload, error))


def request_payload(model: str, kind: str, prompt: str, presence: Any = spec._UNSET, *, system: Any = spec._UNSET) -> tuple[dict | None, str | None]:
    """The /api/generate body of one call, or (None, why). A summary sends the top-level `system` field (system=None: the
    probe's check without it)."""
    if kind not in spec.NUM_PREDICT:
        return None, f"unknown kind {kind!r}"
    if not prompt:
        return None, "empty prompt"
    body = {"model": model, "prompt": prompt, "stream": spec.REQUEST["stream"], "think": spec.REQUEST["think"],
            "keep_alive": spec.REQUEST["keep_alive"], "options": spec.options(kind, presence)}
    sys_text = spec.system_for(kind) if system is spec._UNSET else system
    if sys_text is not None:
        body["system"] = sys_text
    return body, None


def call_once(base_url: str, model: str, kind: str, prompt: str, presence: Any = spec._UNSET, *, system: Any = spec._UNSET,
              post: Callable | None = None) -> dict[str, Any]:
    """One call's record: the reply and its counts, or the error after RETRIES transport retries. M54's own wrapper: its
    overflow guard is hier_spec.overflowed (M46's reads M46's kinds)."""
    from app.eval.llm_query_gen import post_generate

    post = post or post_generate
    payload, error = request_payload(model, kind, prompt, presence, system=system)
    if payload is None:
        return {"error": error, "retries": 0}
    tries = 0
    t0 = time.perf_counter()
    while True:
        t_call = time.perf_counter()
        resp, error = post(base_url, payload)
        wall = (time.perf_counter() - t_call) * 1000.0
        if resp is not None or tries >= RETRIES:
            break
        tries += 1
        time.sleep(2.0 * tries)
    if resp is None:
        return {"error": error, "retries": tries, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 1)}
    rec = {"reply": resp.get("response") or "", "thinking_chars": len(resp.get("thinking") or ""), "done_reason": resp.get("done_reason"),
           "retries": tries, "wall_ms": round(wall, 1), "error": None}
    for k, v in resp.items():
        if (k.endswith("_count") or k.endswith("_duration")) and isinstance(v, (int, float)):
            rec[k] = v
    rec["overflowed"] = spec.overflowed(rec.get("prompt_eval_count"), kind)
    return rec


class Cache:
    """One corpus's append-only call log (JSON lines, flushed per call). get() returns a completed entry from the log, or
    makes the call; a key that failed in two jobs is final; a key that failed in this job raises RetryLater."""

    def __init__(self, path: Path, *, dataset: str, corpus: str, job: str, gpu: str, code_sha: str | None, base_url: str = "",
                 post: Callable | None = None, deadline: float | None = None, model: str | None = None):
        from app.eval.llm_query_gen import cache_state, read_jsonl

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.entries = read_jsonl(self.path)
        self.done, self.failed = cache_state(self.entries)
        self.dataset, self.corpus, self.job, self.gpu, self.code_sha = dataset, corpus, job, gpu, code_sha
        self.base_url, self.post, self.deadline = base_url, post, deadline
        self.model = model or spec.MODELS[spec.MODEL_TAG]["name"]
        self.digest = spec.MODELS[spec.MODEL_TAG]["digest"]
        self.issued = 0
        self.consecutive = 0

    def key(self, kind: str, prompt: str, presence: Any = spec._UNSET, system: Any = spec._UNSET) -> str:
        if system is not spec._UNSET:  # the probe's system check: the system string is part of the key
            blob = [self.digest, spec.options(kind, presence), system, prompt]
            return hashlib.sha256(json.dumps(blob, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()
        return spec.cache_key(self.digest, kind, prompt, presence)

    def get(self, kind: str, prompt: str, presence: Any = spec._UNSET, *, system: Any = spec._UNSET, node: str | None = None) -> dict[str, Any]:
        key = self.key(kind, prompt, presence, system)
        if key in self.done:
            return self.done[key]
        jobs = self.failed.get(key, set())
        if len(jobs) >= 2:
            last = [e for e in self.entries if e["key"] == key][-1]
            return {**last, "final_failure": True}
        if self.job in jobs:
            raise RetryLater(f"{kind} call {key[:12]} failed in this job")
        if self.deadline is not None and time.time() > self.deadline - 600:
            raise DeadlineReached("10 minutes before the deadline")
        if self.post is None and not self.base_url:
            raise RuntimeError("no LLM: the cache has no entry for this call and no server is configured")
        rec = call_once(self.base_url, self.model, kind, prompt, presence, system=system, post=self.post)
        entry = {"key": key, "kind": kind, "dataset": self.dataset, "corpus": self.corpus, "node": node,
                 "prompt_sha256": spec.prompt_sha256(prompt), "presence": None if presence is spec._UNSET else presence,
                 "system_override": system is not spec._UNSET, **rec, "gpu": self.gpu, "job": self.job,
                 "code_sha": self.code_sha, "ts": datetime.now(timezone.utc).isoformat()}
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
        self.entries.append(entry)
        self.issued += 1
        if rec.get("error") is None:
            self.done[key] = entry
            self.consecutive = 0
            return entry
        self.failed.setdefault(key, set()).add(self.job)
        self.consecutive += 1
        if len(self.failed[key]) >= 2:
            return {**entry, "final_failure": True}
        raise RetryLater(f"{kind} call {key[:12]} failed: {rec.get('error')}")


def call_status(entry: dict[str, Any]) -> str:
    """ok | failed | overflowed."""
    if entry.get("error") is not None:
        return "failed"
    if entry.get("overflowed"):
        return "overflowed"
    return "ok"


def summary_body(entry: dict[str, Any]) -> str | None:
    """The cleaned body of a summary call, or None (failed, overflowed or empty after cleaning: the node is omitted)."""
    if call_status(entry) != "ok":
        return None
    return clean_summary(entry.get("reply")) or None


# ---------------------------------------------------------------- one corpus


def committed_p0(root: Path) -> dict[str, Any]:
    side = json.loads((root / "bench/results/small_rerankers.per_query.json").read_text())
    neural = json.loads((root / "bench/results/neural.json").read_text())
    row = next(r for r in neural["results"] if r["config"] == spec.P0)
    return {"ids": side["ids"], "scores": side["scores"][spec.P0], "means": row["retrieval"]}


def p0_reproduction(root: Path, qs: Sequence[Q], rankings: dict[str, list[int]], table: dict[str, Any]) -> dict[str, Any]:
    """Leakage risk 7: the fixture's P0 per-query nDCG@10, Recall@10, MRR@10 and Recall@50 against
    small_rerankers.per_query.json (unrounded, exact) and the means against neural.json (rounded)."""
    from app.eval.gold import load_gold
    from app.eval.hier_bar import retrieval_scores

    gold = {g.id: g for g in load_gold(root / "bench" / "gold" / "questions.jsonl")}
    ref = committed_p0(root)
    diffs = []
    mine: dict[str, list[float]] = {m: [] for m in ("ndcg@10", "recall@10", "mrr@10", "recall@50")}
    for i, qid in enumerate(ref["ids"]):
        s = retrieval_scores(rankings[qid], table, gold[qid].relevant_ids())
        for m in mine:
            mine[m].append(s[m])
            if s[m] != ref["scores"][m][i]:
                diffs.append({"id": qid, "metric": m, "committed": ref["scores"][m][i], "now": s[m]})
    import math

    means = {m: round(math.fsum(v) / len(v), 4) for m, v in mine.items()}
    mean_diffs = {m: (means[m], ref["means"][m]) for m in means if means[m] != ref["means"][m]}
    ok = not diffs and not mean_diffs
    return {"status": "reproduces" if ok else "differs", "withheld": not ok, "per_query_differences": diffs[:20],
            "n_per_query_differences": len(diffs), "mean_differences": mean_diffs, "means": means,
            "against": ["bench/results/small_rerankers.per_query.json scores['hybrid@bge-small'] (unrounded)",
                        "bench/results/neural.json hybrid@bge-small retrieval (rounded)"]}


@dataclass
class CorpusOutput:
    dataset: str
    corpus: str
    complete: bool
    meta: dict[str, Any] = field(default_factory=dict)


def build_corpus(root: Path, dataset: str, corpus: str, files_root: Path, qs: Sequence[Q], embedder: Any, cache: Cache, out_dir: Path, *,
                 probe: bool = False, gmm_seeds: Sequence[int] = (0,), presence_pair: bool = False, system_check: bool = False) -> CorpusOutput:
    """Every row of one corpus (see the module docstring). Writes <out_dir>/<dataset>/<corpus>.json when complete; raises
    DeadlineReached or RetryLater when it cannot finish in this job (the next job resumes from the cache)."""
    from app.eval import hier_arms as arms
    from app.graph.raptor import build_cluster_tree

    t0 = time.time()
    leaves, report = arms.load_leaves(files_root)
    memo = arms.MemoEmbedder(embedder)
    questions = [(q.id, q.text) for q in qs]
    from app.graph.raptor import fixture_k1_context_chars

    meta: dict[str, Any] = {"dataset": dataset, "corpus": corpus, "n_leaves": len(leaves), "n_files": len({c.path for c in leaves}),
                            "ingest": {k: report.get(k) for k in ("files_seen", "files_indexed", "chunks_embedded")}, "probe": probe,
                            "k1_context_chars": fixture_k1_context_chars([c.text for c in leaves])}
    # P0 first, before any LLM call (and, on the fixture, its reproduction against the committed row)
    pt = arms.path_tree(leaves)
    p0_rows = arms.build_rows(leaves, {"path": pt}, {}, questions, memo, reader_questions={}, rows=("P0",))
    if dataset == "fixture":
        meta["reproduction"] = p0_reproduction(root, qs, p0_rows.rankings["P0"], p0_rows.table)
    meta["p0_ranking_sha256"] = arms.ranking_sha256([p0_rows.rankings["P0"][qid] for qid, _ in questions])

    def summarize_call(prompt: str, node: str | None = None) -> str | None:
        return summary_body(cache.get("summary", prompt, node=node))

    llm_bodies: dict[str, dict[str, str | None]] = {"path": {}}
    contexts = arms.llm_context_leaves(pt, leaves)
    for n in pt.nodes:
        llm_bodies["path"][n.node_id] = summarize_call(spec.summary_prompt(contexts[n.node_id]), node=f"path/{n.node_id}")
    trees: dict[str, Any] = {"path": pt}
    cluster_records = {}
    for seed in gmm_seeds:
        name = "cluster" if seed == spec.RAPTOR["gmm_seed"] else f"cluster-s{seed}"
        ct = build_cluster_tree(leaves, memo.encode, lambda bodies, name=name: summarize_call(spec.summary_prompt(bodies), node=name),
                                spec.RAPTOR, seed)
        trees[name] = arms.cluster_tree(ct, leaves, name)
        llm_bodies[name] = {n.node_id: n.body for n in ct.nodes}
        cluster_records[name] = ct
    rows = [r for r in spec.rows_for(dataset)]
    built = arms.build_rows(leaves, trees, llm_bodies, questions, memo, reader_questions=reader_questions(qs, dataset), rows=rows)
    if built.rankings["P0"] != p0_rows.rankings["P0"]:
        raise RuntimeError("P0's ranking changed between its first run and the row build")
    extra: dict[str, Any] = {}
    if presence_pair:
        extra["presence_pair"] = presence_pair_calls(cache, trees, llm_bodies, leaves)
    if system_check:
        extra["system_check"] = system_check_calls(cache, trees, leaves)
    # the readers, row by row (G1, G2 and H0 repeat other rows' prompts: cache hits)
    answers = []
    for (row, qid), prompt in sorted(built.prompts.items(), key=lambda kv: (spec.READER_ROWS.index(kv[0][0]), kv[0][1])):
        e = cache.get("answer", prompt, node=f"{row}/{qid}")
        answers.append({"row": row, "qid": qid, "key": e["key"], "prompt_sha256": spec.prompt_sha256(prompt), **_counts(e),
                        "reply": e.get("reply") or "", "status": call_status(e), "final_failure": bool(e.get("final_failure"))})
    # the summary records (every node of every tree, its prompt rebuilt from the finished tree)
    summaries = []
    for name, tree in trees.items():
        for n in tree.nodes:
            if name == "path":
                prompt = spec.summary_prompt(contexts[n.node_id])
            else:
                ct = cluster_records[name]
                by = ct.by_id()
                node = by[n.node_id]
                prompt = spec.summary_prompt([str(leaves[int(m[5:])].text) if m.startswith("leaf:") else str(by[m].body) for m in node.members])
            e = cache.get("summary", prompt)
            summaries.append({"tree": name, "node": n.node_id, "level": n.level, "layer": n.layer, "members": n.members,
                              "key": e["key"], "prompt_sha256": spec.prompt_sha256(prompt), **_counts(e), "reply": e.get("reply") or "",
                              "body": llm_bodies[name].get(n.node_id), "status": call_status(e),
                              "final_failure": bool(e.get("final_failure"))})
    rank_sha = {row: arms.ranking_sha256([built.rankings[row][qid] for qid, _ in questions]) for row in built.rankings}
    for a in answers:
        a["ranking_sha256"] = _prompt_ranking(a["row"], rank_sha)
    out = {"dataset": dataset, "corpus": corpus, "ids": [qid for qid, _ in questions],
           "templates": [q.template for q in qs], "categories": [q.category for q in qs],
           "table": built.table, "trees": {name: _tree_record(t, cluster_records.get(name)) for name, t in trees.items()},
           "rankings": {row: [built.rankings[row][qid] for qid, _ in questions] for row in built.rankings},
           "ranking_sha256": rank_sha, "h0_levels": built.h0_levels, "gate": built.gate,
           "fill": {f"{row}/{qid}": info for (row, qid), info in built.fill.items()}, "fired": built.fired,
           "answers": answers, "summaries": summaries, "texts_sha256": {row: _sha_json(t) for row, t in built.texts.items()},
           **({"leaf_texts": {str(i): c.text for i, c in enumerate(leaves)}} if probe else {}),
           "meta": {**meta, **extra, "gpu": cache.gpu, "jobs": sorted({str(e.get("job")) for e in cache.entries}),
                    "code_sha": sorted({e.get("code_sha") for e in cache.entries if e.get("code_sha")}),
                    "calls_issued_this_job": cache.issued, "seconds_this_job": round(time.time() - t0, 1),
                    "embedder": getattr(embedder, "name", type(embedder).__name__), "texts_embedded": memo.encoded}}
    path = Path(out_dir) / dataset / f"{corpus}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False) + "\n")
    return CorpusOutput(dataset, corpus, True, out["meta"])


def _prompt_ranking(row: str, rank_sha: dict[str, str]) -> Any:
    if row == "W":
        return None
    if row.startswith("P0b("):
        return {"P0": rank_sha.get("P0"), "arm": rank_sha.get(row[4:-1])}
    return rank_sha.get(row)


def _counts(e: dict[str, Any]) -> dict[str, Any]:
    keep = ("thinking_chars", "done_reason", "eval_count", "prompt_eval_count", "total_duration", "load_duration", "prompt_eval_duration",
            "eval_duration", "wall_ms", "retries", "overflowed", "error", "gpu", "job", "ts")
    return {k: e.get(k) for k in keep if k in e}


def _sha_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _tree_record(tree: Any, ct: Any | None) -> dict[str, Any]:
    nodes = [{"id": n.node_id, "level": n.level, "label": n.label, "layer": n.layer, "members": n.members,
              "descendant_files": n.descendant_files, "n_descendant_leaves": len(n.descendant_leaves)} for n in tree.nodes]
    rec = {"name": tree.name, "kind": tree.kind, "nodes": nodes, "omitted": list(tree.omitted), "tree_sha256": tree.sha256()}
    if ct is not None:
        rec["cluster"] = ct.record()
        rec["single_cluster"] = ct.single_cluster()
    else:
        rec["record"] = tree.record
    return rec


def presence_pair_calls(cache: Cache, trees: dict[str, Any], llm_bodies: dict[str, dict[str, str | None]], leaves: Sequence[Any]) -> list[dict]:
    """The probe's presence pair: the cluster-tree nodes and the path tree's folder and corpus nodes, the same prompts with
    presence_penalty 0 (the omitted-option replies are the build's own calls)."""
    from app.eval import hier_arms as arms

    out = []
    pt = trees["path"]
    ctx = arms.llm_context_leaves(pt, leaves)
    prompts = [("path", n.node_id, n.level, spec.summary_prompt(ctx[n.node_id])) for n in pt.nodes if n.level in ("folder", "corpus")]
    for name in ("cluster",):
        if name not in trees:
            continue
        tree = trees[name]
        bodies = llm_bodies[name]
        by = tree.by_id()
        for n in tree.nodes:
            member_bodies = [str(leaves[int(m[5:])].text) if m.startswith("leaf:") else str(bodies.get(m)) for m in n.members]
            if any(not m.startswith("leaf:") and not bodies.get(m) for m in n.members):
                continue
            prompts.append((name, n.node_id, "corpus" if by[n.node_id].level == "corpus" else "cluster", spec.summary_prompt(member_bodies)))
    for tree, node, level, prompt in prompts:
        omitted = cache.get("summary", prompt, node=f"{tree}/{node}")
        zero = cache.get("summary", prompt, 0, node=f"{tree}/{node}/presence0")
        out.append({"tree": tree, "node": node, "level": level, "omitted_key": omitted["key"], "zero_key": zero["key"]})
    return out


def system_check_calls(cache: Cache, trees: dict[str, Any], leaves: Sequence[Any]) -> dict[str, Any]:
    """One dev summary prompt (the path tree's corpus node) with and without `system`: prompt_eval_count must differ."""
    from app.eval import hier_arms as arms

    pt = trees["path"]
    node = pt.nodes[-1]
    prompt = spec.summary_prompt(arms.llm_context_leaves(pt, leaves)[node.node_id])
    with_sys = cache.get("summary", prompt, node="system-check/with")
    without = cache.get("summary", prompt, system=None, node="system-check/without")
    a, b = with_sys.get("prompt_eval_count"), without.get("prompt_eval_count")
    return {"node": f"path/{node.node_id}", "with_system": a, "without_system": b, "difference": (a - b) if a is not None and b is not None else None,
            "dropped": a is not None and a == b}


def determinism(cache: Cache, n: int = DETERMINISM_N) -> dict[str, Any]:
    """Re-issue n seeded completed calls of this job's corpus on the same node; count byte-identical replies (logged
    beside the cache, never replacing it)."""
    completed = [e for e in cache.done.values() if not e.get("system_override") and e.get("presence") is None]
    if not completed:
        return {"n": 0}
    pick = sorted(np.random.RandomState(0).choice(len(completed), size=min(n, len(completed)), replace=False).tolist())
    prompts = getattr(cache, "prompts", {})
    same = checked = 0
    log = cache.path.with_name(cache.path.stem + ".determinism.jsonl")
    with log.open("a", encoding="utf-8") as fh:
        for i in pick:
            e = completed[i]
            prompt = prompts.get(e["key"])
            if prompt is None:
                continue
            rec = call_once(cache.base_url, cache.model, e["kind"], prompt, post=cache.post)
            identical = rec.get("error") is None and rec.get("reply") == e.get("reply")
            same += int(identical)
            checked += 1
            fh.write(json.dumps({"key": e["key"], "kind": e["kind"], "identical": identical, "error": rec.get("error"), "job": cache.job}) + "\n")
    return {"n": checked, "byte_identical": same, "log": log.name}


class PromptRecordingCache(Cache):
    """A Cache that remembers each key's prompt in memory (for the determinism re-issue)."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.prompts: dict[str, str] = {}

    def get(self, kind, prompt, presence=spec._UNSET, *, system=spec._UNSET, node=None):
        key = self.key(kind, prompt, presence, system)
        self.prompts.setdefault(key, prompt)
        return super().get(kind, prompt, presence, system=system, node=node)


# ---------------------------------------------------------------- the build command (one job: a list of corpora)


def corpus_plan(dataset: str, seeds: Sequence[int], corpora_dir: Path | None, root: Path = ROOT) -> list[tuple[str, Path, list[Q], tuple[int, ...]]]:
    """[(corpus id, files root, questions, GMM seeds)] in seed order."""
    from app.rl.corpora import variant_root

    if dataset == "fixture":
        return [("fixture", root / "bench" / "corpus" / "files", fixture_questions(root), (spec.RAPTOR["gmm_seed"], *spec.GMM_SENSITIVITY_SEEDS))]
    out = []
    for seed in seeds:
        if dataset == "variants" and seed not in spec.TEST_SEEDS:
            raise ValueError(f"seed {seed} is not a test seed")
        if dataset == "dev" and seed not in spec.DEV_SEEDS:
            raise ValueError(f"seed {seed} is not a dev seed")
        out.append((f"{seed:04d}", variant_root(Path(corpora_dir), seed) / "bench" / "corpus" / "files", variant_questions(seed),
                    (spec.RAPTOR["gmm_seed"],)))
    return out


def load_embedder(name: str) -> Any:
    if name == "hash":
        from app.retrieval.embedders import HashEmbedder

        return HashEmbedder()
    from app.eval.provenance import hf_revision
    from app.retrieval.embedders import SentenceTransformerEmbedder

    found = hf_revision(spec.EMBEDDER["model"])
    if found != spec.EMBEDDER["revision"]:
        raise SystemExit(f"{spec.EMBEDDER['model']}: cached revision {found}, pinned {spec.EMBEDDER['revision']}")
    return SentenceTransformerEmbedder(spec.EMBEDDER["model"])  # loaded as every committed bge-small row was


def run_build(root: Path, dataset: str, seeds: Sequence[int], *, corpora_dir: Path | None, work: Path, base_url: str, deadline: float | None,
              embedder_name: str = "bge-small", post: Callable | None = None, gpu: str | None = None, job: str | None = None,
              determinism_n: int = DETERMINISM_N) -> dict[str, Any]:
    """Build every corpus of the list in order; stop cleanly at the deadline. Returns the job summary."""
    from app.eval.llm_query_gen import _git_head, _gpu_name_smi

    probe = dataset == "dev"
    embedder = load_embedder(embedder_name)
    job = job or os.environ.get("SLURM_JOB_ID") or "local"
    gpu = gpu or _gpu_name_smi()
    code_sha = _git_head(root)
    summary: dict[str, Any] = {"dataset": dataset, "job": job, "gpu": gpu, "code_sha": code_sha, "corpora": {}}
    for corpus, files_root, qs, gmm in corpus_plan(dataset, seeds, corpora_dir, root):
        done_path = Path(work) / "out" / dataset / f"{corpus}.json"
        if done_path.exists():
            summary["corpora"][corpus] = "already complete"
            continue
        cache = PromptRecordingCache(Path(work) / "cache" / dataset / f"{corpus}.jsonl", dataset=dataset, corpus=corpus, job=job, gpu=gpu,
                                     code_sha=code_sha, base_url=base_url, post=post, deadline=deadline)
        other_gpu = sorted({str(e.get("gpu")) for e in cache.entries if e.get("gpu") and e.get("gpu") != gpu})
        if other_gpu:  # all calls of one corpus run on one GPU type: resume on that type, or regenerate into a new directory
            summary["corpora"][corpus] = {"complete": False, "stopped": f"refused: the corpus's log holds calls on {other_gpu}, this job is on {gpu}"}
            summary["gpu_type_refused"] = True
            break
        try:
            out = build_corpus(root, dataset, corpus, files_root, qs, embedder, cache, Path(work) / "out", probe=probe, gmm_seeds=gmm,
                               presence_pair=probe, system_check=probe)
            det = determinism(cache, determinism_n) if determinism_n else {"n": 0}
            meta_path = Path(work) / "out" / dataset / f"{corpus}.determinism-{job}.json"
            meta_path.write_text(json.dumps(det) + "\n")
            summary["corpora"][corpus] = {"complete": out.complete, "calls_issued": cache.issued, "determinism": det}
        except DeadlineReached:
            summary["corpora"][corpus] = {"complete": False, "stopped": "deadline", "calls_issued": cache.issued}
            summary["stopped_before_deadline"] = True
            break
        except RetryLater as e:
            summary["corpora"][corpus] = {"complete": False, "stopped": f"retry later: {e}", "calls_issued": cache.issued}
            summary["retry_later"] = True
            break
        print(json.dumps({corpus: summary["corpora"][corpus]}), flush=True)
    return summary


# ---------------------------------------------------------------- merge (make hier-merge; CPU)


def write_gz(path: Path, rows: Sequence[dict]) -> str:
    from app.eval.llm_query_gen import write_gz as gz

    return gz(path, rows)


def merge(root: Path, work: Path, datasets: Sequence[str] = ("fixture", "variants")) -> dict[str, Any]:
    """Every complete corpus output under <work>/out into bench/hier: rankings, answers, summaries, trees, corpora,
    manifest; each referenced call checked against its corpus's cache (key, prompt sha256, reply). An incomplete corpus is
    listed and left out. Written through provenance.scrub."""
    from app.eval.llm_query_gen import read_jsonl
    from app.eval.provenance import scrub

    rankings, answers, summaries = [], [], []
    trees: dict[str, Any] = {"corpora": {}}
    manifest: dict[str, Any] = {"about": "the merged M54 build outputs (make hier-merge); scoring and hier-rescore read only these files",
                                "request": spec.REQUEST, "num_predict": spec.NUM_PREDICT, "presence_penalty": spec.PRESENCE_PENALTY,
                                "options": {k: spec.options(k) for k in spec.KINDS}, "prompts": spec.PROMPTS,
                                "prompts_sha256": {k: spec.prompt_sha256(v) for k, v in spec.PROMPTS.items()}, "prompt_source": spec.PROMPT_SOURCE,
                                "model": spec.MODELS[spec.MODEL_TAG], "server": spec.SERVER, "embedder": spec.EMBEDDER, "raptor": spec.RAPTOR,
                                "corpora": {}, "incomplete": {}}
    for dataset in datasets:
        d = Path(work) / "out" / dataset
        if not d.exists():
            continue
        for f in sorted(d.glob("*.json")):
            if ".determinism-" in f.name:
                continue
            blob = json.loads(f.read_text())
            corpus = blob["corpus"]
            cache = {e["key"]: e for e in read_jsonl(Path(work) / "cache" / dataset / f"{corpus}.jsonl") if e.get("error") is None}
            problems = []
            for rec in blob["answers"] + blob["summaries"]:
                e = cache.get(rec["key"])
                if rec.get("status") == "failed":
                    continue
                if e is None or e.get("prompt_sha256") != rec["prompt_sha256"] or (e.get("reply") or "") != rec["reply"]:
                    problems.append(rec["key"][:12])
            if problems:
                manifest["incomplete"][f"{dataset}/{corpus}"] = f"{len(problems)} records do not match the cache"
                continue
            cid = f"{dataset}/{corpus}"
            for row, lists in blob["rankings"].items():
                rankings.append({"dataset": dataset, "corpus": corpus, "row": row, "ids": blob["ids"], "rankings": lists,
                                 "ranking_sha256": blob["ranking_sha256"][row]})
            for a in blob["answers"]:
                answers.append({"dataset": dataset, "corpus": corpus, **a})
            for s in blob["summaries"]:
                summaries.append({"dataset": dataset, "corpus": corpus, **s})
            trees["corpora"][cid] = {"table": blob["table"], "trees": blob["trees"], "h0_levels": blob["h0_levels"], "gate": blob["gate"],
                                     "fill": blob["fill"], "fired": blob["fired"], "ids": blob["ids"], "templates": blob["templates"],
                                     "categories": blob["categories"],
                                     "single_cluster": bool(blob["trees"].get("cluster", {}).get("single_cluster"))}
            dets = [json.loads(x.read_text()) for x in sorted(d.glob(f"{corpus}.determinism-*.json"))]
            manifest["corpora"][cid] = {**{k: v for k, v in blob["meta"].items()}, "determinism": dets,
                                        "counts": _merge_counts(blob)}
    jobs = {}
    for f in sorted((Path(work) / "jobs").glob("*.load.json")):
        meta = json.loads(f.read_text())
        show = Path(work) / "jobs" / f"{meta.get('job')}.show.json"
        params = None
        if show.exists():
            try:
                blob_show = json.loads(show.read_text())
                params = {"parameters": blob_show.get("parameters"), "template_sha256": hashlib.sha256(str(blob_show.get("template", "")).encode()).hexdigest(),
                          "details": blob_show.get("details")}
            except ValueError:
                params = None
        jobs[str(meta.get("job"))] = {**meta, "params_blob": params}
    for cid, m in manifest["corpora"].items():
        m["job_server"] = {j: jobs[j] for j in m.get("jobs") or [] if j in jobs}
    files = {}
    out_dir = root / HIER_DIR
    files["rankings.jsonl.gz"] = write_gz(out_dir / "rankings.jsonl.gz", scrub(rankings))
    files["answers.jsonl.gz"] = write_gz(out_dir / "answers.jsonl.gz", scrub_keep_text(answers))
    files["summaries.jsonl.gz"] = write_gz(out_dir / "summaries.jsonl.gz", scrub_keep_text(summaries))
    data = json.dumps(scrub(trees), sort_keys=True, ensure_ascii=False).encode("utf-8")
    with open(out_dir / "trees.json.gz", "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as fh:
            fh.write(data)
    files["trees.json.gz"] = hashlib.sha256((out_dir / "trees.json.gz").read_bytes()).hexdigest()
    corpora_json = Path(work) / "corpora" / "corpora.json"
    if corpora_json.exists():
        (out_dir / "corpora.json").write_text(json.dumps(json.loads(corpora_json.read_text()), indent=1) + "\n")
    manifest["files_sha256"] = files
    (out_dir / "manifest.json").write_text(json.dumps(scrub(manifest), indent=1, sort_keys=True, ensure_ascii=False) + "\n")
    return manifest


TEXT_FIELDS = ("reply", "body")


def scrub_keep_text(rows: Sequence[dict]) -> list[dict]:
    """provenance.scrub on every field except the model's text (reply, body), which is kept byte for byte (a summary body
    is part of later prompts, and an altered one would break their hashes). Model text that names this account or host
    stops the merge instead of being committed or altered."""
    from app.eval.provenance import scrub, scrub_names

    out = []
    for r in rows:
        kept = {k: r[k] for k in TEXT_FIELDS if k in r}
        for k, v in kept.items():
            if isinstance(v, str) and scrub_names(v) != v:
                raise RuntimeError(f"model text in {r.get('dataset')}/{r.get('corpus')} {r.get('row') or r.get('node')} names this account or host")
        clean = scrub({k: v for k, v in r.items() if k not in TEXT_FIELDS})
        out.append({**clean, **kept})
    return out


MERGE_COUNT_UNITS = {"calls": "requests issued for this corpus: the distinct prompt keys of its cache (one call each)",
                     "failed, overflowed, truncated, thinking, empty": ("records: one per tree node (summaries) or per (row, question) "
                                                                        "(answers); records that share a prompt share one request")}


def _merge_counts(blob: dict[str, Any]) -> dict[str, Any]:
    """Per corpus: requests ("calls") and per-record counts, labelled (MERGE_COUNT_UNITS): the two units differ where
    records share a prompt (a cluster that is exactly one folder's chunks; G1 and G2 reusing an arm's reader prompt)."""
    def count(recs):
        return {"calls": len({r["key"] for r in recs}), "failed": sum(1 for r in recs if r["status"] == "failed"),
                "overflowed": sum(1 for r in recs if r["status"] == "overflowed"),
                "truncated": sum(1 for r in recs if r.get("done_reason") == "length"),
                "thinking": sum(1 for r in recs if (r.get("thinking_chars") or 0) > 0),
                "empty": sum(1 for r in recs if r["status"] == "ok" and not (r.get("reply") or "").strip())}

    out = {"units": dict(MERGE_COUNT_UNITS), "answers": count(blob["answers"]), "summaries": count(blob["summaries"])}
    out["omitted"] = {name: len(t.get("omitted") or []) for name, t in blob["trees"].items()}
    out["omitted"]["path (H3)"] = sum(1 for s in blob["summaries"] if s["tree"] == "path" and not s.get("body"))
    return out


# ---------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    from app.rl.corpora import parse_seeds

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("corpora")
    s.add_argument("--seeds", required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("build")
    s.add_argument("--dataset", choices=("fixture", "variants", "dev"), required=True)
    s.add_argument("--seeds", default="")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--deadline", type=float, default=None)
    s.add_argument("--embedder", default="bge-small")
    s = sub.add_parser("merge")
    s.add_argument("--work", type=Path, required=True)
    s = sub.add_parser("probe-report")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("design-findings")
    s.add_argument("--data-dir", type=Path, default=Path("bench") / "external",
                   help="the BEIR data directory (the Makefile's BEIR_DATA_DIR): <dir>/scifact and <dir>/fiqa")
    s = sub.add_parser("audit")
    s.add_argument("--work", type=Path, default=None)
    sub.add_parser("check")
    s = sub.add_parser("declare")
    s.add_argument("--d0", required=True)
    s.add_argument("--d1", required=True)
    sub.add_parser("bar")
    s = sub.add_parser("rederive")
    s.add_argument("--out", type=Path, default=None, help="write the report here (default: stdout only)")
    s = sub.add_parser("plan-cell")
    s.add_argument("--write", action="store_true", help="replace PLAN.md row 3.3's status cell")
    args = p.parse_args(argv)
    if args.cmd == "corpora":
        rows = write_corpora(parse_seeds(args.seeds), args.out)
        print(json.dumps(rows, indent=1))
        return 0
    if args.cmd == "build":
        base_url = os.environ.get("OLLAMA_BASE_URL", "")
        if base_url:
            from app.eval.provenance import ollama_tag_entry, ollama_tags, ollama_version

            entry = ollama_tag_entry(spec.MODELS[spec.MODEL_TAG]["name"], ollama_tags(base_url))
            if entry.get("digest") != spec.MODELS[spec.MODEL_TAG]["digest"]:
                raise SystemExit(f"/api/tags digest {entry.get('digest')} is not the pinned {spec.MODELS[spec.MODEL_TAG]['digest']}")
            print(json.dumps({"server": ollama_version(base_url), "digest": entry.get("digest")}), flush=True)
        seeds = parse_seeds(args.seeds) if args.seeds else []
        summary = run_build(ROOT, args.dataset, seeds, corpora_dir=args.work / "corpora", work=args.work, base_url=base_url,
                            deadline=args.deadline, embedder_name=args.embedder)
        print(json.dumps(summary), flush=True)
        complete = all(isinstance(v, str) or v.get("complete") for v in summary["corpora"].values())
        return 0 if complete or summary.get("stopped_before_deadline") else 3
    if args.cmd == "merge":
        manifest = merge(ROOT, args.work)
        print(json.dumps({"corpora": sorted(manifest["corpora"]), "incomplete": manifest["incomplete"]}, indent=1))
        return 0
    if args.cmd == "probe-report":
        from app.eval.hier_tools import probe_report

        report = probe_report(args.work)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report, indent=1)[:8000])
        return 0
    if args.cmd == "design-findings":
        from app.eval.hier_tools import design_findings

        out = design_findings(ROOT, args.data_dir)
        print(json.dumps(out, indent=1)[:8000])
        return 0
    if args.cmd == "audit":
        from app.eval.hier_tools import audit

        return audit(ROOT, args.work)
    if args.cmd == "check":
        from app.eval.hier_tools import hier_check

        problems = hier_check(ROOT)
        for line in problems:
            print(f"  - {line}")
        print(f"hier-check: {'OK' if not problems else f'{len(problems)} problems'}")
        return 1 if problems else 0
    if args.cmd == "declare":
        from app.eval.hier_tools import declare

        out = declare(ROOT, args.d0, args.d1)
        print(json.dumps(out, indent=1))
        return 0
    if args.cmd == "bar":
        from app.eval.hier_tools import print_bar

        return print_bar(ROOT)
    if args.cmd == "rederive":
        import tempfile

        from app.eval.hier_tools import regenerate_corpora, rederive

        with tempfile.TemporaryDirectory(prefix="m54-rederive-") as tmp:
            report = rederive(ROOT, regenerate_corpora(ROOT, Path(tmp)))
        if args.out:
            args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report["summary"]))
        return 0 if report["summary"]["differ"] == 0 else 1
    if args.cmd == "plan-cell":
        from app.eval.hier_tools import plan_cell, write_plan_cell

        print(write_plan_cell(ROOT) if args.write else plan_cell(ROOT))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
