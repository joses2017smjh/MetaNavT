"""M52, part (d): applying an order or scores to P0's 20, then scoring; the reproduction readings.

    python -m app.eval.llm_rerank --family main --dataset scifact --data-dir <beir> --out <results>   (make bench-llm-rerank)

Scoring needs no LLM and no reranker (CPU): P0's raw list and X1's and X2's orders of the 20 come from
bench/llm_rerank/parents.json.gz; every LLM order comes from the merged caches in bench/llm_rerank, found by the cache key
of the prompt rebuilt from the query text and the passages. A missing key stops the run and lists the keys; this module
never imports an Ollama client. The qrels and the gold are read here and by the reproduce step, nowhere else.

Every row reorders exactly the 20 units head_rerank gives (the first 20 of P0's raw first-stage list, before BEIR's
identical-id filter): X1 and X2 by their stored orders, a listwise row by its reading of one reply, a pointwise row by
its per-unit scores. The tail keeps fused order; then a document whose id equals the query id is dropped (BEIR), and the
list is cut at k (50 chunks on the fixture, 100 documents on BEIR). Every interval goes through llm_query_bar.scope_blocks.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from app.eval import llm_rerank_parse as parse
from app.eval import llm_rerank_spec as spec

ROOT = Path(__file__).resolve().parents[2]
LLM_DIR = "bench/llm_rerank"
PARENTS = f"{LLM_DIR}/parents.json.gz"
REPRODUCTION = f"{LLM_DIR}/reproduction.json"
DECLARATION = f"{LLM_DIR}/declaration.json"
CE_TIMING = f"{LLM_DIR}/ce_timing.json"
DETERMINISM = f"{LLM_DIR}/determinism.json"
MANIFEST = f"{LLM_DIR}/manifest.json"
SCHEMA = "llm-rerank-v1"
SIDECAR_SCHEMA = "llm-rerank-per-query-v1"
REF_KEYS = {spec.X1: "x1", spec.X2: "x2"}


def cache_file(dataset: str, method: str, tag: str, variant: str = "bar") -> str:
    return f"{LLM_DIR}/{dataset}.{method}.{tag}{'.path' if variant == 'path' else ''}.jsonl.gz"


def list_sha256(units: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(units).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- one query's list


def reorder(raw: Sequence[str], order: Sequence[int]) -> list[str]:
    """P0's raw list with its first DEPTH units in `order` (0-based indices into the head), the tail in fused order."""
    head = list(raw[: spec.DEPTH])
    if sorted(order) != list(range(len(head))):
        raise ValueError(f"not a permutation of the {len(head)} head units: {list(order)}")
    return [head[i] for i in order] + list(raw[spec.DEPTH:])


def with_head(raw: Sequence[str], head_ids: Sequence[str]) -> list[str]:
    """P0's raw list with its head replaced by a stored order of the same units (X1, X2)."""
    head = list(raw[: spec.DEPTH])
    if sorted(head_ids) != sorted(head):
        raise ValueError("a stored order is not a permutation of P0's head")
    return list(head_ids) + list(raw[spec.DEPTH:])


def finish(dataset: str, qid: str, units: Sequence[str]) -> list[str]:
    """BEIR drops a document whose id equals the query id (beir.run_config's ignore_identical_ids); then the cut at k."""
    if dataset == "fixture":
        return list(units)[: spec.K["fixture"]]
    return [d for d in units if d != qid][: spec.K["beir"]]


# ---------------------------------------------------------------- the LLM step of one query (from the cache)


class MissingKeys(RuntimeError):
    pass


def load_cache(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def by_key(rows: Sequence[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        out.setdefault(r["key"], r)
    return out


def query_prompts(method: str, dataset: str, variant: str, text: str, head: Sequence[str], unit_text: Callable[[str], str],
                  unit_path: Callable[[str], str | None]) -> list[str]:
    """The prompts of one query: one listwise prompt over the head, or one pointwise prompt per head unit."""
    passages = [spec.passage(dataset, variant, unit_path(u), unit_text(u)) for u in head]
    if method == "listwise":
        return [spec.build_prompt("listwise", text, passages)]
    return [spec.build_prompt("pointwise", text, [p]) for p in passages]


def read_query(method: str, reading: str, model: str, entries: Sequence[dict]) -> dict[str, Any]:
    """One query's order of the head and what the row counts about it, from its cached calls in head order (one for
    listwise, one per unit for pointwise; a unit whose prompt equals an earlier unit's shares that call)."""
    n = spec.DEPTH
    if method == "listwise":
        order, status = parse.listwise_reading(entries[0], reading, model)
        return {"order": order, "status": status, "kept": status not in ("permutation", "repaired"),
                "identity": status in ("permutation", "repaired") and order == list(range(n)),
                "truncated": entries[0].get("done_reason") == "length"}
    scores, statuses = [], []
    for e in entries:
        s, st = parse.pointwise_score(e, model)
        scores.append(s)
        statuses.append(st)
    kept = all(st in parse.POINTWISE_UNUSABLE for st in statuses)
    order = list(range(len(entries))) if kept else parse.pointwise_order(scores)
    return {"order": order, "status": "unusable" if kept else "scored", "kept": kept, "unit_statuses": statuses,
            "identity": (not kept) and order == list(range(len(entries))), "truncated": any(e.get("done_reason") == "length" for e in entries),
            "scores": scores}


def calls_of(entries: Sequence[dict]) -> list[dict]:
    """The distinct calls behind one query's entries (identical prompts were called once)."""
    seen, out = set(), []
    for e in entries:
        if e["key"] not in seen:
            seen.add(e["key"])
            out.append(e)
    return out


# ---------------------------------------------------------------- rows over one dataset


def llm_entries(row: dict[str, Any], dataset: str, queries: Sequence[dict], cache: dict[str, dict], unit_text, unit_path) -> dict[str, list[dict]]:
    """{qid: the row's cached calls in head order}, every prompt rebuilt and found by its key; a missing key stops."""
    out, missing = {}, []
    for q in queries:
        head = q["p0"][: spec.DEPTH]
        prompts = query_prompts(row["method"], dataset, row["variant"], q["text"], head, unit_text, unit_path)
        entries = []
        for p in prompts:
            key = spec.cache_key(row["model"], row["method"], p)
            if key not in cache:
                missing.append(f"{row['row']} {q['id']} {key[:16]}")
                continue
            entries.append(cache[key])
        out[q["id"]] = entries
    if missing:
        raise MissingKeys(f"{len(missing)} cache keys missing, e.g. {missing[:10]}")
    return out


def rank_rows(dataset: str, queries: Sequence[dict], rows: Sequence[str], llm: dict[str, dict[str, list[dict]]],
              m16_orders: dict[str, list[int]] | None = None) -> dict[str, Any]:
    """Per row, each query's finished list (in query order), each query's input (P0's raw head) and per-query reading
    records for the LLM rows."""
    lists: dict[str, list[list[str]]] = {}
    records: dict[str, list[dict]] = {}
    for name in rows:
        out, recs = [], []
        for q in queries:
            raw = q["p0"]
            if name == spec.P0:
                units = list(raw)
            elif name in REF_KEYS:
                units = with_head(raw, q[REF_KEYS[name]])
            elif name == spec.M16_ANCHOR:
                units = reorder(raw, (m16_orders or {})[q["id"]])
            else:
                meta = spec.LLM_ROW[name]
                rec = read_query(meta["method"], meta["reading"], meta["model"], llm[name][q["id"]])
                recs.append({"id": q["id"], **{k: v for k, v in rec.items() if k != "scores"}})
                units = reorder(raw, rec["order"])
            out.append(finish(dataset, q["id"], units))
        lists[name] = out
        if recs:
            records[name] = recs
    inputs = [list(q["p0"][: spec.DEPTH]) for q in queries]
    return {"lists": lists, "inputs": inputs, "records": records}


def _recall(retrieved: Sequence[str], relevant: Sequence[str]) -> float:
    rel = set(relevant)
    return len(rel & set(retrieved)) / len(rel) if rel else 0.0


def dedup_paths(units: Sequence[str], unit_path: Callable[[str], str]) -> list[str]:
    out: list[str] = []
    for u in units:
        p = unit_path(u)
        if p not in out:
            out.append(p)
    return out


def fixture_scores(gold, ranked: dict[str, Any], unit_path, n_files: int) -> dict[str, dict[str, list[float]]]:
    """Per row, per metric, one score per gold question (the file paths of the ranked chunks), plus input recall@20."""
    from app.eval.metrics import aggregate_retrieval

    out = {}
    for name, lists in ranked["lists"].items():
        rows = [{"id": q.id, "category": q.category, "relevant": q.relevant_ids(), "retrieved": dedup_paths(u, unit_path)} for q, u in zip(gold, lists)]
        per = aggregate_retrieval(rows, n_files=n_files).per_query
        scores = {m: [float(p[m]) for p in per] for m in spec.FIXTURE_METRICS if m != "input_recall@20"}
        scores["input_recall@20"] = [_recall(dedup_paths(inp, unit_path), q.relevant_ids()) for q, inp in zip(gold, ranked["inputs"])]
        out[name] = scores
    return out


def fixture_per_query(gold, lists: Sequence[Sequence[str]], unit_path, n_files: int) -> list[dict[str, float]]:
    """Every metric aggregate_retrieval gives per question (the reproduction compares every metric a sidecar has)."""
    from app.eval.metrics import aggregate_retrieval

    rows = [{"id": q.id, "category": q.category, "relevant": q.relevant_ids(), "retrieved": dedup_paths(u, unit_path)} for q, u in zip(gold, lists)]
    return aggregate_retrieval(rows, n_files=n_files).per_query


def fixture_retrieval(gold, lists: Sequence[Sequence[str]], subset: Sequence[int], unit_path, n_files: int) -> dict[str, Any]:
    """The rounded `retrieval` block of one scope, as small_rerankers.run_fixture writes it."""
    from app.eval.metrics import aggregate_retrieval

    rows = [{"id": gold[i].id, "category": gold[i].category, "relevant": gold[i].relevant_ids(), "retrieved": dedup_paths(lists[i], unit_path)}
            for i in subset]
    return aggregate_retrieval(rows, n_files=n_files).as_dict()


def beir_scores(qids: Sequence[str], qrels: dict[str, dict[str, int]], ranked: dict[str, Any]) -> dict[str, dict[str, list[float]]]:
    from app.eval.beir import graded_ndcg_at_k
    from app.eval.metrics import mrr_at_k, recall_at_k

    out = {}
    for name, lists in ranked["lists"].items():
        cols: dict[str, list[float]] = {m: [] for m in spec.BEIR_METRICS}
        for qid, ids, inp in zip(qids, lists, ranked["inputs"]):
            relevant = list(qrels[qid])
            cols["ndcg@10"].append(float(graded_ndcg_at_k(ids, qrels[qid], 10)))
            cols["recall@10"].append(float(recall_at_k(ids, relevant, 10)))
            cols["recall@100"].append(float(recall_at_k(ids, relevant, 100)))
            cols["mrr@10"].append(float(mrr_at_k(ids, relevant, 10)))
            cols["input_recall@20"].append(_recall(inp, relevant))
        out[name] = cols
    return out


def trec_sha256(name: str, qids: Sequence[str], lists: Sequence[Sequence[str]]) -> str:
    from app.eval.beir import BeirConfig, trec_run_text

    return hashlib.sha256(trec_run_text(BeirConfig(name=name, mode="hybrid"), dict(zip(qids, lists))).encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- the LLM and cost blocks (from the cache alone)


def _dist(values: Sequence[float], digits: int = 3) -> dict[str, float] | None:
    if not values:
        return None
    v = np.asarray(values, dtype=np.float64)
    return {"p50": round(float(np.percentile(v, 50)), digits), "p95": round(float(np.percentile(v, 95)), digits),
            "mean": round(float(v.mean()), digits)}


def fallback_label(records: Sequence[dict], n: int) -> str:
    """'fused order kept on 12 of 648 queries (partial chain 9, repeated id 3)'."""
    kept = [r for r in records if r["kept"]]
    counts: dict[str, int] = {}
    for r in kept:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    detail = ", ".join(f"{parse.STATUS_WORDS.get(s, s)} {c}" for s, c in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))
    return f"fused order kept on {len(kept)} of {n} queries" + (f" ({detail})" if detail else "")


def llm_block(name: str, records: Sequence[dict], per_query_entries: dict[str, list[dict]], cache_meta: dict | None,
              m46_agreement: dict | None = None) -> dict[str, Any]:
    """What a row records about its LLM: the model, think, the passage variant, the cache, parse statuses, fallbacks and
    their label, identity permutations, top 1 kept, the pointwise mode and unit statuses (and P27's M46 agreement)."""
    meta = spec.LLM_ROW[name]
    model = meta["model"]
    statuses: dict[str, int] = {}
    for r in records:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    block: dict[str, Any] = {
        "model": spec.MODELS[model]["name"], "digest": spec.MODELS[model]["digest"], "think": spec.THINK[model] if spec.THINK[model] is not None else "absent",
        "method": meta["method"], "reading": meta["reading"], "passage_variant": meta["variant"], "n_queries": len(records),
        "statuses": dict(sorted(statuses.items())), "fused_order_kept": sum(1 for r in records if r["kept"]),
        "fallback_label": fallback_label(records, len(records)), "identity_permutations": sum(1 for r in records if r["identity"]),
        "truncated_queries": sum(1 for r in records if r["truncated"]),
        "cache": cache_meta,
    }
    if meta["method"] == "listwise":
        block["top1_is_input_1"] = sum(1 for r in records if not r["kept"] and r["order"][0] == 0)
        if meta["model"] == spec.SECOND:
            block["effort"] = spec.THINK[model] if spec.THINK[model] is not None else "the model's default (no think key: probe rule iii)"
    else:
        units: dict[str, int] = {}
        for r in records:
            for st in r["unit_statuses"]:
                units[st] = units.get(st, 0) + 1
        block["pointwise_mode"] = spec.POINTWISE_MODE
        block["unit_statuses"] = dict(sorted(units.items()))
        block["calls"] = sum(len(calls_of(v)) for v in per_query_entries.values())
        if m46_agreement is not None:
            block["m46_agreement"] = m46_agreement
    if meta["role"] == "path":
        block["label"] = spec.PATH_LABEL
    if meta["role"] == "repaired":
        block["label"] = spec.REPAIRED_LABEL
    if meta["model"] == spec.MAIN and meta["method"] == "pointwise":
        block["label"] = spec.P27_LABEL + ("; " + spec.PATH_LABEL if meta["role"] == "path" else "")
    return block


def cost_block(per_query_entries: dict[str, list[dict]]) -> dict[str, Any]:
    """Per query: calls, prompt and generated tokens (reasoning included), LLM seconds as the sum of the query's sequential
    calls, GPU-seconds (LLM seconds x the GPUs the call held), and the GPU names."""
    calls, prompt, gen, secs, gpus_s, names, cached = [], [], [], [], [], set(), 0
    for entries in per_query_entries.values():
        cs = calls_of(entries)
        calls.append(len(cs))
        prompt.append(sum(int(e.get("prompt_eval_count") or 0) for e in cs))
        gen.append(sum(int(e.get("eval_count") or 0) for e in cs))
        s = sum(float(e.get("wall_ms") or 0.0) for e in cs) / 1000.0
        secs.append(s)
        gpus_s.append(sum(float(e.get("wall_ms") or 0.0) * int(e.get("n_gpus") or 1) for e in cs) / 1000.0)
        names.update(e.get("gpu") for e in cs if e.get("gpu"))
        cached += sum(int(e.get("prompt_eval_cached_count") or 0) for e in cs)
    return {"calls_per_query": _dist(calls, 2), "prompt_tokens_per_query": _dist(prompt, 1), "generated_tokens_per_query": _dist(gen, 1),
            "llm_s_per_query": _dist(secs, 3), "gpu_s_per_query": _dist(gpus_s, 3), "gpu": sorted(names),
            "prompt_eval_cached_tokens": cached,
            "note": "pointwise calls of one query share a prompt prefix, so Ollama's prompt cache makes their latency depend on call order"}


def cost_ratios(cost: dict[str, Any], dataset: str, ce_timing: Sequence[dict]) -> dict[str, Any]:
    """LLM p50 seconds per query over X1's and X2's p50 per query, within one GPU type (ce_timing.json): the generation
    step's dev-list entry for this dataset and GPU, else the parents step's."""
    out = {}
    for gpu in cost.get("gpu") or []:
        cands = [e for e in ce_timing if e.get("gpu") == gpu and e.get("dataset") == dataset]
        cands.sort(key=lambda e: (e.get("step") != "generate", str(e.get("job"))))
        if not cands or not cost.get("llm_s_per_query"):
            continue
        e = cands[0]
        llm_ms = cost["llm_s_per_query"]["p50"] * 1000.0
        out[gpu] = {"ce_timing": {"job": e.get("job"), "step": e.get("step")}, "x1_ms_p50": e["x1"]["p50"], "x2_ms_p50": e["x2"]["p50"],
                    "llm_over_x1": round(llm_ms / e["x1"]["p50"], 1) if e["x1"]["p50"] else None,
                    "llm_over_x2": round(llm_ms / e["x2"]["p50"], 1) if e["x2"]["p50"] else None}
    return out


def m46_agreement(entries: dict[str, list[dict]], m46_rows: Sequence[dict]) -> dict[str, Any]:
    """Leakage risk 9: for every P27 call whose prompt sha256 equals an M46 grader prompt's, how often the first word of the
    reply agrees with M46's (agreement, not equality: the context length and the logprob fields differ)."""
    from app.eval.llm_query_parse import parse_grade

    theirs = {r["prompt_sha256"]: r for r in m46_rows if r.get("kind") == "grade" and not r.get("same_prompt_as")}
    same = agree = 0
    for es in entries.values():
        for e in calls_of(es):
            t = theirs.get(e.get("prompt_sha256"))
            if t is None:
                continue
            same += 1
            mine = parse.binary_reply(e.get("reply"))
            word = parse_grade(t.get("reply"))[0]
            agree += int(mine is not None and word is not None and mine == (1 if word == "yes" else 0))
    return {"prompts_also_in_m46": same, "first_word_agrees": agree, "label": spec.P27_LABEL}


# ---------------------------------------------------------------- the reproduction readings (P0, X1, X2 only)


def _equal_scores(a: Sequence[float], b: Sequence[float]) -> bool:
    return len(a) == len(b) and all(abs(float(x) - float(y)) <= spec.REPRO_ABS_TOL for x, y in zip(a, b))


def _n_differ(a: Sequence[float], b: Sequence[float]) -> int:
    return sum(1 for x, y in zip(a, b) if abs(float(x) - float(y)) > spec.REPRO_ABS_TOL)


def readings(*, dataset: str, ids: Sequence[str], scores: dict[str, dict[str, list[float]]], lists: dict[str, list[list[str]]],
             m43_sidecar: dict, m43_blob: dict, m46_parents: dict[str, dict], gpu: str, x2_means: dict[str, dict] | None = None) -> dict[str, Any]:
    """The Reproduction gates of one dataset. `scores` holds every metric the M43 sidecar has, per query; `x2_means`
    (fixture) maps each M43 scope to X2's recomputed retrieval block; on BEIR the means are rounded from `scores`."""
    if list(m43_sidecar["ids"]) != list(ids):
        raise ValueError(f"{dataset}: the M43 sidecar's ids are not the parents' ids")
    p0x1: dict[str, Any] = {"checks": []}
    scores_equal, hashes_equal, n_hash = True, True, 0
    for name, field in ((spec.P0, "p0_sha256"), (spec.X1, "p1_sha256")):
        side = m43_sidecar["scores"][name]
        differ = {m: _n_differ(side[m], scores[name][m]) for m in m43_sidecar["metrics"]}
        eq = all(v == 0 for v in differ.values())
        mine = [list_sha256(lst) for lst in lists[name]]
        hdiff = sum(1 for q, h in zip(ids, mine) if (m46_parents.get(q) or {}).get(field) != h)
        p0x1["checks"].append({"row": name, "scores_equal": eq, "queries_differ": {m: v for m, v in differ.items() if v}, "hash_target": field,
                               "queries_ordered_differently": hdiff})
        scores_equal &= eq
        hashes_equal &= hdiff == 0
        n_hash = max(n_hash, hdiff)
    if not scores_equal:
        p0x1["reading"] = "withheld"
    elif not hashes_equal:
        p0x1["reading"] = f"reproduces in every metric; near-tied units ordered differently in {n_hash} queries"
    else:
        p0x1["reading"] = "reproduces"
    p0x1["withheld"] = p0x1["reading"] == "withheld"
    # X2: every rounded mean, the whole-run hash where M43 recorded one, the per-query nDCG@10 count
    x2: dict[str, Any] = {}
    side = m43_sidecar["scores"][spec.X2]
    x2["ndcg_queries_differ"] = _n_differ(side["ndcg@10"], scores[spec.X2]["ndcg@10"])
    if dataset == "fixture":
        diffs = {}
        for scope in spec.FIXTURE_SCOPES:
            committed = next(r for r in m43_blob[scope]["results"] if r["config"] == spec.X2)["retrieval"]
            mine = (x2_means or {})[scope]
            diffs.update({f"{scope}.{k}": [committed.get(k), mine.get(k)] for k in set(committed) | set(mine) if committed.get(k) != mine.get(k)})
        x2["means_equal"] = not diffs
        x2["means_differ"] = diffs
        x2["ranking_equal"] = None  # M43 recorded no fixture ranking hash
    else:
        committed_row = next(r for r in m43_blob["results"] if r["config"] == spec.X2)
        committed = {k: v for k, v in committed_row["retrieval"].items() if k != "n_queries"}
        mine = {m: round(sum(scores[spec.X2][m]) / len(ids), 4) for m in committed}
        x2["means_equal"] = committed == mine
        x2["means_differ"] = {m: [committed[m], mine[m]] for m in committed if committed[m] != mine[m]}
        want = committed_row.get("ranking_sha256")
        x2["ranking_equal"] = (trec_sha256(spec.X2, ids, lists[spec.X2]) == want) if want else None
    m43_gpu = (m43_blob.get("device") or {}).get("device_name")
    if not x2["means_equal"]:
        x2["reading"] = "withheld"
    elif x2["ndcg_queries_differ"] == 0 and x2["ranking_equal"] in (True, None) and all(
            _equal_scores(side[m], scores[spec.X2][m]) for m in m43_sidecar["metrics"]):
        x2["reading"] = "reproduces"
    else:
        x2["reading"] = "labelled"
        x2["label"] = spec.X2_LABEL.format(gpu=gpu, m43_gpu=m43_gpu, n=x2["ndcg_queries_differ"])
    x2["withheld"] = x2["reading"] == "withheld"
    x2["gpu"], x2["m43_gpu"] = gpu, m43_gpu
    return {"dataset": dataset, "n_queries": len(ids), "p0_x1": p0x1, "x2": x2}


def withheld_for(repro: dict | None, dataset: str, ref_key: str) -> bool:
    """Whether the cells vs reference `ref_key` (P0, X1 or X2) on `dataset` are withheld by the reproduction readings."""
    entry = ((repro or {}).get("datasets") or {}).get(dataset)
    if entry is None:
        return False
    if entry["p0_x1"]["withheld"]:
        return True
    return ref_key == "X2" and entry["x2"]["withheld"]


# ---------------------------------------------------------------- the results file


def build_results(*, family: str, dataset: str, ids: Sequence[str], scores: dict[str, dict[str, list[float]]], ranked: dict[str, Any],
                  header: dict[str, Any], llm: dict[str, dict], cost: dict[str, dict], not_run: dict[str, str],
                  categories: Sequence[str] | None = None, held_tune: tuple[list[int], list[int]] | None = None) -> tuple[dict, dict]:
    """(the results blob, its per-query sidecar). Every row of the family that was scored, every declared comparison
    whose two rows are present, every scope; nothing read at read time (outcomes, answers, q-values) is stored."""
    from app.eval import llm_query_bar as qb

    metrics = spec.FIXTURE_METRICS if dataset == "fixture" else spec.BEIR_METRICS
    names = [r for r in spec.family_rows(family, dataset) if r in scores]
    pairs = [p for p in spec.family_pairs(family, dataset) if p[0] in scores and p[1] in scores]
    if dataset == "fixture":
        tune, held = held_tune
        scopes = {"held_out": list(held), "tune": list(tune), "all_questions": list(range(len(ids)))}
    else:
        scopes = {"test": list(range(len(ids)))}
    blob: dict[str, Any] = {"schema": SCHEMA, "family": family, "dataset": dataset, **header}
    rows = []
    for name in spec.family_rows(family, dataset):
        if name not in scores:
            continue
        row: dict[str, Any] = {"config": name, "ranking_sha256": trec_sha256(name, ids, ranked["lists"][name])}
        if name in llm:
            row["llm"] = llm[name]
        if name in cost:
            row["cost"] = cost[name]
        if name == spec.M16_ANCHOR:
            row["label"] = spec.M16_LABEL
        if family != "main" and name == spec.L27:
            row["pairing_only"] = "re-scored from its cache for pairing; its comparisons vs the references are in the main file"
        rows.append(row)
    blob["rows"] = rows
    blob["not_run"] = {k: v for k, v in not_run.items() if k in spec.family_rows(family, dataset)}
    blob["scopes"] = {s: qb.scope_blocks(scores, subset, names, pairs, metrics) for s, subset in scopes.items()}
    blob["n_intervals"] = qb.count_intervals(blob)
    blob["does_not_show"] = list(spec.DOES_NOT_SHOW)
    sidecar = {"schema": SIDECAR_SCHEMA,
               "about": "per-query scores of the results file with the same name (.json), unrounded: `make llm-rerank-rescore` recomputes "
                        "every interval, mean and verdict of its scopes from them",
               "git_sha": blob.get("git_sha"), "timestamp": blob.get("timestamp"), "family": family, "dataset": dataset,
               "metrics": list(metrics), "ids": list(ids), **({"categories": list(categories)} if categories is not None else {}),
               "scopes": scopes, "scores": {n: scores[n] for n in names}}
    return blob, sidecar


def m16_check(root: Path, gold, queries: Sequence[dict], unit_path, unit_text, n_files: int) -> tuple[dict[str, list[int]] | None, dict[str, Any]]:
    """The M16 anchor (fixture): its stored completions read by M16's reader (rankgpt.read_permutation of the raw reply),
    reported only if M16's hybrid and listwise means over all 136 re-derive exactly from M52's P0 and q001's 20
    passages in M16's stored prompt equal those built from M52's P0 top 20 (M16's passage: path + text[:280])."""
    from app.retrieval.rankgpt import PASSAGE_CHARS, listwise_prompt, read_permutation

    m16 = json.loads((root / spec.M16_FILE).read_text())
    lw = m16["listwise"]
    completions = {e["id"]: e["completion"] for e in lw["completions"]}
    orders = {q["id"]: read_permutation(completions.get(q["id"]), spec.DEPTH).order for q in queries}
    committed = {r["config"]: r["retrieval"] for r in m16["all_questions"]["results"]}
    every = list(range(len(gold)))
    p0_lists = [finish("fixture", q["id"], q["p0"]) for q in queries]
    anchor_lists = [finish("fixture", q["id"], reorder(q["p0"], orders[q["id"]])) for q in queries]
    mine = {spec.M16_ROWS[0]: fixture_retrieval(gold, p0_lists, every, unit_path, n_files),
            spec.M16_ROWS[1]: fixture_retrieval(gold, anchor_lists, every, unit_path, n_files)}
    means_ok = all(committed.get(n) == mine[n] for n in spec.M16_ROWS)
    ex = lw.get("example_prompt") or {}
    q = next((x for x in queries if x["id"] == ex.get("id")), None)
    passages_ok = False
    if q is not None:
        built = listwise_prompt(q["text"], [f"{unit_path(u)}\n{(unit_text(u) or '')[:PASSAGE_CHARS]}" for u in q["p0"][: spec.DEPTH]])
        passages_ok = built == ex.get("prompt")
    record = {"means_rederive": means_ok, "example_passages_equal": passages_ok, "example_id": ex.get("id"),
              "m16_means": {n: (committed.get(n) or {}).get("ndcg@10") for n in spec.M16_ROWS},
              "m52_means": {n: mine[n].get("ndcg@10") for n in spec.M16_ROWS}, "parse": lw.get("parse")}
    return (orders if means_ok and passages_ok else None), record


# ---------------------------------------------------------------- the parents file, the fixture and BEIR context, the reproduce step


def load_parents(root: Path) -> dict[str, Any]:
    path = root / PARENTS
    if not path.exists():
        raise FileNotFoundError(f"{PARENTS} is missing (make llm-rerank-parents writes it)")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- the fixture and BEIR context (CPU, no torch)


class FixtureData:
    """The fixture's chunks (path and text by chunk id), the gold and the file count; no torch."""

    def __init__(self, root: Path):
        from app.eval.corpus import load_manifest
        from app.eval.gold import load_gold
        from app.eval.index_loader import load_chunks_with_report

        chunks, _ = load_chunks_with_report(root / "bench" / "corpus" / "files", strategy="auto", mtimes="manifest")
        self.by_id = {c.chunk_id: c for c in chunks}
        self.gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
        self.n_files = load_manifest(root / "bench" / "corpus" / "MANIFEST.json")["n_files"]

    def text(self, u: str) -> str:
        return self.by_id[u].text

    def path(self, u: str) -> str:
        return self.by_id[u].path


def unit_accessors(root: Path, data_dir: Path, dataset: str):
    """(unit_text, unit_path, fixture data or None)."""
    if dataset == "fixture":
        fx = FixtureData(root)
        return fx.text, fx.path, fx
    from app.eval.beir import load_corpus

    corpus = load_corpus(Path(data_dir) / dataset)
    return (lambda u: corpus[u]), (lambda u: None), None


# ---------------------------------------------------------------- reproduce (CPU; a named qrels reader; no LLM output)


def reproduce_command(root: Path, data_dir: Path, datasets: Sequence[str] = spec.DATASETS) -> dict[str, Any]:
    """bench/llm_rerank/reproduction.json from parents.json.gz: the Reproduction gates of P0, X1 and X2 per dataset."""
    from app.eval import per_question
    from app.eval.rerank_arms import split_questions

    parents = load_parents(root)
    with gzip.open(root / spec.M46_PARENTS, "rt", encoding="utf-8") as fh:
        m46 = json.load(fh)
    out: dict[str, Any] = {"about": "the Reproduction gates (make llm-rerank-reproduce), decided before D1 and final for attempt 1",
                           "rules": spec.REPRODUCTION_GATES, "tolerance": spec.REPRO_ABS_TOL, "gpu": parents.get("gpu"), "datasets": {}}
    for dataset in datasets:
        test = parents["datasets"][dataset]["test"]
        ids = [q["id"] for q in test]
        names = (spec.P0, spec.X1, spec.X2)
        lists = {spec.P0: [finish(dataset, q["id"], q["p0"]) for q in test],
                 spec.X1: [finish(dataset, q["id"], with_head(q["p0"], q["x1"])) for q in test],
                 spec.X2: [finish(dataset, q["id"], with_head(q["p0"], q["x2"])) for q in test]}
        m43_blob = json.loads((root / spec.M43_FILES[dataset]).read_text())
        m43_side = json.loads(per_question.sidecar_path(root / spec.M43_FILES[dataset]).read_text())
        m46q = {q["id"]: q for q in m46[dataset]["queries"]}
        if dataset == "fixture":
            fx = FixtureData(root)
            if [q.id for q in fx.gold] != ids:
                raise RuntimeError("fixture: parents ids are not the gold order")
            per = {n: fixture_per_query(fx.gold, lists[n], fx.path, fx.n_files) for n in names}
            scores = {n: {m: [float(p[m]) for p in per[n]] for m in m43_side["metrics"]} for n in names}
            tune, held = split_questions(fx.gold)
            subsets = {"held_out": held, "tune": tune, "all_questions": list(range(len(ids)))}
            x2_means = {s: fixture_retrieval(fx.gold, lists[spec.X2], sub, fx.path, fx.n_files) for s, sub in subsets.items()}
        else:
            from app.eval import beir

            _, _, qrels = beir.load_beir(Path(data_dir) / dataset, "test")
            ranked = {"lists": lists, "inputs": [q["p0"][: spec.DEPTH] for q in test]}
            scores = beir_scores(ids, qrels, ranked)
            x2_means = None
        out["datasets"][dataset] = readings(dataset=dataset, ids=ids, scores=scores, lists=lists, m43_sidecar=m43_side, m43_blob=m43_blob,
                                                 m46_parents=m46q, gpu=parents.get("gpu"), x2_means=x2_means)
    out["parents_sha256"] = hashlib.sha256((root / PARENTS).read_bytes()).hexdigest()
    return out


# ---------------------------------------------------------------- scoring (make bench-llm-rerank; CPU)

def _row_cache(root: Path, dataset: str, row: dict[str, Any]) -> tuple[dict[str, dict] | None, dict | None]:
    rel = cache_file(dataset, row["method"], row["model"], row["variant"])
    path = root / rel
    if not path.exists():
        return None, None
    rows = load_cache(path)
    return by_key(rows), {"file": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _m46_rows(root: Path, dataset: str) -> list[dict]:
    path = root / "bench" / "llm_query" / f"{dataset}.qwen3.5-27b.jsonl.gz"
    return load_cache(path) if path.exists() else []


def llm_rows_for(family: str, dataset: str) -> list[dict[str, Any]]:
    rows = set(spec.family_rows(family, dataset))
    return [r for r in spec.LLM_ROWS if r["row"] in rows]


def blocks_for(root: Path, dataset: str, row: dict[str, Any], records: Sequence[dict], entries: dict[str, list[dict]], cache_meta: dict | None,
               ce_timing: Sequence[dict]) -> dict[str, Any]:
    """A row's llm and cost blocks (the same function at scoring and at --rescore)."""
    agree = m46_agreement(entries, _m46_rows(root, dataset)) if (row["model"] == spec.MAIN and row["method"] == "pointwise") else None
    cost = cost_block(entries)
    cost["vs_rerankers"] = cost_ratios(cost, dataset, ce_timing)
    return {"llm": llm_block(row["row"], records, entries, cache_meta, agree), "cost": cost}


def _ce_timing(root: Path) -> list[dict]:
    p = root / CE_TIMING
    return json.loads(p.read_text()) if p.exists() else []


def score_command(root: Path, family: str, dataset: str, data_dir: Path, out: Path, cuts: dict[str, str]) -> int:
    """One results file: every row of the family that is merged (a cut row recorded, never scored), the reproduction
    readings recomputed and compared with reproduction.json (a difference stops), every interval, the LLM and cost
    blocks, the sidecar."""
    from app.eval import per_question
    from app.eval.provenance import command_line, git_state, run_provenance

    started = git_state(root)
    parents = load_parents(root)
    test = parents["datasets"][dataset]["test"]
    ids = [q["id"] for q in test]
    unit_text, unit_path, fx = unit_accessors(root, data_dir, dataset)
    repro_committed = json.loads((root / REPRODUCTION).read_text())
    again = reproduce_command(root, data_dir, [dataset])["datasets"][dataset]
    if again != repro_committed["datasets"][dataset]:
        raise SystemExit(f"{dataset}: the reproduction readings recomputed now differ from {REPRODUCTION}")
    not_run = dict(cuts)
    entries_by_row, records_meta = {}, {}
    for row in llm_rows_for(family, dataset):
        if row["row"] in not_run:
            continue
        cache, meta = _row_cache(root, dataset, row)
        if cache is None:
            raise SystemExit(f"{row['row']}: {cache_file(dataset, row['method'], row['model'], row['variant'])} is not merged (cut it formally)")
        if all(e.get("error") for e in cache.values()):
            not_run[row["row"]] = "not run (request rejected: " + str(next(iter(cache.values())).get("error"))[:160] + ")"
            continue
        entries_by_row[row["row"]] = llm_entries(row, dataset, test, cache, unit_text, unit_path)
        records_meta[row["row"]] = meta
    m16_orders, m16_record = None, None
    rows = [r for r in spec.family_rows(family, dataset) if r not in not_run]
    if spec.M16_ANCHOR in rows:
        m16_orders, m16_record = m16_check(root, fx.gold, test, unit_path, unit_text, fx.n_files)
        if m16_orders is None:
            not_run[spec.M16_ANCHOR] = f"not reported: the M16 checks failed ({json.dumps(m16_record)})"
            rows.remove(spec.M16_ANCHOR)
    ranked = rank_rows(dataset, test, rows, entries_by_row, m16_orders)
    if dataset == "fixture":
        from app.eval.rerank_arms import split_questions

        if [q.id for q in fx.gold] != ids:
            raise SystemExit("fixture: parents ids are not the gold order")
        scores = fixture_scores(fx.gold, ranked, unit_path, fx.n_files)
        held_tune = split_questions(fx.gold)
        categories = [q.category for q in fx.gold]
    else:
        from app.eval import beir

        _, _, qrels = beir.load_beir(Path(data_dir) / dataset, "test")  # scoring: a named qrels reader
        scores = beir_scores(ids, qrels, ranked)
        held_tune, categories = None, None
    timing = _ce_timing(root)
    llm, cost = {}, {}
    for row in llm_rows_for(family, dataset):
        if row["row"] in ranked["records"]:
            b = blocks_for(root, dataset, row, ranked["records"][row["row"]], entries_by_row[row["row"]], records_meta[row["row"]], timing)
            llm[row["row"]], cost[row["row"]] = b["llm"], b["cost"]
    decl_path = root / DECLARATION
    from app.eval.provenance import git_sha

    header = {"git_sha": git_sha(root), **run_provenance(root=root, started=started), "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
              "attempt": spec.ATTEMPT, "declaration": json.loads(decl_path.read_text()) if decl_path.exists() else None,
              "reproduction": repro_committed["datasets"][dataset], "m16_anchor_check": m16_record,
              "parents_sha256": hashlib.sha256((root / PARENTS).read_bytes()).hexdigest(),
              "spec": {"bar": spec.BAR, "request": spec.REQUEST, "num_predict": spec.NUM_PREDICT, "think": {k: v if v is not None else "absent" for k, v in spec.THINK.items()},
                       "pointwise_mode": spec.POINTWISE_MODE, "num_ctx_sent": spec.NUM_CTX_SENT, "normalise_steps": list(parse.NORMALISE_STEPS),
                       "depth": spec.DEPTH, "k": spec.K, "models": spec.MODELS, "rerank_shape": spec.RERANK_SHAPE, "reranker_revisions": spec.RERANKER_REVISIONS},
              "n_queries": len(ids), "split": "test" if dataset != "fixture" else "gold (136): held_out, tune, all_questions"}
    blob, sidecar = build_results(family=family, dataset=dataset, ids=ids, scores=scores, ranked=ranked, header=header, llm=llm, cost=cost,
                                       not_run=not_run, categories=categories, held_tune=held_tune)
    out = out if out.is_absolute() else root / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(blob, indent=2) + "\n")
    per_question.write(per_question.sidecar_path(out), sidecar)
    scope = blob["scopes"][spec.BAR_SCOPE[dataset]]
    from app.eval.llm_query_bar import fmt_block

    for c in scope["comparisons"]:
        print(f"{c['kind']:12s} {c['row']} - {c['other']}: {fmt_block(c)} {c['verdict']} (changed {c['n_changed']})")
    print(f"wrote {out}")
    return 0


def blocks_from_cache(root: Path, blob: dict) -> dict[str, dict[str, Any]]:
    """Every LLM row's llm and cost blocks recomputed from bench/llm_rerank and parents.json.gz, grouping the cache rows by
    query (no dataset, no prompt rebuilt): --res"""
    dataset, family = blob["dataset"], blob["family"]
    test = load_parents(root)["datasets"][dataset]["test"]
    present = {r["config"] for r in blob.get("rows") or []}
    timing = _ce_timing(root)
    out = {}
    for row in llm_rows_for(family, dataset):
        if row["row"] not in present:
            continue
        rel = cache_file(dataset, row["method"], row["model"], row["variant"])
        rows = load_cache(root / rel)
        meta = {"file": rel, "sha256": hashlib.sha256((root / rel).read_bytes()).hexdigest()}
        grouped: dict[str, list[dict]] = {}
        for r in rows:
            grouped.setdefault(r["qid"], []).append(r)
        entries = {}
        for q in test:
            es = grouped.get(q["id"], [])
            if row["method"] == "pointwise":
                pos = {u: i for i, u in enumerate(q["p0"][: spec.DEPTH])}
                es = sorted(es, key=lambda r: pos[r["unit"]])
            entries[q["id"]] = es
        records = [{"id": q["id"], **{k: v for k, v in read_query(row["method"], row["reading"], row["model"], entries[q["id"]]).items() if k != "scores"}}
                   for q in test]
        out[row["row"]] = blocks_for(root, dataset, row, records, entries, meta, timing)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--family", choices=spec.FAMILIES, required=True)
    p.add_argument("--dataset", choices=spec.DATASETS, required=True)
    p.add_argument("--data-dir", type=Path, default=ROOT / "bench" / "external")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cut", default="", help="';'-separated '<row>=<reason>' for rows formally cut or not run (recorded, never scored)")
    args = p.parse_args(argv)
    cuts = dict(x.split("=", 1) for x in args.cut.split(";") if "=" in x)
    return score_command(ROOT, args.family, args.dataset, args.data_dir, args.out, cuts)


if __name__ == "__main__":
    raise SystemExit(main())
