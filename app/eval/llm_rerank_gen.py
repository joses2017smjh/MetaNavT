"""M52, part (e): the plumbing. The X2 loader, the parents job, the reproduce step, the worklists, the Ollama request,
the resumable generation, the merge into bench/llm_rerank, the scoring pre-flight, the probe report and its mechanical
rules, the declaration and the check.

    python -m app.eval.llm_rerank_gen parents --data-dir <beir> --out-dir <work>        (make llm-rerank-parents; GPU; no qrels)
    python -m app.eval.llm_rerank_gen reproduce --data-dir <beir>                         (make llm-rerank-reproduce; CPU; a named qrels reader)
    python -m app.eval.llm_rerank_gen declare --d0 SHA --d1 SHA --probe-b ... --reproduce-sha SHA --reproduce-job ID   (make llm-rerank-declare)
    python -m app.eval.llm_rerank_gen worklist --data-dir <beir> --work <work>            (make llm-rerank-worklist; CPU; no qrels)
    python -m app.eval.llm_rerank_gen generate --dataset D --method M --model T ...       (make llm-rerank-generate; Ollama only)
    python -m app.eval.llm_rerank_gen merge --data-dir <beir> --work <work>               (make llm-rerank-merge; CPU)
    python -m app.eval.llm_rerank_gen score --family F --dataset D --data-dir <beir> --out <results> [--cut ...]
                                                                                          (make bench-llm-rerank: the pre-flight, then part (d)'s scoring)
    python -m app.eval.llm_rerank_gen probe-report --work <work>                          (the probe: dev queries, no qrels, no metric)
    python -m app.eval.llm_rerank_gen check                                               (make llm-rerank-check)
    python -m app.eval.llm_rerank_gen time-rerankers --dataset D ...                      (X1 and X2 on the dev lists, before ollama serve)

Only the query text and the unit passages reach a prompt; prompts are rebuilt from parents.json.gz, the query text and
the passages, and stored only as sha256. The worklist and generation never open qrels.
"""

from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.eval import llm_rerank as core
from app.eval import llm_rerank_parse as parse
from app.eval import llm_rerank_spec as spec
from app.eval.llm_query_gen import post_generate, read_jsonl, shard_queries, write_gz
from app.eval.llm_rerank import load_parents, reproduce_command, unit_accessors

ROOT = Path(__file__).resolve().parents[2]
RETRIES = 2
MAX_CONSECUTIVE_FAILURES = 10
PARTS = {"a": "app/eval/llm_rerank_spec.py", "b": "app/eval/llm_rerank_parse.py", "c": "app/eval/llm_rerank_bar.py", "d": "app/eval/llm_rerank.py"}
PINNED_ELSEWHERE = ("app/retrieval/rankgpt.py", "app/eval/llm_query_spec.py", "app/eval/llm_query_parse.py", "app/eval/llm_query_bar.py",
                    "app/eval/llm_query_arms.py", "app/eval/llm_query_gen.py")
MUTABLE_B = ("NORMALISE_STEPS",)
CACHE_BYTES_STOP = 8 * 1024 * 1024


# ---------------------------------------------------------------- the rerankers (X1 through M46's loader; X2 pinned here)


def _load_mxbai_reranker(device: str = "auto", *, revision_of=None, loader=None, check=None):
    """mxbai-rerank-large-v2 at the served shape (fp32, max_length 512). Its cached revision must be the one pinned in
    llm_rerank_spec.RERANKER_REVISIONS before anything loads; then M41's load-and-score check. Returns (score(query,
    texts), revision, info) as llm_query_arms._load_bge_reranker does."""
    from app.eval.provenance import hf_revision, model_device

    revision_of = revision_of or hf_revision
    model_id = spec.RERANKER_MODELS["X2"]
    rev = revision_of(model_id)
    pinned = spec.RERANKER_REVISIONS["mxbai-rerank-large-v2"]
    if rev != pinned:
        raise RuntimeError(f"mxbai-rerank-large-v2: cached revision {rev}, pinned {pinned}")
    if loader is None:
        from app.retrieval.rerank import get_cross_encoder as loader
    if check is None:
        from app.eval.models_2026 import check_reranker as check
    from app.retrieval.rerank import cross_encoder_provenance, cross_encoder_scores

    model = loader(model_id, precision=spec.RERANK_SHAPE["precision"], max_length=spec.RERANK_SHAPE["max_length"],
                   device=None if device == "auto" else device, raise_errors=True)
    info = {"model": model_id, "revision": rev, "device": model_device(model), **cross_encoder_provenance(model),
            "load_and_score": check(model, "mxbai-rerank-large-v2"), "shape": spec.RERANK_SHAPE, **architecture(model_id)}

    def score(query: str, texts: list[str]) -> list[float]:
        return cross_encoder_scores(model, [(query, t) for t in texts])

    return score, rev, info


def architecture(model_id: str) -> dict[str, Any]:
    """config.json's architecture and the parameter count summed from the safetensors header (no weights read)."""
    import struct

    try:
        from huggingface_hub import snapshot_download

        snap = Path(snapshot_download(model_id, local_files_only=True))
    except Exception:  # noqa: BLE001 - recorded as unknown, the load above is the check that matters
        return {"architecture": None}
    cfg = json.loads((snap / "config.json").read_text())
    total = 0
    for f in sorted(snap.glob("*.safetensors")):
        with f.open("rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for k, v in header.items():
            if k != "__metadata__":
                total += int(np.prod(v["shape"])) if v["shape"] else 1
    return {"architecture": {"architectures": cfg.get("architectures"), "num_hidden_layers": cfg.get("num_hidden_layers"),
                             "hidden_size": cfg.get("hidden_size"), "parameters": total}}


def _load_x1(device: str = "auto"):
    from app.eval.llm_query_arms import _load_bge_reranker

    return _load_bge_reranker(device)


# ---------------------------------------------------------------- the parents job (GPU; no qrels)


def query_ids(root: Path) -> dict[str, Any]:
    return json.loads((root / spec.DEV_IDS).read_text())


EXPECTED_N = {"fixture": {"test": 136, "dev": 20}, "scifact": {"test": 300, "dev": 20}, "fiqa": {"test": 648, "dev": 20}}


def _sync() -> None:
    try:
        import torch
    except ImportError:  # the login venv (tests): nothing to wait for
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _time_rerank(backend, query: str, units: list[str]) -> tuple[list[str], float]:
    _sync()
    t0 = time.perf_counter()
    ranked = [u for u, _ in backend.rerank(query, list(units))]
    _sync()
    return ranked, (time.perf_counter() - t0) * 1000.0


def _ms(samples: Sequence[float]) -> dict[str, float]:
    v = np.asarray(samples, dtype=np.float64)
    return {"p50": round(float(np.percentile(v, 50)), 3), "p95": round(float(np.percentile(v, 95)), 3), "mean": round(float(v.mean()), 3)}


def build_backends(root: Path, data_dir: Path, dataset: str, device: str = "auto"):
    """(P0/X1 backend, X2 backend, reranker infos): the same first stage, each reranker revision-checked and
    load-and-score checked, scoring exactly the strings M43 and M46 score (by_id[u].text; corpus[u])."""
    from app.eval import llm_query_arms as arms

    s1, rev1, info1 = _load_x1(device)
    s2, rev2, info2 = _load_mxbai_reranker(device)
    if rev1 != spec.RERANKER_REVISIONS["bge-reranker-v2-m3"]:
        raise RuntimeError(f"bge-reranker-v2-m3 revision {rev1}")
    if dataset == "fixture":
        from app.eval.harness import BGE_SMALL
        from app.eval.index_loader import build_index

        arms._check_embedder_revision(BGE_SMALL)
        index = build_index(root / "bench" / "corpus" / "files", embedder_name=BGE_SMALL, retrieve_k=spec.K["fixture"], enable_router=False,
                            enable_rerank=False, mtimes="manifest")
        b1 = arms.FixtureBackend(index, lambda q, units: s1(q, [index.by_id[u].text for u in units]))
        b2 = arms.FixtureBackend(index, lambda q, units: s2(q, [index.by_id[u].text for u in units]))
        return b1, b2, {"X1": info1, "X2": info2}
    from app.eval import beir

    arms._check_embedder_revision("st:BAAI/bge-small-en-v1.5")
    corpus = beir.load_corpus(Path(data_dir) / dataset)
    engine = beir.Engine(beir.chunks_from_corpus(corpus), cache_dir=Path(data_dir) / "cache", device=device)
    b1 = arms.BeirBackend(engine, corpus, lambda q, units: s1(q, [corpus[u] for u in units]))
    b2 = arms.BeirBackend(engine, corpus, lambda q, units: s2(q, [corpus[u] for u in units]))
    return b1, b2, {"X1": info1, "X2": info2}


def dataset_texts(root: Path, data_dir: Path, dataset: str, ids: Sequence[str]) -> dict[str, str]:
    from app.eval.llm_query_gen import fixture_queries, load_queries

    return fixture_queries(root, ids) if dataset == "fixture" else load_queries(Path(data_dir) / dataset, ids)


def run_parents_dataset(root: Path, dataset: str, b1, b2, texts_test: dict[str, str], texts_dev: dict[str, str], gpu: str) -> dict[str, Any]:
    """One dataset's parents: dev P0 only; test P0 raw, X1's and X2's orders of P0's head (each timed per query after
    one warm-up), the finished lists' hashes. A plumbing fault (counts, head size, id order) raises."""
    out: dict[str, Any] = {"test": [], "dev": []}
    for qid, text in texts_dev.items():
        raw = b1.first_stage(text, None)
        if len(raw) < spec.DEPTH:
            raise RuntimeError(f"{dataset} dev {qid}: P0 has {len(raw)} units")
        out["dev"].append({"id": qid, "text": text, "p0": raw})
    first = next(iter(texts_test.items()))
    for b in (b1, b2):  # one warm-up per reranker on this GPU, not timed
        b.rerank(first[1], b1.first_stage(first[1], None)[: spec.DEPTH])
    t1, t2 = [], []
    for qid, text in texts_test.items():
        raw = b1.first_stage(text, None)
        if len(raw) < spec.DEPTH:
            raise RuntimeError(f"{dataset} {qid}: P0 has {len(raw)} units")
        head = raw[: spec.DEPTH]
        x1, ms1 = _time_rerank(b1, text, head)
        x2, ms2 = _time_rerank(b2, text, head)
        t1.append(ms1)
        t2.append(ms2)
        entry = {"id": qid, "text": text, "p0": raw, "x1": x1, "x2": x2, "x1_ms": round(ms1, 3), "x2_ms": round(ms2, 3)}
        for key, units in (("p0", raw), ("x1", core.with_head(raw, x1)), ("x2", core.with_head(raw, x2))):
            entry[f"{key}_sha256"] = core.list_sha256(core.finish(dataset, qid, units))
        out["test"].append(entry)
    out["timing"] = {"gpu": gpu, "step": "parents", "dataset": dataset, "n_lists": len(t1), "warmup": 1, "x1": _ms(t1), "x2": _ms(t2)}
    return out


def parents_checks(root: Path, dataset: str, block: dict[str, Any]) -> dict[str, Any]:
    """Without qrels: P0 and X1 per query against bench/llm_query/parents.json.gz; on BEIR, the whole-run sha256 of P0,
    X1 and X2 against ranking_sha256 in beir_<d>_small_rerankers.json. Every mismatch is recorded; nothing stops."""
    with gzip.open(root / spec.M46_PARENTS, "rt", encoding="utf-8") as fh:
        m46 = {q["id"]: q for q in json.load(fh)[dataset]["queries"]}
    test = block["test"]
    per_query = {"p0": sum(1 for q in test if m46.get(q["id"], {}).get("p0_sha256") != q["p0_sha256"]),
                 "x1": sum(1 for q in test if m46.get(q["id"], {}).get("p1_sha256") != q["x1_sha256"])}
    out: dict[str, Any] = {"m46_parents_queries_differ": per_query}
    if dataset != "fixture":
        rows = {r["config"]: r for r in json.loads((root / spec.M43_FILES[dataset]).read_text())["results"]}
        ids = [q["id"] for q in test]
        whole = {}
        for name, key in ((spec.P0, "p0"), (spec.X1, "x1"), (spec.X2, "x2")):
            lists = [core.finish(dataset, q["id"], q["p0"] if key == "p0" else core.with_head(q["p0"], q[key])) for q in test]
            mine = core.trec_sha256(name, ids, lists)
            whole[name] = {"mine": mine, "m43": rows[name].get("ranking_sha256"), "equal": mine == rows[name].get("ranking_sha256")}
        out["m43_ranking_sha256"] = whole
    return out


def parents_command(root: Path, data_dir: Path, out_dir: Path, datasets: Sequence[str], device: str = "auto", *, backends=None,
                    expected: dict | None = EXPECTED_N) -> dict[str, Any]:
    """Writes <out_dir>/parents.json.gz (every dataset of `datasets`), <out_dir>/parents.meta.json and
    <out_dir>/ce_timing.parents.json. `backends(dataset)` -> (P0/X1 backend, X2 backend, infos) replaces the models
    (tests)."""
    def free_gpu():
        if backends is None:
            from app.eval.models_2026 import free_gpu as free

            free()

    ids = query_ids(root)
    gpu = gpu_name()
    payload: dict[str, Any] = {"about": "M52 parents (make llm-rerank-parents): per query P0's raw first-stage list (before BEIR's "
                                        "identical-id filter), X1's and X2's orders of its first 20, the finished lists' sha256 and the "
                                        "rerank ms; dev queries P0 only", "gpu": gpu, "datasets": {}}
    meta: dict[str, Any] = {"gpu": gpu, "job": os.environ.get("SLURM_JOB_ID"), "code_sha": _git_head(root), "checks": {}, "rerankers": {}}
    timing = []
    for dataset in datasets:
        for which in ("test", "dev"):
            if expected is not None and len(ids[dataset][which]) != expected[dataset][which]:
                raise RuntimeError(f"{dataset} {which}: {len(ids[dataset][which])} ids")
        texts_test = dataset_texts(root, data_dir, dataset, ids[dataset]["test"])
        texts_dev = dataset_texts(root, data_dir, dataset, ids[dataset]["dev"])
        b1, b2, infos = (backends or (lambda d: build_backends(root, data_dir, d, device)))(dataset)
        block = run_parents_dataset(root, dataset, b1, b2, texts_test, texts_dev, gpu)
        if [q["id"] for q in block["test"]] != list(ids[dataset]["test"]):
            raise RuntimeError(f"{dataset}: test id order differs from query_ids.json")
        timing.append({**block.pop("timing"), "job": meta["job"]})
        payload["datasets"][dataset] = block
        meta["checks"][dataset] = parents_checks(root, dataset, block)
        meta["rerankers"][dataset] = infos
        print(json.dumps({"dataset": dataset, "checks": meta["checks"][dataset], "timing": timing[-1]}), flush=True)
        del b1, b2
        free_gpu()
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, sort_keys=True).encode("utf-8")
    path = out_dir / "parents.json.gz"
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as fh:
            fh.write(data)
    meta["parents_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    from app.eval.provenance import scrub

    (out_dir / "parents.meta.json").write_text(json.dumps(scrub(meta), indent=1, default=str) + "\n")
    (out_dir / "ce_timing.parents.json").write_text(json.dumps(timing, indent=1) + "\n")
    return meta


# ---------------------------------------------------------------- worklists (CPU; no qrels)


def worklist_name(dataset: str, method: str, variant: str, which: str) -> str:
    return f"{dataset}{'' if which == 'test' else '.' + which}.{method}{'.path' if variant == 'path' else ''}"


def worklist_lines(dataset: str, method: str, variant: str, queries: Sequence[dict], unit_text, unit_path) -> list[dict[str, Any]]:
    """One line per prompt, in query order (pointwise: one per head unit, in head order)."""
    out = []
    for q in queries:
        head = q["p0"][: spec.DEPTH]
        prompts = core.query_prompts(method, dataset, variant, q["text"], head, unit_text, unit_path)
        if method == "listwise":
            out.append({"prompt_sha256": spec.prompt_sha256(prompts[0]), "method": method, "variant": variant, "qid": q["id"], "units": list(head),
                        "template_sha256": spec.template_sha256(method)})
        else:
            for u, p in zip(head, prompts):
                out.append({"prompt_sha256": spec.prompt_sha256(p), "method": method, "variant": variant, "qid": q["id"], "unit": u,
                            "template_sha256": spec.template_sha256(method)})
    return out


WORKLISTS = (("listwise", "bar"), ("listwise", "path"), ("pointwise", "bar"), ("pointwise", "path"))


def worklist_command(root: Path, data_dir: Path, work: Path, datasets: Sequence[str], which: str) -> dict[str, Any]:
    parents = load_parents(root)
    out = {}
    wl = work / "worklist"
    wl.mkdir(parents=True, exist_ok=True)
    for dataset in datasets:
        queries = parents["datasets"][dataset][which]
        unit_text, unit_path, _ = unit_accessors(root, data_dir, dataset)
        for method, variant in WORKLISTS:
            if variant == "path" and dataset != "fixture":
                continue
            lines = worklist_lines(dataset, method, variant, queries, unit_text, unit_path)
            name = worklist_name(dataset, method, variant, which)
            text = "".join(json.dumps(x, sort_keys=True) + "\n" for x in lines)
            (wl / f"{name}.jsonl").write_text(text)
            out[name] = {"n_queries": len(queries), "n_prompts": len(lines), "n_distinct_prompts": len({x["prompt_sha256"] for x in lines}),
                         "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    (wl / f"meta.{which}.json").write_text(json.dumps({"worklists": out, "parents_sha256": hashlib.sha256((root / core.PARENTS).read_bytes()).hexdigest(),
                                                       "code_sha": _git_head(root)}, indent=1) + "\n")
    return out


def read_worklist(work: Path, name: str) -> list[dict]:
    return [json.loads(x) for x in (work / "worklist" / f"{name}.jsonl").read_text().splitlines() if x.strip()]


def rebuild(lines: Sequence[dict], dataset: str, texts: dict[str, str], unit_text, unit_path) -> list[tuple[dict, str]]:
    """Every worklist prompt rebuilt from the template and the text; a prompt whose sha256 differs stops."""
    out = []
    for line in lines:
        units = line["units"] if line["method"] == "listwise" else [line["unit"]]
        passages = [spec.passage(dataset, line["variant"], unit_path(u), unit_text(u)) for u in units]
        prompt = spec.build_prompt(line["method"], texts[line["qid"]], passages)
        if spec.prompt_sha256(prompt) != line["prompt_sha256"]:
            raise RuntimeError(f"worklist prompt {line['method']} {line['qid']}: rebuilt prompt differs")
        out.append((line, prompt))
    return out


# ---------------------------------------------------------------- the request (one at a time; (payload, error))


def request_payload(model: str, method: str, prompt: str) -> tuple[dict | None, str | None]:
    """The /api/generate body of one call, or (None, why) for a call that must not be sent."""
    if model not in spec.MODELS or method not in spec.NUM_PREDICT.get(model, {}):
        return None, f"no NUM_PREDICT for {model} {method}"
    if not prompt:
        return None, "empty prompt"
    return {"model": spec.MODELS[model]["name"], "prompt": prompt, **spec.request_fields(model, method)}, None


def positions_from_response(resp: dict) -> list[dict[str, Any]] | None:
    """The server's logprobs as part (b)'s normalised positions [{"token", "logprob", "top": [{"token", "logprob"}]}];
    None when the response has none. Ollama 0.40's /api/generate returns `logprobs` as a list of {token, logprob,
    top_logprobs: [{token, logprob}]} (the probe stores the raw payload so this adapter can be checked)."""
    raw = resp.get("logprobs")
    if not raw or not isinstance(raw, list):
        return None
    out = []
    for p in raw:
        if not isinstance(p, dict):
            return None
        top = [{"token": t.get("token"), "logprob": t.get("logprob")} for t in (p.get("top_logprobs") or []) if isinstance(t, dict)]
        out.append({"token": p.get("token"), "logprob": p.get("logprob"), "top": top})
    return out


def call_once(base_url: str, model: str, method: str, prompt: str, *, post=post_generate, keep_raw: bool = False) -> dict[str, Any]:
    """One cached call's record: the reply, the thinking length, the counts, the logprob record (pointwise), or the
    error after RETRIES transport retries."""
    payload, error = request_payload(model, method, prompt)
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
    rec: dict[str, Any] = {"reply": resp.get("response") or "", "thinking_chars": len(resp.get("thinking") or ""), "done_reason": resp.get("done_reason"),
                           "retries": tries, "wall_ms": round(wall, 1), "error": None}
    for k, v in resp.items():
        if (k.endswith("_count") or k.endswith("_duration")) and isinstance(v, (int, float)):
            rec[k] = v
    rec["overflowed"] = spec.overflowed(rec.get("prompt_eval_count"), model, method)
    if method == "pointwise":
        rec["logprob_record"] = parse.logprob_record(positions_from_response(resp))
        if keep_raw:
            rec["raw_logprobs"] = resp.get("logprobs")
    return rec


def server_check(base_url: str, model: str) -> dict[str, Any]:
    """The server's version and the model's /api/tags digest; a digest that is not the pinned one stops the run."""
    from app.eval.provenance import ollama_tag_entry, ollama_tags, ollama_version

    name = spec.MODELS[model]["name"]
    entry = ollama_tag_entry(name, ollama_tags(base_url))
    info = {"version": ollama_version(base_url), "digest": entry.get("digest"), "details": entry.get("details")}
    if info["digest"] != spec.MODELS[model]["digest"]:
        raise SystemExit(f"{name}: /api/tags digest {info['digest']} is not the pinned {spec.MODELS[model]['digest']}")
    if info["version"] != spec.MODELS[model]["server"]:
        raise SystemExit(f"{name}: server {info['version']} is not the pinned {spec.MODELS[model]['server']}")
    return info


# ---------------------------------------------------------------- generation (make llm-rerank-generate; resumable)


def cache_state(entries: Sequence[dict]) -> tuple[dict[str, dict], dict[str, set[str]]]:
    """(the first completed output per key, the jobs in which each key failed)."""
    done: dict[str, dict] = {}
    failed: dict[str, set[str]] = {}
    for e in entries:
        if e.get("error") is None:
            done.setdefault(e["key"], e)
        else:
            failed.setdefault(e["key"], set()).add(str(e.get("job")))
    return done, failed


def shard_dir(work: Path, model: str, name: str) -> Path:
    return Path(work) / "cache" / model / name


def generate(root: Path, data_dir: Path, work: Path, dataset: str, method: str, variant: str, model: str, shard: str, *, which: str = "test",
             base_url: str, deadline: float | None = None, job: str | None = None, gpu: str | None = None, n_gpus: int = 1,
             post=post_generate, determinism_n: int = spec.DETERMINISM_N, accessors=None) -> dict[str, Any]:
    """Issue every call of the shard with no completed output yet, one at a time, one JSON line appended and flushed per
    call; stop cleanly 10 minutes before `deadline`. A key that failed in two jobs is final. At the end of a complete
    shard, re-issue `determinism_n` seeded completed calls into a separate log (never replacing a cached output)."""
    name = worklist_name(dataset, method, variant, which)
    lines = read_worklist(work, name)
    parents = load_parents(root)["datasets"][dataset][which]
    texts = {q["id"]: q["text"] for q in parents}
    qids = [q["id"] for q in parents]
    mine = set(shard_queries(qids, shard))
    unit_text, unit_path, _ = accessors or unit_accessors(root, data_dir, dataset)
    work_items = rebuild([x for x in lines if x["qid"] in mine], dataset, texts, unit_text, unit_path)
    d = shard_dir(work, model, name)
    d.mkdir(parents=True, exist_ok=True)
    tag = shard.replace("/", "of")
    path = d / f"shard-{tag}.jsonl"
    done, failed = cache_state(read_jsonl(path))
    job = job or os.environ.get("SLURM_JOB_ID") or "local"
    gpu = gpu or gpu_name()
    code_sha = _git_head(root)
    issued = consecutive = 0
    stopped_early = server_down = False
    keep_raw = which == "dev"
    with path.open("a", encoding="utf-8") as fh:
        for line, prompt in work_items:
            key = spec.cache_key(model, method, prompt)
            if key in done or len(failed.get(key, set())) >= 2 or job in failed.get(key, set()):
                continue
            if deadline is not None and time.time() > deadline - 600:
                stopped_early = True
                break
            rec = call_once(base_url, model, method, prompt, post=post, keep_raw=keep_raw)
            entry = {"key": key, "prompt_sha256": line["prompt_sha256"], "method": method, "variant": variant, "qid": line["qid"],
                     **({"units": line["units"]} if method == "listwise" else {"unit": line["unit"]}), "model": model, **rec, "gpu": gpu,
                     "n_gpus": n_gpus, "job": job, "code_sha": code_sha, "ts": datetime.now(timezone.utc).isoformat()}
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            fh.flush()
            issued += 1
            if rec.get("error") is None:
                done[key] = entry
                consecutive = 0
            else:
                failed.setdefault(key, set()).add(job)
                consecutive += 1
                if consecutive >= MAX_CONSECUTIVE_FAILURES:
                    server_down = True
                    break
    keys = [spec.cache_key(model, method, p) for _, p in work_items]
    complete = all(k in done or len(failed.get(k, set())) >= 2 for k in keys)
    summary = {"dataset": dataset, "method": method, "variant": variant, "queries": which, "model": model, "shard": shard, "job": job, "gpu": gpu,
               "code_sha": code_sha, "calls_in_shard": len(set(keys)), "issued_this_job": issued, "completed": len({k for k in keys if k in done}),
               "final_failures": len({k for k in keys if k not in done and len(failed.get(k, set())) >= 2}), "complete": complete,
               "stopped_before_deadline": stopped_early, "stopped_server_down": server_down}
    det = d / f"determinism-{tag}.jsonl"
    if complete and determinism_n and not det.exists():
        prompts = {k: p for k, (_, p) in zip(keys, work_items)}
        completed = [done[k] for k in dict.fromkeys(keys) if k in done]
        summary["determinism"] = determinism(base_url, model, method, completed, prompts, det, n=determinism_n, post=post)
    return summary


def determinism(base_url: str, model: str, method: str, completed: Sequence[dict], prompts: dict[str, str], log: Path, *, n: int,
                post=post_generate) -> dict[str, Any]:
    """Re-issue n seeded completed calls on the same node; count byte-identical replies."""
    if not completed:
        return {"n": 0, "byte_identical": 0}
    pick = sorted(np.random.RandomState(0).choice(len(completed), size=min(n, len(completed)), replace=False).tolist())
    same = 0
    with log.open("w", encoding="utf-8") as fh:
        for i in pick:
            e = completed[i]
            rec = call_once(base_url, model, method, prompts[e["key"]], post=post)
            identical = rec.get("error") is None and rec.get("reply") == e.get("reply")
            same += int(identical)
            fh.write(json.dumps({"key": e["key"], "identical": identical, "error": rec.get("error"), "job": os.environ.get("SLURM_JOB_ID")}) + "\n")
    return {"n": len(pick), "byte_identical": same}


# ---------------------------------------------------------------- merge (make llm-rerank-merge; CPU)

KEEP_FIELDS = ("key", "prompt_sha256", "method", "variant", "qid", "unit", "units", "reply", "thinking_chars", "done_reason", "eval_count",
               "prompt_eval_count", "prompt_eval_cached_count", "total_duration", "load_duration", "prompt_eval_duration", "eval_duration", "wall_ms",
               "retries", "overflowed", "error", "gpu", "n_gpus", "logprob_record", "server_truncated")


class IncompleteCache(RuntimeError):
    pass


def merge_one(root: Path, data_dir: Path, work: Path, dataset: str, method: str, variant: str, model: str, accessors=None) -> dict[str, Any]:
    """One (dataset, method, variant, model): every worklist line covered by its key's first completed output (or its
    final failure), every prompt rebuilt and matched; written in worklist order to bench/llm_rerank. A line whose prompt
    equals an earlier line's shares that call and is marked `same_prompt_as`."""
    name = worklist_name(dataset, method, variant, "test")
    lines = read_worklist(work, name)
    texts = {q["id"]: q["text"] for q in load_parents(root)["datasets"][dataset]["test"]}
    unit_text, unit_path, _ = accessors or unit_accessors(root, data_dir, dataset)
    items = rebuild(lines, dataset, texts, unit_text, unit_path)
    keys = [spec.cache_key(model, method, p) for _, p in items]
    d = shard_dir(work, model, name)
    files = sorted(d.glob("shard-*.jsonl"))
    entries = [e for f in files for e in read_jsonl(f)]
    done, failed = cache_state(entries)
    extra = sorted({e["key"] for e in entries} - set(keys))
    if extra:
        raise RuntimeError(f"{name} {model}: {len(extra)} cached keys are not in the worklist")
    missing = [k for k in keys if k not in done and len(failed.get(k, set())) < 2]
    jobs_failed = {str(e.get("job")) for e in entries if e.get("error")}
    rejected = not done and len(jobs_failed) >= 2  # no reply at all, in two jobs: the request is rejected (recorded, scored as not run)
    if missing and not rejected:
        raise IncompleteCache(f"{name} {model}: {len(missing)} of {len(keys)} calls have no completed output yet")
    if rejected:
        first_error = next(e.get("error") for e in entries if e.get("error"))
        failed = {k: jobs_failed for k in keys}
        entries = entries + [{"key": k, "error": first_error, "job": "rejected"} for k in keys if not any(x["key"] == k for x in entries)]
    rows, first_line, dup = [], {}, 0
    for k, (line, _) in zip(keys, items):
        e = done.get(k) or {**[x for x in entries if x["key"] == k][-1], "final_failure": True}
        row = {f: e.get(f) for f in KEEP_FIELDS if f in e}
        row.update({"qid": line["qid"], **({"units": line["units"]} if method == "listwise" else {"unit": line["unit"]})})
        if e.get("final_failure"):
            row["final_failure"] = True
        if k in first_line:
            row["same_prompt_as"] = first_line[k]
            dup += 1
        else:
            first_line[k] = {"qid": line["qid"], **({"unit": line["unit"]} if method == "pointwise" else {})}
        rows.append(row)
    rel = core.cache_file(dataset, method, model, variant)
    sha = write_gz(root / rel, rows)
    shards = []
    for f in files:
        es = read_jsonl(f)
        tag = f.stem.replace("shard-", "")
        metas = [json.loads(m.read_text()) for m in sorted(d.glob(f"shard-{tag}.meta-*.json"))]
        truncated = sum(int(m.get("server_log_truncated") or 0) for m in metas)
        if truncated:  # the overflow guard's second half: a server-log "truncated" line has no per-call key, so it stops the merge
            raise RuntimeError(f"{name} {model} shard {tag}: the server log reports {truncated} truncated prompts; find the calls before merging")
        det = read_jsonl(d / f"determinism-{tag}.jsonl")
        shards.append({"shard": tag.replace("of", "/"), "calls_logged": len(es), "jobs": sorted({str(e.get("job")) for e in es}),
                       "gpu": sorted({e.get("gpu") for e in es if e.get("gpu")}), "code_sha": sorted({e.get("code_sha") for e in es if e.get("code_sha")}),
                       "server": metas, "determinism": {"n": len(det), "byte_identical": sum(1 for x in det if x.get("identical")),
                                                        "jobs": sorted({str(x.get("job")) for x in det})} if det else None})
    return {"file": rel, "sha256": sha, "bytes": (root / rel).stat().st_size, "n_rows": len(rows), "n_calls": len(rows) - dup, "tag": model, "worklist": name,
            "duplicate_prompt_lines": dup, "model": spec.MODELS[model], "shards": shards}


def merge_command(root: Path, data_dir: Path, work: Path, items: Sequence[tuple[str, str, str, str]]) -> dict[str, Any]:
    """Merge each complete (dataset, method, variant, model) into bench/llm_rerank, then the manifest, ce_timing.json and
    determinism.json. An incomplete item is reported and left out."""
    from app.eval.provenance import scrub

    mpath = root / core.MANIFEST
    old = json.loads(mpath.read_text()) if mpath.exists() else {}
    files = dict(old.get("files") or {})
    incomplete = {}
    acc: dict[str, Any] = {}
    for dataset, method, variant, model in items:
        if dataset not in acc:
            acc[dataset] = unit_accessors(root, data_dir, dataset)
        key = f"{dataset}.{method}.{model}{'.path' if variant == 'path' else ''}"
        try:
            files[key] = merge_one(root, data_dir, work, dataset, method, variant, model, accessors=acc[dataset])
        except (IncompleteCache, FileNotFoundError) as e:
            incomplete[key] = str(e)
    manifest = scrub({"about": "the merged LLM caches of M52 (make llm-rerank-merge): one row per worklist prompt, the first completed "
                               "output per cache key; scoring reads only these files", "request": spec.REQUEST,
                      "num_predict": spec.NUM_PREDICT, "think": {k: v if v is not None else "absent" for k, v in spec.THINK.items()},
                      "pointwise_mode": spec.POINTWISE_MODE, "num_ctx_sent": spec.NUM_CTX_SENT, "normalise_steps": list(parse.NORMALISE_STEPS),
                      "models": spec.MODELS, "files": files, "incomplete": incomplete,
                      "total_bytes": sum(int(f.get("bytes") or 0) for f in files.values())})
    mpath.parent.mkdir(parents=True, exist_ok=True)
    mpath.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    merge_records(root, work)
    if manifest["total_bytes"] > CACHE_BYTES_STOP:
        raise SystemExit(f"bench/llm_rerank caches total {manifest['total_bytes']} bytes, over the 8 MB stop: stop and ask")
    return manifest


def merge_records(root: Path, work: Path) -> None:
    """ce_timing.json (the parents job's entry and every generation job's) and determinism.json (per job and shard), from
    the work dir's records; entries already committed are kept."""
    tpath, dpath = root / core.CE_TIMING, root / core.DETERMINISM
    timing = json.loads(tpath.read_text()) if tpath.exists() else []
    seen = {(str(e.get("job")), e.get("dataset"), e.get("step")) for e in timing}
    for f in sorted(Path(work).glob("**/ce_timing*.json")):
        for e in json.loads(f.read_text()):
            k = (str(e.get("job")), e.get("dataset"), e.get("step"))
            if k not in seen:
                timing.append(e)
                seen.add(k)
    tpath.parent.mkdir(parents=True, exist_ok=True)
    tpath.write_text(json.dumps(sorted(timing, key=lambda e: (str(e.get("job")), e.get("dataset") or "", e.get("step") or "")), indent=1) + "\n")
    det = []
    for f in sorted(Path(work).glob("cache/*/*/determinism-*.jsonl")):
        rows = read_jsonl(f)
        model, name = f.parent.parent.name, f.parent.name
        if ".dev." in name:
            continue
        for job in sorted({str(r.get("job")) for r in rows}):
            rs = [r for r in rows if str(r.get("job")) == job]
            gpus = sorted({e.get("gpu") for e in read_jsonl(f.parent / f.name.replace("determinism-", "shard-")) if str(e.get("job")) == job and e.get("gpu")})
            det.append({"job": job, "model": model, "worklist": name, "shard": f.stem.replace("determinism-", "").replace("of", "/"), "gpu": gpus,
                        "n_reissued": len(rs), "n_byte_identical": sum(1 for r in rs if r.get("identical"))})
    dpath.write_text(json.dumps(det, indent=1) + "\n")


def determinism_problems(root: Path) -> list[str]:
    """determinism.json against the manifest's per-shard determinism counts (rescore)."""
    dpath, mpath = root / core.DETERMINISM, root / core.MANIFEST
    if not dpath.exists() or not mpath.exists():
        return []
    det = json.loads(dpath.read_text())
    out = []
    for key, f in (json.loads(mpath.read_text()).get("files") or {}).items():
        for s in f.get("shards") or []:
            d = s.get("determinism")
            if not d:
                continue
            rows = [e for e in det if e["model"] == f["tag"] and e["worklist"] == f["worklist"] and e["shard"] == s["shard"]]
            if sum(e["n_reissued"] for e in rows) != d["n"] or sum(e["n_byte_identical"] for e in rows) != d["byte_identical"]:
                out.append(f"determinism {key} shard {s['shard']}: manifest {d}, determinism.json {rows}")
    return out


# ---------------------------------------------------------------- scoring (make bench-llm-rerank): part (d) behind a pre-flight


def parse_cuts(text: str | None) -> dict[str, dict[str, str]]:
    """CUT, ';'-separated '[<dataset>:]<row>=<reason>': a formal cut of an LLM row, on one dataset when it is prefixed,
    on every dataset otherwise. Returns {dataset: {row: reason}}. A name that is not an LLM row, or an entry with no
    reason, raises."""
    rows = {r["row"] for r in spec.LLM_ROWS}
    out: dict[str, dict[str, str]] = {d: {} for d in spec.DATASETS}
    for item in (text or "").split(";"):
        if not item.strip():
            continue
        name, sep, reason = item.partition("=")
        if not sep or not reason.strip():
            raise ValueError(f"CUT entry {item.strip()!r} has no '=<reason>'")
        name = name.strip()
        head, colon, rest = name.partition(":")
        datasets = [head] if colon and head in spec.DATASETS else list(spec.DATASETS)
        name = rest.strip() if colon and head in spec.DATASETS else name
        if name not in rows:
            raise ValueError(f"CUT names {name!r}, which is not an LLM row of llm_rerank_spec.LLM_ROWS")
        for d in datasets:
            out[d][name] = reason.strip()
    return out


def score_preflight(root: Path, family: str, dataset: str, cuts: dict[str, dict[str, str]], out: Path) -> list[str]:
    """What must hold before part (d)'s score_command writes one results file (the brief, Pipeline step 6): a family is
    scored only when every one of its datasets has each LLM row's cache merged or the row formally cut on that dataset
    (so an early result cannot steer the rest); a merged row is scored, never cut; each file is scored once and never
    rewritten (a re-derivation goes to another path)."""
    from app.eval import per_question

    out = out if out.is_absolute() else root / out
    problems = [f"{p.name} exists: each results file is scored once and never rewritten (LLM_RERANK_OUT=<another path> re-derives it elsewhere)"
                for p in (out, per_question.sidecar_path(out)) if p.exists()]
    for d in spec.DATASETS:
        for row in core.llm_rows_for(family, d):
            merged = (root / core.cache_file(d, row["method"], row["model"], row["variant"])).exists()
            cut = row["row"] in cuts.get(d, {})
            if not merged and not cut:
                problems.append(f"{d}: {row['row']} is neither merged nor formally cut, and family {family} is scored only when all its "
                                "datasets are (CUT='<dataset>:<row>=<reason>')")
            if merged and cut:
                problems.append(f"{d}: {row['row']} is merged, so it is scored, not cut")
    return problems


def score(root: Path, family: str, dataset: str, data_dir: Path, out: Path, cut_text: str | None) -> int:
    """make bench-llm-rerank: the pre-flight, then part (d)'s score_command with this dataset's cuts only."""
    cuts = parse_cuts(cut_text)
    problems = score_preflight(root, family, dataset, cuts, out)
    if problems:
        for line in problems:
            print(f"  - {line}")
        print(f"bench-llm-rerank {family} {dataset}: not scored ({len(problems)} problems)")
        return 1
    return core.score_command(root, family, dataset, data_dir, out, cuts[dataset])


# ---------------------------------------------------------------- the probe report and its mechanical rules


def probe_report(root: Path, work: Path, models: Sequence[str]) -> dict[str, Any]:
    """Per (model, method, variant, dataset) on the dev worklists: completed and failed calls, thinking, truncation,
    overflow, parse statuses, format faults, logprob coverage, latency, tokens, bytes per line, and the server's
    load records."""
    out: dict[str, Any] = {"items": {}, "rules": None}
    for model in models:
        for dataset in spec.DATASETS:
            for method, variant in WORKLISTS:
                if method not in spec.MODEL_METHODS[model] or (variant == "path" and dataset != "fixture"):
                    continue
                name = worklist_name(dataset, method, variant, "dev")
                d = shard_dir(work, model, name)
                entries = [e for f in sorted(d.glob("shard-*.jsonl")) for e in read_jsonl(f)]
                if not entries:
                    continue
                done, failed = cache_state(entries)
                calls = list(done.values())
                st: dict[str, int] = {}
                faults: dict[str, int] = {}
                for e in calls:
                    if method == "listwise":
                        s = parse.strict(e.get("reply")).status
                        for f in parse.faults_in(e.get("reply")):
                            faults[f] = faults.get(f, 0) + 1
                    else:
                        s = parse.pointwise_score(e, model, mode="logprob")[1]
                    st[s] = st.get(s, 0) + 1
                errors = sorted({str(e.get("error"))[:200] for e in entries if e.get("error")})
                wall = [float(e.get("wall_ms") or 0) for e in calls]
                per_q: dict[str, float] = {}
                for e in calls:
                    per_q[e["qid"]] = per_q.get(e["qid"], 0.0) + float(e.get("wall_ms") or 0)
                metas = [json.loads(m.read_text()) for m in sorted(d.glob("shard-*.meta-*.json"))]
                out["items"][f"{model}|{name}"] = {
                    "model": model, "method": method, "variant": variant, "dataset": dataset, "completed": len(calls),
                    "failed_keys": len([k for k in failed if k not in done]), "errors": errors[:5], "thinking_nonempty": sum(1 for e in calls if (e.get("thinking_chars") or 0) > 0),
                    "truncated": sum(1 for e in calls if e.get("done_reason") == "length"), "overflowed": sum(1 for e in calls if e.get("overflowed")),
                    "statuses": st, "format_faults": faults,
                    "logprob_yes_no": sum(1 for e in calls if parse.has_yes_no(e.get("logprob_record"))) if method == "pointwise" else None,
                    "wall_ms": _ms(wall) if wall else None, "llm_s_per_query": _ms([v / 1000 for v in per_q.values()]) if per_q else None,
                    "eval_count": _ms([float(e.get("eval_count") or 0) for e in calls]) if calls else None,
                    "prompt_eval_count": _ms([float(e.get("prompt_eval_count") or 0) for e in calls]) if calls else None,
                    "bytes_per_line": round(float(np.mean([len(json.dumps({k: e.get(k) for k in KEEP_FIELDS if k in e}, ensure_ascii=False).encode()) for e in calls])), 1) if calls else None,
                    "server": metas,
                }
    out["rules"] = probe_rules(out["items"])
    return out


def probe_rules(items: dict[str, dict]) -> dict[str, Any]:
    """The probe's mechanical rules (i)-(vi), from the probe report's items; returns the values each rule sets."""
    rules: dict[str, Any] = {"i_stop": [], "ii_num_predict": {}, "iii_gpt_oss_think": spec.GPT_OSS_THINK, "iv_pointwise_mode": spec.POINTWISE_MODE,
                             "v_normalise_steps": [], "vi_num_ctx_sent": dict(spec.NUM_CTX_SENT), "notes": []}
    by_mm: dict[tuple[str, str], list[dict]] = {}
    for it in items.values():
        by_mm.setdefault((it["model"], it["method"]), []).append(it)
        if it["model"] in (spec.MAIN, spec.STRETCH) and it["thinking_nonempty"]:
            rules["i_stop"].append(f"{it['model']} {it['method']} {it['dataset']}: {it['thinking_nonempty']} calls with non-empty thinking")
        for f in it["format_faults"]:
            if f not in rules["v_normalise_steps"]:
                rules["v_normalise_steps"].append(f)
    rules["v_normalise_steps"] = [f for f in parse.FORMAT_FAULTS if f in rules["v_normalise_steps"]]
    for (model, method), its in by_mm.items():
        n = sum(i["completed"] for i in its)
        t = sum(i["truncated"] for i in its)
        cap = spec.NUM_PREDICT[model][method]
        if n and t / n > spec.TRUNCATION_LIMIT and cap in spec.NUM_PREDICT_RAISE:
            rules["ii_num_predict"][f"{model}|{method}"] = {"from": cap, "to": spec.NUM_PREDICT_RAISE[cap], "truncated": t, "calls": n}
        if model == spec.SECOND and method == "listwise" and n == 0 and any("think" in e.lower() for i in its for e in i["errors"]):
            rules["iii_gpt_oss_think"] = None
            rules["notes"].append("gpt-oss rejected the think value: GPT_OSS_THINK = None (no think key)")
        if method == "pointwise" and n:
            cov = sum(i["logprob_yes_no"] or 0 for i in its) / n
            rules["iv_pointwise_mode"] = "logprob" if cov >= spec.LOGPROB_COVERAGE else "binary"
            rules["notes"].append(f"pointwise logprob coverage {cov:.4f} over {n} dev calls")
        if model == spec.CONTINUITY:
            ctx = [m.get("context_length") for i in its for m in i["server"] if m.get("context_length") is not None]
            if ctx and min(ctx) < spec.CONTEXT_LENGTH:
                rules["vi_num_ctx_sent"] = {spec.CONTINUITY: spec.CONTEXT_LENGTH}
    return rules


# ---------------------------------------------------------------- D0, D1, the declaration and the check


def _git(root: Path, *args: str) -> str:
    return subprocess.check_output(["git", "-c", "pack.threads=1", *args], cwd=root, text=True, stderr=subprocess.DEVNULL)


def _show(root: Path, sha: str, rel: str) -> str | None:
    try:
        return _git(root, "show", f"{sha}:{rel}")
    except subprocess.CalledProcessError:
        return None


def _is_ancestor(root: Path, older: str, newer: str) -> bool:
    return subprocess.run(["git", "merge-base", "--is-ancestor", older, newer], cwd=root, capture_output=True).returncode == 0


def blank_assignments(source: str, names: Sequence[str]) -> str:
    """The module's syntax tree with the values of the named top-level assignments blanked."""
    tree = ast.parse(source)
    for node in tree.body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(getattr(t, "id", None) in names for t in targets):
            node.value = ast.Constant(value=None)
            if isinstance(node, ast.AnnAssign):
                node.annotation = ast.Constant(value=None)
    return ast.dump(tree, include_attributes=False)


def assigned(source: str | None, name: str) -> Any:
    if source is None:
        return None
    for node in ast.parse(source).body:
        targets = node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        if any(getattr(t, "id", None) == name for t in targets):
            return ast.literal_eval(node.value)
    return None


def d0_d1_problems(a0: str | None, a1: str | None, b0: str | None, b1: str | None, c0: str | None, c1: str | None) -> list[str]:
    """Between D0 and D1: (a) equal but for MUTABLE, (b) equal but for NORMALISE_STEPS, (c) byte-identical."""
    out = []
    if a0 is None or a1 is None or blank_assignments(a0, spec.MUTABLE) != blank_assignments(a1, spec.MUTABLE):
        out.append("part (a) differs between D0 and D1 beyond " + ", ".join(spec.MUTABLE))
    if b0 is None or b1 is None or blank_assignments(b0, MUTABLE_B) != blank_assignments(b1, MUTABLE_B):
        out.append("part (b) differs between D0 and D1 beyond NORMALISE_STEPS")
    if c0 is None or c0 != c1:
        out.append("part (c) is not byte-identical between D0 and D1")
    return out


def sha256_text(text: str | None) -> str | None:
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None


def minimum_detectable(root: Path) -> dict[str, Any]:
    """Per dataset, llm_query_bar.minimum_detectable of X2 minus X1 per-query nDCG@10 in M43's committed sidecars (the
    fixture's 68 held-out questions, SciFact test, FiQA test)."""
    from app.eval import per_question
    from app.eval.gold import load_gold
    from app.eval.llm_query_bar import minimum_detectable as mde
    from app.eval.rerank_arms import split_questions

    out = {}
    for d, rel in spec.M43_FILES.items():
        side = json.loads(per_question.sidecar_path(root / rel).read_text())
        a, b = side["scores"][spec.X2]["ndcg@10"], side["scores"][spec.X1]["ndcg@10"]
        idx = split_questions(load_gold(root / "bench" / "gold" / "questions.jsonl"))[1] if d == "fixture" else range(len(a))
        diffs = [a[i] - b[i] for i in idx]
        out[d] = {"mde": round(mde(diffs), 4), "n": len(diffs), "source": per_question.sidecar_path(Path(rel)).as_posix(),
                  "of": "X2 minus X1 per-query nDCG@10"}
    return out


def reproduction_run_problems(root: Path, code_sha: str, d1: str) -> list[str]:
    """reproduction.json records no commit, so the declaration records the reproduce run's: it must descend to D1 with
    part (d) (the readings) byte-identical and part (a) equal but for its named assignments (the constants it reads)."""
    out = []
    if not _is_ancestor(root, code_sha, d1):
        out.append(f"the reproduce run's commit {code_sha[:12]} does not descend to D1 {d1[:12]}")
    if _show(root, code_sha, PARTS["d"]) != _show(root, d1, PARTS["d"]):
        out.append(f"part (d) {PARTS['d']} at the reproduce run's commit {code_sha[:12]} differs from D1's")
    a_r, a_1 = _show(root, code_sha, PARTS["a"]), _show(root, d1, PARTS["a"])
    if a_r is None or a_1 is None or blank_assignments(a_r, spec.MUTABLE) != blank_assignments(a_1, spec.MUTABLE):
        out.append(f"part (a) {PARTS['a']} at the reproduce run's commit {code_sha[:12]} differs from D1's beyond " + ", ".join(spec.MUTABLE))
    return out


def declare(root: Path, d0: str, d1: str, probe_b: str, reproduce_sha: str, reproduce_job: str) -> dict[str, Any]:
    d0, d1 = _git(root, "rev-parse", d0).strip(), _git(root, "rev-parse", d1).strip()
    reproduce_sha = _git(root, "rev-parse", reproduce_sha).strip()
    files = [x for x in _git(root, "diff", "--name-only", d0, d1).splitlines() if x]
    parts = {k: (_show(root, d0, rel), _show(root, d1, rel)) for k, rel in PARTS.items()}
    pinned = {rel: {"D0": sha256_text(_show(root, d0, rel)), "D1": sha256_text(_show(root, d1, rel))} for rel in PINNED_ELSEWHERE}
    return {"D0": d0, "D1": d1, "D0_time": _git(root, "show", "-s", "--format=%cI", d0).strip(), "D1_time": _git(root, "show", "-s", "--format=%cI", d1).strip(),
            "attempt": spec.ATTEMPT,
            "d0_to_d1": {"files": files, "problems": d0_d1_problems(parts["a"][0], parts["a"][1], parts["b"][0], parts["b"][1], parts["c"][0], parts["c"][1]),
                         "mutable": {n: {"D0": assigned(parts["a"][0], n), "D1": assigned(parts["a"][1], n)} for n in spec.MUTABLE}
                         | {n: {"D0": assigned(parts["b"][0], n), "D1": assigned(parts["b"][1], n)} for n in MUTABLE_B}},
            "parents_sha256": hashlib.sha256((root / core.PARENTS).read_bytes()).hexdigest(),
            "reproduction_sha256": hashlib.sha256((root / core.REPRODUCTION).read_bytes()).hexdigest(),
            "reproduction_run": {"code_sha": reproduce_sha, "job": reproduce_job, "command": "make llm-rerank-reproduce",
                                 "problems": reproduction_run_problems(root, reproduce_sha, d1)},
            "pinned_modules_sha256": pinned, "pinned_modules_equal": all(v["D0"] == v["D1"] for v in pinned.values()),
            "minimum_detectable": minimum_detectable(root), "families": spec.family_counts(), "probe_b": probe_b,
            "rule": "between D0 and D1: (a) only the MUTABLE assignments by probe rules ii, iii, iv and vi; (b) only NORMALISE_STEPS by rule v; "
                    "(c) byte-identical; (d) only a wiring bug with a failing test first; (e) plumbing. After D1 parts (a)-(d) are frozen"}


SCORING_IMPORTS = (PARTS["a"], PARTS["b"], PARTS["d"])  # every scoring run imports these, so its source_sha256 must hold them


def source_problems(what: str, sources: dict[str, str] | None, expected: dict[str, str | None]) -> list[str]:
    """A scoring run's `source_sha256` (provenance.run_provenance: the sha256 of every app module the run imported, read
    from disk) against `expected`: parts (a)-(d) as committed at D1 and the pinned modules at D0. A file the run did not
    import is not compared; one of SCORING_IMPORTS missing means the record cannot show what ran. Unlike git_head, this
    catches a score made from uncommitted edits."""
    if not sources:
        return [f"{what}: no source_sha256, so the code it ran is unknown"]
    out = [f"{what}: {rel} is missing from its source_sha256" for rel in SCORING_IMPORTS if rel not in sources]
    for rel, want in expected.items():
        got = sources.get(rel)
        if got is not None and got != want:
            out.append(f"{what}: {rel} ran with sha256 {got[:12]}, not the declared {str(want)[:12]} (uncommitted or later edits)")
    return out


def check(root: Path) -> list[str]:
    """llm-rerank-check: every test generation shard and scoring run is at D1 or a descendant with parts (a)-(d)
    byte-identical to D1 (a scoring run by the sha256 of the files it imported, not only its git_head); D1 descends from
    D0; the D0-to-D1 diff is within the rules; parents.json.gz and reproduction.json match the sha256 recorded at D1, and
    the reproduce run's commit is recorded; rankgpt.py and the imported M46 modules match their D0 sha256."""
    path = root / core.DECLARATION
    if not path.exists():
        return [f"{core.DECLARATION} is missing"]
    decl = json.loads(path.read_text())
    d0, d1 = decl["D0"], decl["D1"]
    problems = []
    if not _is_ancestor(root, d0, d1):
        problems.append(f"D1 {d1[:12]} does not descend from D0 {d0[:12]}")
    problems += d0_d1_problems(_show(root, d0, PARTS["a"]), _show(root, d1, PARTS["a"]), _show(root, d0, PARTS["b"]), _show(root, d1, PARTS["b"]),
                               _show(root, d0, PARTS["c"]), _show(root, d1, PARTS["c"]))
    run = decl.get("reproduction_run") or {}
    if not run.get("code_sha"):
        problems.append(f"{core.DECLARATION} records no reproduce run (the commit and job that wrote {core.REPRODUCTION})")
    else:
        problems += reproduction_run_problems(root, run["code_sha"], d1)
    expected = {rel: sha256_text(_show(root, d1, rel)) for rel in PARTS.values()}
    expected |= {rel: v.get("D0") for rel, v in (decl.get("pinned_modules_sha256") or {}).items()}
    for rel, key in ((core.PARENTS, "parents_sha256"), (core.REPRODUCTION, "reproduction_sha256")):
        f = root / rel
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != decl.get(key):
            problems.append(f"{rel} does not match the sha256 recorded at D1")
    for rel, v in (decl.get("pinned_modules_sha256") or {}).items():
        f = root / rel
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != v["D0"]:
            problems.append(f"{rel} differs from its D0 sha256 (a merge changed it: report before scoring)")
    shas: dict[str, str] = {}
    m = root / core.MANIFEST
    if m.exists():
        for key, f in (json.loads(m.read_text()).get("files") or {}).items():
            for s in f.get("shards") or []:
                for sha in s.get("code_sha") or []:
                    shas[sha] = f"generation {key} shard {s['shard']}"
    for files in spec.RESULTS.values():
        for rel in files.values():
            f = root / rel
            if f.exists():
                blob = json.loads(f.read_text())
                head = blob.get("git_head")
                if head:
                    shas[head] = f"scoring run {rel}"
                else:
                    problems.append(f"{rel}: no git_head")
                problems += source_problems(f"scoring run {rel}", blob.get("source_sha256"), expected)
    for sha, what in sorted(shas.items()):
        if not _is_ancestor(root, d1, sha):
            problems.append(f"{what}: code {sha[:12]} does not descend from D1 {d1[:12]}")
            continue
        for part, rel in PARTS.items():
            if _show(root, d1, rel) != _show(root, sha, rel):
                problems.append(f"{what}: part ({part}) {rel} differs from D1 at {sha[:12]}")
    return problems


# ---------------------------------------------------------------- X1 and X2 timed on a generation job's GPU (dev lists)


def time_rerankers(root: Path, data_dir: Path, dataset: str, out: Path, device: str = "auto", step: str = "generate") -> dict[str, Any]:
    """X1 and X2 over this dataset's 20 dev lists (P0's head from parents.json.gz) on this GPU, one warm-up, then per
    query; written as one ce_timing entry. Runs in its own process before `ollama serve` starts."""
    from app.eval.models_2026 import free_gpu

    dev = load_parents(root)["datasets"][dataset]["dev"]
    b1, b2, _ = build_backends(root, data_dir, dataset, device)
    entry: dict[str, Any] = {"gpu": gpu_name(), "job": os.environ.get("SLURM_JOB_ID"), "step": step, "dataset": dataset, "n_lists": len(dev), "warmup": 1}
    for key, b in (("x1", b1), ("x2", b2)):
        b.rerank(dev[0]["text"], dev[0]["p0"][: spec.DEPTH])
        entry[key] = _ms([_time_rerank(b, q["text"], q["p0"][: spec.DEPTH])[1] for q in dev])
    del b1, b2
    free_gpu()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([entry], indent=1) + "\n")
    return entry


# ---------------------------------------------------------------- helpers


def _git_head(root: Path) -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # noqa: BLE001
        return None


def gpu_name() -> str:
    name = os.environ.get("M52_GPU_NAME")
    if name:
        return name
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True, stderr=subprocess.DEVNULL, timeout=30)
        return out.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("parents")
    s.add_argument("--data-dir", type=Path, required=True)
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--datasets", default=",".join(spec.DATASETS))
    s.add_argument("--device", default="auto")
    s = sub.add_parser("reproduce")
    s.add_argument("--data-dir", type=Path, required=True)
    s = sub.add_parser("declare")
    s.add_argument("--d0", required=True)
    s.add_argument("--d1", required=True)
    s.add_argument("--probe-b", required=True, choices=("finished", "past its deadline"))
    s.add_argument("--reproduce-sha", required=True, help="the commit the reproduce run that wrote reproduction.json ran at")
    s.add_argument("--reproduce-job", required=True, help="its Slurm job id")
    sub.add_parser("check")
    s = sub.add_parser("score")
    s.add_argument("--family", choices=spec.FAMILIES, required=True)
    s.add_argument("--dataset", choices=spec.DATASETS, required=True)
    s.add_argument("--data-dir", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--cut", default="", help="';'-separated '[<dataset>:]<row>=<reason>' (no dataset: every dataset)")
    s = sub.add_parser("worklist")
    s.add_argument("--data-dir", type=Path, required=True)
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--datasets", default=",".join(spec.DATASETS))
    s.add_argument("--queries", choices=("test", "dev"), default="test")
    s = sub.add_parser("generate")
    s.add_argument("--data-dir", type=Path, required=True)
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--dataset", choices=spec.DATASETS, required=True)
    s.add_argument("--method", choices=spec.METHODS, required=True)
    s.add_argument("--variant", choices=spec.PASSAGE_VARIANTS, default="bar")
    s.add_argument("--model", choices=tuple(spec.MODELS), required=True)
    s.add_argument("--shard", default="1/1")
    s.add_argument("--queries", choices=("test", "dev"), default="test")
    s.add_argument("--deadline", type=float, default=None)
    s.add_argument("--n-gpus", type=int, default=1)
    s = sub.add_parser("merge")
    s.add_argument("--data-dir", type=Path, required=True)
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--items", required=True, help="space-separated dataset:method:variant:model")
    s = sub.add_parser("probe-report")
    s.add_argument("--work", type=Path, required=True)
    s.add_argument("--models", default=",".join(spec.MODELS))
    s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("time-rerankers")
    s.add_argument("--data-dir", type=Path, required=True)
    s.add_argument("--dataset", choices=spec.DATASETS, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--step", default="generate", choices=("generate", "probe"))
    args = p.parse_args(argv)
    if args.cmd == "parents":
        meta = parents_command(ROOT, args.data_dir, args.out_dir, [d for d in args.datasets.split(",") if d], args.device)
        print(json.dumps({"parents_sha256": meta["parents_sha256"], "checks": meta["checks"]}, indent=1))
        return 0
    if args.cmd == "reproduce":
        out = reproduce_command(ROOT, args.data_dir)
        (ROOT / core.REPRODUCTION).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        for d, e in out["datasets"].items():
            print(f"{d}: P0/X1 {e['p0_x1']['reading']}; X2 {e['x2']['reading']} {e['x2'].get('label', '')}")
        return 0
    if args.cmd == "declare":
        out = declare(ROOT, args.d0, args.d1, args.probe_b, args.reproduce_sha, args.reproduce_job)
        (ROOT / core.DECLARATION).write_text(json.dumps(out, indent=1) + "\n")
        print(json.dumps(out, indent=1))
        return 1 if out["d0_to_d1"]["problems"] or out["reproduction_run"]["problems"] or not out["pinned_modules_equal"] else 0
    if args.cmd == "score":
        return score(ROOT, args.family, args.dataset, args.data_dir, args.out, args.cut)
    if args.cmd == "check":
        problems = check(ROOT)
        for line in problems:
            print(f"  - {line}")
        print(f"llm-rerank-check: {'OK' if not problems else f'{len(problems)} problems'}")
        return 1 if problems else 0
    if args.cmd == "worklist":
        out = worklist_command(ROOT, args.data_dir, args.work, [d for d in args.datasets.split(",") if d], args.queries)
        print(json.dumps(out, indent=1))
        return 0
    if args.cmd == "generate":
        base_url = os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        print(json.dumps({"server": server_check(base_url, args.model)}), flush=True)
        summary = generate(ROOT, args.data_dir, args.work, args.dataset, args.method, args.variant, args.model, args.shard, which=args.queries,
                           base_url=base_url, deadline=args.deadline, n_gpus=args.n_gpus,
                           determinism_n=spec.DETERMINISM_N if args.queries == "test" else 0)
        print(json.dumps(summary), flush=True)
        return 0 if summary["complete"] or summary["stopped_before_deadline"] else 1
    if args.cmd == "merge":
        items = [tuple(x.split(":")) for x in args.items.split() if x]
        manifest = merge_command(ROOT, args.data_dir, args.work, items)
        print(json.dumps({"files": {k: {"n_calls": v["n_calls"], "bytes": v["bytes"]} for k, v in manifest["files"].items()},
                          "incomplete": manifest["incomplete"], "total_bytes": manifest["total_bytes"]}, indent=1))
        return 0
    if args.cmd == "probe-report":
        report = probe_report(ROOT, args.work, [m for m in args.models.split(",") if m])
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
        print(json.dumps(report["rules"], indent=1))
        return 0
    if args.cmd == "time-rerankers":
        print(json.dumps(time_rerankers(ROOT, args.data_dir, args.dataset, args.out, step=args.step)))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
