"""The GPU side of M53: the cell runner, the flush, the pilot (dev corpora only) and the retrieval preflight
(app/eval/long_context.py holds the constants, the layouts and the CPU side).

    python -m app.eval.long_context_run pilot --model M --work DIR --corpora-dir DIR --beir-data-dir DIR [--parts A,B,C]
    python -m app.eval.long_context_run run --model M --cells rag,full,... --work DIR --beir-data-dir DIR

Every answer call goes through M47's MeteredClient (trial 0: the committed request {temperature 0, seed 0}, plus the
answer cap added in place by M53's Client subclass, think false, timeout 1,800 s, the job's context; M47's files are used
read-only). The flush is a raw POST here,
because MeteredClient adds num_predict 256 to every non-answer call; it writes MeteredClient's record shape with role
`flush`. A call is cold when its prompt_eval_cached_count is at most 16 tokens, read from the server.

Rows are append-only JSONL, one file per (model, cell), one line per call (flushes included), flushed and fsynced. The
resume unit is the cell: a resumed cell starts with a flush at its first missing question. An infrastructure error is
re-run on resume with the same request (`attempt` + 1, the old line kept); a client timeout is re-run once at 3,600 s,
and a second one stops the job as a configuration defect; an input cut stops the job (Protocol, failure rules).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from app.eval import agent_loops as al
from app.eval import agent_loops_run as run
from app.eval import long_context as lc
from app.eval.gold import GoldQuestion
from app.eval.harness import project_root
from app.eval.provenance import device_info
from app.retrieval.types import Chunk

EXIT_INPUT_CUT, EXIT_TIMEOUT, EXIT_CONFIG, EXIT_ERRORS = 6, 7, 8, 4


class Client(run.MeteredClient):
    """M47's MeteredClient, used read-only, with two M53 hooks: an answer call carries the answer cap (num_predict
    1,024), added to the options dict in place before the request is sent, so the record M47's call() stores (that same
    dict) shows the options as sent; and the server-log delta of the last call is kept, so an input cut can be told
    from a filled generation by its log line. The flush, the unload and the memory probe go through _http with no cap."""

    last_log = ""
    _capping = False

    def call(self, prompt: str, *, role: str, template: str, ref: dict) -> str:
        self._capping = role == "answer"
        try:
            return super().call(prompt, role=role, template=template, ref=ref)
        finally:
            self._capping = False

    def _http(self, route: str, body: dict, timeout: float) -> dict:
        if self._capping and route == "/api/generate":
            body["options"].update(lc.ANSWER_EXTRA_OPTIONS)
        return super()._http(route, body, timeout)

    def _new_log(self) -> str:
        self.last_log = super()._new_log()
        return self.last_log


def make_client(model: str, *, timeout: float = lc.TIMEOUT_S, post=None, server_log: str | None = None) -> Client:
    return Client(model, trial=0, think=lc.THINK, timeout=timeout, post=post, server_log=server_log, keep_alive=lc.KEEP_ALIVE,
                  context_length=lc.CONTEXT)


def expected_answer_options() -> dict[str, Any]:
    return {**lc.ANSWER_OPTIONS, **lc.ANSWER_EXTRA_OPTIONS}


def cache_key(digest: str, options: dict, think: bool, context: int, prompt_sha256: str) -> str:
    """M53's cache key: the model digest, the options as sent, think, the server context and the prompt's sha256."""
    return hashlib.sha256(json.dumps([digest, options, think, context, prompt_sha256], sort_keys=True).encode()).hexdigest()


def cached_count(rec: dict) -> int | None:
    v = (rec.get("cache_fields") or {}).get("prompt_eval_cached_count")
    return None if v is None else int(v)


def is_cold(rec: dict) -> bool | None:
    c = cached_count(rec)
    return None if c is None else c <= lc.COLD_MAX_CACHED


def flush(client: Client) -> dict[str, Any]:
    """The flush: a raw POST of the literal flush prompt (think false, {temperature 0, seed 0, num_predict 4}), never
    scored; it replaces the slot's cache. Returns MeteredClient's record shape with role `flush`."""
    body = {"model": client.model, "prompt": lc.FLUSH_PROMPT, "stream": False, "keep_alive": lc.KEEP_ALIVE, "think": False,
            "options": dict(lc.FLUSH_OPTIONS)}
    rec: dict[str, Any] = {"role": "flush", "template": "flush", "ref": {}, "prompt_sha256": lc.FLUSH_SHA256,
                           "prompt_chars": len(lc.FLUSH_PROMPT), "options": dict(lc.FLUSH_OPTIONS), "think": False}
    t0 = time.perf_counter()
    try:
        payload = client._http("/api/generate", body, client.timeout)
    except Exception as e:  # noqa: BLE001 - kept in the row; a failed flush stops the cell (its next call is not cold)
        rec.update(seconds=round(time.perf_counter() - t0, 3), error={"class": "infrastructure", "kind": "flush_failed",
                                                                      "message": f"{type(e).__name__}: {e}"[:400]})
        client._new_log()
        return rec
    rec["seconds"] = round(time.perf_counter() - t0, 3)
    rec.update({"reply": payload.get("response") or "", "prompt_eval_count": payload.get("prompt_eval_count"),
                "eval_count": payload.get("eval_count"), "done_reason": payload.get("done_reason"),
                "durations_ns": {k: payload.get(k) for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")},
                "cache_fields": {k: v for k, v in payload.items() if "cache" in k.lower()}})
    rec["truncated_prompt"] = bool(al.TRUNCATION_RE.search(client._new_log()))
    return rec


def unload(client: Client) -> dict[str, Any]:
    """The cold gate's declared remedy: unload the model (keep_alive 0) before a cold call."""
    t0 = time.perf_counter()
    try:
        client._http("/api/generate", {"model": client.model, "keep_alive": 0}, 120)
        ok = True
    except Exception:  # noqa: BLE001
        ok = False
    client._new_log()
    return {"role": "unload", "ok": ok, "seconds": round(time.perf_counter() - t0, 3)}


# ---- rows --------------------------------------------------------------------------------------------------------------
def cell_file(work: Path, model: str, corpus: str, cell: str) -> Path:
    return Path(work) / "calls" / corpus / model.replace(":", "-") / f"{cell}.jsonl"


def read_rows(path: Path) -> list[dict]:
    return run.read_rows(path, repair=True)


def append(path: Path, row: dict) -> None:
    run.append_row(path, row)


def answer_rows(rows: Sequence[dict]) -> list[dict]:
    return [r for r in rows if r.get("kind") == "answer"]


def done_ids(rows: Sequence[dict], reissue: bool = False) -> set[tuple[str, int]]:
    """(id, slot) of answers whose last attempt is neither an infrastructure failure nor a client timeout: a timeout
    whose re-run never wrote a row (the job was killed during the 3,600 s re-run) is re-run on resume."""
    last: dict[tuple[str, int], dict] = {}
    for r in answer_rows(rows):
        if bool(r.get("reissue")) == reissue:
            last[(r["id"], r.get("slot", 0))] = r
    return {k for k, r in last.items() if (r.get("failure") or {}).get("class") not in ("infrastructure", "model_timeout")}


def timeouts_before(rows: Sequence[dict], reissue: bool = False) -> dict[tuple[str, int], int]:
    """(id, slot) -> the number of its attempts that failed with a client timeout: one or more means its next attempt
    is the timeout's re-run (at RETRY_TIMEOUT_S), and a timeout there is the second one."""
    out: dict[tuple[str, int], int] = {}
    for r in answer_rows(rows):
        if bool(r.get("reissue")) == reissue and (r.get("failure") or {}).get("class") == "model_timeout":
            out[(r["id"], r.get("slot", 0))] = out.get((r["id"], r.get("slot", 0)), 0) + 1
    return out


def server_gates(log_text: str) -> dict[str, Any]:
    """The cache-RAM and full-offload lines of a server log: whether llama-server's host-RAM prompt cache is enabled,
    and every "offloaded N/N layers to GPU" pair (full when both numbers are equal)."""
    pairs = [(int(a), int(b)) for a, b in lc.OFFLOAD_RE.findall(log_text)]
    return {"cache_ram_enabled": lc.CACHE_RAM_LINE in log_text, "offloaded": pairs,
            "full_offload": bool(pairs) and all(a == b for a, b in pairs),
            "checkpoint_lines": sum(1 for line in log_text.splitlines() if "created context checkpoint" in line),
            "fit_lines": [line[-200:] for line in log_text.splitlines() if "fitting params to device memory" in line][:8]}


# ---- one cell ---------------------------------------------------------------------------------------------------------
class CellRunner:
    """Runs (model, cell) plans: a flush, then each question's answer call in order; then the cell's cold re-issues,
    each after a flush. `plan` is a list of (id, question, units, slot). Rows carry the chunk-table indices of `shown`."""

    def __init__(self, model: str, corpus: str, work: Path, table_index: dict[str, int], *, post=None, server_log: str | None = None,
                 segment: dict | None = None, digest: str = "", unload_before_cold: bool = False):
        self.model, self.corpus, self.work = model, corpus, Path(work)
        self.index = table_index
        self.post, self.server_log = post, server_log
        self.client = make_client(model, post=post, server_log=server_log)
        self.segment = segment or {}
        self.digest = digest
        self.unload_before_cold = unload_before_cold
        self.completed: dict[str, dict] = {}  # cache key -> the completed call's (cell, id, slot, attempt)
        self.errors_in_a_row = 0
        self.seq = 0
        self.flushed = False  # the previous call of this runner was a flush

    def _row(self, cell: str, kind: str, **kw) -> dict:
        self.seq += 1
        return {"kind": kind, "model": self.model, "corpus": self.corpus, "cell": cell, "job": self.segment.get("job"),
                "gpu": (self.segment.get("device") or {}).get("device_name"), "seq": self.seq,
                "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw}

    def do_flush(self, path: Path, cell: str) -> dict:
        """A flush, repeated until one succeeds: the next answer call is sent only after a successful flush (so a call
        meant to be cold never follows a failed one); five failures in a row stop the job."""
        while True:
            pre = unload(self.client) if self.unload_before_cold else None
            rec = flush(self.client)
            row = self._row(cell, "flush", calls=[rec], unload=pre, failure=rec.get("error"))
            append(path, row)
            self.flushed = not rec.get("error")
            if not rec.get("error"):
                return row
            self.errors_in_a_row += 1
            if self.errors_in_a_row >= lc.MAX_ERRORS_IN_A_ROW:
                raise run.JobStop(f"{self.errors_in_a_row} calls failed in a row (flush, {cell})")

    def answer(self, path: Path, cell: str, qid: str, question: str, units: Sequence[Chunk], *, slot: int = 0, reissue: bool = False,
               attempt: int = 1, timeouts: int = 0) -> dict:
        """One answer call. timeouts: how many earlier attempts of this (id, slot) failed with a client timeout; with one,
        this attempt is the re-run, sent at RETRY_TIMEOUT_S (also when it resumes in a later job), and a timeout here is
        the second, a configuration defect."""
        if timeouts and self.client.timeout < lc.RETRY_TIMEOUT_S:
            slow = make_client(self.model, timeout=lc.RETRY_TIMEOUT_S, post=self.post, server_log=self.server_log)
            slow._log_offset = self.client._log_offset
            keep, self.client = self.client, slow
            try:
                return self.answer(path, cell, qid, question, units, slot=slot, reissue=reissue, attempt=attempt, timeouts=timeouts)
            finally:
                keep._log_offset = self.client._log_offset
                self.client = keep
        after_flush, self.flushed = self.flushed, False
        prompt = lc.prompt_for(question, units)
        psha = run.sha256_text(prompt)
        key = cache_key(self.digest, expected_answer_options(), lc.THINK, lc.CONTEXT, psha)
        shown = [self.index[c.chunk_id] for c in units]
        base = {"id": qid, "slot": slot, "reissue": reissue, "attempt": attempt, "after_flush": after_flush, "cache_key": key,
                "prompt_sha256": psha, "prompt_chars": len(prompt), "n": len(units)}
        if key in self.completed and not reissue and cell != "full-cold":
            src = self.completed[key]
            row = self._row(cell, "answer", **base, answer={"raw": src["raw"], "shown": shown}, calls=[], failure=None,
                            served_from_call=src["ref"], cold=None, cached=None, trigger=None)
            append(path, row)
            return row
        ref = {"question": question, "shown": shown, "n": len(units)}
        trigger = None
        try:
            raw = self.client.call(prompt, role="answer", template=run.ANSWER_TEMPLATE, ref=ref)
            failure = None
            self.errors_in_a_row = 0
        except run.CallError as e:
            raw, failure = "", {"class": e.cls, "kind": e.kind, "message": str(e)[:400]}
            self.errors_in_a_row += 1
        rec = self.client.records[-1]
        self.client.reset()
        kind = al.call_truncation(rec, lc.CONTEXT) if not failure else None
        if not failure and (kind == "input_cut" or "truncating input prompt" in (self.client.last_log or "")):
            trigger = {"kind": "input_cut", "prompt_eval_count": rec.get("prompt_eval_count"), "context": lc.CONTEXT}
        if failure and failure["kind"] == "client_timeout":
            failure = {**failure, "class": "model_timeout"}  # never a 0: re-run once at the longer timeout (M53's rule)
        if not failure:
            bad = config_problems(rec)
            if bad:
                trigger = {"kind": "configuration_mismatch", "problems": bad}
        row = self._row(cell, "answer", **base, answer={"raw": raw, "shown": shown}, calls=[rec], failure=failure,
                        served_from_call=None, cold=is_cold(rec) if not failure else None, cached=cached_count(rec) if not failure else None,
                        trigger=trigger)
        append(path, row)
        if trigger:
            raise CellStop(trigger["kind"], EXIT_INPUT_CUT if trigger["kind"] == "input_cut" else EXIT_CONFIG)
        if failure and failure["class"] == "model_timeout":
            if timeouts >= 1:
                stop = self._row(cell, "trigger", id=qid, slot=slot, reissue=reissue,
                                 trigger={"kind": "second_client_timeout", "attempts": attempt})
                append(path, stop)
                raise CellStop("second_client_timeout", EXIT_TIMEOUT)
            return self.answer(path, cell, qid, question, units, slot=slot, reissue=reissue, attempt=attempt + 1, timeouts=timeouts + 1)
        if not failure and not reissue and cell != "full-cold":
            self.completed.setdefault(key, {"raw": raw, "ref": {"cell": cell, "id": qid, "slot": slot, "attempt": attempt}})
        if self.errors_in_a_row >= lc.MAX_ERRORS_IN_A_ROW:
            raise run.JobStop(f"{self.errors_in_a_row} calls failed in a row (last {cell} {qid})")
        return row

    def run_cell(self, cell: str, plan: Sequence[tuple[str, str, Sequence[Chunk]]], reissues: Sequence[tuple[str, str, Sequence[Chunk]]] = (),
                 *, flush_each: bool = False) -> dict[str, int]:
        """flush_each: every question after its own flush (full-cold, and the pilot's cold re-issues)."""
        path = cell_file(self.work, self.model, self.corpus, cell)
        rows = read_rows(path)
        self.seed_completed()
        done = done_ids(rows)
        attempts = {(r["id"], r.get("slot", 0)): r.get("attempt", 1) for r in answer_rows(rows) if not r.get("reissue")}
        tos = timeouts_before(rows)
        need_flush = True
        n_new = 0
        for slot, (qid, question, units) in enumerate(plan):
            if (qid, slot) in done:
                need_flush = True  # a later missing question starts after a flush (the resume unit is the cell)
                continue
            if need_flush or flush_each:
                self.do_flush(path, cell)
                need_flush = False
            self.answer(path, cell, qid, question, units, slot=slot, attempt=attempts.get((qid, slot), 0) + 1, timeouts=tos.get((qid, slot), 0))
            n_new += 1
        rdone = done_ids(rows, reissue=True)
        rattempts = {(r["id"], r.get("slot", 0)): r.get("attempt", 1) for r in answer_rows(rows) if r.get("reissue")}
        rtos = timeouts_before(rows, reissue=True)
        for slot, (qid, question, units) in enumerate(reissues):
            if (qid, slot) in rdone:
                continue
            self.do_flush(path, cell)
            self.answer(path, cell, qid, question, units, slot=slot, reissue=True, attempt=rattempts.get((qid, slot), 0) + 1,
                        timeouts=rtos.get((qid, slot), 0))
            n_new += 1
        return {"new_calls": n_new}

    def seed_completed(self) -> None:
        """M53's cache key across jobs: every completed, non-re-issue answer call in any of this model's cell files (in
        the cells' declared order, file order within a cell; the first wins, as in one job) is a call an identical
        later prompt is served from. So a rag-L cell resumed in a later job than rag's is still served from rag."""
        d = cell_file(self.work, self.model, self.corpus, "x").parent
        files = sorted(d.glob("*.jsonl"), key=lambda p: (lc.CELLS.index(p.stem) if p.stem in lc.CELLS else len(lc.CELLS), p.stem))
        for p in files:
            for r in answer_rows(read_rows(p)):
                if (r.get("calls") and not r.get("failure") and not r.get("reissue") and not r.get("trigger") and r.get("cell") != "full-cold"
                        and r.get("cache_key")):
                    self.completed.setdefault(r["cache_key"], {"raw": r["answer"]["raw"], "ref": {"cell": r["cell"], "id": r["id"],
                                                                                             "slot": r.get("slot", 0), "attempt": r.get("attempt", 1)}})


class CellStop(RuntimeError):
    def __init__(self, kind: str, code: int):
        super().__init__(kind)
        self.kind, self.code = kind, code


def config_problems(rec: dict) -> list[str]:
    """M47's configuration check on one answer call: the options as sent and think. The server's settings (digest,
    version, context, threads, cache-RAM and offload lines) are one server and one model per job, so they are checked
    per job segment: at its start (segment_problems, ollama_checks, the start gates) and, from the segments sidecar, by
    the results' --check (the end gates included)."""
    out = []
    if rec.get("options") != expected_answer_options():
        out.append(f"options {rec.get('options')}")
    if rec.get("think") is not lc.THINK:
        out.append(f"think {rec.get('think')}")
    return out


# ---- chunk tables ---------------------------------------------------------------------------------------------------
def chunk_table(block: Sequence[Chunk], distractors: Sequence[Chunk], keep_text: bool = True) -> list[dict]:
    """The chunk table rows: the block's chunks first (their text, from M47's table), then each distractor once in first-use
    order (`"text": ""`, since BEIR text is not committed; cited_answer needs only the path and the byte range)."""
    out, seen = [], set()
    for c in list(block) + list(distractors):
        if c.chunk_id in seen:
            continue
        seen.add(c.chunk_id)
        is_block = len(out) < len(block)
        out.append({"id": c.chunk_id, "path": c.path, "start": c.start_byte, "end": c.end_byte, "sha256": run.sha256_text(c.text),
                    "text": c.text if (is_block or keep_text) else ""})
    return out


# ---- the job helpers -------------------------------------------------------------------------------------------------
def nvidia_used_mib() -> int | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
        return int(out.stdout.strip().splitlines()[0])
    except Exception:  # noqa: BLE001
        return None


def segment_info(model: str, base_url: str | None, *, check_ollama: bool = True) -> dict[str, Any]:
    job, task = os.environ.get("SLURM_JOB_ID"), os.environ.get("SLURM_ARRAY_TASK_ID")
    jobtag = f"{os.environ.get('SLURM_ARRAY_JOB_ID')}_{task}" if task is not None else job  # the kept logs' names (m53_common.sh)
    seg: dict[str, Any] = {"job": job, "array_task": task, "jobtag": jobtag, "model": model,
                           "commit": al.git_head_sha(project_root()), "device": device_info("auto"),
                           "context_length_env": os.environ.get("OLLAMA_CONTEXT_LENGTH"), "threads": os.environ.get("LLAMA_ARG_THREADS"),
                           "threads_batch": os.environ.get("LLAMA_ARG_THREADS_BATCH"), "cache_ram_env": os.environ.get("LLAMA_ARG_CACHE_RAM"),
                           "num_parallel": os.environ.get("OLLAMA_NUM_PARALLEL"), "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if check_ollama:
        seg["ollama"] = run.ollama_checks(model, base_url)
    return seg


def segment_problems(seg: dict) -> list[str]:
    out = []
    if str(seg.get("context_length_env")) != str(lc.CONTEXT):
        out.append(f"OLLAMA_CONTEXT_LENGTH {seg.get('context_length_env')}, not {lc.CONTEXT}")
    if str(seg.get("cache_ram_env")) != lc.CACHE_RAM_ENV["LLAMA_ARG_CACHE_RAM"]:
        out.append(f"LLAMA_ARG_CACHE_RAM {seg.get('cache_ram_env')}, not 0")
    if str(seg.get("num_parallel")) != "1":
        out.append(f"OLLAMA_NUM_PARALLEL {seg.get('num_parallel')}, not 1")
    cpus = os.environ.get("SLURM_CPUS_PER_TASK")
    if cpus and (seg.get("threads") != cpus or seg.get("threads_batch") != cpus):
        out.append(f"threads {seg.get('threads')}/{seg.get('threads_batch')}, not the {cpus} CPUs allocated")
    return out


def write_segment(work: Path, name: str, seg: dict) -> None:
    d = Path(work) / "segments"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}-{seg.get('jobtag') or 'local'}.json").write_text(json.dumps(seg, indent=1) + "\n")


def read_log(path: str | None) -> str:
    if not path or not os.path.exists(path):
        return ""
    return Path(path).read_text(errors="replace")


# ---- the pilot (dev corpora only) ------------------------------------------------------------------------------------
def pilot_questions(gold: Sequence[GoldQuestion]) -> list[GoldQuestion]:
    """Pilot A: the first 20 simple_factual and the first 20 other questions of the dev corpus, in gold order."""
    sf = [q for q in gold if q.category == lc.SIMPLE][: lc.PILOT_A_PER_KIND]
    other = [q for q in gold if q.category != lc.SIMPLE][: lc.PILOT_A_PER_KIND]
    keep = {q.id for q in sf + other}
    return [q for q in gold if q.id in keep]


def dev_layouts(root: Path, data_dir: Path, corpora_dir: Path, corpus: str = lc.DEV_CORPUS) -> dict[str, Any]:
    """The pilot's padded layouts on the dev corpus at the provisional budgets (r0 = 3.6): the dev corpus's block, the
    seed-253 SciFact order over the pool filtered with the dev corpus's own paths and golds, its longest question."""
    from app.eval.agent_loops_run import corpus_gold

    files_root = lc.dev_files_root(corpora_dir, corpus)
    gold = corpus_gold(corpus, root)
    block = lc.corpus_block(files_root)
    filt = lc.LexicalFilter(lc.dev_corpus_paths(corpora_dir, corpus), gold)
    pool = lc.eligible_pool(data_dir, "scifact", filt, keep_text=True)
    order = [pool["chunks"][d] for d in lc.seeded_order(pool["sorted_docids"], lc.SEEDS["dev"])]
    budgets = {L: lc.budget(L, lc.PILOT_R0) for L in lc.LENGTHS}
    q = lc.longest_question(gold).question
    lay = lc.build_layouts(block, {"scifact": order}, budgets, q, extra=False)
    return {"files_root": files_root, "gold": gold, "block": block, "order": order, "budgets": budgets, "layouts": lay,
            "pool_sha256": lc.sha256_text(json.dumps(pool["sorted_docids"])), "longest": q}


def pilot(args) -> int:
    root = project_root()
    if not args.no_freeze_check:
        probs = lc.freeze_problems(root, "F1")
        if probs:
            raise SystemExit("refusing to run the pilot: " + "; ".join(probs))
    model, work = args.model, Path(args.work)
    base_url = os.environ.get("OLLAMA_BASE_URL")
    server_log = os.environ.get("OLLAMA_LOG")
    seg = segment_info(model, base_url, check_ollama=not args.no_ollama_check)
    gates = server_gates(read_log(server_log))
    seg["server_gates_at_start"] = gates
    probs = segment_problems(seg) if not args.no_ollama_check else []
    parts = set(args.parts.split(","))
    dev = dev_layouts(root, args.beir_data_dir, args.corpora_dir)
    table = chunk_table(dev["block"], [c for lay in dev["layouts"].values() for c in lay["units"]], keep_text=False)
    index_of = {row["id"]: i for i, row in enumerate(table)}
    (work / "pilot").mkdir(parents=True, exist_ok=True)
    (work / "pilot" / "chunks.json").write_text(json.dumps({"corpus": lc.DEV_CORPUS, "chunks": table}) + "\n")
    runner = CellRunner(model, lc.DEV_CORPUS, work / "pilot", index_of, server_log=server_log, segment=seg,
                        digest=(seg.get("ollama") or {}).get("digest", ""), unload_before_cold=args.unload_before_cold)
    seg["unload_before_cold"] = args.unload_before_cold
    seg["layouts"] = {c: {"k": v["k"], "j": v["j"], "units": len(v["units"]), "chars": len(lc.prompt_for(dev["longest"], v["units"]))}
                      for c, v in dev["layouts"].items()}
    seg["budgets"], seg["pool_sha256"] = dev["budgets"], dev["pool_sha256"]
    stopped = None
    if probs:
        stopped = "configuration: " + "; ".join(probs)
    try:
        if not stopped and "A" in parts:
            prep = json.loads((work / "pilot" / "prep.json").read_text())
            gold_by_id = {q.id: q for q in dev["gold"]}
            qs = [gold_by_id[i] for i in prep["questions"]]
            by_id = {c.chunk_id: c for c in dev["block"]}
            rag = [(q.id, q.question, [by_id[c] for c in prep["rag"][q.id]]) for q in qs]
            seg["pilot_a"] = {k: prep[k] for k in ("questions", "search_cache_sha256", "in_job_searches", "commit")}
            runner.run_cell("rag", rag)
            full = [(q.id, q.question, dev["block"]) for q in qs]
            runner.run_cell("full", full, reissues=full[: lc.PILOT_FULL_REISSUES])
        if not stopped and "C" in parts:
            seg["memory_probe"] = memory_probe(runner.client, server_log)  # C before B: the eligibility read (a full offload at C) does not wait on the slow 128k cells
        if not stopped and "B" in parts:
            qs = dev["gold"][: lc.PILOT_B_QUESTIONS]
            for cell in lc.PADDED_CELLS[:12]:
                units = dev["layouts"][cell]["units"]
                plan = [(q.id, q.question, units) for q in qs]
                try:
                    runner.run_cell(cell, plan, reissues=plan[-1:])
                except CellStop as e:  # the pilot records an input cut or a second timeout and goes on to the next cell
                    seg.setdefault("cell_stops", []).append({"cell": cell, "kind": e.kind})
    except CellStop as e:
        stopped = f"{e.kind}"
    except run.JobStop as e:
        stopped = str(e)
    seg["server_gates_at_end"] = server_gates(read_log(server_log))
    seg.update(ended=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stopped=stopped)
    write_segment(work / "pilot", f"pilot-{model.replace(':', '-')}", seg)
    print(json.dumps({"model": model, "parts": sorted(parts), "stopped": stopped}))
    return 0 if not stopped else 4


def pilot_prep(args) -> int:
    """Pilot A's `rag` units on the dev corpus, searched over the real index (bge-small, bge-reranker-v2-m3, the router,
    staleness Tier 1) BEFORE Ollama starts, so the retrieval models never share the GPU with the generator: M47's
    search cache serves the questions it holds, the rest are searched here. Writes WORK/pilot/prep.json."""
    from app.eval.agent_loops_run import SearchProxy, build_real_index, load_cache, shared_search
    from app.graph.staleness import cluster_versions

    root = project_root()
    if not args.no_freeze_check:
        probs = lc.freeze_problems(root, "F1")
        if probs:
            raise SystemExit("refusing to run the pilot prep: " + "; ".join(probs))
    from app.eval.agent_loops_run import corpus_gold

    files_root = lc.dev_files_root(args.corpora_dir)
    qs = pilot_questions(corpus_gold(lc.DEV_CORPUS, root))
    index = build_real_index(files_root)
    cache, cache_sha = load_cache(root / al.SEARCH_CACHE, lc.DEV_CORPUS)
    proxy = SearchProxy(index, cache)
    clusters = cluster_versions(index.chunks)
    rag = {q.id: [h.chunk.chunk_id for h in shared_search(proxy, clusters, q.question)[: al.TOP_N]] for q in qs}
    out = {"corpus": lc.DEV_CORPUS, "questions": [q.id for q in qs], "rag": rag, "search_cache_sha256": cache_sha,
           "in_job_searches": len(proxy.job_cache), "commit": al.git_head_sha(root), "device": device_info("auto")}
    d = Path(args.work) / "pilot"
    d.mkdir(parents=True, exist_ok=True)
    (d / "prep.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("corpus", "in_job_searches", "search_cache_sha256")}))
    return 0


def memory_probe(client: Client, server_log: str | None) -> list[dict]:
    """Pilot C: the model loaded at each condition-sized context and at C, each with a 1-token generation; GPU memory
    after the load, /api/ps, and the server log's offload lines of that load."""
    out = []
    for ctx in lc.MEMORY_PROBE_CONTEXTS:
        client._new_log()
        body = {"model": client.model, "prompt": lc.FLUSH_PROMPT, "stream": False, "keep_alive": lc.KEEP_ALIVE, "think": False,
                "options": {"temperature": 0, "seed": 0, "num_predict": 1, "num_ctx": ctx}}
        t0 = time.perf_counter()
        try:
            payload = client._http("/api/generate", body, client.timeout)
            err = None
        except Exception as e:  # noqa: BLE001
            payload, err = {}, f"{type(e).__name__}: {e}"[:300]
        log = client._new_log()
        try:
            ps = run.ps_entry(client.model, client.base_url)
        except Exception as e:  # noqa: BLE001
            ps = {"error": str(e)[:200]}
        out.append({"num_ctx": ctx, "seconds": round(time.perf_counter() - t0, 3), "error": err, "nvidia_used_mib": nvidia_used_mib(),
                    "ps": ps, "load_duration_ns": payload.get("load_duration"), "gates": server_gates(log)})
    return out


# ---- the fixture: tasks, units, the retrieval preflight and the run --------------------------------------------------
TASKS = {  # (model key, task) -> cells, in the declared queue order (Q's bar cells first)
    ("Q", "T1"): ("rag", "full", "full-cold") + lc.RAG_L_CELLS,
    ("Q", "T2"): tuple(f"pad-{L}-{p}" for L in ("8k", "32k") for p in lc.POSITIONS),
    ("Q", "T3"): tuple(f"pad-64k-{p}" for p in lc.POSITIONS),
    ("Q", "T4"): ("pad-128k-start", "pad-128k-mid"),
    ("Q", "T5"): ("pad-128k-end", "pad-128k-mid-seedB", "pad-128k-mid-fiqa"),
    ("G", "T1"): ("rag", "full", "full-cold") + lc.RAG_L_CELLS,
    ("G", "T2"): tuple(f"pad-{L}-{p}" for L in ("8k", "32k", "64k") for p in lc.POSITIONS),
    ("G", "T3"): tuple(f"pad-128k-{p}" for p in lc.POSITIONS),
    ("X", "T1"): ("rag", "full") + tuple(f"pad-{L}-{p}" for L in ("8k", "32k") for p in lc.POSITIONS),
    ("X", "T2"): tuple(f"pad-{L}-{p}" for L in ("64k", "128k") for p in lc.POSITIONS),
}


def padded_corpus(out: Path, root: Path, distractors: Sequence[Chunk]) -> Path:
    """A padded corpus in fixture_manifest's layout: OUT/files/ holds fixture v1's files byte for byte and each
    distractor as library/<source>-<docid>.md; OUT/MANIFEST.json lists every file with its mtime (fixture files at
    their frozen mtimes, distractors at 1,600,000,000). Returns the files directory."""
    import shutil

    src = root / "bench" / "corpus" / "files"
    manifest = json.loads((root / "bench" / "corpus" / "MANIFEST.json").read_text())
    files = Path(out) / "files"
    files.mkdir(parents=True, exist_ok=False)
    entries = []
    for e in manifest["files"]:
        dst = files / e["path"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src / e["path"], dst)
        entries.append({"path": e["path"], "mtime": e["mtime"]})
    for c in distractors:
        dst = files / c.path
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(c.metadata["raw"].encode("utf-8"))
        entries.append({"path": c.path, "mtime": lc.DISTRACTOR_MTIME})
    (Path(out) / "MANIFEST.json").write_text(json.dumps({"root": "files", "files": entries}, indent=1) + "\n")
    return files


def fixture_units(root: Path, data_dir: Path, layouts: dict) -> dict[str, Any]:
    """Every padded cell's units rebuilt from the layouts file and the pinned zips (each distractor's sha256 checked),
    the fixture block, and the chunk table (block first, then each distractor once in first-use order)."""
    fx = lc.fixture_orders(root, data_dir, layouts["budgets"]["128k"])
    block = fx["block"]
    by_doc = {(c.path): c for order in fx["orders"].values() for c in order}
    by_block = {c.chunk_id: c for c in block}
    cells: dict[str, list[Chunk]] = {}
    for cell, v in layouts["cells"].items():
        units = []
        for m in v["units"]:
            if "fixture" in m:
                units.append(by_block[m["fixture"]])
                continue
            c = by_doc[m["path"]]
            if run.sha256_text(c.text) != m["sha256"] and hashlib.sha256(c.text.encode("utf-8")).hexdigest() != m["sha256"]:
                raise SystemExit(f"{m['path']}: its text does not match the layouts file's sha256")
            units.append(c)
        cells[cell] = units
    dist = [c for cell in lc.PADDED_CELLS if cell in cells for c in cells[cell] if c.chunk_id not in by_block]
    return {"block": block, "cells": cells, "table": chunk_table(block, dist, keep_text=False), "gold": fx["gold"]}


def preflight(args) -> int:
    """rag-L's search cache (retrieval only, no LLM): the padded corpora for the four L written outside the repository,
    the real index built on each, search(question) stored for the 136 questions; parity at L = 0 against M47's cache."""
    from app.eval.agent_loops_run import SearchProxy, build_real_index, load_cache
    from app.eval.index_loader import mtime_provenance
    from app.graph.staleness import cluster_versions

    root = project_root()
    if not args.no_freeze_check:
        probs = lc.freeze_problems(root, "F2")
        if probs:
            raise SystemExit("refusing to run the preflight: " + "; ".join(probs))
    layouts = json.loads((root / lc.LAYOUTS_FILE).read_text())
    fx = fixture_units(root, args.beir_data_dir, layouts)
    gold, block = fx["gold"], fx["block"]
    ids = {c.chunk_id for c in block}
    blob: dict[str, Any] = {"what": "M53 preflight: search(question) over fixture v1 and the four padded corpora, retrieval only",
                            "device": device_info("auto"), "commit": al.git_head_sha(root), "corpora": {}}
    m47, m47_sha = load_cache(root / al.SEARCH_CACHE, "fixture")
    fixture_index = build_real_index(root / "bench" / "corpus" / "files")
    proxy0 = SearchProxy(fixture_index)
    bad = [q.id for q in gold if [h[0] for h in proxy0.entry(q.question)[0]["hits"]] != [h[0] for h in m47[q.question]["hits"]]]
    blob["parity"] = {"n": len(gold), "equal": len(gold) - len(bad), "differ_ids": bad, "m47_cache_sha256": m47_sha}
    if bad:
        print("PARITY FAILED", bad[:10])
        return 3
    def fixture_clusters(chunks):
        return {k: sorted(m.chunk_id for m in v.members) for k, v in cluster_versions(chunks).items()
                if all(not m.path.startswith("library/") for m in v.members)}

    want_clusters = fixture_clusters(fixture_index.chunks)
    for L in lc.LENGTHS:
        k = layouts["cells"][f"pad-{L}-start"]["k"]
        dist = [c for c in fx["cells"][f"pad-{L}-start"] if c.chunk_id not in ids]
        assert len(dist) == k
        files = padded_corpus(Path(args.out_dir) / f"pad-{L}", root, dist)
        index = build_real_index(files)
        prov = mtime_provenance(files)
        fixture_part = [c for c in index.chunks if not c.path.startswith("library/")]
        checks = {"mtimes_from_manifest": prov["source"] == "manifest",
                  "fixture_chunks_equal": [(c.chunk_id, c.text) for c in fixture_part] == [(c.chunk_id, c.text) for c in fixture_index.chunks],
                  "fixture_clusters_equal": fixture_clusters(index.chunks) == want_clusters,
                  "distractors_one_chunk": sum(1 for c in index.chunks if c.path.startswith("library/")) == k}
        proxy = SearchProxy(index)
        for q in gold:
            proxy.entry(q.question)
        times = sorted(proxy.search_seconds)
        blob["corpora"][f"pad-{L}"] = {"k": k, "n_chunks": len(index.chunks), "queries": proxy.job_cache, "checks": checks,
                                        "search_seconds_median": times[len(times) // 2] if times else None}
        print(L, "k", k, "chunks", len(index.chunks), checks)
        if not all(checks.values()):
            return 3
    out = Path(args.out)
    al.write_gz(out, json.dumps(blob, sort_keys=True).encode())
    print("wrote", out.name, hashlib.sha256(out.read_bytes()).hexdigest())
    return 0


def rag_l_units(root: Path, cache_path: Path, L: str, gold: Sequence[GoldQuestion], block: Sequence[Chunk],
                dist: Sequence[Chunk]) -> dict[str, list[Chunk]]:
    """rag-L's shown units: the top 8 of search(question) over the padded corpus, served from the preflight's cache;
    prefer_current over the padded corpus's own chunks (fixture chunks keep their manifest mtimes)."""
    from types import SimpleNamespace

    from app.eval.agent_loops_run import SearchProxy, load_cache, shared_search
    from app.graph.staleness import cluster_versions

    cache, _ = load_cache(cache_path, f"pad-{L}")
    from app.eval.index_loader import load_chunks

    fixture_chunks = load_chunks(root / "bench" / "corpus" / "files")
    chunks = sorted(list(fixture_chunks) + list(dist), key=lambda c: (c.path, c.start_byte))
    proxy = SearchProxy(SimpleNamespace(chunks=chunks), cache)
    clusters = cluster_versions(chunks)
    by_id = {c.chunk_id: c for c in list(block) + list(dist)}
    return {q.id: [by_id[h.chunk.chunk_id] for h in shared_search(proxy, clusters, q.question)[: al.TOP_N]] for q in gold}


def run_fixture(args) -> int:
    """One task of the fixture's generation (TASKS): every cell's 136 questions in gold order after a flush, the
    padded cells' 3 cold re-issues, full-cold's 136 cold re-issues; refuses unless HEAD descends from F2 with the
    prereg byte-identical and every configuration check passes."""
    root = project_root()
    if not args.no_freeze_check:
        probs = lc.freeze_problems(root, "F2")
        if probs:
            raise SystemExit("refusing to run the fixture: " + "; ".join(probs))
    model = args.model
    key = lc.MODEL_KEY[model]
    cells = args.cells.split(",") if args.cells else list(TASKS[(key, args.task)])
    layouts = json.loads((root / lc.LAYOUTS_FILE).read_text())
    fx = fixture_units(root, args.beir_data_dir, layouts)
    gold, block = fx["gold"], fx["block"]
    index_of = {row["id"]: i for i, row in enumerate(fx["table"])}
    work = Path(args.work)
    (work / "fixture").mkdir(parents=True, exist_ok=True)
    tpath = work / "fixture" / "chunks.json"
    if not tpath.exists():
        tpath.write_text(json.dumps({"corpus": "fixture", "chunks": fx["table"]}) + "\n")
    base_url = os.environ.get("OLLAMA_BASE_URL")
    server_log = os.environ.get("OLLAMA_LOG")
    seg = segment_info(model, base_url, check_ollama=not args.no_ollama_check)
    seg.update(task=args.task, cells=cells, server_gates_at_start=server_gates(read_log(server_log)), unload_before_cold=args.unload_before_cold)
    probs = segment_problems(seg) if not args.no_ollama_check else []
    gates = seg["server_gates_at_start"]
    if not args.no_ollama_check and (not gates["full_offload"] or (gates["cache_ram_enabled"] and not args.cache_ram_remedy)):
        probs.append(f"server gates {gates}")
    runner = CellRunner(model, "fixture", work / "fixture", index_of, server_log=server_log, segment=seg,
                        digest=(seg.get("ollama") or {}).get("digest", ""), unload_before_cold=args.unload_before_cold)
    write_segment(work / "fixture", f"{key}-{args.task}", {**seg, "ended": None, "server_gates_at_end": None})  # a job killed later keeps its start
    rag = lc.rag_units(root, gold, block=block) if "rag" in cells or "full" in cells else {}
    stopped, code = ("configuration: " + "; ".join(probs), EXIT_CONFIG) if probs else (None, 0)
    try:
        for cell in cells if not stopped else []:
            if cell == "rag":
                plan = [(q.id, q.question, rag[q.id]) for q in gold]
                runner.run_cell(cell, plan)
            elif cell in ("full", "full-cold"):
                plan = [(q.id, q.question, block) for q in gold]
                runner.run_cell(cell, plan, flush_each=cell == "full-cold")
            elif cell.startswith("rag-"):
                L = cell.split("-")[1]
                dist = [c for c in fx["cells"][f"pad-{L}-start"] if c.chunk_id not in {b.chunk_id for b in block}]
                units = rag_l_units(root, root / lc.SEARCH_CACHE, L, gold, block, dist)
                runner.run_cell(cell, [(q.id, q.question, units[q.id]) for q in gold])
            else:
                units = fx["cells"][cell]
                by_id = {q.id: q for q in gold}
                plan = [(q.id, q.question, units) for q in gold]
                re_ = [(i, by_id[i].question, units) for i in lc.reissue_draw(cell, gold)]
                runner.run_cell(cell, plan, reissues=re_)
            print(json.dumps({"cell": cell, "done": True}), flush=True)
    except CellStop as e:
        stopped, code = e.kind, e.code
    except run.JobStop as e:
        stopped, code = str(e), EXIT_ERRORS
    seg.update(server_gates_at_end=server_gates(read_log(server_log)), ended=time.strftime("%Y-%m-%dT%H:%M:%S%z"), stopped=stopped)
    write_segment(work / "fixture", f"{key}-{args.task}", seg)
    print(json.dumps({"model": model, "task": args.task, "stopped": stopped}))
    return code


def read_task_lines(path: Path) -> list[tuple[str, str]]:
    """The generation array's task table: one line per array task, MODEL TASK."""
    return [tuple(x.split()[:2]) for x in Path(path).read_text().splitlines() if x.strip() and not x.startswith("#")]


def task_state(model: str, task: str, work: Path, gold: Sequence[GoldQuestion]) -> dict[str, Any]:
    """Missing answers of one task (each cell's 136 questions and its re-issues, last attempt not an infrastructure
    failure) and any recorded trigger (a triggered task is never resubmitted by the sweeper: its decision comes first)."""
    missing, triggers = 0, []
    for cell in TASKS[(lc.MODEL_KEY[model], task)]:
        rows = run.read_rows(cell_file(Path(work) / "fixture", model, "fixture", cell))
        done = done_ids(rows)
        missing += sum(1 for slot, q in enumerate(gold) if (q.id, slot) not in done)
        if cell in lc.PADDED_CELLS:
            rdone = done_ids(rows, reissue=True)
            missing += sum(1 for slot, i in enumerate(lc.reissue_draw(cell, gold)) if (i, slot) not in rdone)
        triggers += [f"{cell}: {(r.get('trigger') or {}).get('kind')}" for r in rows if r.get("trigger")]
    return {"missing": missing, "triggers": triggers}


def status(args) -> int:
    gold = lc.fixture_gold(project_root())
    todo = []
    for i, (model, task) in enumerate(read_task_lines(args.tasks)):
        st = task_state(model, task, args.work, gold)
        if args.verbose:
            print(i, model, task, st, file=sys.stderr)
        if st["missing"] and not st["triggers"]:
            todo.append(str(i))
    print(",".join(todo))
    return 0


# ---- command line ----------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--model", required=True, choices=sorted(lc.MODEL_KEY))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--corpora-dir", type=Path, required=True)
    p.add_argument("--beir-data-dir", type=Path, required=True)
    p.add_argument("--parts", default="A,B,C")
    p.add_argument("--unload-before-cold", action="store_true", help="the cold gate's declared remedy")
    p.add_argument("--no-freeze-check", action="store_true", help="tests only")
    p.add_argument("--no-ollama-check", action="store_true", help="tests only")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True, choices=sorted(lc.MODEL_KEY))
    r.add_argument("--task", default=None)
    r.add_argument("--cells", default=None, help="comma-separated cells instead of a task")
    r.add_argument("--work", type=Path, required=True)
    r.add_argument("--beir-data-dir", type=Path, required=True)
    r.add_argument("--unload-before-cold", action="store_true")
    r.add_argument("--cache-ram-remedy", action="store_true", help="declared at F2 when the cache-RAM line cannot be removed")
    r.add_argument("--resume", action="store_true", help="kept for the make target; every run resumes its cell files")
    r.add_argument("--no-freeze-check", action="store_true", help="tests only")
    r.add_argument("--no-ollama-check", action="store_true", help="tests only")
    f = sub.add_parser("preflight")
    f.add_argument("--beir-data-dir", type=Path, required=True)
    f.add_argument("--out-dir", type=Path, required=True, help="where the padded corpora are written (outside the repository)")
    f.add_argument("--out", type=Path, default=Path(lc.SEARCH_CACHE))
    f.add_argument("--no-freeze-check", action="store_true", help="tests only")
    st = sub.add_parser("status", help="print the comma-separated array task ids that are incomplete and not triggered")
    st.add_argument("--tasks", type=Path, required=True)
    st.add_argument("--work", type=Path, required=True)
    st.add_argument("--verbose", action="store_true")
    pp = sub.add_parser("pilot-prep")
    pp.add_argument("--work", type=Path, required=True)
    pp.add_argument("--corpora-dir", type=Path, required=True)
    pp.add_argument("--no-freeze-check", action="store_true", help="tests only")
    args = ap.parse_args(argv)
    if args.cmd == "pilot":
        return pilot(args)
    if args.cmd == "pilot-prep":
        return pilot_prep(args)
    if args.cmd == "status":
        return status(args)
    if args.cmd == "run":
        return run_fixture(args)
    if args.cmd == "preflight":
        return preflight(args)
    return 2


if __name__ == "__main__":
    sys.exit(main())
