"""Audit of gemma4:26b's AB/BA pair calls that the server cut at its context length (an M42 follow-up).

    python -m app.eval.judge_truncation_audit prompts --out PROMPTS.jsonl
    python -m app.eval.judge_truncation_audit identify --server-log LOG [--tokens TOKENS.jsonl] --out IDENT.json
    python -m app.eval.judge_truncation_audit scan --jobs JOBS.tsv --out SCAN.json
    python -m app.eval.judge_truncation_audit rejudge --ident IDENT.json --out CALLS.jsonl [--shard I/N]   (GPU)
    python -m app.eval.judge_truncation_audit assemble --ident IDENT.json --calls CALLS.jsonl[,...] --scan SCAN.json \
        --server-log NEW_LOG[,...] [--tokenizer TOKENIZER.json]
    python -m app.eval.judge_truncation_audit --check [AUDIT.json]

The pairs segment of bench/results/jury_v3_judge_gemma4-26b.json (its third judging run, job 22142775: gemma4:26b on a
Quadro RTX 8000, server context 8192) made 1084 calls, the AB and BA orders of 542 pairs. Its server log has 65 lines
"stop processing: n_tokens = 8191, truncated = 1". This module finds which calls those were and re-asks them.

1. Which calls. The server (llama-server inside Ollama 0.40.16, one slot) logs every task in order: the prompt's
   token count (`task.n_tokens`), and at the end the tokens in the context and whether the task ran out of it. The
   run's calls come in a fixed order (judge_stored.run: the answer sets in command order, their rows in file order,
   AB before BA), after the job's smoke and the run's warm-up, so task i of the run is call i. The prompts are rebuilt
   by app/eval/judge.py pairwise_ab_ba itself (a recording callable; the stored replies replayed through it must give
   the stored readings), and three checks tie the log to the calls: the counts, each prompt's token count from the
   model's own tokenizer plus one constant chat-template overhead against the server's count, and each pair's
   stored seconds against the server's two request durations. The cut was in the reply, not the prompt: the prompts
   are a few hundred tokens, and a cut task's prompt plus its generated tokens (reasoning included) fill the context.
2. The other judge jobs. `scan` counts, in each named server log, the tasks that ran out of the context (and whether
   the prompt or the reply filled it) and Ollama's own "truncating input prompt" lines.
3. The re-judge (the declared rule, bench/prereg/jury_v3_truncation_audit.md, committed before the run): the declared
   calls (bench/prereg/jury_v3_truncation_audit.calls.json: the cut calls and, as a control, the uncut other order of
   their pairs) are asked again with the same prompts and the request every committed judge call sends
   (judge.ollama_payload: temperature 0, seed 0, no `think` key, no num_ctx), the same weights (manifest digest) and
   server version, on a server started with a larger context (AUDIT_CTX). One JSON line per call, so a job cut short
   is continued by running the same command again.
4. The readings (`readings`, pure; `--check` recomputes them, and the identification's per-call counts, from the
   committed judge file, the declared calls and the sidecar alone): per cut call, the original reading against the re-judged one (the same parse: pairwise_ab_ba); per answer set, the
   published P(LLM answer better), mean position gap and order flips beside the same summaries with the re-judged
   readings in place of the cut ones (a sensitivity reading: the published numbers stay as measured); and for the
   control calls, whether the larger context alone changed a reply.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from app.eval.harness import project_root
from app.eval.judge import ollama_payload, pairwise_ab_ba
from app.eval.provenance import command_line, device_info, git_sha, git_state, run_provenance, scrub, sha256_file

JUDGE_FILE = "bench/results/jury_v3_judge_gemma4-26b.json"
AUDIT_FILE = "bench/results/jury_v3_judge_gemma4-26b_truncation_audit.json"
CALLS_FILE = "bench/results/jury_v3_judge_gemma4-26b_truncation_audit.calls.jsonl"
DECLARATION = "bench/prereg/jury_v3_truncation_audit.md"
DECLARED_CALLS = "bench/prereg/jury_v3_truncation_audit.calls.json"
JUDGE_MODEL = "gemma4:26b"
JUDGE_DIGEST = "001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c"  # the manifest the judge file's verdicts came from
SERVER_VERSION = "0.40.16"
PAIRS_SEGMENT = 2  # the judge file's third judging run: the AB/BA pairs (job 22142775, commit ff4fd6c)
PAIRS_JOB = "22142775"
ORIGINAL_CTX = 8192
AUDIT_CTX = 32768
POSITIONS = ("AB", "BA")
MAX_ERRORS_IN_A_ROW = 5  # as judge_stored: failed calls in a row before a re-judge job stops
# llama-server's lines (Ollama 0.40.16 runs it as its runner): a task's prompt, how it ended, its generated tokens.
_NEW_PROMPT = re.compile(r"\| task (\d+) \| new prompt, n_ctx_slot = (\d+), n_keep = \d+, task\.n_tokens = (\d+)")
_RELEASE = re.compile(r"\| task (\d+) \| stop processing: n_tokens = (\d+), truncated = (\d+)")
_EVAL = re.compile(r"\| task (\d+) \|\s+eval time =\s+[\d.]+ ms /\s+(\d+) tokens")
_GIN = re.compile(r"^\[GIN\] (\d{4}/\d\d/\d\d - \d\d:\d\d:\d\d) \|\s*(\d+) \|\s*(\S+) \|.*POST\s+\"/api/(?:generate|chat)\"")
_DURATION = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)(s|ms|µs|us|ns))?$")
_OLLAMA_CUT = "truncating input prompt"  # Ollama's own line when it cuts a prompt before the runner sees it


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _load(path: Path) -> dict:
    return json.loads(path.read_text())


# ---- 1. the calls of the pairs segment, rebuilt by pairwise_ab_ba itself -------------------------------------------

def _replay(question: str, answer: str, extractive: str, replies: Sequence[str] | None = None) -> tuple[list[str], dict]:
    """(the two prompts pairwise_ab_ba sends, its reading) with `replies` as the judge's answers ("" when None)."""
    prompts: list[str] = []

    def complete(prompt: str) -> str:
        prompts.append(prompt)
        return "" if replies is None else replies[len(prompts) - 1]

    return prompts, pairwise_ab_ba(complete, question, answer, extractive)


def pair_calls(blob: dict) -> list[dict]:
    """Every AB/BA call of a judge file in the order judge_stored.run asked them, with its prompt (rebuilt), the stored
    reply and the stored reading of that call (P(LLM answer better) from that order alone: p_a_ab, or p_a_ba). The
    stored replies replayed through pairwise_ab_ba must give the stored readings, or this raises."""
    calls: list[dict] = []
    for answer_set in blob["answer_sets"]:
        for row in answer_set["rows"]:
            if row.get("failed") or row.get("extractive") is None or not row.get("pairwise"):
                continue
            pw = row["pairwise"]
            prompts, again = _replay(row["question"], row["answer"], row["extractive"], pw["raw"])
            if any(again[k] != pw[k] for k in ("p_a_ab", "p_a_ba", "p_a", "position_gap")):
                raise ValueError(f"{answer_set['file']} {row['id']}: the stored replies do not give the stored pair reading")
            for pos, prompt in enumerate(prompts):
                calls.append({"k": len(calls), "file": answer_set["file"], "id": row["id"], "position": POSITIONS[pos],
                              "prompt": prompt, "prompt_sha256": _sha(prompt), "reply": pw["raw"][pos],
                              "p_llm": pw["p_a_ab"] if pos == 0 else pw["p_a_ba"], "pair_seconds": pw["seconds"]})
    return calls


def call_key(call: dict) -> str:
    return f"{call['file']}#{call['id']}#{call['position']}"


# ---- the server log -------------------------------------------------------------------------------------------------

def duration_seconds(text: str) -> tuple[float, bool]:
    """(seconds, coarse) from Gin's printed latency ('2.88s', '567.767µs', '3m10s'); coarse when it was printed in
    minutes, which Ollama does in whole 10 s steps (the true value is up to 10 s more)."""
    m = _DURATION.match(text.strip())
    if not m or not any(m.groups()):
        raise ValueError(f"not a duration: {text!r}")
    h, mins, value, unit = m.groups()
    scale = {"s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9}.get(unit or "s", 1.0)
    return int(h or 0) * 3600 + int(mins or 0) * 60 + float(value or 0) * scale, bool(h or mins)


def parse_server_log(text: str) -> dict[str, Any]:
    """The tasks of an Ollama 0.40.16 server log in the order they ran, each with its request's Gin line. A POST with no
    task launched since the previous one is a load request (a request without a prompt generates nothing)."""
    tasks: dict[int, dict] = {}
    order: list[int] = []
    loads: list[dict] = []
    launched: list[int] = []  # tasks launched since the previous POST line
    for line in text.splitlines():
        if m := _NEW_PROMPT.search(line):
            t = int(m.group(1))
            tasks[t] = {"task": t, "n_ctx_slot": int(m.group(2)), "prompt_tokens": int(m.group(3)), "end_tokens": None,
                        "truncated": None, "generated": None, "gin": None}
            order.append(t)
            launched.append(t)
        elif m := _RELEASE.search(line):
            tasks[int(m.group(1))].update(end_tokens=int(m.group(2)), truncated=int(m.group(3)))
        elif m := _EVAL.search(line):
            tasks[int(m.group(1))]["generated"] = int(m.group(2))
        elif m := _GIN.search(line):
            seconds, coarse = duration_seconds(m.group(3))
            gin = {"time": m.group(1), "status": int(m.group(2)), "seconds": seconds, "coarse": coarse}
            if launched:
                tasks[launched[-1]]["gin"] = gin
            else:
                loads.append(gin)
            launched = []
    return {"tasks": [tasks[t] for t in order], "loads": loads,
            "context_shift_disabled": "disabling KV cache shifting" in text, "ollama_prompt_cuts": text.count(_OLLAMA_CUT)}


_CMD = re.compile(r'msg="starting llama-server" cmd="([^"]*)"')


def server_flags(text: str) -> list[str]:
    """The llama-server command line(s) Ollama started, as flags with paths cut to their file name and the port
    removed: two servers started the same way give the same list."""
    out = []
    for cmd in _CMD.findall(text):
        parts = cmd.split()[1:]
        norm, skip = [], False
        for i, p in enumerate(parts):
            if skip:
                skip = False
                continue
            if p == "--port":
                skip = True
                continue
            norm.append(p.rsplit("/", 1)[-1] if p.startswith("/") else p)
        out.append(" ".join(norm))
    return out


# ---- the identification -----------------------------------------------------------------------------------------

def identify(blob: dict, log: dict, tokens: dict[str, int] | None = None, *, n_ctx: int = ORIGINAL_CTX) -> dict[str, Any]:
    """Tie the pairs segment's calls to the server log's tasks and flag the cut ones. `tokens` maps a prompt's sha256 to
    its token count by the model's own tokenizer (no template); the server's count minus it must be one constant."""
    calls = pair_calls(blob)
    segment = blob["segments"][PAIRS_SEGMENT]
    tasks = log["tasks"]
    problems: list[str] = []
    if segment.get("calls") != len(calls):
        problems.append(f"the pairs segment made {segment.get('calls')} calls, the file holds {len(calls)} pair calls")
    prefix = len(tasks) - len(calls)
    if prefix < 0:
        raise ValueError(f"the log has {len(tasks)} tasks, fewer than the {len(calls)} pair calls")
    run = tasks[prefix:]
    rows = []
    for call, task in zip(calls, run):
        gin = task["gin"] or {}
        rows.append({k: call[k] for k in ("k", "file", "id", "position", "prompt_sha256", "p_llm")}
                    | {"reply_empty": not call["reply"].strip(), "reply_chars": len(call["reply"]), "reply_sha256": _sha(call["reply"]),
                       "server_prompt_tokens": task["prompt_tokens"], "server_end_tokens": task["end_tokens"],
                       "server_generated": task["generated"], "cut": task["truncated"] == 1,
                       "prompt_over_context": task["prompt_tokens"] >= task["n_ctx_slot"],
                       "tokenizer_tokens": (tokens or {}).get(call["prompt_sha256"]),
                       "end_time": gin.get("time"), "seconds": gin.get("seconds"), "seconds_coarse": gin.get("coarse")})
    cut = [r for r in rows if r["cut"]]
    empty = [r for r in rows if r["reply_empty"]]
    if any(r["server_end_tokens"] != n_ctx - 1 for r in cut):
        problems.append("a cut task did not end at the context length")
    if not {r["k"] for r in empty} <= {r["k"] for r in cut}:
        problems.append("an empty stored reply is not a cut task")
    offsets = sorted({r["server_prompt_tokens"] - r["tokenizer_tokens"] for r in rows if r["tokenizer_tokens"] is not None})
    if tokens is not None and (len(offsets) != 1 or any(r["tokenizer_tokens"] is None for r in rows)):
        problems.append(f"tokenizer counts plus one constant do not give the server's counts (offsets {offsets[:5]})")
    timing_bad = []
    for a, b, call in zip(rows[::2], rows[1::2], calls[::2]):
        coarse = 10.0 * sum(bool(r["seconds_coarse"]) for r in (a, b))
        if a["seconds"] is None or b["seconds"] is None or not (-1.0 <= call["pair_seconds"] - a["seconds"] - b["seconds"] <= coarse + 1.5):
            timing_bad.append(call_key(call).rsplit("#", 1)[0])
    if timing_bad:
        problems.append(f"{len(timing_bad)} pairs whose stored seconds do not fit the server's request durations")
    fields = {"job": PAIRS_JOB, "n_ctx": n_ctx, "tasks_in_log": len(tasks), "load_requests": len(log["loads"]), "tasks_before_the_run": prefix,
              "context_shift_disabled": log["context_shift_disabled"], "ollama_prompt_cuts": log["ollama_prompt_cuts"],
              "cut_in_the_log": sum(1 for t in tasks if t["truncated"] == 1)} | row_counts(rows) | {"problems": problems, "rows": rows}
    return {k: fields[k] for k in _IDENT_ORDER}


# The identification's fields in the order identify() writes them.
_IDENT_ORDER = ("job", "n_ctx", "tasks_in_log", "load_requests", "tasks_before_the_run", "calls", "context_shift_disabled", "ollama_prompt_cuts",
                "cut_calls", "cut_in_the_log", "prompts_over_the_context", "prompt_tokens_max", "prompt_tokens_min", "cut_prompt_tokens",
                "cut_generated_tokens", "uncut_generated_max", "cut_seconds", "cut_first_end_time", "cut_last_end_time", "cut_by_set",
                "pairs_with_a_cut_call", "pairs_cut_in_both_orders", "cut_reply_empty", "cut_reply_partial", "empty_replies", "tokenizer_offset",
                "timing_pairs_checked", "problems", "rows")


def row_counts(rows: Sequence[dict]) -> dict[str, Any]:
    """The identification's counts that follow from its per-call rows alone (identify's rows, or the sidecar's, which are
    the same rows): what `check` recomputes. The rest of the identification (the log's task, load and cut-line counts,
    the timing check, the problems) needs the server log, which the repository does not hold."""
    cut = [r for r in rows if r["cut"]]
    by_set: dict[str, dict[str, int]] = {}
    for r in cut:
        by_set.setdefault(r["file"], {"AB": 0, "BA": 0})[r["position"]] += 1
    pairs_cut = sorted({(r["file"], r["id"]) for r in cut})
    offsets = sorted({r["server_prompt_tokens"] - r["tokenizer_tokens"] for r in rows if r["tokenizer_tokens"] is not None})
    return {
        "calls": len(rows), "cut_calls": len(cut), "prompts_over_the_context": sum(1 for r in rows if r["prompt_over_context"]),
        "prompt_tokens_max": max(r["server_prompt_tokens"] for r in rows), "prompt_tokens_min": min(r["server_prompt_tokens"] for r in rows),
        "cut_prompt_tokens": [min(r["server_prompt_tokens"] for r in cut), max(r["server_prompt_tokens"] for r in cut)] if cut else None,
        "cut_generated_tokens": [min(r["server_generated"] for r in cut), max(r["server_generated"] for r in cut)] if cut else None,
        "uncut_generated_max": max((r["server_generated"] for r in rows if not r["cut"]), default=None),
        "cut_seconds": [min(r["seconds"] for r in cut), max(r["seconds"] for r in cut)] if cut else None,
        "cut_first_end_time": cut[0]["end_time"] if cut else None, "cut_last_end_time": cut[-1]["end_time"] if cut else None,
        "cut_by_set": by_set, "pairs_with_a_cut_call": len(pairs_cut),
        "pairs_cut_in_both_orders": sum(1 for f, i in pairs_cut if sum(1 for r in cut if (r["file"], r["id"]) == (f, i)) == 2),
        "cut_reply_empty": sum(1 for r in cut if r["reply_empty"]), "cut_reply_partial": [call_key(r) for r in cut if not r["reply_empty"]],
        "empty_replies": sum(1 for r in rows if r["reply_empty"]),
        "tokenizer_offset": offsets[0] if len(offsets) == 1 else None,
        "timing_pairs_checked": len(rows) // 2,
    }


def declared_calls(ident: dict) -> list[dict]:
    """The calls the audit re-asks: every cut call (`role` cut) and the other order of each pair with one cut call
    (`role` control), in the run's order."""
    cut_pairs = {(r["file"], r["id"]) for r in ident["rows"] if r["cut"]}
    return [{"k": r["k"], "key": call_key(r), "prompt_sha256": r["prompt_sha256"], "role": "cut" if r["cut"] else "control"}
            for r in ident["rows"] if (r["file"], r["id"]) in cut_pairs]


# ---- 2. the other judge jobs ----------------------------------------------------------------------------------------

def scan_log(text: str) -> dict[str, Any]:
    """Counts for one server log: tasks, tasks that ran out of the context (split by whether the prompt alone already
    filled it), Ollama's "truncating input prompt" lines, and the raw count of the lines `truncated = N` with N > 0."""
    log = parse_server_log(text)
    tasks = log["tasks"]
    cut = [t for t in tasks if t["truncated"]]
    return {"tasks": len(tasks), "truncated_lines": len(re.findall(r"truncated = [1-9]", text)), "cut_tasks": len(cut),
            "cut_by_prompt": sum(1 for t in cut if t["prompt_tokens"] >= t["n_ctx_slot"]),
            "cut_in_reply": sum(1 for t in cut if t["prompt_tokens"] < t["n_ctx_slot"]),
            "n_ctx_slot": sorted({t["n_ctx_slot"] for t in tasks}), "ollama_prompt_cuts": log["ollama_prompt_cuts"],
            "truncated_zero_lines": len(re.findall(r"truncated = 0", text))}


def scan(jobs: Iterable[dict]) -> list[dict]:
    """One row per job of `jobs` (milestone, job, role, model, ctx, log, printed): its server log scanned, or, when the
    log is gone, the count the job printed itself. No path is kept."""
    out = []
    for job in jobs:
        row = {k: job.get(k) for k in ("milestone", "job", "role", "model", "ctx", "printed")}
        path = Path(job["log"]) if job.get("log") and job["log"] != "-" else None
        if path is not None and path.exists():
            text = path.read_text(errors="replace")
            row |= {"source": "server log", "log_sha256": hashlib.sha256(text.encode(errors="replace")).hexdigest()} | scan_log(text)
        else:
            row |= {"source": "the job's printed line only (the server log is no longer on disk)"}
        out.append(row)
    return out


def read_jobs(path: Path) -> list[dict]:
    """A tab-separated job list with the header milestone, job, role, model, ctx, log, printed."""
    lines = [ln for ln in path.read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    head = lines[0].split("\t")
    return [dict(zip(head, ln.split("\t"))) for ln in lines[1:]]


# ---- the tokenizer: llama-server's /tokenize on the model's GGUF ------------------------------------------------------

def tokenize(prompts: Sequence[dict], server: str, *, post: Callable[[str, dict], dict] | None = None) -> list[dict]:
    """Each prompt's token count by the llama-server at `server` (started on the judge's GGUF), without the chat
    template and special tokens: {"prompt_sha256", "tokens"}. The template the runner adds is one constant, which
    `identify` reads off against the server log's counts."""
    def _post(route: str, body: dict) -> dict:
        import urllib.request

        req = urllib.request.Request(server.rstrip("/") + route, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=120) as resp:
            return json.loads(resp.read().decode())

    post = post or _post
    return [{"prompt_sha256": p["prompt_sha256"], "tokens": len(post("/tokenize", {"content": p["prompt"], "add_special": False, "parse_special": True})["tokens"])}
            for p in prompts]


# ---- 3. the re-judge -------------------------------------------------------------------------------------------------

def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()] if path.exists() else []


def _append(path: Path, row: dict) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(row) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def rejudge(declared: Sequence[dict], blob: dict, out: Path, *, shard: tuple[int, int] = (0, 1),
            complete: Callable[[str], tuple[dict, str | None]] | None = None, judge_block: dict | None = None) -> dict[str, int]:
    """Ask the declared calls of shard I of N again; one JSON line per call appended to `out`. A call already in `out`
    without an error is not asked again. Before any call the server must hold the pinned weights at AUDIT_CTX (the
    judge_stored load check: wholly on the GPU, a warm-up reply); `complete` with `judge_block` replaces Ollama in tests."""
    from app.eval.judge_stored import ollama_judge_block

    calls = {call_key(c): c for c in pair_calls(blob)}
    mine = [d for i, d in enumerate(declared) if i % shard[1] == shard[0]]
    for d in mine:
        if calls[d["key"]]["prompt_sha256"] != d["prompt_sha256"]:
            raise SystemExit(f"{d['key']}: the rebuilt prompt is not the declared one")
    done = {r["key"] for r in read_jsonl(out) if r.get("kind") == "call" and not r.get("error")}
    todo = [d for d in mine if d["key"] not in done]
    block = judge_block if complete is not None else ollama_judge_block(JUDGE_MODEL)
    loaded = block.get("loaded") or {}
    if complete is None:
        wrong = [f"{name} {got!r}, declared {want!r}" for name, got, want in (
            ("digest", block.get("revision"), JUDGE_DIGEST), ("loaded digest", loaded.get("digest"), JUDGE_DIGEST),
            ("server version", block.get("server_version"), SERVER_VERSION), ("context length", loaded.get("context_length"), AUDIT_CTX)) if got != want]
        if wrong:
            raise SystemExit("not the declared judge configuration: " + "; ".join(wrong))
        complete = lambda prompt: ollama_payload(prompt, model=JUDGE_MODEL)  # noqa: E731 - the committed request
    started = git_state()
    _append(out, {"kind": "header", "timestamp": datetime.now(timezone.utc).isoformat(), "git_sha": git_sha(), **run_provenance(started=started),
                  "command": command_line(), "device": device_info("auto"), "judge": scrub(block), "shard": list(shard),
                  "client_timeout_s": float(os.environ.get("OLLAMA_TIMEOUT", "600")), "slurm_job": os.environ.get("SLURM_JOB_ID"),
                  "todo": [d["key"] for d in todo]})
    asked = errors = in_a_row = 0
    for d in todo:
        if in_a_row >= MAX_ERRORS_IN_A_ROW:  # the server is gone: stop, keep what was asked; run again to continue
            break
        t0 = time.perf_counter()
        payload, error = complete(calls[d["key"]]["prompt"])
        thinking = payload.get("thinking") or ""
        _append(out, {"kind": "call", "key": d["key"], "k": d["k"], "role": d["role"], "prompt_sha256": d["prompt_sha256"],
                      "reply": payload.get("response") or payload.get("text") or "", "thinking_chars": len(thinking),
                      "thinking_sha256": _sha(thinking) if thinking else None, "eval_count": payload.get("eval_count"),
                      "prompt_eval_count": payload.get("prompt_eval_count"), "done_reason": payload.get("done_reason"),
                      "seconds": round(time.perf_counter() - t0, 3), "error": error, "end": datetime.now(timezone.utc).isoformat()})
        asked += 1
        errors += bool(error)
        in_a_row = in_a_row + 1 if error else 0
    return {"declared": len(mine), "asked": asked, "errors": errors, "kept": len(mine) - len(todo)}


# ---- 4. the readings (pure: what --check recomputes) -------------------------------------------------------------------

def _position_reading(row: dict, position: str, reply: str) -> float:
    """P(LLM answer better) from one order's reply, by pairwise_ab_ba's own parse."""
    replies = [reply, ""] if position == "AB" else ["", reply]
    return _replay(row["question"], row["answer"], row["extractive"], replies)[1]["p_a_ab" if position == "AB" else "p_a_ba"]


def _pair_summary(pairs: Sequence[tuple[float, float]]) -> dict[str, Any]:
    """set_summary's pairwise block from (ab, ba) readings."""
    return {"p_llm_better_mean": round(sum(0.5 * (a + b) for a, b in pairs) / len(pairs), 4),
            "position_gap_mean": round(sum(abs(a - b) for a, b in pairs) / len(pairs), 4),
            "position_flips": sum(1 for a, b in pairs if a != b), "n": len(pairs)}


def readings(blob: dict, rows: Sequence[dict]) -> dict[str, Any]:
    """The declared readings from the judge file and the sidecar rows (each audited row carries `rejudge`)."""
    by_key = {(s["file"], r["id"]): r for s in blob["answer_sets"] for r in s["rows"]}
    audited = [r for r in rows if r.get("rejudge")]
    for r in audited:
        r["rejudge"]["p_llm"] = _position_reading(by_key[(r["file"], r["id"])], r["position"], r["rejudge"]["reply"])
    cut = [r for r in audited if r["role"] == "cut"]
    control = [r for r in audited if r["role"] == "control"]
    transitions: dict[str, int] = {}
    for r in cut:
        t = f"{r['p_llm']} -> {r['rejudge']['p_llm']}"
        transitions[t] = transitions.get(t, 0) + 1
    new = {(r["file"], r["id"], r["position"]): r["rejudge"]["p_llm"] for r in cut}
    sets = {}
    for s in blob["answer_sets"]:
        published = (s.get("summary") or {}).get("pairwise_llm_vs_extractive")
        if not published:
            continue
        rows_ = [r for r in s["rows"] if not r.get("failed") and r.get("pairwise")]
        before = [(r["pairwise"]["p_a_ab"], r["pairwise"]["p_a_ba"]) for r in rows_]
        after = [(new.get((s["file"], r["id"], "AB"), a), new.get((s["file"], r["id"], "BA"), b)) for r, (a, b) in zip(rows_, before)]
        orig, sens = _pair_summary(before), _pair_summary(after)
        sets[s["file"]] = {
            "published": {k: published[k] for k in ("p_llm_better_mean", "position_gap_mean", "position_flips", "n")},
            "recomputed_equals_published": all(orig[k] == published[k] for k in orig),
            "with_rejudged": sens, "cut_calls": sum(1 for r in cut if r["file"] == s["file"]),
            "difference": {k: round(sens[k] - orig[k], 4) for k in ("p_llm_better_mean", "position_gap_mean", "position_flips")}}

    def agree(group: Sequence[dict]) -> dict[str, int]:
        return {"same_reading": sum(1 for r in group if r["p_llm"] == r["rejudge"]["p_llm"]), "n": len(group)}

    return {
        "cut_calls": {**agree(cut), "of_which_empty_originally": agree([r for r in cut if r["reply_empty"]]),
                      "of_which_partial_originally": agree([r for r in cut if not r["reply_empty"]]),
                      "transitions_original_to_rejudged": dict(sorted(transitions.items())),
                      # a breakdown of the agreement above (added after the run): a call cut again is read as before
                      # by the declared rule (an empty reply is a tie), so its agreement says nothing about the verdict
                      "of_which_finished_at_the_larger_context": agree([r for r in cut if not r["rejudge"]["cut_again"]]),
                      "rejudged_cut_again": sum(1 for r in cut if r["rejudge"]["cut_again"]),
                      "rejudged_empty": sum(1 for r in cut if not r["rejudge"]["reply"].strip()),
                      "rejudged_errors": sum(1 for r in cut if r["rejudge"].get("error"))},
        "control_calls": {**agree(control), "reply_byte_identical": sum(1 for r in control if r["rejudge"]["reply_sha256"] == r["reply_sha256"]),
                          "rejudged_cut_again": sum(1 for r in control if r["rejudge"]["cut_again"])},
        "answer_sets": sets,
        "pairs_still_holding_a_cut_call": len({(r["file"], r["id"]) for r in cut if r["rejudge"]["cut_again"]}),
    }


# ---- the results file ------------------------------------------------------------------------------------------------

DOES_NOT_SHOW = (
    "a cut prompt: no prompt of the pairs segment was over the server's context; the cut was in the reply (reasoning included)",
    "that the re-judged reading is the right one: a reading at a larger context is another measurement of the same call, "
    "and the AB/BA pairs measure position bias, not answer quality",
    "the reasoning: the files store each reply, the number of generated tokens and the reasoning's length and sha256, not its text",
    "other judges, prompts or answer sets: only the declared calls of gemma4:26b's pairs segment were asked again",
)


def _rejudge_rows(lines: Sequence[dict], logs: Sequence[dict]) -> tuple[dict[str, dict], list[dict]]:
    """The re-judge's call lines tied to its server logs: segment i (the lines after the i-th header) to log i, after
    the one warm-up task (a load request makes no task) and before a last task that never ended (the job stopped at its
    time limit during that call, which a later segment asks again); any other count of tasks, or a reply whose prompt
    count is not its task's, stops the assembly. Returns ({key: the last successful call line with its task}, the headers)."""
    segments: list[list[dict]] = []
    headers = []
    for line in lines:
        if line["kind"] == "header":
            headers.append(line)
            segments.append([])
        else:
            segments[-1].append(line)
    if len(segments) != len(logs):
        raise SystemExit(f"{len(segments)} re-judge segments and {len(logs)} server logs")
    out: dict[str, dict] = {}
    for header, calls, log in zip(headers, segments, logs):
        tasks = list(log["tasks"])
        while tasks and tasks[-1]["end_tokens"] is None:  # a call in flight when the job ended (its time limit): no line
            tasks.pop()
        prefix = len(tasks) - len(calls)
        if prefix != 1:
            raise SystemExit(f"segment of job {header.get('slurm_job')}: {len(tasks)} server tasks for {len(calls)} calls and one warm-up")
        for line, task in zip(calls, tasks[prefix:]):
            if line.get("prompt_eval_count") is not None and line["prompt_eval_count"] != task["prompt_tokens"]:
                raise SystemExit(f"{line['key']}: the reply says {line['prompt_eval_count']} prompt tokens, the server log {task['prompt_tokens']}")
            if not line.get("error"):
                out[line["key"]] = line | {"task": task, "job": header.get("slurm_job")}
    return out, headers


def assemble(*, root: Path, ident: dict, declared: Sequence[dict], lines: Sequence[dict], logs: Sequence[dict], flags: dict,
             scan_rows: Sequence[dict], tokenizer: dict | None) -> tuple[dict, list[dict]]:
    """(the audit file, the sidecar rows)."""
    blob = _load(root / JUDGE_FILE)
    got, headers = _rejudge_rows(lines, logs)
    roles = {d["key"]: d["role"] for d in declared}
    rows = []
    for r in ident["rows"]:
        key = call_key(r)
        row = dict(r) | {"role": roles.get(key)}
        if key in roles and key in got:
            line, task = got[key], got[key]["task"]
            row["rejudge"] = {"reply": line["reply"], "reply_sha256": _sha(line["reply"]), "thinking_chars": line["thinking_chars"],
                              "thinking_sha256": line["thinking_sha256"], "eval_count": line["eval_count"],
                              "prompt_eval_count": line["prompt_eval_count"], "done_reason": line["done_reason"], "seconds": line["seconds"],
                              "server_prompt_tokens": task["prompt_tokens"], "server_end_tokens": task["end_tokens"],
                              "cut_again": task["truncated"] == 1, "n_ctx_slot": task["n_ctx_slot"], "job": line.get("job")}
        rows.append(row)
    missing = [d["key"] for d in declared if d["key"] not in got]
    started = git_state(root)
    out = {
        "git_sha": git_sha(root), **run_provenance(root=root, started=started),
        "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(),
        "what": "gemma4:26b's AB/BA pair calls that its server cut at the context length (pairs segment of the judge file), found "
                "in the server log and asked again at a larger context; a sensitivity reading beside the published numbers, which "
                "stay as measured (app/eval/judge_truncation_audit.py)",
        "does_not_show": list(DOES_NOT_SHOW),
        "judge_file": {"file": JUDGE_FILE, "sha256": sha256_file(root / JUDGE_FILE), "pairs_segment": blob["segments"][PAIRS_SEGMENT],
                       "pairs_job": PAIRS_JOB, "server_context": ORIGINAL_CTX},
        "declaration": {"file": DECLARATION, "sha256": sha256_file(root / DECLARATION), "calls_file": DECLARED_CALLS,
                        "calls_sha256": sha256_file(root / DECLARED_CALLS), "cut": sum(1 for d in declared if d["role"] == "cut"),
                        "control": sum(1 for d in declared if d["role"] == "control")},
        "identification": {k: v for k, v in ident.items() if k != "rows"} | {"server_log_sha256": flags.get("original_log_sha256")},
        "tokenizer": tokenizer,
        "other_judge_jobs": list(scan_rows),
        "rejudge": {"model": JUDGE_MODEL, "digest": JUDGE_DIGEST, "server_version": SERVER_VERSION, "server_context": AUDIT_CTX,
                    "request": "judge.ollama_payload: /api/generate, temperature 0, seed 0, stream false, no think key, no num_ctx",
                    "segments": [{k: h.get(k) for k in ("timestamp", "git_head", "working_tree_dirty", "command", "shard", "client_timeout_s", "slurm_job", "todo")}
                                 | {"device_name": (h.get("device") or {}).get("device_name"), "loaded": (h.get("judge") or {}).get("loaded")} for h in headers],
                    "server_flags": flags, "declared": len(declared), "answered": len(declared) - len(missing), "missing": missing},
        "sidecar": {"file": CALLS_FILE, "rows": len(rows)},
    }
    out["readings"] = readings(blob, rows)
    return out, rows


def write_audit(root: Path, audit: dict, rows: Sequence[dict]) -> None:
    side = root / CALLS_FILE
    side.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    audit["sidecar"]["sha256"] = sha256_file(side)
    (root / AUDIT_FILE).write_text(json.dumps(audit, indent=2) + "\n")


def check(path: Path, root: Path | None = None) -> list[str]:
    """What differs between the audit file and what the committed judge file, the declared calls and the sidecar give
    today ([] when nothing does). No model call, no server log. Recomputed: the identification's per-call counts
    (row_counts) and its job and context, the tokenizer block's counts, the re-judge's model, digest, server version,
    context, declared, answered and missing calls, whether its recorded server command lines differ only in the context,
    and every reading. The sidecar's server-side fields (each call's token counts, whether it was cut, its timing) were
    read from the server logs, which are not committed: they are taken as recorded, and so are the log-only fields (the
    log's task, load and cut-line counts, the timing check, the scan of the other judge jobs)."""
    root = root or project_root()
    audit = _load(path)
    problems = []
    for name, rel, want in (("judge file", JUDGE_FILE, audit["judge_file"]["sha256"]), ("declaration", DECLARATION, audit["declaration"]["sha256"]),
                            ("declared calls", DECLARED_CALLS, audit["declaration"]["calls_sha256"]), ("sidecar", CALLS_FILE, audit["sidecar"]["sha256"])):
        if sha256_file(root / rel) != want:
            problems.append(f"{name} {rel}: sha256 differs from the audit file's")
    blob = _load(root / JUDGE_FILE)
    rows = read_jsonl(root / CALLS_FILE)
    calls = pair_calls(blob)
    if len(rows) != len(calls):
        problems.append(f"the sidecar has {len(rows)} rows, the judge file {len(calls)} pair calls")
    for row, call in zip(rows, calls):
        if (row["file"], row["id"], row["position"], row["prompt_sha256"], row["p_llm"], row["reply_sha256"], row["reply_empty"], row["reply_chars"]) != \
                (call["file"], call["id"], call["position"], call["prompt_sha256"], call["p_llm"], _sha(call["reply"]), not call["reply"].strip(), len(call["reply"])):
            problems.append(f"sidecar row {row['k']}: not the judge file's call {call_key(call)}")
            break
    declared = _load(root / DECLARED_CALLS)["calls"]
    if {d["key"]: d["role"] for d in declared} != {call_key(r): r["role"] for r in rows if r.get("role")}:
        problems.append("the sidecar's audited calls are not the declared ones")
    roles = [d["role"] for d in declared]
    if (audit["declaration"].get("cut"), audit["declaration"].get("control")) != (roles.count("cut"), roles.count("control")):
        problems.append("declaration: its cut and control counts are not the declared calls'")
    problems += _identification_problems(audit, rows)
    problems += _rejudge_problems(audit, rows, declared)
    again = readings(blob, [json.loads(json.dumps(r)) for r in rows])
    if again != audit["readings"]:
        problems.append("readings: the sidecar and the judge file give other readings than the audit file's")
    return problems


def _identification_problems(audit: dict, rows: Sequence[dict]) -> list[str]:
    """The identification's and the tokenizer block's fields that the sidecar rows give, against the audit file's."""
    ident, problems, counted = audit["identification"], [], row_counts(rows)
    for k, v in counted.items():
        if ident.get(k) != v:
            problems.append(f"identification {k}: the sidecar gives {v!r}, the audit file {ident.get(k)!r}")
    if (ident.get("job"), ident.get("n_ctx"), audit["judge_file"].get("pairs_job"), audit["judge_file"].get("server_context")) != \
            (PAIRS_JOB, ORIGINAL_CTX, PAIRS_JOB, ORIGINAL_CTX):
        problems.append(f"identification: not the pairs job {PAIRS_JOB} at the context {ORIGINAL_CTX}")
    if any(r["server_end_tokens"] != ident.get("n_ctx", 0) - 1 for r in rows if r["cut"]):
        problems.append("identification n_ctx: a cut call of the sidecar did not end at that context")
    if any(r["prompt_over_context"] != (r["server_prompt_tokens"] >= ident.get("n_ctx", 0)) for r in rows):
        problems.append("identification n_ctx: a sidecar row's prompt_over_context does not follow from its prompt tokens")
    tok = audit.get("tokenizer")
    if tok:
        counts = [r["tokenizer_tokens"] for r in rows if r["tokenizer_tokens"] is not None]
        offsets = sorted({r["server_prompt_tokens"] - r["tokenizer_tokens"] for r in rows if r["tokenizer_tokens"] is not None})
        want = {"prompts": len(rows), "counted": len(counts), "offsets_seen": offsets, "template_offset": offsets[0] if len(offsets) == 1 else None,
                "tokens_min": min(counts, default=None), "tokens_max": max(counts, default=None), "context": ORIGINAL_CTX,
                "prompts_over_the_context": counted["prompts_over_the_context"]}
        problems += [f"tokenizer {k}: the sidecar gives {v!r}, the audit file {tok.get(k)!r}" for k, v in want.items() if tok.get(k) != v]
    return problems


def _rejudge_problems(audit: dict, rows: Sequence[dict], declared: Sequence[dict]) -> list[str]:
    """The re-judge block's configuration and counts against the module's constants, the declared calls and the sidecar."""
    rj, problems = audit["rejudge"], []
    for name, got, want in (("model", rj.get("model"), JUDGE_MODEL), ("digest", rj.get("digest"), JUDGE_DIGEST),
                            ("server_version", rj.get("server_version"), SERVER_VERSION), ("server_context", rj.get("server_context"), AUDIT_CTX)):
        if got != want:
            problems.append(f"rejudge {name}: {got!r} in the audit file, {want!r} declared")
    audited = [r for r in rows if r.get("rejudge")]
    if any(r["rejudge"]["n_ctx_slot"] != rj.get("server_context") for r in audited):
        problems.append("rejudge server_context: not the context of the sidecar's re-judged tasks")
    if any(r["rejudge"]["server_end_tokens"] != rj.get("server_context", 0) - 1 for r in audited if r["rejudge"]["cut_again"]):
        problems.append("rejudge server_context: a call cut again did not end at that context")
    answered = {call_key(r) for r in audited}
    missing = [d["key"] for d in declared if d["key"] not in answered]
    if (rj.get("declared"), rj.get("answered"), rj.get("missing")) != (len(declared), len(declared) - len(missing), missing):
        problems.append(f"rejudge: declared {rj.get('declared')}, answered {rj.get('answered')}, missing {rj.get('missing')!r} in the audit file; "
                        f"the declared calls and the sidecar give {len(declared)}, {len(declared) - len(missing)}, {missing!r}")
    flags = rj.get("server_flags") or {}
    old, new = flags.get("original") or [], flags.get("rejudge") or []
    same = len(old) == 1 and bool(new) and all(f.replace(f"-c {rj.get('server_context')} ", f"-c {audit['identification'].get('n_ctx')} ") == old[0]
                                               for f in new)
    if flags.get("differ_only_in_context") != same:
        problems.append(f"rejudge differ_only_in_context: {flags.get('differ_only_in_context')!r} in the audit file, its recorded server command lines give {same!r}")
    return problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", nargs="?", const=AUDIT_FILE, help="recompute the per-call counts and the readings from the committed files; exit 1 on a difference")
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("prompts", help="the pair calls' prompts (and the warm-up prompt) as JSONL, for the tokenizer")
    s.add_argument("--out", required=True)
    s = sub.add_parser("tokens", help="token counts of PROMPTS by a llama-server started on the judge's GGUF")
    s.add_argument("--prompts", required=True)
    s.add_argument("--server", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("identify", help="tie the pairs segment's calls to its server log")
    s.add_argument("--server-log", required=True)
    s.add_argument("--tokens")
    s.add_argument("--out", required=True)
    s.add_argument("--declare", help="also write the declared calls file here")
    s = sub.add_parser("scan", help="count the cut tasks in each judge job's server log")
    s.add_argument("--jobs", required=True)
    s.add_argument("--out", required=True)
    s = sub.add_parser("rejudge", help="ask the declared calls again (GPU; Ollama at OLLAMA_BASE_URL)")
    s.add_argument("--out", required=True)
    s.add_argument("--shard", default="0/1")
    s = sub.add_parser("assemble", help="write the audit file and its sidecar")
    s.add_argument("--ident", required=True)
    s.add_argument("--calls", required=True, help="the re-judge JSONL files, comma-separated")
    s.add_argument("--server-logs", required=True, help="per re-judge file, its server logs in segment order: a,b;c (';' between files)")
    s.add_argument("--original-log", required=True)
    s.add_argument("--scan", required=True)
    s.add_argument("--tokenizer")
    args = p.parse_args(argv)
    root = project_root()
    if args.check:
        problems = check(Path(args.check), root)
        print("\n".join(problems) or f"{args.check}: OK (the identification's per-call counts, the re-judge's configuration and counts, and the "
                                     "readings recomputed from the judge file, the declared calls and the sidecar; the server-log fields as recorded)")
        return 1 if problems else 0
    blob = _load(root / JUDGE_FILE)
    if args.cmd == "prompts":
        from app.eval.judge_stored import WARMUP_PROMPT

        rows = [{"key": call_key(c), "prompt_sha256": c["prompt_sha256"], "prompt": c["prompt"]} for c in pair_calls(blob)]
        rows.append({"key": "warm-up", "prompt_sha256": _sha(WARMUP_PROMPT), "prompt": WARMUP_PROMPT})
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in rows))
        print(f"{len(rows)} prompts -> {args.out}")
    elif args.cmd == "tokens":
        counts = tokenize(read_jsonl(Path(args.prompts)), args.server)
        Path(args.out).write_text("".join(json.dumps(r) + "\n" for r in counts))
        print(f"{len(counts)} counts -> {args.out}")
    elif args.cmd == "identify":
        tokens = {r["prompt_sha256"]: r["tokens"] for r in read_jsonl(Path(args.tokens))} if args.tokens else None
        ident = identify(blob, parse_server_log(Path(args.server_log).read_text(errors="replace")), tokens)
        Path(args.out).write_text(json.dumps(ident, indent=1) + "\n")
        print(json.dumps({k: v for k, v in ident.items() if k != "rows"}, indent=1))
        if args.declare:
            calls = declared_calls(ident)
            Path(args.declare).write_text(json.dumps({"judge_file": JUDGE_FILE, "judge_file_sha256": sha256_file(root / JUDGE_FILE),
                                                      "pairs_job": PAIRS_JOB, "calls": calls}, indent=1) + "\n")
            print(f"{len(calls)} declared calls -> {args.declare}")
        return 1 if ident["problems"] else 0
    elif args.cmd == "scan":
        rows = scan(read_jobs(Path(args.jobs)))
        Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")
        for r in rows:
            print(r["milestone"], r["job"], r["role"], r["model"], r.get("source"), r.get("cut_tasks"), r.get("cut_by_prompt"), r.get("ollama_prompt_cuts"), r.get("printed"))
    elif args.cmd == "rejudge":
        i, n = (int(x) for x in args.shard.split("/"))
        result = rejudge(_load(root / DECLARED_CALLS)["calls"], blob, Path(args.out), shard=(i, n))
        print(json.dumps(result))
        return 1 if result["errors"] else 0
    elif args.cmd == "assemble":
        lines, logs, new_flags = [], [], []
        for calls_file, group in zip(args.calls.split(","), args.server_logs.split(";")):
            job_lines = read_jsonl(Path(calls_file))
            texts = [Path(x).read_text(errors="replace") for x in group.split(",")]
            seg_logs = [parse_server_log(t) for t in texts]
            lines += job_lines
            logs += seg_logs
            new_flags += [f for t in texts for f in server_flags(t)]
        original = Path(args.original_log).read_text(errors="replace")
        old_flags = server_flags(original)
        flags = {"original": old_flags, "rejudge": sorted(set(new_flags)), "original_log_sha256": hashlib.sha256(original.encode(errors="replace")).hexdigest(),
                 "differ_only_in_context": all(f.replace(f"-c {AUDIT_CTX} ", f"-c {ORIGINAL_CTX} ") == old_flags[0] for f in new_flags) and len(old_flags) == 1}
        tokenizer = _load(Path(args.tokenizer)) if args.tokenizer else None
        audit, rows = assemble(root=root, ident=_load(Path(args.ident)), declared=_load(root / DECLARED_CALLS)["calls"], lines=lines, logs=logs,
                               flags=flags, scan_rows=_load(Path(args.scan)), tokenizer=tokenizer)
        write_audit(root, audit, rows)
        print(json.dumps(audit["readings"], indent=1))
        print(f"wrote {AUDIT_FILE} and {CALLS_FILE}")
    else:
        p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
