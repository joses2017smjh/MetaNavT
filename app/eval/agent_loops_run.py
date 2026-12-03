"""The GPU-side runtime of M47: the metered Ollama client, the shared search behind a caching proxy, the six arms
and the shard runner (app/eval/agent_loops.py holds the protocol's constants and the CPU side).

    python -m app.eval.agent_loops_run preflight --work DIR [--corpora fixture,v0101,...] --out FILE.json.gz
    python -m app.eval.agent_loops_run run --stage P0 --model qwen3.5:27b --corpus fixture --trials 1 --shard h0 \
        --work DIR [--search-cache FILE] [--resume]
    python -m app.eval.agent_loops_run probe-cache --model M --corpus v0201 --work DIR

Every LLM call of every arm goes through MeteredClient, which stores the role, the prompt's template id, a reference
from which the CPU check rebuilds the prompt (question, chunk ids, queries) and its sha256, the raw reply, the
server's token counts and durations, `done_reason`, the options sent, `think`, any error with its class (the failure
taxonomy of bench/prereg/agent_loops.md), whether the server log reported a truncated prompt (al.TRUNCATION_RE) and
whether the call's prompt and output tokens filled the server's context. Every search goes
through SearchProxy: a query string the preflight searched is served from the committed search cache (identical chunk
ids on any GPU); any other query (written by an LLM) is searched in the job and kept in a cache inside the job. The
proxy builds fresh hits on every call, because prefer_current rewrites `hit.rank` in place.

A loop receives the question text and nothing else from the gold row. Trajectories are append-only JSONL, one file
per (model, corpus, arm, trial, shard), one line per finished episode, flushed and fsynced; `--resume` re-runs an
episode whose last line is an infrastructure failure (same seed and options, `attempt` + 1, the old line kept) and
keeps every other line, model-side failures included.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import http.client
import json
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Sequence

from app.agent import llm_nodes
from app.agent.deep_research import DeepResearchAgent
from app.agent.generate import build_prompt, cited_answer
from app.agent.retrieval_loop import RetrievalAgent
from app.eval import agent_loops as al
from app.eval.gold import GoldQuestion, load_gold
from app.eval.harness import BGE_RERANKER, BGE_SMALL, project_root
from app.eval.index_loader import build_index
from app.eval.provenance import device_info, ollama_tag_entry, ollama_tags, ollama_version, sanitize_path
from app.graph.staleness import cluster_versions, prefer_current
from app.retrieval.hybrid import RetrievalResult
from app.retrieval.router import RouteDecision, RouteType
from app.retrieval.types import RetrievalHit

EXPANDER_TEMPLATE = "expander.as_built"  # deep_research.expand_queries' own prompt, rebuilt from (question, n)
ANSWER_TEMPLATE = "answer.build_prompt"  # app/agent/generate.py build_prompt(question, shown, n)
BLOCK = 17  # questions per block, in gold order
SHARDS = {"h0": (0, 4), "h1": (4, 8), "q0": (0, 2), "q1": (2, 4), "q2": (4, 6), "q3": (6, 8), "all": (0, 99),
          **{f"b{i}": (i, i + 1) for i in range(8)}}  # b<i>: one block (the reasoning-on branch's job size)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def expander_prompt(question: str, n: int) -> str:
    """deep_research.expand_queries' prompt, byte for byte (the CPU check rebuilds expander calls with it)."""
    q = (question or "").strip()
    return f"Write {n - 1} short alternative search queries for: {q}\nOne per line, no numbering."


# ---- corpora and questions ---------------------------------------------------------------------------------------
def corpus_paths(corpus: str, corpora_dir: Path | None, root: Path | None = None) -> tuple[Path, Path]:
    """(files root, gold file) of `fixture` or a variant `vNNNN` written under CORPORA_DIR (app/rl/corpora.py)."""
    root = root or project_root()
    if corpus == "fixture":
        return root / "bench" / "corpus" / "files", root / "bench" / "gold" / "questions.jsonl"
    from app.rl.corpora import variant_root

    if corpora_dir is None:
        raise SystemExit(f"corpus {corpus} needs --corpora-dir (variant corpora live outside the repository)")
    vr = variant_root(Path(corpora_dir), int(corpus[1:]))
    return vr / "bench" / "corpus" / "files", vr / "bench" / "gold" / "questions.jsonl"


def p1_template_meta(seed: int) -> list[dict]:
    """The builder's metadata of a variant corpus's questions (template, constant answer), a pure function of the seed."""
    from app.rl.corpora import variant_spec
    from bench.corpus.build import build_gold

    meta: list[dict] = []
    build_gold(variant_spec(seed), meta)
    return meta


def corpus_gold(corpus: str, root: Path | None = None) -> list[GoldQuestion]:
    """The gold questions of `fixture` (bench/gold) or of a variant (its builder's gold, a pure function of the seed)."""
    if corpus == "fixture":
        return load_gold((root or project_root()) / "bench" / "gold" / "questions.jsonl")
    from app.rl.corpora import variant_spec
    from bench.corpus.build import build_gold

    return list(build_gold(variant_spec(int(corpus[1:])), []))


def stage_questions(stage: str, corpus: str, gold: Sequence[GoldQuestion], reasoning_on: bool = False) -> list[GoldQuestion]:
    """pilot: the first 10 multi-step questions in gold order; P0/P2: all of fixture v1 (the reasoning-on branch: its
    34 multi-step questions); P1: the multi-step questions whose template's answer is not a builder constant
    (app/rl/corpora.py rule (b))."""
    ms = [q for q in gold if q.category in al.MULTI_STEP]
    if stage == "pilot":
        return ms[: al.PILOT_PER_CORPUS]
    if stage in ("P0", "P2"):
        if corpus != "fixture":
            raise SystemExit(f"stage {stage} runs on fixture v1 only")
        return ms if reasoning_on else list(gold)
    if stage == "P1":
        meta = {m["id"]: m for m in p1_template_meta(int(corpus[1:]))}
        return [q for q in ms if not meta[q.id]["constant_answer"]]
    raise SystemExit(f"unknown stage {stage}")


def stage_arms(stage: str, reasoning_on: bool = False) -> tuple[str, ...]:
    if reasoning_on:
        return al.BRANCH_ARMS
    return al.P1_ARMS if stage == "P1" else al.ARMS


def blocks(questions: Sequence[GoldQuestion], shard: str) -> list[tuple[int, list[GoldQuestion]]]:
    lo, hi = SHARDS[shard]
    all_blocks = [list(questions[i:i + BLOCK]) for i in range(0, len(questions), BLOCK)]
    return [(b, all_blocks[b]) for b in range(lo, min(hi, len(all_blocks)))]


def arm_order(arms: Sequence[str], trial: int, block: int) -> list[str]:
    k = (trial + block) % len(arms)
    return list(arms[k:]) + list(arms[:k])


# ---- the search proxy ----------------------------------------------------------------------------------------------
def entry_from_result(result: RetrievalResult) -> dict[str, Any]:
    hits = [[h.chunk.chunk_id, h.rank, _f(h.score), _f(h.bm25), _f(h.dense), _f(h.rrf), _f(h.rerank)] for h in result.hits]
    return {"hits": hits, "route": result.route.route.value, "reason": result.route.reason,
            "sha256": sha256_text(json.dumps([h[0] for h in hits]))}


def _f(x) -> float | None:
    return None if x is None else float(x)


class SearchProxy:
    """index.retrieve(q, k=50) served from the preflight cache or searched once per job; fresh hits every call."""

    def __init__(self, index, cache: dict[str, dict] | None = None):
        self.index = index
        self.chunks = index.chunks
        self.by_id = {c.chunk_id: c for c in index.chunks}
        self.position = {c.chunk_id: i for i, c in enumerate(index.chunks)}
        self.cache = cache or {}
        self.job_cache: dict[str, dict] = {}
        self.log: list[dict] = []
        self.search_seconds: list[float] = []

    def reset(self) -> None:
        self.log = []

    def entry(self, q: str) -> tuple[dict, str]:
        if q in self.cache:
            return self.cache[q], "cache"
        if q in self.job_cache:
            return self.job_cache[q], "job"
        t0 = time.perf_counter()
        entry = entry_from_result(self.index.retrieve(q, k=al.SEARCH_K))
        self.search_seconds.append(time.perf_counter() - t0)
        self.job_cache[q] = entry
        return entry, "search"

    def retrieve(self, q: str, k: int | None = None, **kwargs) -> RetrievalResult:
        if (k or al.SEARCH_K) != al.SEARCH_K or kwargs:
            raise ValueError(f"the proxy serves index.retrieve(q, k={al.SEARCH_K}) only, got k={k} {sorted(kwargs)}")
        entry, source = self.entry(q)
        self.log.append({"query": q, "source": source, "sha256": entry["sha256"],
                         "top50": [self.position[h[0]] for h in entry["hits"]]})
        hits = [RetrievalHit(chunk=self.by_id[cid], score=s, rank=r, bm25=b, dense=d, rrf=f, rerank=x)
                for cid, r, s, b, d, f, x in entry["hits"]]
        return RetrievalResult(query=q, hits=hits, route=RouteDecision(RouteType(entry["route"]), entry["reason"]), stages_ms={})


def shared_search(proxy: SearchProxy, clusters, q: str) -> list[RetrievalHit]:
    """search(q) = prefer_current(index.retrieve(q, k=50).hits, clusters, q): the one search every arm shares."""
    return prefer_current(proxy.retrieve(q, k=al.SEARCH_K).hits, clusters, q)


def shared_result(proxy: SearchProxy, clusters, q: str) -> RetrievalResult:
    hits = shared_search(proxy, clusters, q)
    return RetrievalResult(query=q, hits=hits, route=RouteDecision(RouteType.SEMANTIC, "shared search"), stages_ms={})


# ---- the metered client ------------------------------------------------------------------------------------------
class CallError(RuntimeError):
    def __init__(self, cls: str, kind: str, message: str):
        super().__init__(message)
        self.cls, self.kind = cls, kind


class JobStop(RuntimeError):
    """MAX_ERRORS_IN_A_ROW calls failed in a row: the job stops; the sweeper's resume continues it."""


class MeteredClient:
    def __init__(self, model: str, *, trial: int, think: bool | None, base_url: str | None = None,
                 reasoning_on_branch: bool = False, timeout: float = al.CLIENT_TIMEOUT_S, server_log: str | None = None,
                 post: Callable[[str, dict], dict] | None = None, keep_alive: str = "60m", context_length: int | None = None):
        self.model, self.trial, self.think = model, trial, think
        # the server's context (the job's OLLAMA_CONTEXT_LENGTH): a call whose prompt and output tokens reach it filled
        # the context, which its own counts show whenever the server writes its log line
        env_ctx = int(os.environ.get("OLLAMA_CONTEXT_LENGTH") or 0) or None
        self.context_length = context_length if context_length is not None else env_ctx
        self.base_url = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.reasoning_on_branch = reasoning_on_branch
        self.timeout, self.server_log, self.post, self.keep_alive = timeout, server_log, post, keep_alive
        self.records: list[dict] = []
        self.errors_in_a_row = 0
        self._log_offset = os.path.getsize(server_log) if server_log and os.path.exists(server_log) else 0

    def reset(self) -> None:
        self.records = []

    def _http(self, route: str, body: dict, timeout: float) -> dict:
        if self.post is not None:
            return self.post(route, body)
        req = urllib.request.Request(self.base_url + route, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())

    def version_ok(self) -> bool:
        if self.post is not None:
            return True
        try:
            with urllib.request.urlopen(self.base_url + "/api/version", timeout=10) as resp:
                resp.read()
            return True
        except Exception:  # noqa: BLE001 - any failure means the server did not answer
            return False

    def _new_log(self) -> str:
        if not self.server_log or not os.path.exists(self.server_log):
            return ""
        with open(self.server_log, "rb") as f:
            f.seek(self._log_offset)
            data = f.read()
        self._log_offset += len(data)
        return data.decode("utf-8", errors="replace")

    def classify(self, e: Exception) -> tuple[str, str]:
        if isinstance(e, urllib.error.HTTPError):
            return ("infrastructure", "http_5xx") if e.code >= 500 else ("infrastructure", f"http_{e.code}")
        reason = getattr(e, "reason", None)
        timeout = isinstance(e, (TimeoutError, socket.timeout)) or isinstance(reason, (TimeoutError, socket.timeout))
        alive = self.version_ok()
        if timeout:
            return ("model", "client_timeout") if alive else ("infrastructure", "server_gone")
        if isinstance(e, (ConnectionError, urllib.error.URLError, http.client.HTTPException)):
            return ("infrastructure", "connection") if alive else ("infrastructure", "server_gone")
        return ("infrastructure", "other")

    def call(self, prompt: str, *, role: str, template: str, ref: dict) -> str:
        node = role != "answer"
        options = al.request_options(self.model, self.trial, node=node, reasoning_on_branch=self.reasoning_on_branch)
        body: dict[str, Any] = {"model": self.model, "prompt": prompt, "stream": False, "keep_alive": self.keep_alive, "options": options}
        if self.think is not None:
            body["think"] = self.think
        rec: dict[str, Any] = {"role": role, "template": template, "ref": ref, "prompt_sha256": sha256_text(prompt),
                               "prompt_chars": len(prompt), "options": options, "think": self.think}
        t0 = time.perf_counter()
        try:
            payload = self._http("/api/generate", body, self.timeout)
        except Exception as e:  # noqa: BLE001 - classified and kept in the row (failure taxonomy)
            rec["seconds"] = round(time.perf_counter() - t0, 3)
            cls, kind = self.classify(e)
            log = self._new_log()
            if cls == "infrastructure" and re.search(r"out of memory", log, re.I):
                kind = "cuda_oom"
            rec["error"] = {"class": cls, "kind": kind, "message": f"{type(e).__name__}: {e}"[:400]}
            rec["truncated_prompt"] = bool(al.TRUNCATION_RE.search(log))
            self.records.append(rec)
            self.errors_in_a_row += 1
            raise CallError(cls, kind, rec["error"]["message"]) from e
        rec["seconds"] = round(time.perf_counter() - t0, 3)
        reply = payload.get("response") or ""
        rec.update({
            "reply": reply, "thinking_chars": len(payload.get("thinking") or ""),
            "prompt_eval_count": payload.get("prompt_eval_count"), "eval_count": payload.get("eval_count"),
            "done_reason": payload.get("done_reason"),
            "durations_ns": {k: payload.get(k) for k in ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")},
            "cache_fields": {k: v for k, v in payload.items() if "cache" in k.lower()},
        })
        rec["truncated_prompt"] = bool(al.TRUNCATION_RE.search(self._new_log()))
        pe, ec = rec["prompt_eval_count"], rec["eval_count"]
        rec["context_filled"] = bool(self.context_length and pe is not None and ec is not None and pe + ec >= self.context_length - 1)
        rec["capped"] = rec["done_reason"] == "length"
        self.records.append(rec)
        self.errors_in_a_row = 0
        return reply


# ---- the arms ------------------------------------------------------------------------------------------------------
class AnswerStep:
    """The answer slot: build_prompt(question, shown, n) with `n` explicit; `shown` is captured here."""

    def __init__(self, client: MeteredClient, proxy: SearchProxy, n: int | None):
        self.client, self.proxy, self.n = client, proxy, n
        self.reply: str | None = None
        self.shown: list[RetrievalHit] = []

    def __call__(self, question: str, hits: Sequence[RetrievalHit]) -> str:
        self.shown = list(hits)[: self.n] if self.n else list(hits)
        n = self.n or len(self.shown)
        prompt = build_prompt(question, self.shown, n=n)
        ref = {"question": question, "shown": [self.proxy.position[h.chunk.chunk_id] for h in self.shown], "n": n}
        self.reply = self.client.call(prompt, role="answer", template=ANSWER_TEMPLATE, ref=ref)
        return self.reply


class Grader:
    def __init__(self, client: MeteredClient, proxy: SearchProxy, template_id: str = "grader.v1"):
        self.client, self.proxy = client, proxy
        self.node = llm_nodes.LlmGrader(self._complete, template_id)
        self.records: list[dict] = []
        self._ref: dict = {}

    def _complete(self, prompt: str) -> str:
        return self.client.call(prompt, role="grader", template=self.node.template_id, ref=self._ref)

    def __call__(self, question: str, hits: Sequence[RetrievalHit]):
        self._ref = {"question": question, "shown": [self.proxy.position[h.chunk.chunk_id] for h in list(hits)[: llm_nodes.GRADER_SOURCES]]}
        relevant, enough, rec = self.node(question, hits)
        rec = {k: v for k, v in rec.items() if k != "shown"}
        self.records.append(rec)
        return relevant, enough, rec


class Rewriter:
    def __init__(self, client: MeteredClient, proxy: SearchProxy, template_id: str = "rewrite.v1"):
        self.client, self.proxy = client, proxy
        self.node = llm_nodes.LlmRewriter(self._complete, template_id)
        self.records: list[dict] = []
        self._ref: dict = {}

    def _complete(self, prompt: str) -> str:
        return self.client.call(prompt, role="rewriter", template=self.node.template_id, ref=self._ref)

    def __call__(self, question: str, queries: Sequence[str], hits: Sequence[RetrievalHit], iteration: int):
        self._ref = {"question": question, "queries": list(queries),
                     "hits": [self.proxy.position[h.chunk.chunk_id] for h in list(hits)[: llm_nodes.GRADER_SOURCES]]}
        query, rec = self.node(question, queries, hits, iteration)
        self.records.append(rec)
        return query, rec


class Expander:
    """The `llm` DeepResearchAgent hands expand_queries: one call, the reply kept for query authorship."""

    def __init__(self, client: MeteredClient, question: str, n: int):
        self.client, self.question, self.n = client, question, n
        self.reply: str | None = None

    def __call__(self, prompt: str) -> str:
        if prompt != expander_prompt(self.question, self.n):
            raise RuntimeError("expand_queries' prompt is not the one the CPU check rebuilds")
        self.reply = self.client.call(prompt, role="expander", template=EXPANDER_TEMPLATE, ref={"question": self.question, "n": self.n})
        return self.reply


def _stop_reason(events) -> str:
    rewrites = [e.payload for e in events if e.step == "rewrite"]
    if any(r.get("stop") for r in rewrites):
        return "rewrite_empty"
    grades = [e.payload for e in events if e.step == "grade_relevance"]
    last = grades[-1] if grades else {}
    enough = (last.get("record") or {}).get("enough", last.get("n_relevant", 0) >= 1)
    return "enough" if enough else "max_iters"


def run_episode(arm: str, q: GoldQuestion, *, proxy: SearchProxy, clusters, client: MeteredClient,
                templates: dict[str, str] | None = None) -> dict[str, Any]:
    """One (arm, question) episode. The loop sees `q.question` only."""
    templates = templates or {"grader": "grader.v1", "rewriter": "rewrite.v1"}
    client.reset()
    proxy.reset()
    answer = AnswerStep(client, proxy, al.ARM_N.get(arm))
    row: dict[str, Any] = {"arm": arm, "id": q.id}
    t0 = time.perf_counter()
    failure = None
    info: dict[str, Any] = {}
    try:
        if arm == "single-shot":
            answer(q.question, shared_search(proxy, clusters, q.question))
            info = {"iterations": 1, "queries": [q.question]}
        elif arm in ("retrieval-loop", "retrieval-loop+llm"):
            kw: dict[str, Any] = {"retrieve": lambda s: shared_result(proxy, clusters, s)}
            grader = rewriter = None
            if arm.endswith("+llm"):
                grader, rewriter = Grader(client, proxy, templates["grader"]), Rewriter(client, proxy, templates["rewriter"])
                kw.update(grader=grader, rewriter=rewriter)
            ans = RetrievalAgent(proxy, generator=answer, max_iters=al.MAX_ITERS, **kw).run(q.question)
            info = {"iterations": ans.iterations, "stop": _stop_reason(ans.events), "confidence": ans.confidence,
                    "agent_failed": ans.failed, "fail_reason": ans.fail_reason,
                    "queries": [e.payload["query"] for e in ans.events if e.step == "search"],
                    "n_relevant": [e.payload["n_relevant"] for e in ans.events if e.step == "grade_relevance"],
                    "grader": grader.records if grader else None, "rewriter": rewriter.records if rewriter else None}
        else:
            n_q = 1 if arm == "single-shot-wide" else al.DEEP_N_QUERIES
            expander = Expander(client, q.question, n_q) if arm == "deep-research+llm" else None
            agent = DeepResearchAgent(proxy, n_queries=n_q, token_budget=al.SCRATCHPAD_TOKENS, llm=expander, generator=answer)
            ans = agent.run(q.question)
            plan = next(e.payload for e in ans.events if e.step == "plan")
            pad = next((e.payload for e in ans.events if e.step == "scratchpad"), {})
            info = {"iterations": ans.iterations, "confidence": ans.confidence, "agent_failed": ans.failed,
                    "fail_reason": ans.fail_reason, "queries": plan["queries"],
                    "authors": llm_nodes.query_authors(q.question, plan["queries"], expander.reply if expander else None, n_q),
                    "scratchpad": pad, "graded": next((e.payload["n_relevant"] for e in ans.events if e.step == "grade_relevance"), None)}
        if answer.reply is None:
            failure = {"class": "loop", "kind": "loop_refusal", "fail_reason": info.get("fail_reason")}
    except CallError as e:
        failure = {"class": e.cls, "kind": e.kind}
    row.update(info)
    row.update({
        "failure": failure,
        "calls": client.records,
        "searches": proxy.log,
        "answer": None if answer.reply is None else {
            "raw": answer.reply, "shown": [proxy.position[h.chunk.chunk_id] for h in answer.shown],
            "n": answer.n or len(answer.shown)},
        "checks": None if answer.reply is None else _checks(answer.reply, answer.shown),
        "llm_seconds": round(sum(c.get("seconds") or 0 for c in client.records), 3),
        "wall_seconds": round(time.perf_counter() - t0, 3),
    })
    return row


def _checks(reply: str, shown: Sequence[RetrievalHit]) -> dict[str, Any]:
    """Recorded for the pilot's think-mode rule; the assembler recomputes every check from the raw reply."""
    info = cited_answer(reply, shown)
    return {"uncited": info["uncited"], "abstained": info["abstained"], "n_citations": len(info["citations"])}


# ---- trajectory files ------------------------------------------------------------------------------------------------
def shard_file(work: Path, stage: str, model: str, corpus: str, arm: str, trial: int, shard: str) -> Path:
    return Path(work) / "trajectories" / stage / model.replace(":", "-") / corpus / arm / f"t{trial}_{shard}.jsonl"


def read_rows(path: Path, *, repair: bool = False) -> list[dict]:
    """The complete lines of a trajectory file. With `repair`, a partial last line (a job killed mid-write) is cut off."""
    if not path.exists():
        return []
    data = path.read_bytes()
    keep = data if data.endswith(b"\n") or not data else data[: data.rfind(b"\n") + 1]
    if repair and keep != data:
        with open(path, "r+b") as f:
            f.truncate(len(keep))
    return [json.loads(line) for line in keep.decode("utf-8").splitlines() if line.strip()]


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def last_attempts(rows: Sequence[dict]) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for r in rows:
        out[r["id"]] = r
    return out


def needs_run(last: dict | None) -> bool:
    return last is None or (last.get("failure") or {}).get("class") == "infrastructure"


# ---- the job ------------------------------------------------------------------------------------------------------
def load_cache(path: Path | None, corpus: str) -> tuple[dict[str, dict], str | None]:
    if not path:
        return {}, None
    blob = json.loads(gzip.decompress(Path(path).read_bytes()))
    return blob["corpora"].get(corpus, {}).get("queries", {}), hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_real_index(files_root: Path):
    index = build_index(files_root, embedder_name=BGE_SMALL, retrieve_k=al.SEARCH_K, rerank_n=al.TOP_N,
                        enable_router=True, enable_rerank=True, reranker=BGE_RERANKER, require_reranker=True)
    if getattr(index, "reranker_fallback", None) or not getattr(index, "reranker_loaded", False):
        raise SystemExit("the reranker did not load (overlap fallback): declared infrastructure defect 2")
    return index


def ollama_checks(model: str, base_url: str | None) -> dict[str, Any]:
    version = ollama_version(base_url)
    entry = ollama_tag_entry(model, ollama_tags(base_url))
    digest = entry.get("digest") or ""
    prefix = al.MODELS[model]["digest_prefix"] if model in al.MODELS else al.JUDGE_DIGEST_PREFIX
    if version != al.OLLAMA_VERSION:
        raise SystemExit(f"Ollama {version}, not {al.OLLAMA_VERSION}: declared infrastructure defect 1")
    if not digest.startswith(prefix):
        raise SystemExit(f"{model} digest {digest[:12]} is not {prefix}: declared infrastructure defect 1")
    return {"version": version, "digest": digest}


def ps_entry(model: str, base_url: str | None) -> dict[str, Any]:
    base = (base_url or os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
    with urllib.request.urlopen(base + "/api/ps", timeout=10) as resp:
        models = json.loads(resp.read().decode()).get("models", [])
    m = next((x for x in models if x.get("name") == model or x.get("model") == model), {})
    return {k: m.get(k) for k in ("name", "digest", "size", "size_vram", "context_length")}


def run_job(args) -> int:
    root = project_root()
    stage, model, corpus = args.stage, args.model, args.corpus
    need = "F2" if stage in ("P0", "P1", "P2") else "F1"
    if not args.no_freeze_check:
        probs = al.freeze_problems(root, need)
        if probs:
            raise SystemExit(f"refusing to run stage {stage}: " + "; ".join(probs))
    reasoning_on_branch = args.think == "on"
    if reasoning_on_branch and (model != al.BRANCH_MODEL or stage not in ("pilot", "P0")):
        raise SystemExit(f"the reasoning-on branch is declared for {al.BRANCH_MODEL} on the pilot's dev corpora and P0 only")
    files_root, gold_path = corpus_paths(corpus, args.corpora_dir, root)
    gold = load_gold(gold_path)
    if [(q.id, q.question) for q in gold] != [(q.id, q.question) for q in corpus_gold(corpus, root)]:
        raise SystemExit(f"{corpus}: the written gold file is not the builder's")
    questions = stage_questions(stage, corpus, gold, reasoning_on_branch)
    trials = [int(t) for t in args.trials.split(",")]
    cache, cache_sha = load_cache(args.search_cache, corpus)
    if stage in ("P0", "P1", "P2") and not cache:
        raise SystemExit("fixture and replication runs serve fixed query strings from the committed search cache (--search-cache)")
    index = build_real_index(files_root)
    proxy = SearchProxy(index, cache)
    clusters = cluster_versions(index.chunks)
    base_url = os.environ.get("OLLAMA_BASE_URL")
    checks = ollama_checks(model, base_url)
    think = al.MODELS[model]["think"] if args.think == "model" else {"off": False, "on": True, "default": None}[args.think]
    templates = {"grader": args.grader_template, "rewriter": args.rewrite_template}
    segment = {"job": os.environ.get("SLURM_JOB_ID"), "array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
               "stage": stage, "model": model, "corpus": corpus, "trials": trials, "shard": args.shard,
               "commit": al.git_head_sha(root), "device": device_info("auto"),
               "ollama": checks, "context_length_env": os.environ.get("OLLAMA_CONTEXT_LENGTH"),
               "threads": os.environ.get("LLAMA_ARG_THREADS"), "search_cache_sha256": cache_sha, "think": think,
               "templates": templates, "reasoning_on_branch": reasoning_on_branch, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    server_log = os.environ.get("OLLAMA_LOG")
    done_episodes = 0
    stopped = None
    for trial in trials:
        client = MeteredClient(model, trial=trial, think=think, base_url=base_url, reasoning_on_branch=reasoning_on_branch,
                               server_log=server_log)
        for b, qs in blocks(questions, args.shard):
            for arm in arm_order(stage_arms(stage, reasoning_on_branch), trial, b):
                path = shard_file(args.work, stage, model, corpus, arm, trial, args.shard)
                last = last_attempts(read_rows(path, repair=True))
                for q in qs:
                    prev = last.get(q.id)
                    if not needs_run(prev):
                        continue
                    row = run_episode(arm, q, proxy=proxy, clusters=clusters, client=client, templates=templates)
                    row.update({"stage": stage, "model": model, "corpus": corpus, "trial": trial, "shard": args.shard,
                                "block": b, "attempt": (prev or {}).get("attempt", 0) + 1, "job": segment["job"],
                                "gpu": segment["device"].get("device_name")})
                    append_row(path, row)
                    done_episodes += 1
                    if client.errors_in_a_row >= al.MAX_ERRORS_IN_A_ROW:
                        stopped = f"{client.errors_in_a_row} calls failed in a row (last on {arm} {q.id} trial {trial})"
                        break
                if stopped:
                    break
            if stopped:
                break
        if stopped:
            break
    if not segment.get("ps"):
        try:
            segment["ps"] = ps_entry(model, base_url)
        except Exception as e:  # noqa: BLE001 - recorded, not fatal
            segment["ps"] = {"error": str(e)[:200]}
    segment.update({"ended": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "episodes_written": done_episodes, "stopped": stopped,
                    "in_job_searches": len(proxy.job_cache),
                    "in_job_search_median_s": (sorted(proxy.search_seconds)[len(proxy.search_seconds) // 2] if proxy.search_seconds else None),
                    "in_job_search_hashes": {q: e["sha256"] for q, e in proxy.job_cache.items()},
                    "server_log_truncations": _count_truncations(server_log)})
    seg_dir = Path(args.work) / "segments"
    seg_dir.mkdir(parents=True, exist_ok=True)
    name = f"{stage}-{model.replace(':', '-')}-{corpus}-t{args.trials.replace(',', '_')}-{args.shard}-{segment['job'] or 'local'}.json"
    (seg_dir / name).write_text(json.dumps(segment, indent=1) + "\n")
    print(json.dumps({k: segment[k] for k in ("stage", "model", "corpus", "trials", "shard", "episodes_written", "stopped")}))
    return 4 if stopped else 0


def _count_truncations(server_log: str | None) -> int | None:
    if not server_log or not os.path.exists(server_log):
        return None
    return sum(1 for line in open(server_log, errors="replace") if al.TRUNCATION_RE.search(line))


# ---- the preflight (retrieval only, no LLM) ----------------------------------------------------------------------------
def fixed_queries(q: GoldQuestion) -> list[str]:
    """Every query string an arm searches without an LLM: the question and the as-built expansion's queries."""
    from app.agent.deep_research import expand_queries

    out = [q.question]
    for x in expand_queries(q.question, al.DEEP_N_QUERIES) + expand_queries(q.question, 1):
        if x not in out:
            out.append(x)
    return out


def wide_prompt_lengths(proxy: SearchProxy, clusters, q: GoldQuestion) -> dict[str, int]:
    """Characters of the answer prompts that need no LLM: single-shot-wide and as-built deep-research."""
    out = {}
    for arm, n_q in (("single-shot-wide", 1), ("deep-research", al.DEEP_N_QUERIES)):
        captured: dict[str, int] = {}

        def gen(question, hits, _c=captured):
            _c["chars"] = len(build_prompt(question, list(hits), n=len(list(hits))))
            return ""

        DeepResearchAgent(proxy, n_queries=n_q, token_budget=al.SCRATCHPAD_TOKENS, generator=gen).run(q.question)
        out[arm] = captured.get("chars", 0)
    return out


def preflight(args) -> int:
    root = project_root()
    if not args.no_freeze_check:
        probs = al.freeze_problems(root, "F1")
        if probs:
            raise SystemExit("refusing to run the preflight: " + "; ".join(probs))
    corpora = args.corpora.split(",")
    blob: dict[str, Any] = {"what": "M47 preflight: search(q) for every query string that needs no LLM, retrieval only",
                            "device": device_info("auto"), "commit": al.git_head_sha(root),
                            "corpora": {}}
    for corpus in corpora:
        files_root, gold_path = corpus_paths(corpus, args.corpora_dir, root)
        gold = load_gold(gold_path)
        index = build_real_index(files_root)
        proxy = SearchProxy(index)
        clusters = cluster_versions(index.chunks)
        questions = gold if corpus == "fixture" else [q for q in gold if q.category in al.MULTI_STEP]
        for q in questions:
            for s in fixed_queries(q):
                proxy.entry(s)
        lengths = {q.id: wide_prompt_lengths(proxy, clusters, q) for q in questions}
        parity = None
        if corpus == "fixture":
            committed = json.loads((root / "bench/results/jury_v3_answers_qwen3.5-27b_think-off.json").read_text())
            want = {r["id"]: r["retrieved_paths"] for r in committed["rows"]}  # the one field read (leakage check 2)
            got = {}
            for q in questions:
                paths: list[str] = []
                for h in shared_search(proxy, clusters, q.question):
                    if h.chunk.path not in paths:
                        paths.append(h.chunk.path)
                got[q.id] = paths[: al.TOP_N]
            bad = sorted(i for i in want if got.get(i) != want[i])
            parity = {"n": len(want), "equal": len(want) - len(bad), "differ_ids": bad}
        times = sorted(proxy.search_seconds)
        blob["corpora"][corpus] = {
            "files_sha256": hashlib.sha256(json.dumps([(c.chunk_id, c.content_hash or sha256_text(c.text)) for c in index.chunks]).encode()).hexdigest(),
            "n_chunks": len(index.chunks), "reranker_loaded": bool(getattr(index, "reranker_loaded", False)),
            "queries": proxy.job_cache, "wide_prompt_chars": lengths, "parity": parity,
            "search_seconds_median": times[len(times) // 2] if times else None, "n_searches": len(times),
        }
        print(corpus, "queries", len(proxy.job_cache), "parity", parity and {k: v for k, v in parity.items() if k != "differ_ids"},
              "max wide chars", max((max(v.values()) for v in lengths.values()), default=0))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(blob, sort_keys=True).encode()
    with open(out, "wb") as f, gzip.GzipFile(fileobj=f, mode="wb", compresslevel=9, mtime=0, filename="") as gz:
        gz.write(raw)
    print("wrote", sanitize_path(str(out)), hashlib.sha256(out.read_bytes()).hexdigest())
    fixture = blob["corpora"].get("fixture")
    if fixture and fixture["parity"]["differ_ids"]:
        print("PARITY FAILED: the shared search does not reproduce jury_v3's retrieved_paths on", fixture["parity"]["differ_ids"][:10])
        return 3
    return 0


# ---- the cache-count probe (pilot) --------------------------------------------------------------------------------
def probe_cache(args) -> int:
    """Send one dev answer prompt twice at trial 0: does prompt_eval_count fall (prompt-cache reuse)?"""
    root = project_root()
    files_root, gold_path = corpus_paths(args.corpus, args.corpora_dir, root)
    gold = load_gold(gold_path)
    q = stage_questions("pilot", args.corpus, gold)[0]
    index = build_real_index(files_root)
    proxy = SearchProxy(index)
    clusters = cluster_versions(index.chunks)
    hits = shared_search(proxy, clusters, q.question)[: al.TOP_N]
    prompt = build_prompt(q.question, hits, n=al.TOP_N)
    client = MeteredClient(args.model, trial=0, think=al.MODELS[args.model]["think"])
    for _ in range(2):
        client.call(prompt, role="answer", template=ANSWER_TEMPLATE, ref={"question": q.question})
    a, b = client.records
    out = {"model": args.model, "corpus": args.corpus, "id": q.id, "prompt_sha256": a["prompt_sha256"],
           "first": {k: a.get(k) for k in ("prompt_eval_count", "eval_count", "cache_fields", "durations_ns")},
           "second": {k: b.get(k) for k in ("prompt_eval_count", "eval_count", "cache_fields", "durations_ns")},
           "falls": (b.get("prompt_eval_count") or 0) < (a.get("prompt_eval_count") or 0)}
    path = Path(args.work) / "pilot" / f"cache_probe_{args.model.replace(':', '-')}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out))
    return 0


def read_tasks(path: Path) -> list[dict[str, str]]:
    """The generation array's task table: one line per array task, STAGE MODEL CORPUS TRIALS SHARD THINK."""
    keys = ("stage", "model", "corpus", "trials", "shard", "think")
    lines = [ln.split() for ln in Path(path).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    return [dict(zip(keys, ln)) for ln in lines]


def task_missing(task: dict[str, str], work: Path, root: Path | None = None) -> int:
    """Episodes of one task that are missing or whose last attempt is an infrastructure failure."""
    reasoning_on = task.get("think") == "on"
    questions = stage_questions(task["stage"], task["corpus"], corpus_gold(task["corpus"], root), reasoning_on)
    missing = 0
    for trial in (int(t) for t in task["trials"].split(",")):
        for b, qs in blocks(questions, task["shard"]):
            for arm in stage_arms(task["stage"], reasoning_on):
                last = last_attempts(read_rows(shard_file(work, task["stage"], task["model"], task["corpus"], arm, trial, task["shard"])))
                missing += sum(1 for q in qs if needs_run(last.get(q.id)))
    return missing


def status(args) -> int:
    tasks = read_tasks(args.tasks)
    todo = [i for i, t in enumerate(tasks) if task_missing(t, args.work)]
    for i, t in enumerate(tasks):
        if args.verbose:
            print(i, " ".join(t.values()), "missing", task_missing(t, args.work), file=sys.stderr)
    print(",".join(str(i) for i in todo))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--stage", required=True, choices=("pilot", "P0", "P1", "P2"))
    r.add_argument("--model", required=True, choices=sorted(al.MODELS))
    r.add_argument("--corpus", required=True)
    r.add_argument("--trials", required=True, help="comma-separated, e.g. 1 or 0,1 or 1,2,3,4,5")
    r.add_argument("--shard", default="all", choices=sorted(SHARDS))
    r.add_argument("--work", type=Path, required=True, help="durable directory: trajectories/, segments/")
    r.add_argument("--corpora-dir", type=Path, default=None, help="where app.rl.corpora wrote the variant corpora")
    r.add_argument("--search-cache", type=Path, default=None)
    r.add_argument("--think", default="model", choices=("model", "off", "on", "default"))
    r.add_argument("--grader-template", default="grader.v1")
    r.add_argument("--rewrite-template", default="rewrite.v1")
    r.add_argument("--resume", action="store_true", help="kept for the make target; every run resumes its shard files")
    r.add_argument("--no-freeze-check", action="store_true", help="tests only")
    p = sub.add_parser("preflight")
    p.add_argument("--corpora-dir", type=Path, default=None)
    p.add_argument("--corpora", default="fixture")
    p.add_argument("--out", required=True)
    p.add_argument("--no-freeze-check", action="store_true", help="tests only")
    c = sub.add_parser("probe-cache")
    c.add_argument("--model", required=True, choices=sorted(al.MODELS))
    c.add_argument("--corpus", required=True)
    c.add_argument("--work", type=Path, required=True)
    c.add_argument("--corpora-dir", type=Path, default=None)
    st = sub.add_parser("status", help="print the comma-separated array task ids that are not complete")
    st.add_argument("--tasks", type=Path, required=True)
    st.add_argument("--work", type=Path, required=True)
    st.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)
    if args.cmd == "status":
        return status(args)
    try:
        if args.cmd == "run":
            return run_job(args)
        if args.cmd == "preflight":
            return preflight(args)
        return probe_cache(args)
    except JobStop as e:
        print("stopped:", e)
        return 4


if __name__ == "__main__":
    sys.exit(main())
