"""M47's runtime on a CPU: the shared search, the six arms with a fake Ollama, the trajectory files and the leakage
rule that a loop sees the question text and nothing else from the gold row (hash embedder, no model)."""

from __future__ import annotations

import json
import re
from dataclasses import replace
from pathlib import Path

import pytest

from app.agent.generate import source_tag
from app.eval import agent_loops as al
from app.eval import agent_loops_run as run
from app.eval.gold import GoldQuestion, load_gold
from app.eval.harness import _paths_from_hits, _retrieve
from app.eval.index_loader import build_index
from app.eval.latency import StageTimer
from app.graph.staleness import cluster_versions

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "bench" / "corpus" / "files"
GOLD = load_gold(ROOT / "bench" / "gold" / "questions.jsonl")
MS = [q for q in GOLD if q.category in al.MULTI_STEP]


@pytest.fixture(scope="module")
def env():
    cfg = replace(al.DEFAULT_CONFIG, embedder="hash", reranker="overlap")
    index = build_index(FILES, embedder_name="hash", retrieve_k=cfg.retrieve_k, enable_router=True, enable_rerank=True, reranker="overlap")
    return cfg, index, cluster_versions(index.chunks)


class FakeOllama:
    """A stand-in for /api/generate that answers each node in its format and cites the first shown source."""

    def __init__(self, grader='{"relevant": [1], "enough": false}', rewrite="encoder sweep results table", expand="alt query one\nalt query two"):
        self.grader, self.rewrite, self.expand = grader, rewrite, expand
        self.prompts: list[str] = []

    def __call__(self, route, body):
        prompt = body["prompt"]
        self.prompts.append(prompt)
        if prompt.startswith("You decide whether"):
            reply = self.grader
        elif prompt.startswith("You search a research"):
            reply = self.rewrite
        elif prompt.startswith("Write "):
            reply = self.expand
        else:
            tags = re.findall(r"^Source 1 (\[[^\]]+\])", prompt, re.M)
            reply = f"An answer {tags[0]}" if tags else "NOT IN SOURCES"
        return {"response": reply, "prompt_eval_count": len(prompt) // 4, "eval_count": 7, "done_reason": "stop"}


def _client(fake, trial=1):
    return run.MeteredClient("qwen3.5:27b", trial=trial, think=False, post=fake)


def test_shared_search_reproduces_retrieves_paths_on_every_question(env):
    """CPU parity: prefer_current(index.retrieve(q, k=50)) gives _retrieve's (post-staleness) paths, all 136."""
    cfg, index, clusters = env
    proxy = run.SearchProxy(index)
    for q in GOLD:
        paths, _ = _retrieve(index, q.question, cfg, StageTimer(), clusters, None)
        assert _paths_from_hits(run.shared_search(proxy, clusters, q.question)) == paths, q.id


def test_proxy_serves_the_cache_and_mints_fresh_hits(env):
    _, index, clusters = env
    proxy = run.SearchProxy(index)
    q = GOLD[0].question
    a = proxy.retrieve(q, k=50)
    a.hits[0].rank = 999
    b = proxy.retrieve(q, k=50)
    assert b.hits[0].rank == 1 and a.hits[0] is not b.hits[0]
    assert [x["source"] for x in proxy.log] == ["search", "job"]
    cached = run.SearchProxy(index, cache={q: proxy.job_cache[q]})
    c = cached.retrieve(q)
    assert [h.chunk.chunk_id for h in c.hits] == [h.chunk.chunk_id for h in b.hits] and cached.log[0]["source"] == "cache"
    with pytest.raises(ValueError):
        proxy.retrieve(q, k=8)


@pytest.mark.parametrize("arm", al.ARMS)
def test_every_arm_runs_and_records_its_calls(env, arm):
    _, index, clusters = env
    proxy = run.SearchProxy(index)
    fake = FakeOllama()
    q = MS[0]
    row = run.run_episode(arm, q, proxy=proxy, clusters=clusters, client=_client(fake))
    assert row["failure"] is None and row["answer"]["raw"].startswith("An answer")
    roles = [c["role"] for c in row["calls"]]
    assert roles[-1] == "answer" and roles.count("answer") == 1
    expected_n = {"single-shot": 8, "retrieval-loop": 8, "retrieval-loop+llm": 8}.get(arm, len(row["answer"]["shown"]))
    assert row["answer"]["n"] == expected_n
    if arm == "retrieval-loop+llm":
        assert roles.count("grader") == 3 and roles.count("rewriter") == 2 and row["stop"] == "max_iters"
        assert row["queries"] == [q.question, "encoder sweep results table", "encoder sweep results table"]
    if arm == "deep-research+llm":
        assert roles == ["expander", "answer"] and row["authors"][:3] == ["question", "llm", "llm"]
    if arm in ("single-shot", "single-shot-wide", "retrieval-loop", "deep-research"):
        assert roles == ["answer"]
    for c in row["calls"]:
        assert c["options"] == al.request_options("qwen3.5:27b", 1, node=c["role"] != "answer")


def test_the_wide_arms_show_every_scratchpad_item(env):
    """A reused 8-source generator would turn the primary comparison into a staleness-and-filter one."""
    _, index, clusters = env
    for arm in ("single-shot-wide", "deep-research", "deep-research+llm"):
        for q in MS:
            fake = FakeOllama()
            row = run.run_episode(arm, q, proxy=run.SearchProxy(index), clusters=clusters, client=_client(fake))
            shown = [index.chunks[i] for i in row["answer"]["shown"]]
            answer_prompt = [p for p in fake.prompts if p.startswith("You answer")][0]
            assert row["scratchpad"]["n"] == len(shown)
            for c in shown:
                assert f"[{c.path}:{c.start_byte}-{c.end_byte}]" in answer_prompt


def test_first_searches_agree_across_arms(env):
    _, index, clusters = env
    for q in MS[:6]:
        firsts = {}
        for arm in ("single-shot", "single-shot-wide", "retrieval-loop", "retrieval-loop+llm"):
            row = run.run_episode(arm, q, proxy=run.SearchProxy(index), clusters=clusters, client=_client(FakeOllama()))
            firsts[arm] = row["searches"][0]["top50"]
        assert len({tuple(v) for v in firsts.values()}) == 1


def test_an_empty_grader_reply_is_unparsed_and_stops(env):
    _, index, clusters = env
    row = run.run_episode("retrieval-loop+llm", MS[1], proxy=run.SearchProxy(index), clusters=clusters,
                          client=_client(FakeOllama(grader="I think so.")))
    assert row["iterations"] == 1 and row["stop"] == "enough" and row["grader"][0]["unparsed"]


def test_an_infrastructure_error_is_a_failure_row_and_resume_reruns_it(env, tmp_path):
    _, index, clusters = env

    def broken(route, body):
        raise ConnectionResetError("reset by peer")

    client = _client(broken)
    client.version_ok = lambda: True
    row = run.run_episode("single-shot", MS[0], proxy=run.SearchProxy(index), clusters=clusters, client=client)
    assert row["failure"] == {"class": "infrastructure", "kind": "connection"} and row["answer"] is None
    path = tmp_path / "t1_h0.jsonl"
    run.append_row(path, {**row, "attempt": 1})
    with open(path, "a") as f:
        f.write('{"partial": ')
    rows = run.read_rows(path, repair=True)
    assert len(rows) == 1 and path.read_text().endswith("\n")
    assert run.needs_run(run.last_attempts(rows)[MS[0].id])
    assert not run.needs_run({"failure": {"class": "model", "kind": "client_timeout"}})


def test_a_loop_refusal_is_a_failure_row(env):
    _, index, clusters = env
    q = GoldQuestion(id="qx", question="zzzz qqqq", category="aggregation", answer="", relevant_paths=[])

    class Empty(run.SearchProxy):
        def entry(self, s):
            return {"hits": [], "route": "semantic", "reason": "t", "sha256": "0"}, "search"

    row = run.run_episode("deep-research", q, proxy=Empty(index), clusters=clusters, client=_client(FakeOllama()))
    assert row["failure"]["kind"] == "loop_refusal" and row["answer"] is None and not row["calls"]


def test_the_gold_row_never_reaches_a_loop(env):
    """Leakage check 2: sentinel answers and paths in the gold row appear in no prompt, query or reply."""
    _, index, clusters = env
    sentinel = "SENTINEL-7f3a9c"
    for q in MS[:5]:
        poisoned = replace(q, answer=f"{sentinel} answer", relevant_paths=[f"{sentinel}/path.yaml"], notes=sentinel)
        for arm in al.ARMS:
            fake = FakeOllama()
            row = run.run_episode(arm, poisoned, proxy=run.SearchProxy(index), clusters=clusters, client=_client(fake))
            assert sentinel not in json.dumps(row) and not any(sentinel in p for p in fake.prompts)


def test_sentinel_gold_and_jury_answers_reach_no_prompt_query_reply_or_cache(tmp_path, monkeypatch):
    """Leakage check 2, as declared: bench/gold/questions.jsonl and jury_v3_answers_qwen3.5-27b_think-off.json are
    replaced by copies whose answers, extractive answers and paths are sentinel strings never present in the corpus.
    The preflight (the one runner path that reads the jury file, its retrieved_paths field only) and a fixture shard of
    every arm then run through the real entry points (hash embedder, overlap reranker and a fake Ollama in place of the
    GPU pieces), and no stored prompt, query, reply, segment or cache entry carries a sentinel."""
    import gzip
    import os

    sentinel = "SENTINEL-c41d0e"
    root = tmp_path / "root"
    (root / "bench" / "gold").mkdir(parents=True)
    (root / "bench" / "results").mkdir(parents=True)
    for rel in ("bench/corpus", "bench/prereg"):
        os.symlink(ROOT / rel, root / rel)
    lines = []
    for line in (ROOT / "bench" / "gold" / "questions.jsonl").read_text().splitlines():
        q = json.loads(line)
        q.update(answer=f"{sentinel} answer {q['id']}", relevant_paths=[f"{sentinel}/{q['id']}.yaml"], notes=sentinel)
        if q.get("relevant_chunk_ids"):
            q["relevant_chunk_ids"] = [f"{sentinel}-chunk"]
        lines.append(json.dumps(q))
    (root / "bench" / "gold" / "questions.jsonl").write_text("\n".join(lines) + "\n")
    jury_rel = "bench/results/jury_v3_answers_qwen3.5-27b_think-off.json"
    jury = json.loads((ROOT / jury_rel).read_text())
    for r in jury["rows"]:
        r.update(answer=f"{sentinel} reply {r['id']}", extractive=f"{sentinel} extractive", gold=sentinel,
                 retrieved_paths=[f"{sentinel}/{r['id']}.yaml"])
    (root / jury_rel).write_text(json.dumps(jury))
    assert [q.question for q in load_gold(root / "bench" / "gold" / "questions.jsonl")] == [q.question for q in GOLD]

    fake = FakeOllama()

    class Client(run.MeteredClient):
        def __init__(self, *a, **kw):
            super().__init__(*a, **{**kw, "post": fake})

    def hash_index(files_root):
        return build_index(files_root, embedder_name="hash", retrieve_k=al.SEARCH_K, rerank_n=al.TOP_N, enable_router=True,
                           enable_rerank=True, reranker="overlap")

    monkeypatch.setattr(run, "project_root", lambda: root)
    monkeypatch.setattr(run, "build_real_index", hash_index)
    monkeypatch.setattr(run, "device_info", lambda requested: {"device_name": "cpu"})
    monkeypatch.setattr(run, "ollama_checks", lambda model, base: {"version": al.OLLAMA_VERSION, "digest": "test"})
    monkeypatch.setattr(run, "ps_entry", lambda model, base: {})
    monkeypatch.setattr(run, "MeteredClient", Client)
    cache = tmp_path / "cache.json.gz"
    rc = run.main(["preflight", "--corpora", "fixture", "--out", str(cache), "--no-freeze-check"])
    blob = json.loads(gzip.decompress(cache.read_bytes()))
    assert rc == 3 and blob["corpora"]["fixture"]["parity"]["equal"] == 0  # the sentinel paths were read, and matched nothing
    work = tmp_path / "work"
    assert run.main(["run", "--stage", "P0", "--model", "qwen3.5:27b", "--corpus", "fixture", "--trials", "1", "--shard", "b0",
                     "--work", str(work), "--search-cache", str(cache), "--no-freeze-check"]) == 0
    stored = [p.read_text() for p in sorted(work.rglob("*.json*"))]  # trajectories (prompts by reference, queries, replies) and the segment
    rows = [json.loads(x) for p in sorted(work.rglob("*.jsonl")) for x in p.read_text().splitlines()]
    assert len(rows) == 17 * len(al.ARMS) and all(r["calls"] and r["searches"] for r in rows)
    assert len(fake.prompts) == sum(len(r["calls"]) for r in rows)  # every prompt the model saw
    assert not any(sentinel in t for t in stored) and sentinel not in json.dumps(blob)
    assert not any(sentinel in p for p in fake.prompts)


def test_arm_rotation_and_blocks():
    assert run.arm_order(al.ARMS, 0, 0) == list(al.ARMS)
    assert run.arm_order(al.ARMS, 1, 2) == list(al.ARMS[3:]) + list(al.ARMS[:3])
    bl = run.blocks(GOLD, "h1")
    assert [b for b, _ in bl] == [4, 5, 6, 7] and sum(len(qs) for _, qs in bl) == 68
    assert sum(len(qs) for _, qs in run.blocks(GOLD, "h0")) == 68
    assert sum(len(qs) for s in ("q0", "q1", "q2", "q3") for _, qs in run.blocks(GOLD, s)) == 136


def test_expander_prompt_is_expand_queries_own():
    from app.agent.deep_research import expand_queries

    seen = []
    expand_queries("  a question  ", 3, llm=lambda p: seen.append(p) or "")
    assert seen == [run.expander_prompt("  a question  ", 3)]


def test_source_tags_in_fake_answers_are_valid(env):
    _, index, clusters = env
    row = run.run_episode("single-shot", MS[2], proxy=run.SearchProxy(index), clusters=clusters, client=_client(FakeOllama()))
    first = index.chunks[row["answer"]["shown"][0]]
    assert source_tag(type("H", (), {"chunk": first})()) in row["answer"]["raw"]


def test_the_freeze_holds_at_head():
    """F1 (and F2 once recorded) are ancestors of HEAD; F1's prereg is a byte prefix of HEAD's (and of F2's, which
    HEAD's equals). CI's eval job checks out full history, so this runs there."""
    freeze = json.loads((ROOT / al.FREEZE_FILE).read_text())
    need = "F2" if freeze.get("F2") else "F1"
    assert al.freeze_problems(ROOT, need, clean=False) == []


def test_pilot_summary_reads_the_rules_off_the_trajectories(env, tmp_path):
    import gzip

    _, index, clusters = env
    for model in ("qwen3.5:27b", "gemma4:26b"):
        for arm in al.ARMS:
            for q in MS[:3]:
                row = run.run_episode(arm, q, proxy=run.SearchProxy(index), clusters=clusters,
                                      client=run.MeteredClient(model, trial=1, think=False, post=FakeOllama(grader="nope")))
                row.update(stage="pilot", model=model, corpus="v0201", trial=1, gpu="cpu", job=f"j-{model[:4]}")
                for c in row["calls"]:
                    c["truncated_prompt"] = True  # what the detector of ef7a587 wrote on every call
                run.append_row(run.shard_file(tmp_path, "pilot", model, "v0201", arm, 1, "all"), row)
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "ollama-j-qwen.log").write_text(f"{LOG_RELEASE}\n{LOG_RELEASE}\n")
    (logs / "ollama-j-gemm.log").write_text(f"{LOG_RELEASE}\n{LOG_CUT_INPUT}\n")
    (tmp_path / "segments").mkdir()
    (tmp_path / "segments" / "pilot-q.json").write_text(json.dumps({"job": "j-qwen", "context_length_env": "32768", "commit": "ef7a587" + "0" * 33}))
    cache = tmp_path / "cache.json.gz"
    cache.write_bytes(gzip.compress(json.dumps({"corpora": {"fixture": {"wide_prompt_chars": {"q1": {"single-shot-wide": 30000}}},
                                                            "v0201": {"wide_prompt_chars": {"q1": {"deep-research": 1000}}}}}).encode()))
    s = al.pilot_summary(tmp_path, ROOT, cache, server_logs=logs)
    q = s["models"]["qwen3.5:27b"]
    assert q["episodes"] == 18 and q["grader"]["unparsed_rate"] == 1.0 and q["grader"]["calls"] == 3
    assert s["format_rule"]["triggered_nodes"] == []  # fewer than 20 grader calls: no trigger
    assert s["context"]["L"] == 30000 and s["context"]["context_length"] in al.CONTEXTS
    assert not s["gemma_think_rule"]["think_false_kept"]  # 3 grader calls < 40 and every reply unparsed
    t = s["truncation"]["by_job"]
    assert t["j-qwen"]["flagged_in_rows"] == t["j-qwen"]["calls"] > 0  # the stored flags are not the count
    assert t["j-qwen"]["runner_commit"] == "ef7a587" and t["j-gemm"]["runner_commit"] is None  # read off the segment
    assert t["j-qwen"]["server_log_truncations"] == 0 and t["j-qwen"]["context_filled_calls"] == 0
    assert t["j-gemm"]["server_log_truncations"] == 1 and t["j-gemm"]["context_filled_calls"] is None  # no segment
    assert s["truncation"]["jobs_with_a_truncation"] is None  # a context is unknown: not computed
    (tmp_path / "segments" / "pilot-g.json").write_text(json.dumps({"job": "j-gemm", "context_length_env": "32768"}))
    assert al.pilot_summary(tmp_path, ROOT, cache, server_logs=logs)["truncation"]["jobs_with_a_truncation"] == ["j-gemm"]


# Captured from Ollama 0.40.16 server logs (the 2026 store): llama-server's release line, printed on EVERY request;
# Ollama's own warning when it cuts an input to the context (llama-server then reports `truncated = 0` for that
# task); and llama-server's release line when generation filled the context.
LOG_RELEASE = "slot      release: id  0 | task 0 | stop processing: n_tokens = 923, truncated = 0"
LOG_CUT_INPUT = ('time=2026-11-25T10:57:24.429-08:00 level=WARN source=llama_server.go:344 msg="truncating input prompt" '
                 "limit=16386 prompt=54353 keep=4 new=16386")
LOG_CONTEXT_FULL = "slot      release: id  0 | task 5320 | stop processing: n_tokens = 16383, truncated = 1"


def test_the_truncation_rule_reads_the_reported_value_not_the_word():
    """A bare "truncat" match flagged every call of the pilot (each request's release line says `truncated = 0`)."""
    assert not al.TRUNCATION_RE.search(LOG_RELEASE)
    assert al.TRUNCATION_RE.search(LOG_CUT_INPUT) and al.TRUNCATION_RE.search(LOG_CONTEXT_FULL)


def _logging_post(log: Path, lines: list[str], prompt_eval_count: int = 900, eval_count: int = 20):
    def post(route, body):
        with open(log, "a") as f:
            f.write("".join(line + "\n" for line in lines))
        return {"response": "An answer", "prompt_eval_count": prompt_eval_count, "eval_count": eval_count, "done_reason": "stop"}
    return post


def test_a_call_is_flagged_only_by_a_real_truncation(tmp_path):
    log = tmp_path / "ollama.log"
    log.write_text(LOG_RELEASE + "\n")  # written before the client starts: never read
    client = run.MeteredClient("qwen3.5:27b", trial=1, think=False, server_log=str(log), context_length=16384,
                               post=_logging_post(log, [LOG_RELEASE]))
    client.call("p", role="answer", template="answer.build_prompt", ref={})
    assert client.records[-1]["truncated_prompt"] is False and client.records[-1]["context_filled"] is False
    client.post = _logging_post(log, [LOG_CUT_INPUT, LOG_RELEASE], prompt_eval_count=16386, eval_count=1)
    client.call("p", role="grader", template="grader.v1", ref={})
    assert client.records[-1]["truncated_prompt"] is True and client.records[-1]["context_filled"] is True
    # the context filled during generation; its release line may reach the log after the reply, so the call's own
    # counts flag it whatever the log shows
    client.post = _logging_post(log, [], prompt_eval_count=1037, eval_count=15346)
    client.call("p", role="answer", template="answer.build_prompt", ref={})
    assert client.records[-1]["truncated_prompt"] is False and client.records[-1]["context_filled"] is True
    with open(log, "a") as f:
        f.write(LOG_CONTEXT_FULL + "\n")
    assert run._count_truncations(str(log)) == 2  # the whole-log count, per job


def test_a_truncated_call_follows_the_preregistered_reading():
    """F1's taxonomy (D10): a prompt the server cut, on any call, or an answer call that ended at its limit or filled
    the context fails the episode as a truncated call; a grader, rewriter or expander call whose generation filled the
    context is parsed as it is and counted as node_capped. The 53cb7ff reading (any flag or filled context on any call)
    is the labelled sensitivity. Shapes from real records: an input Ollama cut (m50 probe 22150790: prompt_eval_count
    16387, eval_count 2, done_reason stop) and a generation that filled a 16384 context (M42 gemma q022: 1037 + 15346)."""
    ctx = 16384
    chunks = [{"id": "c0", "path": "configs/run_340.yaml", "text": "lr: 0.0003", "start": 0, "end": 10}]
    answer = {"role": "answer", "done_reason": "stop", "truncated_prompt": False, "context_filled": False,
              "prompt_eval_count": 900, "eval_count": 20}
    row = {"failure": None, "answer": {"raw": "0.0003 [configs/run_340.yaml:0-10]", "shown": [0], "n": 1}, "calls": [answer]}
    assert al.scored_answer(row, chunks, ctx)["failed"] is None
    filled = {"role": "grader", "prompt_eval_count": 1037, "eval_count": 15346, "done_reason": "length", "capped": True,
              "truncated_prompt": True, "context_filled": True}  # llama-server's `truncated = 1` set the log flag
    cut = {"role": "rewriter", "prompt_eval_count": 16387, "eval_count": 2, "done_reason": "stop", "truncated_prompt": True,
           "context_filled": True}
    flag_only = {"role": "expander", "prompt_eval_count": 300, "eval_count": 30, "done_reason": "stop", "truncated_prompt": True,
                 "context_filled": False}
    assert [al.call_truncation(c, ctx) for c in (answer, filled, cut, flag_only)] == [None, "generation_filled", "input_cut", "log_only"]
    assert al.call_truncation({**filled, "done_reason": "stop"}, ctx) == "generation_filled"  # done_reason is not read
    node_filled = {**row, "calls": [filled, answer]}
    assert al.scored_answer(node_filled, chunks, ctx)["failed"] is None  # parsed as it is: not a failure row
    assert al.scored_answer(node_filled, chunks, ctx, reading="53cb7ff")["failed"] == "truncated_call"
    assert al.node_capped_calls(node_filled, ctx) == (1, 1)
    for node in (cut, flag_only):
        for reading in al.TRUNCATION_READINGS:
            assert al.scored_answer({**row, "calls": [node, answer]}, chunks, ctx, reading)["failed"] == "truncated_call"
    for bad in ({**answer, **{k: v for k, v in filled.items() if k != "role"}}, {**answer, "done_reason": "length"},
                {**answer, **{k: v for k, v in cut.items() if k != "role"}}, {**answer, "truncated_prompt": True}):
        for reading in al.TRUNCATION_READINGS:
            assert al.scored_answer({**row, "calls": [bad]}, chunks, ctx, reading)["failed"] == "truncated_call"
    # with no known context the runner's own context_filled flag reads as a filled generation
    assert al.call_truncation({"role": "grader", "context_filled": True}, None) == "generation_filled"


def test_the_reasoning_on_branch_runs_four_arms_on_the_multi_step_questions(tmp_path):
    assert [q.id for q in run.stage_questions("P0", "fixture", GOLD, reasoning_on=True)] == [q.id for q in MS]
    assert run.stage_arms("P0", reasoning_on=True) == al.BRANCH_ARMS
    assert [len(qs) for _, qs in run.blocks(MS, "b0")] == [17] and [b for b, _ in run.blocks(MS, "b1")] == [1]
    assert run.blocks(MS, "b2") == []  # two blocks of 17: a third block job would have nothing to run
    assert "num_predict" not in al.request_options(al.BRANCH_MODEL, 1, node=True, reasoning_on_branch=True)
    # the sweeper counts a branch task against the branch's own population, so a finished shard reads complete
    task = {"stage": "P0", "model": al.BRANCH_MODEL, "corpus": "fixture", "trials": "1", "shard": "b0", "think": "on"}
    assert run.task_missing(task, tmp_path) == 17 * len(al.BRANCH_ARMS)
    for arm in al.BRANCH_ARMS:
        for q in MS[:17]:
            run.append_row(run.shard_file(tmp_path, "P0", al.BRANCH_MODEL, "fixture", arm, 1, "b0"),
                           {"id": q.id, "trial": 1, "failure": None, "attempt": 1})
    assert run.task_missing(task, tmp_path) == 0
    assert run.task_missing({**task, "think": "model"}, tmp_path) > 0  # think off: six arms on every question


def test_the_reasoning_on_branch_is_refused_outside_its_declaration(tmp_path):
    with pytest.raises(SystemExit, match="reasoning-on branch"):
        run.main(["run", "--stage", "P0", "--model", "qwen3.5:27b", "--corpus", "fixture", "--trials", "1",
                  "--work", str(tmp_path), "--think", "on", "--no-freeze-check"])


def test_the_branch_projection_reads_the_probe_and_the_cost_basis(env, tmp_path):
    _, index, clusters = env

    def probe(think: bool):
        work = tmp_path / f"probe-{think}"
        for arm in al.BRANCH_ARMS:
            for q in MS[:2]:
                client = run.MeteredClient(al.BRANCH_MODEL, trial=1, think=think, reasoning_on_branch=think, post=FakeOllama())
                row = run.run_episode(arm, q, proxy=run.SearchProxy(index), clusters=clusters, client=client)
                row.update(stage="pilot", model=al.BRANCH_MODEL, corpus="v0201", trial=1, gpu="cpu", job="jp")
                run.append_row(run.shard_file(work, "pilot", al.BRANCH_MODEL, "v0201", arm, 1, "all"), row)
        return work

    b = al.branch_projection(probe(True), ROOT, server_logs=tmp_path / "logs")
    per_qt = sum(x["wall_seconds_mean"] for x in b["by_arm"].values())
    assert b["status"] == "computed" and b["questions"] == 34 and b["drops"] is (b["projected_gpu_hours"] > al.REASONING_ON_BUDGET_H)
    assert abs(b["projected_gpu_hours"] - per_qt * 34 * 5 / 3600) < 0.01
    assert b["m42_basis"]["seconds_per_answer_mean"] > 0 and b["truncation"]["by_job"]["jp"]["server_log"] == "missing"
    with pytest.raises(ValueError, match="not all think true"):
        al.branch_projection(probe(False), ROOT)
