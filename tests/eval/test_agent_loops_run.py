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
                row.update(stage="pilot", model=model, corpus="v0201", trial=1, gpu="cpu")
                run.append_row(run.shard_file(tmp_path, "pilot", model, "v0201", arm, 1, "all"), row)
    cache = tmp_path / "cache.json.gz"
    cache.write_bytes(gzip.compress(json.dumps({"corpora": {"fixture": {"wide_prompt_chars": {"q1": {"single-shot-wide": 30000}}},
                                                            "v0201": {"wide_prompt_chars": {"q1": {"deep-research": 1000}}}}}).encode()))
    s = al.pilot_summary(tmp_path, ROOT, cache)
    q = s["models"]["qwen3.5:27b"]
    assert q["episodes"] == 18 and q["grader"]["unparsed_rate"] == 1.0 and q["grader"]["calls"] == 3
    assert s["format_rule"]["triggered_nodes"] == []  # fewer than 20 grader calls: no trigger
    assert s["context"]["L"] == 30000 and s["context"]["context_length"] in al.CONTEXTS
    assert not s["gemma_think_rule"]["think_false_kept"]  # 3 grader calls < 40 and every reply unparsed
