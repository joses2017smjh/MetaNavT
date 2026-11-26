"""M53's runner on a CPU with a fake Ollama: the flush, the rows, cold and warm read from the server's cached count,
the cache key, the timeout and input-cut rules, the cell as the resume unit, and M47's scored_answer on a padded row
(no model; the fake's replies are canned, so nothing here is an outcome)."""

from __future__ import annotations

import math
import re
from pathlib import Path

import pytest

from app.eval import agent_loops as al
from app.eval import agent_loops_run as run
from app.eval import long_context as lc
from app.eval import long_context_run as lr

ROOT = Path(__file__).resolve().parents[2]
BLOCK = lc.m47_fixture_chunks(ROOT)


def _dist(n: int):
    return [lc.one_chunk(lc.distractor_path("scifact", str(i)), f"# Doc {i}\n\n" + "words about oceans. " * 12 + "\n") for i in range(n)]


DIST = _dist(6)
TABLE = lr.chunk_table(BLOCK, DIST, keep_text=False)
INDEX = {r["id"]: i for i, r in enumerate(TABLE)}


class Fake:
    """/api/generate: the flush answers OK; an answer cites the prompt's first source. cached: the count it reports for
    each answer call in turn (default: 0 after a flush, else most of the prompt); plan: exceptions or overrides."""

    def __init__(self, plan=None):
        self.bodies, self.plan, self.after_flush = [], list(plan or []), True

    def __call__(self, route, body):
        self.bodies.append(body)
        if body.get("keep_alive") == 0:
            return {}
        prompt = body["prompt"]
        if prompt == lc.FLUSH_PROMPT:
            self.after_flush = True
            return {"response": "OK", "prompt_eval_count": 12, "eval_count": 1, "done_reason": "stop", "prompt_eval_cached_count": 0,
                    "prompt_eval_duration": 10**7, "eval_duration": 10**7, "total_duration": 3 * 10**7, "load_duration": 0}
        step = self.plan.pop(0) if self.plan else None
        if isinstance(step, Exception):
            raise step
        n = len(prompt) // 3
        cached = 2 if self.after_flush else n - 400
        self.after_flush = False
        tag = re.findall(r"^Source 1 (\[[^\]]+\])", prompt, re.M)[0]
        out = {"response": f"An answer {tag}", "prompt_eval_count": n, "eval_count": 9, "done_reason": "stop", "prompt_eval_cached_count": cached,
               "prompt_eval_duration": 10**9, "eval_duration": 10**8, "total_duration": 2 * 10**9, "load_duration": 10**5}
        if isinstance(step, dict):
            out.update(step)
        return out


def _runner(tmp_path, fake, **kw):
    return lr.CellRunner("qwen3.5:27b", "fixture", tmp_path, INDEX, post=fake, segment={"job": "1"}, digest="d" * 64, **kw)


def _plan(units, ids=("q001", "q002", "q003")):
    gold = {q.id: q for q in lc.fixture_gold(ROOT)}
    return [(i, gold[i].question, units) for i in ids]


def test_the_flush_is_a_raw_post_with_its_declared_options():
    fake = Fake()
    rec = lr.flush(lr.make_client("qwen3.5:27b", post=fake))
    body = fake.bodies[0]
    assert body["prompt"] == lc.FLUSH_PROMPT and body["options"] == lc.FLUSH_OPTIONS and body["think"] is False
    assert rec["role"] == "flush" and rec["prompt_sha256"] == lc.FLUSH_SHA256 and rec["reply"] == "OK"


def test_a_cell_runs_flush_questions_then_cold_reissues(tmp_path):
    fake = Fake()
    units = lc.arrange(BLOCK, DIST, "mid", 3)
    plan = _plan(units)
    _runner(tmp_path, fake).run_cell("pad-8k-mid", plan, reissues=plan[-1:])
    rows = lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "pad-8k-mid"))
    assert [r["kind"] for r in rows] == ["flush", "answer", "answer", "answer", "flush", "answer"]
    ans = [r for r in rows if r["kind"] == "answer"]
    assert [r["cold"] for r in ans] == [True, False, False, True]
    assert [r["reissue"] for r in ans] == [False, False, False, True]
    for r in ans:
        assert r["calls"][0]["options"] == {"temperature": 0, "seed": 0, "num_predict": 1024}
        assert r["answer"]["shown"] == [INDEX[c.chunk_id] for c in units] and r["n"] == len(units)
    assert all(b["options"].get("num_predict") != al.NODE_NUM_PREDICT for b in fake.bodies)


def test_an_identical_prompt_is_served_from_the_earlier_call(tmp_path):
    fake = Fake()
    r = _runner(tmp_path, fake)
    plan = _plan(BLOCK, ("q001",))
    r.run_cell("rag", plan)
    r.run_cell("rag-8k", plan)
    rows = lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "rag-8k"))
    served = [x for x in rows if x["kind"] == "answer"][0]
    assert served["served_from_call"] == {"cell": "rag", "id": "q001", "slot": 0, "attempt": 1} and served["calls"] == []


def test_full_cold_flushes_before_every_question_and_is_never_served(tmp_path):
    fake = Fake()
    r = _runner(tmp_path, fake)
    plan = _plan(BLOCK)
    r.run_cell("full", plan)
    r.run_cell("full-cold", plan, flush_each=True)
    rows = lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "full-cold"))
    assert [x["kind"] for x in rows] == ["flush", "answer"] * 3
    assert all(x["cold"] and x["calls"] for x in rows if x["kind"] == "answer")


def test_a_client_timeout_is_rerun_once_and_a_second_stops_the_job(tmp_path):
    fake = Fake([TimeoutError("timed out")])
    _runner(tmp_path, fake).run_cell("full", _plan(BLOCK, ("q001",)))
    rows = [x for x in lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "full")) if x["kind"] == "answer"]
    assert [(x["attempt"], (x["failure"] or {}).get("class")) for x in rows] == [(1, "model_timeout"), (2, None)]
    fake2 = Fake([TimeoutError("a"), TimeoutError("b")])
    with pytest.raises(lr.CellStop) as e:
        _runner(tmp_path / "b", fake2).run_cell("full", _plan(BLOCK, ("q001",)))
    assert e.value.code == lr.EXIT_TIMEOUT
    rows = lr.read_rows(lr.cell_file(tmp_path / "b", "qwen3.5:27b", "fixture", "full"))
    assert rows[-1]["kind"] == "trigger" and rows[-1]["trigger"]["kind"] == "second_client_timeout"


def test_an_input_cut_stops_the_job_with_its_trigger(tmp_path):
    fake = Fake([{"prompt_eval_count": lc.CONTEXT}])
    with pytest.raises(lr.CellStop) as e:
        _runner(tmp_path, fake).run_cell("pad-128k-end", _plan(BLOCK, ("q001",)))
    assert e.value.code == lr.EXIT_INPUT_CUT
    row = [x for x in lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "pad-128k-end")) if x["kind"] == "answer"][-1]
    assert row["trigger"]["kind"] == "input_cut"


def test_a_resumed_cell_starts_with_a_flush_at_its_first_missing_question(tmp_path):
    fake = Fake()
    plan = _plan(BLOCK)
    _runner(tmp_path, fake).run_cell("full", plan)
    path = lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "full")
    lines = path.read_text().splitlines(keepends=True)
    path.write_text("".join(lines[:-1]) + lines[-1][:20])  # a job killed while writing the last answer
    _runner(tmp_path, Fake()).run_cell("full", plan)
    rows = lr.read_rows(path)
    assert [x["kind"] for x in rows] == ["flush", "answer", "answer", "flush", "answer"]
    assert [x["id"] for x in rows if x["kind"] == "answer"] == ["q001", "q002", "q003"] and rows[-1]["cold"] is True


def test_scored_answer_reads_a_padded_row_with_empty_distractor_text(tmp_path):
    units = lc.arrange(BLOCK, DIST, "start")
    _runner(tmp_path, Fake()).run_cell("pad-8k-start", _plan(units, ("q001",)))
    row = [x for x in lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "pad-8k-start")) if x["kind"] == "answer"][0]
    assert all(TABLE[i]["text"] == "" for i in row["answer"]["shown"][len(BLOCK):])
    s = al.scored_answer(row, TABLE, lc.CONTEXT)
    assert s["failed"] is None and len(s["citations"]) == 1


def test_server_gates_read_the_cache_ram_and_offload_lines():
    log = ("x prompt cache is enabled, size limit: 8192 MiB\nload_tensors: offloaded 65/65 layers to GPU\n"
           "load_tensors: offloaded 5/6 layers to GPU\ncreated context checkpoint 1 of 32\n")
    g = lr.server_gates(log)
    assert g["cache_ram_enabled"] and g["offloaded"] == [(65, 65), (5, 6)] and not g["full_offload"] and g["checkpoint_lines"] == 1
    assert lr.server_gates("offloaded 31/31 layers to GPU")["full_offload"]


def test_the_cache_key_covers_the_request():
    k = lr.cache_key("d", {"a": 1}, False, lc.CONTEXT, "p")
    assert k != lr.cache_key("d", {"a": 1}, False, lc.CONTEXT - 1, "p") and k != lr.cache_key("e", {"a": 1}, False, lc.CONTEXT, "p")


def test_the_cap_rides_on_answer_calls_only_and_m47s_client_is_unchanged():
    fake = Fake()
    client = lr.make_client("qwen3.5:27b", post=fake)
    client.call(lc.prompt_for("q", BLOCK[:2]), role="answer", template="t", ref={})
    assert fake.bodies[-1]["options"] == {"temperature": 0, "seed": 0, "num_predict": 1024} == client.records[-1]["options"]
    lr.flush(client)
    assert fake.bodies[-1]["options"] == lc.FLUSH_OPTIONS
    m47 = run.MeteredClient("qwen3.5:27b", trial=0, think=False, post=fake)
    m47.call(lc.prompt_for("q", BLOCK[:2]), role="answer", template="t", ref={})
    assert fake.bodies[-1]["options"] == al.TRIAL0_OPTIONS == m47.records[-1]["options"]


def test_the_pilot_summary_reads_rows_into_f2_values(tmp_path):
    """Pilot A and B rows from the fake on dev corpus 201's questions (the units are stand-ins: the summary reads counts
    and flags, never texts), then the summary and F2's mechanical values."""
    import json

    from app.eval.agent_loops_run import corpus_gold

    gold = corpus_gold(lc.DEV_CORPUS, ROOT)
    qs = gold[:4]
    pw = tmp_path / "pilot"
    seg = {"job": "7", "model": "qwen3.5:27b", "device": {"device_name": "Quadro RTX 8000"},
           "memory_probe": [{"num_ctx": c, "gates": {"full_offload": True}} for c in lc.MEMORY_PROBE_CONTEXTS]}
    r = lr.CellRunner("qwen3.5:27b", lc.DEV_CORPUS, pw, INDEX, post=Fake(), segment=seg, digest="d" * 64)
    r.run_cell("rag", [(q.id, q.question, BLOCK[:8]) for q in qs])
    full = [(q.id, q.question, BLOCK) for q in qs]
    r.run_cell("full", full, reissues=full[:3])
    for i, cell in enumerate(lc.PADDED_CELLS[:12]):  # a distinct layout per cell, as in the pilot
        units = lc.arrange(BLOCK, DIST[: 2 + i // 3], cell.split("-")[2], 1)
        plan = [(q.id, q.question, units) for q in gold[:3]]
        r.run_cell(cell, plan, reissues=plan[-1:])
    (pw / "chunks.json").write_text(json.dumps({"corpus": lc.DEV_CORPUS, "chunks": TABLE}))
    (pw / "segments").mkdir()
    (pw / "segments" / "pilot-qwen3.5-27b-7.json").write_text(json.dumps(seg))
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "ollama-7.log").write_text("llama_context: n_ubatch = 1024\nload_tensors: offloaded 65/65 layers to GPU\n")
    models = lc.pilot_summary(ROOT, tmp_path, logs)
    s = models["qwen3.5:27b"]
    assert s["n_ubatch"] == 1024 and s["cold_gate"]["passes"]
    assert s["format"]["rag"]["n"] == 4 and s["format"]["empty_or_uncited_rate_all"] == 0
    for L in lc.LENGTHS:
        b = s["by_length"][L]
        assert b["calls"] == 12 and b["reuse_works"] and b["determinism_n"] == 3 and b["determinism_identical"] == 3
    f2 = lc.f2_values(models)
    assert f2["status"] == "computed" and set(f2["budgets"]) == set(lc.LENGTHS)
    for L, v in f2["budgets"].items():
        assert v["budget"] == lc.budget(L, v["r"]) or v["resizes"] > 0
        assert v["fit"]["qwen3.5:27b"]["tokens"] < lc.CONTEXT
    d = f2["models"]["qwen3.5:27b"]
    assert d["eligibility"]["eligible"] and d["decision_on_pilot_lane"]["lane"] == "rtx8000"


def test_the_fit_check_resizes_until_every_model_fits():
    r = {L: 4.0 for L in lc.LENGTHS}
    t = {"a": {L: 0.25 for L in lc.LENGTHS}, "b": {L: 0.40 for L in lc.LENGTHS}}
    fit = lc.fit_budgets(r, t)
    b = fit["128k"]
    want = b["initial"]
    while math.ceil(want * 0.40) + 1024 >= lc.CONTEXT:
        want = lc.resized(want)
    assert b["budget"] == want and b["resizes"] == 3
    assert all(v["fit"]["b"]["tokens"] < lc.CONTEXT for v in fit.values())
    assert fit["8k"]["resizes"] == 0


def test_the_drop_ladder_and_the_terminal_rule():
    q = lc.lane_decision("Q", "rtx8000", True, {c: 1.2 for c in lc.CELLS})
    assert q["drops"] == ["pad-128k-mid-fiqa", "pad-128k-mid-seedB", "pad-64k-start", "pad-64k-mid", "pad-64k-end"]
    assert q["terminal_rule"] is None and q["projected_hours"] == 19.2
    g = lc.lane_decision("G", "rtx8000", True, {c: 1.0 for c in lc.CELLS})
    assert g["terminal_rule"] == "G kept rag, full, full-cold and the 128k cells" and len(g["cells"]) == 6
    g2 = lc.lane_decision("G", "rtx8000", True, {c: 2.0 for c in lc.CELLS})
    assert g2["cells"] == [] and g2["terminal_rule"] == "not run: budget (F2 projection)"
    q2 = lc.lane_decision("Q", "rtx8000", True, {c: 2.0 for c in lc.CELLS})
    assert q2["terminal_rule"].startswith("over budget by 6.0 GPU-hours")
