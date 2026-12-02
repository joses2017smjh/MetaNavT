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
    pw = tmp_path / "rtx8000" / "pilot"
    seg = {"job": "7", "model": "qwen3.5:27b", "device": {"device_name": "Quadro RTX 8000"},
           "memory_probe": [{"num_ctx": c, "gates": {"full_offload": True, "offloaded": [[65, 65]]}} for c in lc.MEMORY_PROBE_CONTEXTS]}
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
    models = lc.pilot_summary(ROOT, [tmp_path / "rtx8000"], logs)
    s = models["qwen3.5:27b|rtx8000"]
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
    assert f2["lanes"]["qwen3.5:27b|rtx8000"]["eligibility"]["eligible"] is True
    choice = f2["models"]["qwen3.5:27b"]["lane_choice"]
    assert choice["rule_step"] == "a" and choice["lane"] == "rtx8000" and choice["drops"] == []
    seg["memory_probe"][-1]["gates"]["offloaded"] = []  # no offload line at C and none at the job's start: incomplete (D14)
    (pw / "segments" / "pilot-qwen3.5-27b-7.json").write_text(json.dumps(seg))
    f2 = lc.f2_values(lc.pilot_summary(ROOT, [tmp_path / "rtx8000"], logs))
    assert f2["lanes"]["qwen3.5:27b|rtx8000"]["eligibility"]["eligible"] == "incomplete"
    assert f2["models"]["qwen3.5:27b"]["lane_choice"] == {"status": "incomplete: an eligibility input is missing on rtx8000"}
    seg["server_gates_at_start"] = {"offloaded": [[65, 65]]}  # D14: the job's initial load at C counts
    (pw / "segments" / "pilot-qwen3.5-27b-7.json").write_text(json.dumps(seg))
    f2 = lc.f2_values(lc.pilot_summary(ROOT, [tmp_path / "rtx8000"], logs))
    assert f2["lanes"]["qwen3.5:27b|rtx8000"]["eligibility"]["full_offload_at_C"] is True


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


def _beir(tmp: Path) -> Path:
    import json

    words = ("tidal", "coral", "plankton", "salinity", "estuary", "kelp", "reef", "current", "sediment", "algae")
    for source in ("scifact", "fiqa"):
        d = tmp / "beir" / source
        d.mkdir(parents=True)
        rows = [{"_id": str(1000 + i), "title": f"{words[i % 10].title()} study {i}",
                 "text": " ".join(words[(i + j) % 10] for j in range(40 + i % 30)) + "."} for i in range(90)]
        (d / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp / "beir"


def _root(tmp: Path) -> Path:
    """A repository stand-in: links to the fixture, the gold and M47's committed tables; M53's files are written here."""
    r = tmp / "root"
    (r / "bench" / "results").mkdir(parents=True)
    (r / "bench" / "prereg").mkdir()
    for rel in ("bench/corpus", "bench/gold"):
        (r / rel).symlink_to(ROOT / rel)
    for rel in (lc.M47_CHUNKS, al.SEARCH_CACHE):
        (r / rel).symlink_to(ROOT / rel)
    return r


def test_layouts_preflight_and_a_fixture_run_end_to_end(tmp_path, monkeypatch):
    """F2 to P0 on a CPU: the layouts file at small budgets over a synthetic BEIR corpus, its prompt lengths recomputed
    without text, the preflight's padded corpora (hash index in place of bge), and the fixture run over a few cells
    with the fake (no model; the fixture is used only as the corpus, no outcome is computed)."""
    import json

    from app.eval.agent_loops_run import entry_from_result
    from app.eval.index_loader import build_index

    beir, root = _beir(tmp_path), _root(tmp_path)
    q = lc.longest_question(lc.fixture_gold(ROOT)).question
    base = len(lc.prompt_for(q, BLOCK))
    budgets = {"8k": base + 1500, "32k": base + 4000, "64k": base + 7000, "128k": base + 10000}
    blob = lc.layouts_blob(root, beir, budgets)
    lengths = {c.chunk_id: (f"[{c.path}:{c.start_byte}-{c.end_byte}]", len(c.text.strip())) for c in BLOCK}
    for cell, v in blob["cells"].items():
        assert lc.prompt_length(q, v["units"], lengths) == v["prompt_chars_longest_question"] <= budgets[v["L"]], cell
        assert v["block_span"][1] - v["block_span"][0] == len(BLOCK)
    assert blob["cells"]["pad-128k-mid-seedB"]["k"] > 0 and blob["cells"]["pad-128k-mid-fiqa"]["source"] == "fiqa"
    seedb = {m["docid"] for m in blob["cells"]["pad-128k-mid-seedB"]["units"] if "docid" in m}
    primary = {m["docid"] for m in blob["cells"]["pad-128k-start"]["units"] if "docid" in m}
    assert not seedb & primary
    (root / lc.LAYOUTS_FILE).write_text(json.dumps(blob))

    def hash_index(files_root):
        return build_index(files_root, embedder_name="hash", retrieve_k=50, rerank_n=8, enable_router=True, enable_rerank=True, reranker="overlap")

    fixture_hash = hash_index(ROOT / "bench" / "corpus" / "files")
    monkeypatch.setattr(run, "build_real_index", hash_index)
    monkeypatch.setattr(run, "load_cache", lambda path, corpus: ({g.question: entry_from_result(fixture_hash.retrieve(g.question, k=50))
                                                                 for g in lc.fixture_gold(ROOT)}, "stand-in"))
    monkeypatch.setattr(lr, "project_root", lambda: root)
    assert lr.main(["preflight", "--beir-data-dir", str(beir), "--out-dir", str(tmp_path / "padded"), "--out", str(root / lc.SEARCH_CACHE),
                    "--no-freeze-check"]) == 0
    cache = json.loads(al.read_gz(root / lc.SEARCH_CACHE))
    assert set(cache["corpora"]) == {f"pad-{L}" for L in lc.LENGTHS} and cache["parity"]["equal"] == 136
    assert all(all(v["checks"].values()) for v in cache["corpora"].values())

    monkeypatch.undo()
    monkeypatch.setattr(lr, "project_root", lambda: root)
    fake = Fake()
    orig = lr.make_client
    monkeypatch.setattr(lr, "make_client", lambda model, **kw: orig(model, **{**kw, "post": fake}))
    work = tmp_path / "work"
    rc = lr.main(["run", "--model", "qwen3.5:27b", "--cells", "rag,full-cold,pad-8k-mid,rag-8k", "--work", str(work), "--beir-data-dir", str(beir),
                  "--no-freeze-check", "--no-ollama-check"])
    assert rc == 0
    table = json.loads((work / "fixture" / "chunks.json").read_text())["chunks"]
    for cell, n_re in (("rag", 0), ("full-cold", 0), ("pad-8k-mid", 3), ("rag-8k", 0)):
        rows = lr.read_rows(lr.cell_file(work / "fixture", "qwen3.5:27b", "fixture", cell))
        ans = [r for r in rows if r["kind"] == "answer"]
        assert len([r for r in ans if not r["reissue"]]) == 136 and len([r for r in ans if r["reissue"]]) == n_re, cell
        assert all(al.scored_answer(r, table, lc.CONTEXT)["failed"] in (None, "uncited_answer") for r in ans if r["calls"]), cell
        if cell == "full-cold":
            assert [r["kind"] for r in rows] == ["flush", "answer"] * 136
    gold = {g.id: g for g in lc.fixture_gold(ROOT)}
    drawn = [r["id"] for r in lr.read_rows(lr.cell_file(work / "fixture", "qwen3.5:27b", "fixture", "pad-8k-mid")) if r.get("reissue")]
    assert drawn == lc.reissue_draw("pad-8k-mid", list(gold.values()))


def test_the_pilot_file_rederives_from_its_sidecars(tmp_path):
    import json

    test_the_pilot_summary_reads_rows_into_f2_values(tmp_path)  # writes pilot rows, segments and a log under tmp_path
    root = tmp_path / "root"
    (root / "bench" / "results").mkdir(parents=True)
    assert lc.pack_pilot(root, [tmp_path / "rtx8000"], tmp_path / "logs")["rows"] > 0
    models = lc.pilot_summary(ROOT, [tmp_path / "rtx8000"], tmp_path / "logs")
    (root / lc.PILOT_FILE).write_text(json.dumps({"models": models, "f2": lc.f2_values(models)}, default=str))
    assert lc.pilot_check(root) == []
    blob = json.loads((root / lc.PILOT_FILE).read_text())
    blob["f2"]["budgets"]["8k"]["budget"] += 1
    (root / lc.PILOT_FILE).write_text(json.dumps(blob))
    assert lc.pilot_check(root) == ["f2 differs from a recomputation"]


def test_task_status_counts_missing_answers_and_holds_back_triggered_tasks(tmp_path, capsys):
    gold = lc.fixture_gold(ROOT)
    st = lr.task_state("qwen3.5:27b", "T1", tmp_path, gold)
    assert st == {"missing": 136 * len(lr.TASKS[("Q", "T1")]), "triggers": []}
    st = lr.task_state("qwen3.5:27b", "T4", tmp_path, gold)
    assert st["missing"] == (136 + 3) * 2
    p = lr.cell_file(tmp_path / "fixture", "qwen3.5:27b", "fixture", "pad-128k-start")
    lr.append(p, {"kind": "answer", "id": "q001", "slot": 0, "reissue": False, "failure": None, "trigger": {"kind": "input_cut"}})
    (tmp_path / "tasks.tsv").write_text("qwen3.5:27b T1\nqwen3.5:27b T4\n")
    assert lr.main(["status", "--tasks", str(tmp_path / "tasks.tsv"), "--work", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == "0"
    assert set(lr.TASKS) == {("Q", f"T{i}") for i in range(1, 6)} | {("G", f"T{i}") for i in range(1, 4)} | {("X", "T1"), ("X", "T2")}
    assert sorted(c for k, v in lr.TASKS.items() if k[0] == "Q" for c in v) == sorted(lc.CELLS)
    assert sorted(c for k, v in lr.TASKS.items() if k[0] == "X" for c in v) == sorted(lc.X_CELLS)


def _lane(lane, eligible, total, budget_key="Q"):
    return {"lane": lane, "eligibility": {"eligible": eligible}, "projected_total_hours": total,
            "within_budget": total <= lc.BUDGET_GPU_HOURS[budget_key], "_hours": {c: total / len(lc.CELLS) for c in lc.CELLS}}


def test_the_lane_order_of_the_brief():
    assert lc.choose_lane("Q", {"rtx8000": _lane("rtx8000", True, 12)})["rule_step"] == "a"  # Q: 12 of 20
    assert lc.choose_lane("G", {"rtx8000": _lane("rtx8000", True, 12, "G")}) == {"status": "incomplete: the lane rule needs the a40 pilot"}
    g = lc.choose_lane("G", {"rtx8000": _lane("rtx8000", True, 12, "G"), "a40": _lane("a40", True, 9, "G")})
    assert g["rule_step"] == "b" and g["lane"] == "a40" and g["drops"] == []
    g = lc.choose_lane("G", {"rtx8000": _lane("rtx8000", True, 12, "G"), "a40": _lane("a40", True, 15, "G")})
    assert g["rule_step"] == "c" and g["lane"] == "rtx8000" and g["drops"]
    g = lc.choose_lane("G", {"rtx8000": _lane("rtx8000", False, 12, "G"), "a40": _lane("a40", False, 9, "G")})
    assert g == {"status": "incomplete: the lane rule needs the dgxh pilot"}
    g = lc.choose_lane("G", {"rtx8000": _lane("rtx8000", False, 12, "G"), "a40": _lane("a40", False, 9, "G"), "dgxh": _lane("dgxh", True, 8, "G")})
    assert g["rule_step"] == "d" and g["lane"] == "dgxh"
    assert lc.choose_lane("Q", {"rtx8000": _lane("rtx8000", "incomplete", 5)})["status"].startswith("incomplete")
    x = {"h200": {**_lane("h200", True, 6, "X"), "_hours": {c: 6 / len(lc.X_CELLS) for c in lc.X_CELLS}}}
    assert lc.choose_lane("X", x)["rule_step"] == "X: h200"


def test_a_timeout_whose_rerun_never_wrote_a_row_is_rerun_on_resume_at_the_longer_timeout(tmp_path, monkeypatch):
    """A job killed during the 3,600 s re-run leaves the first attempt's model_timeout as the last row: it is not done
    (task_state counts it missing, so the sweeper resubmits it), and the resumed job re-runs it as attempt 2 at
    RETRY_TIMEOUT_S; a timeout there is the second one, a configuration defect."""
    timeouts = []
    orig = lr.make_client
    monkeypatch.setattr(lr, "make_client", lambda model, **kw: timeouts.append(kw.get("timeout", lc.TIMEOUT_S)) or orig(model, **kw))
    plan = _plan(BLOCK, ("q001",))
    path = lr.cell_file(tmp_path / "fixture", "qwen3.5:27b", "fixture", "full")
    r = lr.CellRunner("qwen3.5:27b", "fixture", tmp_path / "fixture", INDEX, post=Fake([TimeoutError("timed out")]), segment={"job": "1"}, digest="d")
    r.do_flush(path, "full")
    r.client.post = Fake([TimeoutError("timed out")])
    try:
        r.client.call(lc.prompt_for(plan[0][1], BLOCK), role="answer", template=run.ANSWER_TEMPLATE, ref={})
    except run.CallError as e:
        lr.append(path, {"kind": "answer", "model": "qwen3.5:27b", "cell": "full", "id": "q001", "slot": 0, "reissue": False, "attempt": 1,
                         "failure": {"class": "model_timeout", "kind": e.kind}, "calls": [r.client.records[-1]], "answer": {"raw": "", "shown": []}})
    rows = lr.read_rows(path)
    assert lr.done_ids(rows) == set() and lr.timeouts_before(rows) == {("q001", 0): 1}
    gold = lc.fixture_gold(ROOT)
    assert lr.task_state("qwen3.5:27b", "T1", tmp_path, gold)["missing"] == 136 * len(lr.TASKS[("Q", "T1")])
    timeouts.clear()
    lr.CellRunner("qwen3.5:27b", "fixture", tmp_path / "fixture", INDEX, post=Fake(), segment={"job": "2"}, digest="d").run_cell("full", plan)
    ans = [x for x in lr.read_rows(path) if x["kind"] == "answer"]
    assert [(x["attempt"], (x["failure"] or {}).get("class")) for x in ans] == [(1, "model_timeout"), (2, None)]
    assert lc.RETRY_TIMEOUT_S in timeouts
    # the same resume, but the re-run times out too: the second timeout stops the job with its trigger
    path.write_text("".join(line + "\n" for line in path.read_text().splitlines()[:3]))
    with pytest.raises(lr.CellStop) as e:
        lr.CellRunner("qwen3.5:27b", "fixture", tmp_path / "fixture", INDEX, post=Fake([TimeoutError("again")]), segment={"job": "3"},
                      digest="d").run_cell("full", plan)
    assert e.value.code == lr.EXIT_TIMEOUT
    rows = lr.read_rows(path)
    assert rows[-1]["kind"] == "trigger" and rows[-1]["trigger"] == {"kind": "second_client_timeout", "attempts": 2}


def test_rag_l_is_served_from_rag_when_it_resumes_in_a_later_job(tmp_path):
    plan = _plan(BLOCK, ("q001", "q002"))
    _runner(tmp_path, Fake()).run_cell("rag", plan)
    fake = Fake()
    _runner(tmp_path, fake).run_cell("rag-8k", plan)  # a new runner: a later job
    rows = [x for x in lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "rag-8k")) if x["kind"] == "answer"]
    assert [x["served_from_call"] for x in rows] == [{"cell": "rag", "id": i, "slot": s, "attempt": 1} for s, i in enumerate(("q001", "q002"))]
    assert not [b for b in fake.bodies if b.get("prompt") != lc.FLUSH_PROMPT]
    _runner(tmp_path, Fake()).run_cell("full-cold", plan, flush_each=True)  # full-cold is never served and never serves
    r = _runner(tmp_path, Fake())
    r.seed_completed()
    assert all(v["ref"]["cell"] != "full-cold" for v in r.completed.values())


def test_a_failed_flush_is_retried_before_the_answer_is_sent(tmp_path):
    class FlakyFlush(Fake):
        def __init__(self):
            super().__init__()
            self.failures = 2

        def __call__(self, route, body):
            if body.get("prompt") == lc.FLUSH_PROMPT and self.failures:
                self.failures -= 1
                raise ConnectionError("refused")
            return super().__call__(route, body)

    fake = FlakyFlush()
    _runner(tmp_path, fake).run_cell("full-cold", _plan(BLOCK, ("q001",)), flush_each=True)
    rows = lr.read_rows(lr.cell_file(tmp_path, "qwen3.5:27b", "fixture", "full-cold"))
    assert [(x["kind"], bool(x.get("failure"))) for x in rows] == [("flush", True), ("flush", True), ("flush", False), ("answer", False)]
    assert rows[-1]["after_flush"] is True and rows[-1]["cold"] is True
    always = FlakyFlush()
    always.failures = 99
    with pytest.raises(run.JobStop):
        _runner(tmp_path / "b", always).run_cell("full-cold", _plan(BLOCK, ("q001",)), flush_each=True)
    assert not [b for b in always.bodies if b.get("prompt") != lc.FLUSH_PROMPT]


def test_a_fixture_job_writes_its_segment_at_start_so_a_killed_job_keeps_it(tmp_path, monkeypatch):
    import json

    monkeypatch.setattr(lr, "project_root", lambda: ROOT)
    monkeypatch.setattr(lr, "fixture_units", lambda r, d, lay: {"block": BLOCK, "cells": {}, "gold": lc.fixture_gold(ROOT),
                                                               "table": lr.chunk_table(BLOCK, [], keep_text=False)})
    class Killed(Fake):  # the job is killed (a signal) during its first answer call
        def __call__(self, route, body):
            if body.get("prompt") != lc.FLUSH_PROMPT:
                raise KeyboardInterrupt
            return super().__call__(route, body)

    fake = Killed()
    orig = lr.make_client
    monkeypatch.setattr(lr, "make_client", lambda model, **kw: orig(model, **{**kw, "post": fake}))
    with pytest.raises(KeyboardInterrupt):
        lr.main(["run", "--model", "qwen3.5:27b", "--cells", "full", "--work", str(tmp_path), "--beir-data-dir", str(tmp_path),
                 "--no-freeze-check", "--no-ollama-check"])
    [seg] = [json.loads(p.read_text()) for p in (tmp_path / "fixture" / "segments").glob("*.json")]
    assert seg["ended"] is None and seg["server_gates_at_end"] is None and seg["cells"] == ["full"] and "server_gates_at_start" in seg


# ---- X after F2 (D20): checked against the fixed budgets, never re-sizing them ---------------------------------------
def _x_entry(hours_each=0.5, cold128=300.0, offloaded=((49, 49),)):
    """A pilot summary entry whose projection gives each of X's cells `hours_each` GPU-hours."""
    padded = hours_each * 3600 / 139  # 4 cold + 135 warm, no flush time
    per_q = hours_each * 3600 / 136
    seg = {"gpu": "NVIDIA H200", "stopped": None, "cell_stops": None,
           "memory_probe": [{"num_ctx": lc.CONTEXT, "gates": {"offloaded": [list(p) for p in offloaded]}}]}
    by_length = {L: {"calls": 12, "cold_total_s_mean": padded, "warm_total_s_mean": padded, "reuse_works": True,
                     "cold_prefill_s": {"max": cold128 if L == "128k" else 10.0}} for L in lc.LENGTHS}
    return {"model": lc.MODELS["X"], "lane": "h200", "segments": [seg], "by_length": by_length,
            "pilot_a_seconds": {"rag_mean": per_q, "full_cold_mean": per_q, "full_warm_mean": per_q, "flush_mean": 0.0}}


def _t(value=0.25, at=None):
    return {L: {"tokens_per_char_max": (at or {}).get(L, value), "calls": 12} for L in lc.LENGTHS}


BUDGETS = {"8k": 24_147, "32k": 127_975, "64k": 267_761, "128k": 550_629}


def test_x_fits_and_runs_every_planned_cell():
    xc = lc.x_check(_x_entry(), _t(), BUDGETS)
    assert xc["status"] == "run" and xc["cells"] == list(lc.X_CELLS) and xc["not_run"] == {} and xc["not_fit"] == []
    assert xc["eligibility"]["eligible"] is True and xc["budgets"] == BUDGETS
    assert xc["fit"]["128k"]["tokens"] == math.ceil(550_629 * 0.25) + 1024


def test_x_at_a_length_that_does_not_fit_reads_not_run_there_and_never_resizes():
    t128 = (lc.CONTEXT - 1024) / 550_629  # ceil(B x t) + 1,024 == C: not < C
    xc = lc.x_check(_x_entry(), _t(at={"128k": t128}), BUDGETS)
    assert xc["not_fit"] == ["128k"] and xc["budgets"]["128k"] == 550_629
    assert xc["not_run"] == {f"pad-128k-{p}": lc.NOT_FIT for p in lc.POSITIONS}
    assert xc["status"] == "run" and not any(c.startswith("pad-128k") for c in xc["cells"])


def test_x_eligibility_reads_the_offload_and_the_cold_128k_prefill():
    slow = lc.x_check(_x_entry(cold128=901.0), _t(), BUDGETS)
    assert slow["eligibility"]["eligible"] is False and slow["cells"] == []
    assert set(slow["not_run"]) == set(lc.X_CELLS) and set(slow["not_run"].values()) == {"not run: X is not eligible on its h200 lane"}
    partial = lc.x_check(_x_entry(offloaded=((48, 49),)), _t(), BUDGETS)
    assert partial["eligibility"]["eligible"] is False
    missing = lc.x_check(_x_entry(offloaded=()), _t(), BUDGETS)
    assert missing["eligibility"]["eligible"] == "incomplete" and missing["status"] == "not run: X's h200 pilot is incomplete"
    none = lc.x_check(None, _t(), BUDGETS)
    assert none["status"] == "not run: X's h200 pilot is incomplete" and set(none["not_run"]) == set(lc.X_CELLS)


def test_x_drop_ladder_and_its_terminal_rule():
    eight = [f"pad-8k-{p}" for p in lc.POSITIONS]
    sixty_four = [f"pad-64k-{p}" for p in lc.POSITIONS]
    ladder = lc.x_check(_x_entry(hours_each=0.99), _t(), BUDGETS)  # 14 x 0.99 > 8; without 64k and 8k: 8 x 0.99
    assert ladder["drops"] == sixty_four + eight and ladder["terminal_rule"] is None and len(ladder["cells"]) == 8
    assert set(ladder["not_run"]) == set(sixty_four + eight) and set(ladder["not_run"].values()) == {lc.X_BUDGET_DROP}
    keep = lc.x_check(_x_entry(hours_each=1.2), _t(), BUDGETS)  # 8 x 1.2 > 8: keep rag, full and the 128k cells (6.0)
    assert keep["terminal_rule"] == "X kept rag, full and the 128k cells"
    assert keep["cells"] == ["rag", "full"] + [f"pad-128k-{p}" for p in lc.POSITIONS] and keep["projected_hours"] == 6.0
    gone = lc.x_check(_x_entry(hours_each=2.0), _t(), BUDGETS)  # 5 x 2.0 > 8
    assert gone["cells"] == [] and gone["status"] == lc.X_BUDGET_DROP and set(gone["not_run"]) == set(lc.X_CELLS)


def test_x_ratios_are_exact_and_the_x_pilot_rederives_from_its_sidecars(tmp_path):
    import json

    test_the_pilot_summary_reads_rows_into_f2_values(tmp_path)  # pilot rows under tmp_path/rtx8000 (qwen3.5:27b)
    s = lc.pilot_summary(ROOT, [tmp_path / "rtx8000"], tmp_path / "logs")["qwen3.5:27b|rtx8000"]
    exact = lc.x_ratios_exact(tmp_path / "rtx8000" / "pilot", "qwen3.5:27b")
    for L in lc.LENGTHS:
        assert round(exact[L]["tokens_per_char_max"], 6) == s["by_length"][L]["tokens_per_char_max"] and exact[L]["calls"] == 12
    root = tmp_path / "root"
    (root / "bench" / "results").mkdir(parents=True)
    (root / "bench" / "prereg").mkdir(parents=True)
    small = dict.fromkeys(lc.LENGTHS, 10_000)  # every length fits at the fake's tokens per character
    (root / lc.PILOT_FILE).write_text(json.dumps({"f2": {"budgets": {L: {"budget": b} for L, b in small.items()}}}))
    x_dir = tmp_path / "h200"
    (x_dir / "pilot").parent.mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copytree(tmp_path / "rtx8000" / "pilot", x_dir / "pilot")
    for p in (x_dir / "pilot").rglob("*.jsonl"):  # the same rows, relabelled as X's
        p.write_text("".join(json.dumps({**json.loads(x), "model": lc.MODELS["X"]}) + "\n" for x in p.read_text().splitlines() if x.strip()))
    d = x_dir / "pilot" / "calls" / lc.DEV_CORPUS
    (d / "qwen3.5-27b").rename(d / "qwen3.5-122b")
    seg = x_dir / "pilot" / "segments" / "pilot-qwen3.5-27b-7.json"
    seg.write_text(json.dumps({**json.loads(seg.read_text()), "model": lc.MODELS["X"], "device": {"device_name": "NVIDIA H200"}}))
    assert lc.pack_pilot(root, [x_dir], tmp_path / "logs", calls=lc.X_PILOT_CALLS, inputs=lc.X_PILOT_INPUTS)["rows"] > 0
    assert not (root / lc.PILOT_CALLS).exists()  # F2's sidecars are untouched
    blob = lc.write_x_pilot(root, [x_dir], root / lc.X_PILOT_FILE, tmp_path / "logs")
    xc = blob["x_check"]
    assert xc["model"] == lc.MODELS["X"] and xc["budgets"] == small and xc["eligibility"]["eligible"] is True and xc["status"] == "run"
    assert lc.x_pilot_check(root) == []
    assert lc.x_decisions(root) == []
    blob["x_check"]["not_run"] = {"pad-8k-start": lc.NOT_FIT, "pad-8k-mid": lc.NOT_FIT, "rag": "not run: x"}
    (root / lc.X_PILOT_FILE).write_text(json.dumps(blob))
    assert lc.x_pilot_check(root) == ["x_check differs from a recomputation"]
    assert lc.x_decisions(root) == [
        {"kind": "not_run", "model": lc.MODELS["X"], "cells": ["rag"], "reason": "not run: x", "source": lc.X_PILOT_FILE},
        {"kind": "not_run", "model": lc.MODELS["X"], "cells": ["pad-8k-start", "pad-8k-mid"], "reason": lc.NOT_FIT, "source": lc.X_PILOT_FILE}]
