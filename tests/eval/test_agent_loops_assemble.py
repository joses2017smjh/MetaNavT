"""M47's CPU side end to end on fake trajectories: the sidecars, the export to the judge (dedup, never rewritten), the
labels under each rule, the declared verdicts and the generated reading sentences, in a temporary repository root
(hash embedder, a fake Ollama, a fake judge file; no model)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from app.eval import agent_loops as al
from app.eval import agent_loops_run as run
from app.eval.gold import load_gold
from app.eval.index_loader import build_index
from app.graph.staleness import cluster_versions

ROOT = Path(__file__).resolve().parents[2]
GOLD = load_gold(ROOT / "bench" / "gold" / "questions.jsonl")


class Fake:
    """Cites the first shown source; on multi-step questions of even trials it answers the gold verbatim."""

    def __init__(self, gold_by_question):
        self.gold = gold_by_question

    def __call__(self, route, body):
        p = body["prompt"]
        if p.startswith("You decide whether"):
            reply = '{"relevant": [1, 2], "enough": true}'
        elif p.startswith("You search a research"):
            reply = "another query"
        elif p.startswith("Write "):
            reply = "first alternative\nsecond alternative"
        else:
            tag = re.findall(r"^Source 1 (\[[^\]]+\])", p, re.M)[0]
            q = p.rsplit("Question: ", 1)[1].rsplit("\nAnswer:", 1)[0]
            gold = self.gold.get(q)
            reply = f"{gold} {tag}" if gold and body["options"]["seed"] % 2 == 0 else f"Something else {tag}"
        return {"response": reply, "prompt_eval_count": len(p) // 4, "eval_count": 9, "done_reason": "stop"}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    root = tmp_path_factory.mktemp("root")
    (root / "bench" / "results").mkdir(parents=True)
    for rel in ("bench/corpus", "bench/gold", "bench/prereg"):
        os.symlink(ROOT / rel, root / rel)
    for rel in (al.DESIGN_FILE, "bench/results/jury_v2.json", al.M42_ANSWERS, al.JURY_V3_JUDGE):
        os.symlink(ROOT / rel, root / rel)
    index = build_index(ROOT / "bench" / "corpus" / "files", embedder_name="hash")
    clusters = cluster_versions(index.chunks)
    proxy = run.SearchProxy(index)
    fake = Fake({q.question: q.answer for q in GOLD if q.category in al.MULTI_STEP})
    work = root / "work"
    for trial in al.TRIALS:
        client = run.MeteredClient("qwen3.5:27b", trial=trial, think=False, post=fake)
        for arm in al.ARMS:
            for q in GOLD:
                row = run.run_episode(arm, q, proxy=proxy, clusters=clusters, client=client)
                row.update(stage="P0", model="qwen3.5:27b", corpus="fixture", trial=trial, shard="all", attempt=1)
                run.append_row(run.shard_file(work, "P0", "qwen3.5:27b", "fixture", arm, trial, "all"), row)
    al.pack(work, None, root, ["P0"])
    return root


def test_pack_is_byte_identical_on_a_rerun(world):
    before = (world / al.TRAJECTORIES).read_bytes(), (world / al.CHUNKS).read_bytes()
    al.pack(world / "work", None, world, ["P0"])
    assert ((world / al.TRAJECTORIES).read_bytes(), (world / al.CHUNKS).read_bytes()) == before


def test_packing_one_stage_keeps_the_others_and_refuses_to_drop_rows(world, tmp_path):
    """Packing P1 after a committed P0 pack keeps P0's rows (as the segments of other stages are kept), so the export's
    order guard still sees P0; re-packing a stage from a work directory that lacks its rows is refused."""
    import shutil

    root = tmp_path / "root"
    (root / "bench" / "results").mkdir(parents=True)
    for rel in ("bench/corpus", "bench/gold", "bench/prereg"):
        os.symlink(ROOT / rel, root / rel)
    for rel in (al.TRAJECTORIES, al.CHUNKS):
        shutil.copy(world / rel, root / rel)
    before = (root / al.TRAJECTORIES).read_bytes(), (root / al.CHUNKS).read_bytes()
    empty = tmp_path / "empty-work"
    (empty / "trajectories" / "P1").mkdir(parents=True)
    assert al.pack(empty, None, root, ["P1"])["rows"] == len(al.load_sidecars(world)[0])
    assert ((root / al.TRAJECTORIES).read_bytes(), (root / al.CHUNKS).read_bytes()) == before
    with pytest.raises(SystemExit, match="would drop"):
        al.pack(empty, None, root, ["P0"])
    assert (root / al.TRAJECTORIES).read_bytes() == before[0]


def test_every_stored_prompt_rebuilds_from_the_chunk_table(world):
    rows, chunks = al.load_sidecars(world)
    for r in rows:
        for c in r["calls"]:
            assert al.llm_nodes.sha256_text(al.prompt_of(c, chunks[r["corpus"]])) == c["prompt_sha256"]


def test_export_dedupes_never_rewrites_and_matches_judge_stored(world):
    from app.eval.judge_stored import load_answers

    first = al.export(world, ["P0:qwen3.5:27b"])
    assert {f"sanity_{n}.jsonl" for n in al.SANITY_SETS} <= set(first["written"])
    again = al.export(world, ["P0:qwen3.5:27b"])
    assert again["written"] == [] and set(again["unchanged"]) == set(first["written"])
    d = world / al.ANSWERS_DIR
    path = d / "P0_qwen3.5-27b_single-shot_t0_ms.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(SystemExit):
        al.export(world, ["P0:qwen3.5:27b"])
    path.write_text(path.read_text()[:-1])
    gold = {q.id: q for q in GOLD}
    ids_seen: dict[tuple, str] = {}
    for p in al.judge_answer_files(world):
        loaded = load_answers(p, world, gold)  # judge_stored reads every exported file without objection
        assert all(not r.get("failed") for r in loaded["rows"])  # exported rows are cited: judge_stored's uncited decision agrees
        for line in p.read_text().splitlines():
            r = json.loads(line)
            key = (r["id"], al.strip_citations(r["answer"]))
            assert key not in ids_seen or p.name.startswith("sanity_"), (p.name, ids_seen.get(key))
            if not p.name.startswith("sanity_"):
                ids_seen[key] = p.name
    order = [p.name for p in al.judge_answer_files(world)]
    assert order[:4] == [f"sanity_{n}.jsonl" for n in al.SANITY_SETS]
    assert order.index("P0_qwen3.5-27b_single-shot_t0_ms.jsonl") < order.index("P0_qwen3.5-27b_single-shot_t0_other.jsonl")


def _fake_judge(world, label_of) -> Path:
    sets = []
    for p in al.judge_answer_files(world):
        rows = [json.loads(x) for x in p.read_text().splitlines()]
        sets.append({"file": f"{al.ANSWERS_DIR}/{p.name}", "rows": [{"id": r["id"], "correctness": {"label": label_of(p.name, r)}} for r in rows]})
    out = world / "bench" / "results" / "agent_loops_judge_fake.json"
    out.write_text(json.dumps({"judge": {"model": "gpt-oss:120b"}, "status": "complete",
                               "gate": {"kappa": 1.0, "interval": None, "n": 160, "complete": True, "passes": True}, "answer_sets": sets}))
    return out


def _sanity_label(name, r):
    gold = {q.id: q for q in GOLD}[r["id"]]
    if name.startswith("sanity_"):
        return "correct" if r["answer"] == gold.answer else "wrong"
    return "correct" if al.strip_citations(r["answer"]) == gold.answer else "wrong"


def test_compute_labels_verdicts_and_reading(world):
    al.export(world, ["P0:qwen3.5:27b"])
    judge = _fake_judge(world, _sanity_label)
    out = al.compute(world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "not in this test", "P2": "not in this test"},
                                      "not_run_models": {"gemma4:26b": "not in this test"}})
    assert out["judge"]["gate2"]["passes"] and out["bar_population"] == al.BAR_POPULATION
    v = {x["id"]: x for x in out["verdicts"]}
    assert len(v) == al.N_DECLARED == 42
    assert v["V0"]["status"] == "computed" and v["V0"]["n"] == 34
    # even trials answer the gold verbatim on every multi-step question in every arm: a tie, all deltas zero
    assert v["V0"]["delta"] == 0.0 and v["V0"]["word"] == "covers zero" and v["V0"]["per_question_deltas"]["zero"] == 34
    assert v["V0"]["sign_flip_p"] == 1.0
    assert v["V0"]["truncation_sensitivity"] == {"reading": "53cb7ff", "episodes_differ": 0}  # no node call filled a context
    assert set(out["truncation"]["episodes_differ_by_arm"].values()) == {0}
    for arm in al.ARMS:  # trials 2 and 4 of the five sampled ones are correct everywhere
        assert out["per_arm"][f"{arm}@qwen3.5:27b"]["multi_step"]["success_pass1"]["mean"] == 0.4
    assert v["S2"]["status"] == "not run" and v["R0"]["status"] == "not run" and v["X0"]["status"] == "not run"
    assert v["N.1"]["status"] == "computed" and v["N.1"]["neutralised_share"] is not None
    assert v["S6.1"]["status"] == "computed" and v["S6.1"]["a"] == 0.0  # pass^5: no question succeeds in all five
    sentences = {r["config"]: r["sentence"] for r in out["reading"]}
    assert "not worth its tokens" in sentences["deep-research+llm@qwen3.5:27b"] or "no difference detected" in sentences["deep-research+llm@qwen3.5:27b"]
    again = al.compute(world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"}, "not_run_models": {"gemma4:26b": "x"}})
    assert json.dumps(again["verdicts"], sort_keys=True) == json.dumps(
        al.compute(world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"}, "not_run_models": {"gemma4:26b": "x"}})["verdicts"], sort_keys=True)


def test_a_missing_cell_is_never_imputed(world):
    judge = _fake_judge(world, _sanity_label)
    out = al.compute(world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5, 6]}, "not_run": {}, "not_run_models": {}})
    v0 = next(x for x in out["verdicts"] if x["id"] == "V0")
    assert v0["status"] == "incomplete" and v0["reason"] == "incomplete: not computed" and v0["n_missing"] == 34  # trial 6 of each question, in both arms


def test_a_failed_gate_falls_back_to_exact_match_on_single_values(world):
    judge = _fake_judge(world, lambda name, r: "correct")  # labels every truncated and donor gold correct: gate 2 fails
    out = al.compute(world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"}, "not_run_models": {"gemma4:26b": "x"}})
    assert not out["judge"]["gate2"]["passes"]
    assert (out["bar_population"], out["bar_label_rule"]) == (al.FALLBACK_POPULATION, al.FALLBACK_LABEL_RULE)
    v = {x["id"]: x for x in out["verdicts"]}
    assert v["V0"]["population"] == al.FALLBACK_POPULATION and v["V0"]["n"] == 19
    assert v["E.1"]["status"] == "not computed"


@pytest.mark.parametrize("ac,ap,cp,expect", [
    ((0.01, 0.2), None, None, "the loop's searching adds correctness"),
    ((-0.2, -0.01), None, None, "the loop's searching costs correctness"),
    ((-0.05, 0.05), (0.02, 0.3), (0.01, 0.3), "the gain over single-shot is a context gain"),
    ((-0.05, 0.2), (0.02, 0.3), (0.01, 0.3), "beats single-shot"),
    ((-0.05, 0.2), (-0.3, -0.01), None, "costs correctness against single-shot"),
    ((-0.05, 0.2), (-0.05, 0.08), None, "not worth its tokens"),
    ((-0.05, 0.2), (-0.05, 0.2), None, "no difference detected"),
])
def test_reading_rules_first_match_wins(ac, ap, cp, expect):
    def v(vid, cfg, ref, lohi, pop=al.BAR_POPULATION, rule="bar", role="exploratory"):
        return {"id": vid, "stage": "P0", "config": cfg, "reference": ref, "population": pop, "statistic": "pass^1", "label_rule": rule,
                "status": "computed", "role": role, "lo": lohi[0], "hi": lohi[1], "delta": sum(lohi) / 2, "word": "covers zero", "n": 34}
    m = "qwen3.5:27b"
    vs = {"V0": v("V0", f"deep-research+llm@{m}", f"single-shot-wide@{m}", ac, role="primary"),
          "S5": v("S5", f"deep-research+llm@{m}", f"single-shot@{m}", (-0.01, 0.01), pop=al.SF_POPULATION, rule="em_bounded")}
    if ap:
        vs["S1"] = v("S1", f"deep-research+llm@{m}", f"single-shot@{m}", ap)
    if cp:
        vs["S3"] = v("S3", f"single-shot-wide@{m}", f"single-shot@{m}", cp)
    s = al.reading_sentences(vs, {m: {"deep-research+llm": {"tokens_ratio_to_control": 2.0, "tokens_ratio_to_parent": 3.0}}})
    assert len(s) == 1 and expect in s[0]["sentence"] and "no harm to simple lookups beyond -0.05 at 95%" in s[0]["sentence"]
    assert "V0: the declared primary" in s[0]["sentence"]


def test_banned_words_appear_only_under_their_rules():
    import inspect

    src = inspect.getsource(al.reading_sentences)
    assert src.count("not worth its tokens") == 1 and src.count("context gain") == 1 and src.count("no harm to simple lookups") == 1


def test_replication_reading():
    w = lambda word: {"status": "computed", "word": word}  # noqa: E731
    assert al.replication_reading(w("above zero"), w("above zero")).startswith("replicated: a win")
    assert al.replication_reading(w("covers zero"), w("covers zero")).startswith("consistent")
    assert al.replication_reading(w("above zero"), w("covers zero")) == "not replicated: fixture above zero, variants covers zero"
    assert al.replication_reading(w("above zero"), w("below zero")).startswith("contradicted")
    assert al.replication_reading(w("above zero"), {"status": "not run"}) is None


def test_the_readme_block_and_the_chart_render_from_the_results_alone(world, tmp_path):
    from app.eval.figures import write_agent_loops_figure
    from app.eval.report import agent_loops_table

    judge = _fake_judge(world, _sanity_label)
    out = al.compute(world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"}, "not_run_models": {"gemma4:26b": "x"}})
    blob = {**out, "n_declared": al.N_DECLARED, "exploratory_label": al.EXPLORATORY_LABEL.format(n=al.N_DECLARED),
            "freeze": {"F1": "a" * 40, "F2": "b" * 40}, "does_not_show": al.does_not_show(ROOT), "git_sha": "abc1234"}
    text = agent_loops_table(blob)
    assert "**V0, declared primary**" in text and "exploratory: one of 42 declared comparisons" in text
    assert "deep-research (as built)" in text and "| single-shot |" in text
    assert text.count("not worth its tokens") <= sum(1 for r in out["reading"] if "not worth its tokens" in r["sentence"])
    assert agent_loops_table(None).startswith("_bench/results/agent_loops.json is missing")
    (tmp_path / "bench" / "results").mkdir(parents=True)
    (tmp_path / "bench" / "results" / "agent_loops.json").write_text(json.dumps(blob))
    paths = write_agent_loops_figure(tmp_path, tmp_path)
    svg = paths[0].read_text()
    assert svg.startswith("<svg") and svg.count("<circle") >= 6 and "DR+" in svg
    assert write_agent_loops_figure(tmp_path / "nothing", tmp_path) == []


def test_the_m42_comparison_splits_on_the_pre_and_post_staleness_top8(world):
    judge = _fake_judge(world, _sanity_label)
    out = al.compute(world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"}, "not_run_models": {"gemma4:26b": "x"}})
    m = out["m42_comparison"]
    g = m["groups"]
    assert g["top8_coincide"].get("n", 0) + g["top8_differ"].get("n", 0) == 136
    assert g["top8_coincide"].get("byte_identical_answers", 0) == 0  # the fake replies are not M42's


@pytest.fixture(scope="module")
def branch_world(tmp_path_factory):
    """gemma4:26b under the reasoning-on branch alone: the four branch arms on the 34 multi-step questions, trials 1
    to 5, every call `think` true without num_predict."""
    root = tmp_path_factory.mktemp("branch")
    (root / "bench" / "results").mkdir(parents=True)
    for rel in ("bench/corpus", "bench/gold", "bench/prereg"):
        os.symlink(ROOT / rel, root / rel)
    for rel in (al.DESIGN_FILE, "bench/results/jury_v2.json", al.M42_ANSWERS, al.JURY_V3_JUDGE):
        os.symlink(ROOT / rel, root / rel)
    index = build_index(ROOT / "bench" / "corpus" / "files", embedder_name="hash")
    clusters = cluster_versions(index.chunks)
    proxy = run.SearchProxy(index)
    fake = Fake({q.question: q.answer for q in GOLD if q.category in al.MULTI_STEP})
    work = root / "work"
    for trial in al.SAMPLED_TRIALS:
        client = run.MeteredClient(al.BRANCH_MODEL, trial=trial, think=True, reasoning_on_branch=True, post=fake)
        for arm in run.stage_arms("P0", reasoning_on=True):
            for b, qs in run.blocks(run.stage_questions("P0", "fixture", GOLD, reasoning_on=True), "all"):
                for q in qs:
                    row = run.run_episode(arm, q, proxy=proxy, clusters=clusters, client=client)
                    row.update(stage="P0", model=al.BRANCH_MODEL, corpus="fixture", trial=trial, shard=f"b{b}", attempt=1)
                    run.append_row(run.shard_file(work, "P0", al.BRANCH_MODEL, "fixture", arm, trial, f"b{b}"), row)
    al.pack(work, None, root, ["P0"])
    return root


def test_the_reasoning_on_branch_is_labelled_and_its_undeclared_rows_not_run(branch_world):
    rows, _ = al.load_sidecars(branch_world)
    assert al.reasoning_on_models(rows) == {al.BRANCH_MODEL}
    assert all(c["think"] is True and "num_predict" not in c["options"] for r in rows for c in r["calls"])
    exported = [n for n in al.export(branch_world, ["P0:gemma4:26b"])["written"] if not n.startswith("sanity_")]
    assert exported and all(n.startswith("P0_gemma4-26b-think_") and n.endswith("_ms.jsonl") for n in exported)
    assert {p.name for p in al.judge_answer_files(branch_world)} >= set(exported)
    judge = _fake_judge(branch_world, _sanity_label)
    out = al.compute(branch_world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"},
                                             "not_run_models": {"qwen3.5:27b": "not in this test"}})
    v = {x["id"]: x for x in out["verdicts"]}
    assert len(v) == al.N_DECLARED and v["V0"]["status"] == "not run"
    for vid in ("S1.3", "S1.4", "S2", "S3.2", "S6.3", "S6.4", "E.4", "E.5", "N.3"):  # gemma's rows from the arms that ran
        assert v[vid]["status"] == "computed" and v[vid]["n"] == 34, vid
        assert v[vid]["config"].endswith("@gemma4:26b-think") and v[vid]["reference"].endswith("@gemma4:26b-think"), vid
        assert v[vid]["label"].endswith("; reasoning on"), vid
    for vid in ("S4.3", "S4.4", "S5.5", "S5.6", "S5.7", "S5.8"):
        assert v[vid]["status"] == "not run" and v[vid]["reason"] == al.BRANCH_NOT_RUN_REASON, vid
    assert set(out["per_arm"]) == {f"{a}@gemma4:26b-think" for a in al.BRANCH_ARMS}
    block = out["per_arm"]["single-shot@gemma4:26b-think"]
    assert block["simple_factual"]["status"] == "not run" and block["multi_step"]["success_pass1"]["mean"] == 0.4
    sentence = {r["config"]: r["sentence"] for r in out["reading"]}["deep-research+llm@gemma4:26b-think"]
    assert "harm to simple lookups not measured" in sentence and "no harm" not in sentence


def test_the_sanity_sets_export_before_any_episode_exists(tmp_path):
    for rel in ("bench/corpus", "bench/gold", "bench/prereg"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        os.symlink(ROOT / rel, tmp_path / rel)
    out = al.export(tmp_path, [])
    assert sorted(out["written"]) == sorted(f"sanity_{n}.jsonl" for n in al.SANITY_SETS)
    assert [p.name for p in al.judge_answer_files(tmp_path)] == [f"sanity_{n}.jsonl" for n in al.SANITY_SETS]
    assert sorted(al.export(tmp_path, [])["unchanged"]) == sorted(out["written"])  # never rewritten
    with pytest.raises(FileNotFoundError):  # a group needs the sidecars
        al.export(tmp_path, ["P0:qwen3.5:27b"])


def test_the_readme_block_and_the_chart_carry_the_branch_label(branch_world, tmp_path):
    from app.eval.figures import write_agent_loops_figure
    from app.eval.report import agent_loops_table

    al.export(branch_world, ["P0:gemma4:26b"])
    judge = _fake_judge(branch_world, _sanity_label)
    out = al.compute(branch_world, [judge], {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"},
                                             "not_run_models": {"qwen3.5:27b": "x"}})
    blob = {**out, "n_declared": al.N_DECLARED, "exploratory_label": al.EXPLORATORY_LABEL.format(n=al.N_DECLARED),
            "freeze": {"F1": "a" * 40, "F2": "b" * 40}, "does_not_show": al.does_not_show(ROOT), "git_sha": "abc1234"}
    text = agent_loops_table(blob)
    assert "**gemma4:26b-think** (reasoning on" in text and "| deep-research+llm |" in text
    assert "| retrieval-loop (as built) |" not in text  # the branch does not run the as-built loops
    assert "(S2)" in text and "not run" in text  # gemma's S2 is computed; its no-harm cell reads not run
    (tmp_path / "bench" / "results").mkdir(parents=True)
    (tmp_path / "bench" / "results" / "agent_loops.json").write_text(json.dumps(blob))
    svg = write_agent_loops_figure(tmp_path, tmp_path)[0].read_text()
    assert "gemma4:26b-think" in svg and svg.count("<circle") >= len(al.BRANCH_ARMS) + 1


def test_export_keeps_the_declared_order_and_exports_only_complete_groups(world, branch_world, tmp_path_factory):
    """A later set dedupes against every earlier one and an exported file is never rewritten, so a group may be
    exported only with every earlier group that has episodes, and only once each of them is complete."""
    def root_with(rows):
        root = tmp_path_factory.mktemp("order")
        (root / "bench" / "results").mkdir(parents=True)
        for rel in ("bench/corpus", "bench/gold", "bench/prereg"):
            os.symlink(ROOT / rel, root / rel)
        al.write_gz(root / al.TRAJECTORIES, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())
        os.symlink(world / al.CHUNKS, root / al.CHUNKS)
        return root

    qwen, _ = al.load_sidecars(world)
    gemma, _ = al.load_sidecars(branch_world)
    both = root_with(qwen + gemma)
    with pytest.raises(SystemExit, match="declared order: include P0:qwen3.5:27b"):
        al.export(both, ["P0:gemma4:26b"])
    written = al.export(both, ["P0:qwen3.5:27b", "P0:gemma4:26b"])["written"]
    assert any(n.startswith("P0_qwen3.5-27b_") for n in written)  # (the fake's gemma answers all dedupe against qwen's)
    assert al.export(both, ["P0:qwen3.5:27b", "P0:gemma4:26b"])["written"] == []  # in order and complete: unchanged
    holed = root_with(qwen + gemma[1:])  # one gemma cell missing
    with pytest.raises(SystemExit, match="P0:gemma4:26b is incomplete \\(1 cells missing"):
        al.export(holed, ["P0:qwen3.5:27b", "P0:gemma4:26b"])
    al.export(holed, ["P0:qwen3.5:27b"])  # the earlier group alone is complete


def test_a_node_call_that_filled_the_context_is_scored_by_the_bar_and_reported_under_both_readings(branch_world, tmp_path_factory):
    """D10: under the bar's (F1) reading a grader call whose generation filled the context is node_capped and its
    episode is scored; the 53cb7ff reading fails it. The episode is exported (the bar's reading judges the most
    episodes), counted per arm, and every verdict over that arm carries the recomputation under the stricter reading."""
    rows, _ = al.load_sidecars(branch_world)
    root = tmp_path_factory.mktemp("filled")
    (root / "bench" / "results").mkdir(parents=True)
    for rel in ("bench/corpus", "bench/gold", "bench/prereg"):
        os.symlink(ROOT / rel, root / rel)
    for rel in (al.DESIGN_FILE, "bench/results/jury_v2.json", al.M42_ANSWERS, al.JURY_V3_JUDGE):
        os.symlink(ROOT / rel, root / rel)
    os.symlink(branch_world / al.CHUNKS, root / al.CHUNKS)
    target = next(r for r in rows if r["arm"] == "retrieval-loop+llm" and r["trial"] == 2 and any(c["role"] == "grader" for c in r["calls"]))
    g = next(c for c in target["calls"] if c["role"] == "grader")
    g.update(prompt_eval_count=1037, eval_count=15346, truncated_prompt=True, context_filled=True)  # a filled 16384 context
    al.write_gz(root / al.TRAJECTORIES, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())
    al.export(root, ["P0:gemma4:26b"])
    judge = _fake_judge(root, _sanity_label)
    log = {"trials": {"P0": [1, 2, 3, 4, 5]}, "not_run": {"P1": "x", "P2": "x"}, "not_run_models": {"qwen3.5:27b": "x"},
           "context_length": 16384}
    out = al.compute(root, [judge], log)
    assert out["truncation"]["episodes_differ_by_arm"]["P0|gemma4:26b-think|retrieval-loop+llm"] == 1
    assert sum(out["truncation"]["episodes_differ_by_arm"].values()) == 1
    block = out["per_arm"]["retrieval-loop+llm@gemma4:26b-think"]["loop"]
    assert block["truncated_calls"] == 0 and block["node_context_filled"] == 1 and block["truncation_readings_differ"] == 1
    v = {x["id"]: x for x in out["verdicts"]}
    s1 = v["S1.3"]  # retrieval-loop+llm vs single-shot, gemma
    assert s1["config"] == "retrieval-loop+llm@gemma4:26b-think" and s1["truncation_sensitivity"]["episodes_differ"] == 1
    assert s1["truncation_sensitivity"]["status"] == "computed"
    # trial 2 answers the gold verbatim: the bar scores the episode correct, the 53cb7ff reading fails it
    assert s1["truncation_sensitivity"]["a"] < s1["a"]
    assert v["S2"]["truncation_sensitivity"] == {"reading": "53cb7ff", "episodes_differ": 0}
