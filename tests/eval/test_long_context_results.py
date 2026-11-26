"""M53's results on a CPU: the label rule, the bar's decision table for the reading sentences, the 49 verdicts from
synthetic labels (no model; the labels are constructed, not outcomes), and the judge's export from fake rows."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.eval import long_context as lc
from app.eval import long_context_results as res

ROOT = Path(__file__).resolve().parents[2]
GOLD = lc.fixture_gold(ROOT)
Q = lc.MODELS["Q"]


def _v(word, p, delta, lo, hi, nlo=None, role="primary"):
    v = {"word": word, "sign_flip_p": p, "delta": delta, "lo": lo, "hi": hi, "role": role, "label": "x",
         "established": lc.established(word, p, delta)}
    if nlo is not None:
        v["newcombe"] = {"lo": nlo}
    return v


EXTRA = {"over_inclusion": {"full@q": 1, "rag@q": 0}}


@pytest.mark.parametrize("col", ["V0", "V1"])
def test_an_established_difference_has_no_margin_reading(col):
    up = res.reading_sentences(_v("above zero", 0.01, 0.06, 0.02, 0.1, 0.01), col, EXTRA)
    down = res.reading_sentences(_v("below zero", 0.01, -0.06, -0.1, -0.02, -0.11), col, EXTRA)
    assert len(up) == len(down) == 1
    assert up[0].startswith("full context answers more questions than RAG" if col == "V0" else "padding raised success")
    assert down[0].startswith("full context answers fewer questions than RAG" if col == "V0" else "context rot detected")
    assert "can replace" not in " ".join(down)


def test_a_directional_word_without_the_sign_flip_test_is_not_established():
    s = res.reading_sentences(_v("below zero", 0.125, -0.0294, -0.0588, -0.0074, -0.06), "V0", EXTRA)
    assert s[0].startswith("the interval excludes zero but the exact sign-flip test does not (p = 0.125): not established")
    assert s[1] == "replacement not shown: a loss up to 0.0600 is not excluded"
    assert s[2].startswith("over-inclusion counts")


def test_the_v0_margin_needs_both_intervals():
    ok = res.reading_sentences(_v("covers zero", 1.0, 0.0, -0.03, 0.03, -0.04), "V0", EXTRA)
    assert ok[0].startswith("no difference established") and ok[1] == "full context can replace RAG here (no worse than −0.05 at 95%)"
    no = res.reading_sentences(_v("covers zero", 1.0, 0.0, -0.03, 0.03, -0.07), "V0", EXTRA)
    assert no[1] == "replacement not shown: a loss up to 0.0700 is not excluded"


def test_the_v1_margin_rests_on_the_bootstrap_and_says_so():
    s = res.reading_sentences(_v("covers zero", 0.5, -0.01, -0.04, 0.02), "V1", EXTRA)
    assert s[0].startswith("no decay established") and s[1].startswith("no decay beyond 0.05 at 128k (bootstrap bound)")
    assert "bootstrap alone" in s[1]
    s = res.reading_sentences(_v("covers zero", 0.5, -0.02, -0.08, 0.02), "V1", EXTRA)
    assert s[1].startswith("a decay up to 0.0800 is not excluded")


def test_a_non_primary_reading_carries_its_label():
    s = res.reading_sentences(_v("covers zero", 1.0, 0.0, -0.03, 0.03, -0.04, role="exploratory"), "V0", EXTRA)
    assert all(x.startswith("x: ") for x in s)


def _labels(flip=(), cells=("rag", "full", "pad-128k-start", "pad-128k-mid", "pad-128k-end"), model=Q):
    out = {}
    for c in cells:
        for q in GOLD:
            out[(model, c, q.id)] = {"success": 1.0, "content_only": 1.0 if q.category == lc.SIMPLE else None}
    for qid in flip:
        out[(model, "full", qid)] = {"success": 0.0, "content_only": 0.0}
    return out


def test_verdicts_from_constructed_labels():
    v = {x["id"]: x for x in res.compute_verdicts(_labels(), GOLD, {}, 6481)}
    assert v["V0"]["status"] == "computed" and v["V0"]["delta"] == 0 and v["V0"]["word"] == "covers zero" and v["V0"]["sign_flip_p"] == 1.0
    assert v["V0"]["reading_sentences"][0].startswith("no difference established")
    assert "the fixture is about 6,481 prompt tokens" in v["V0"]["reading_sentences"][-1]
    assert v["V1"]["status"] == "computed" and v["V1"]["units"] == 3
    assert v["S0"]["status"] == "incomplete: not computed" and v["G0"]["status"] == "incomplete: not computed"
    assert len(v) == lc.N_DECLARED
    four = [q.id for q in GOLD if q.category == lc.SIMPLE][:4]
    v = {x["id"]: x for x in res.compute_verdicts(_labels(four), GOLD, {}, None)}
    assert v["V0"]["word"] == "below zero" and v["V0"]["sign_flip_p"] == 0.125
    assert v["V0"]["counts"] == {"positive": 0, "negative": 4, "zero": 132} and v["V0"]["established"] is False
    assert v["V0"]["newcombe"]["table"] == [132, 0, 4, 0]


def test_the_label_rule():
    sf = next(q for q in GOLD if q.category == lc.SIMPLE)
    ns = next(q for q in GOLD if q.category != lc.SIMPLE)
    scored = {"status": "scored", "failed": None, "citations": [{"path": "x"}]}
    assert res.label(sf, scored, None, f"It was {sf.answer} [x:0-1].")["success"] == 1.0
    assert res.label(ns, scored, None, "x")["success"] is None
    assert res.label(ns, scored, "correct", "x")["success"] == 1.0 and res.label(ns, scored, "partial", "x")["success"] == 0.0
    assert res.label(sf, {"status": "scored", "failed": None, "citations": []}, None, "NOT IN SOURCES")["success"] == 0.0
    unc = res.label(sf, {"status": "scored", "failed": "uncited_answer"}, None, f"{sf.answer}")
    assert unc["success"] == 0.0 and unc["content_only"] == 1.0
    assert res.label(sf, {"status": "defect"}, None, "")["success"] is None


def test_over_inclusion_counts_extra_values():
    q = next(q for q in GOLD if q.answer == "43")
    assert res.over_included(q, "43 and 47 [results/x.csv:0-10]") and not res.over_included(q, "run 43 [a:0-1]")


def test_pack_export_assemble_and_check_end_to_end(tmp_path, monkeypatch):
    """Fake rows for Q's rag and full cells, packed, exported, judged by a constructed judge file (gate 1 passed by
    construction; gate 2 computed from constructed sanity verdicts), assembled, then re-checked: V0 is computed and
    every other row reads "incomplete: not computed". No model; the labels are constructed, not outcomes."""
    import json

    from app.eval import agent_loops as al
    from app.eval import long_context_run as lr

    root = tmp_path / "root"
    (root / "bench" / "results").mkdir(parents=True)
    (root / "bench" / "prereg").mkdir()
    for rel in ("bench/corpus", "bench/gold", al.ANSWERS_DIR):
        (root / rel).symlink_to(ROOT / rel)
    for rel in (lc.M47_CHUNKS, al.SEARCH_CACHE, lc.DESIGN_FILE, lc.PREREG, "bench/results/jury_v2.json"):
        (root / rel).symlink_to(ROOT / rel)
    (root / lc.FREEZE_FILE).write_text(json.dumps({"F1": "f1", "F2": "f2"}))
    (root / lc.LAYOUTS_FILE).write_text(json.dumps({"budgets": {}, "cells": {}}))
    monkeypatch.setattr(lr, "project_root", lambda: root)
    monkeypatch.setattr(lr, "fixture_units", lambda r, d, lay: {"block": lc.m47_fixture_chunks(ROOT), "cells": {}, "gold": GOLD,
                                                               "table": lr.chunk_table(lc.m47_fixture_chunks(ROOT), [], keep_text=False)})

    class Fake:
        def __call__(self, route, body):
            import re

            if body["prompt"] == lc.FLUSH_PROMPT:
                return {"response": "OK", "prompt_eval_count": 12, "eval_count": 1, "done_reason": "stop", "prompt_eval_cached_count": 0}
            tag = re.findall(r"^Source 1 (\[[^\]]+\])", body["prompt"], re.M)[0]
            return {"response": f"An answer {tag}", "prompt_eval_count": 900, "eval_count": 9, "done_reason": "stop",
                    "prompt_eval_cached_count": 0, "prompt_eval_duration": 10**9, "eval_duration": 10**8, "total_duration": 2 * 10**9}

    orig = lr.make_client
    monkeypatch.setattr(lr, "make_client", lambda model, **kw: orig(model, **{**kw, "post": Fake()}))
    work = tmp_path / "work"
    assert lr.main(["run", "--model", Q, "--cells", "rag,full", "--work", str(work), "--beir-data-dir", str(tmp_path),
                    "--no-freeze-check", "--no-ollama-check"]) == 0
    monkeypatch.setattr(res, "project_root", lambda: root)
    assert res.pack(root, work)["rows"] == 2 * (136 + 1)
    out = res.write_export(root)
    assert out["files"] == 2 and out["rows"] == 56 + 80  # rag's non-simple and simple sets; full's identical texts deduplicate against them
    sets = []
    for name in json.loads((root / res.MAPPING_FILE).read_text())["order"]:
        rows = [json.loads(x) for x in (root / lc.ANSWERS_DIR / name).read_text().splitlines()]
        sets.append({"file": f"{lc.ANSWERS_DIR}/{name}", "rows": [{"id": r["id"], "correctness": {"label": "correct"}} for r in rows]})
    want = {"verbatim": "correct", "truncated": "partial", "donor": "wrong", "over_inclusion": "correct"}
    for s in al.SANITY_SETS:
        rows = [json.loads(x) for x in (ROOT / al.ANSWERS_DIR / f"sanity_{s}.jsonl").read_text().splitlines()]
        sets.append({"file": f"{al.ANSWERS_DIR}/sanity_{s}.jsonl", "rows": [{"id": r["id"], "correctness": {"label": want[s]}} for r in rows]})
    judge = {"judge": {"model": "gpt-oss:120b"}, "status": "complete", "gate": {"kappa": 1.0, "interval": [1, 1], "n": 160, "complete": True, "passes": True},
             "answer_sets": sets, "segments": []}
    (root / lc.JUDGE_FILE).write_text(json.dumps(judge))
    blob = res.write_results(root, root / lc.RESULTS_FILE)
    v = {x["id"]: x for x in blob["verdicts"]}
    assert blob["judge"]["plan"]["level"] == 1
    assert v["V0"]["status"] == "computed" and v["V0"]["delta"] == 0 and v["V0"]["word"] == "covers zero"
    assert v["V1"]["status"] == "incomplete: not computed" and v["G0"]["status"] == "incomplete: not computed"
    assert blob["header"]["m47_edits"].startswith("none") and len(blob["header"]["deviations"]) == 5
    assert blob["header"]["m47_shas_merged"][0] == lc.M47_SHA
    assert blob["readme_block"][0].startswith("**qwen3.5:27b, reasoning off.** whole corpus in the prompt against RAG (V0, primary): no difference")
    assert any(x.startswith("**V0**") for x in blob["readme_block"])
    assert blob["warm_cold_flips"][Q] == {"status": "incomplete: not computed"}
    g = blob["guards"][f"rag@{Q}"]
    assert g["sf_judged_n"] == 80 and g["sf_judge_agrees_with_em"] == 0 and g["content_only_n"] == 136
    assert g["single_value_n"] == sum(1 for q in GOLD if q.category != lc.SIMPLE and len(res.gold_values(q.answer)) == 1)
    d = blob["cells"][f"rag@{Q}"]["descriptive"]
    assert d["n"] == 136 and d["cites_a_distractor"] == 0 and d["cites_the_example_tag"] == 0 and d["determinism_n"] == 0
    monkeypatch.setattr(lc, "freeze_problems", lambda r, need, clean=True: [])
    assert res.check(root) == []
    blob["verdicts"][0]["delta"] = 0.5
    (root / lc.RESULTS_FILE).write_text(json.dumps(blob))
    assert res.check(root) == ["verdicts differs from a recomputation"]


def test_the_level_3_fallback_moves_every_row_to_the_simple_factual_population():
    v = {x["id"]: x for x in res.compute_verdicts(_labels(), GOLD, {}, None, level3=True)}
    assert v["V0"]["status"] == "computed" and v["V0"]["n"] == 80 and v["V0"]["population"] == 80
    assert all(s.startswith("the bar (declared before any run); " + res.LEVEL3_LABEL) for s in v["V0"]["reading_sentences"])
