"""M53's results on a CPU: the label rule, the bar's decision table for the reading sentences, the 49 verdicts from
synthetic labels (no model; the labels are constructed, not outcomes), and the judge's export from fake rows."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.eval import agent_loops as al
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
    over = {(Q, "full"): 2, (Q, "pad-128k-mid"): 1}  # a cell with none prints 0; a mean side prints its three cells
    v = {x["id"]: x for x in res.compute_verdicts(_labels(), GOLD, over, None)}
    assert f"over-inclusion counts: full@{Q} 2, rag@{Q} 0" in v["V0"]["reading_sentences"]
    assert (f"over-inclusion counts: pad-128k-start@{Q} 0, pad-128k-mid@{Q} 1, pad-128k-end@{Q} 0, full@{Q} 2"
            in v["V1"]["reading_sentences"])
    assert len(v) == lc.N_DECLARED
    four = [q.id for q in GOLD if q.category == lc.SIMPLE][:4]
    v = {x["id"]: x for x in res.compute_verdicts(_labels(four), GOLD, {}, None)}
    assert v["V0"]["word"] == "below zero" and v["V0"]["sign_flip_p"] == 0.125
    assert v["V0"]["counts"] == {"positive": 0, "negative": 4, "zero": 132} and v["V0"]["established"] is False
    assert v["V0"]["newcombe"]["table"] == [132, 0, 4, 0]
    sf = [q.id for q in GOLD if q.category == lc.SIMPLE]  # 80 flips: p = 2 / 2^80, six significant digits, never 0
    v = {x["id"]: x for x in res.compute_verdicts(_labels(sf), GOLD, {}, None)}
    assert v["V0"]["sign_flip_p"] == float(f"{2 / 2 ** 80:.6g}") > 0 and v["V0"]["established"] is True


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


def test_success_by_gold_depth_bins_by_thirds_and_names_no_word():
    cell = "pad-128k-mid"
    ids = [q.id for q in GOLD[:6]]
    depth = {i: {"first": f, "last": f} for i, f in zip(ids, (0.1, 0.2, 0.5, 0.6, 0.9, 0.95))}
    labels = {(Q, cell, i): {"success": s} for i, s in zip(ids, (1.0, 0.0, 1.0, 1.0, 0.0, 0.0))}
    out = res.success_by_gold_depth(labels, {"cells": {cell: {"gold_depth": depth}}}, GOLD[:6])[f"{cell}@{Q}"]
    assert out["first third"]["n"] == 2 and out["first third"]["mean"] == 0.5
    assert out["middle third"] == {"n": 2, "mean": 1.0, "lo": 1.0, "hi": 1.0} and out["last third"]["mean"] == 0.0
    assert out["no depth"] == 0 and "word" not in json.dumps(out)


def test_over_inclusion_counts_extra_values():
    q = next(q for q in GOLD if q.answer == "43")
    assert res.over_included(q, "43 and 47 [results/x.csv:0-10]") and not res.over_included(q, "run 43 [a:0-1]")


def test_distinct_values_count_a_corrected_count_and_not_a_one_value_sentence():
    """Leakage 6 (D26): a reply that states a wrong count before the gold one names two values of the gold's type; a
    sentence that repeats the gold value names one, however many clauses it has (D13's count flags it)."""
    vocab = res.value_vocabularies(GOLD)
    count_q = next(q for q in GOLD if q.question == "how many runs used 3 stereo pairs")
    word_q = next(q for q in GOLD if q.question == "what bark type did run 40 use")
    corrected = "10 runs used 3 stereo pairs. Wait, re-checking: there are 9."
    assert res.typed_values(count_q, corrected, vocab) == {"10", "9"}  # 3 is in the question
    assert len(res.typed_values(count_q, count_q.answer, vocab)) == 1
    sentence = "Run 40 used the oak bark type. This is confirmed in the log file for run 40, which lists bark_type=oak."
    assert res.typed_values(word_q, sentence, vocab) == {"oak"} and res.over_included(word_q, sentence)
    assert res.typed_values(word_q, "oak or pine", vocab) == {"oak", "pine"}
    path_q = next(q for q in GOLD if q.category == "multi_hop" and "/" in q.answer)
    assert res.gold_type(path_q) == "path" and res.gold_type(count_q) == "number" and res.gold_type(word_q) == "word"
    assert res.cited_paths("x [a/b.yaml:0-9, c/d.log:1-2] y [a/b.yaml:3-4]") == {"a/b.yaml", "c/d.log"}
    assert res._numbers("lr 3e-4, also 3e-04 and 0.0003; run_040 and resnet50") == {"0.0003"}
    raw = {"count": f"{corrected} [configs/run_042.yaml:0-10]", "word": f"{sentence} [configs/run_040.yaml:0-10]"}
    rows = [{"kind": "answer", "model": Q, "cell": "full", "id": q.id, "calls": [{}], "answer": {"raw": raw[k]}}
            for k, q in (("count", count_q), ("word", word_q))]
    labels = {(Q, "full", count_q.id): {"success": 1.0}, (Q, "full", word_q.id): {"success": 1.0}}
    out = res.distinct_values(rows, labels, GOLD)[f"full@{Q}"]
    assert out == {"n": 2, "values_more_than_gold": 1, "labelled_correct": 2, "labelled_correct_values_more_than_gold": 1,
                   "cited_paths_more_than_gold": 0}


def test_the_per_cell_deltas_reproduce_a_declared_row_and_stay_outside_the_49():
    four = [q.id for q in GOLD if q.category == lc.SIMPLE][:4]
    labels = _labels(four)
    v = {x["id"]: x for x in res.compute_verdicts(labels, GOLD, {}, None)}
    d = res.cell_deltas(labels, GOLD)
    got = d[f"full@{Q}"]["vs_rag"]
    assert (got["delta"], got["lo"], got["hi"], got["word"], got["sign_flip_p"], got["established"]) == \
        (v["V0"]["delta"], v["V0"]["lo"], v["V0"]["hi"], v["V0"]["word"], v["V0"]["sign_flip_p"], v["V0"]["established"])
    assert "vs_full" not in d[f"full@{Q}"] and "vs_rag" not in d[f"rag@{Q}"] and d[f"rag@{Q}"]["vs_full"]["delta"] == -got["delta"]
    assert len(res.compute_verdicts(labels, GOLD, {}, None)) == lc.N_DECLARED


def test_a_complete_cell_whose_judged_answers_are_not_exported_reads_not_judged_by_design():
    G = lc.MODELS["G"]
    labels = {(G, "full-cold", q.id): ({"success": 1.0, "source": "exact_match"} if q.category == lc.SIMPLE
                                       else {"success": None, "source": "judge_missing"}) for q in GOLD}
    keys = [(G, "full-cold", q.id) for q in GOLD]
    assert res.not_judged_by_design(G, "full-cold", labels, keys, GOLD)
    assert not res.not_judged_by_design(Q, "full-cold", {(Q, "full-cold", k[2]): v for k, v in labels.items()},
                                        [(Q, "full-cold", k[2]) for k in keys], GOLD)  # Q's full-cold is judged: incomplete
    labels[keys[0]] = {"success": None, "source": "missing"}
    assert not res.not_judged_by_design(G, "full-cold", labels, keys, GOLD)


def test_pack_export_assemble_and_check_end_to_end(tmp_path, monkeypatch):
    """Fake rows for Q's rag, full and full-cold cells (Q's planned cells narrowed to these three, a test seam), packed;
    the export waits until every planned cell is complete and never rewrites a set; before any judge the judged rows
    read "incomplete: not computed (judge not run)"; then a constructed judge file (gate 1 passed by construction; gate 2
    computed from constructed sanity verdicts), assembled, the evidence row built from the stored reading, and re-checked:
    V0 and S0 are computed and every other row reads "incomplete: not computed". No model; the labels are constructed."""
    from app.eval import evidence
    from app.eval import long_context_run as lr

    root = tmp_path / "root"
    (root / "bench" / "results").mkdir(parents=True)
    (root / "bench" / "prereg").mkdir()
    for rel in ("bench/corpus", "bench/gold", al.ANSWERS_DIR):
        (root / rel).symlink_to(ROOT / rel)
    for rel in (lc.M47_CHUNKS, al.SEARCH_CACHE, lc.DESIGN_FILE, lc.PREREG, lc.LAYOUTS_FILE, lc.PILOT_FILE, lc.PILOT_CALLS, lc.PILOT_INPUTS,
                "bench/results/jury_v2.json"):
        (root / rel).symlink_to(ROOT / rel)
    (root / lc.FREEZE_FILE).write_text(json.dumps({"F1": "f1", "F2": "f2"}))
    monkeypatch.setattr(lr, "project_root", lambda: root)
    monkeypatch.setattr(lr, "fixture_units", lambda r, d, lay: {"block": lc.m47_fixture_chunks(ROOT), "cells": {}, "gold": GOLD,
                                                               "table": lr.chunk_table(lc.m47_fixture_chunks(ROOT), [], keep_text=False)})
    planned = lc.planned_cells
    monkeypatch.setattr(lc, "planned_cells", lambda key: ("rag", "full", "full-cold") if key == "Q" else planned(key))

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
    run = ["run", "--model", Q, "--work", str(work), "--beir-data-dir", str(tmp_path), "--no-freeze-check", "--no-ollama-check"]
    assert lr.main(run + ["--cells", "rag,full"]) == 0
    monkeypatch.setattr(res, "project_root", lambda: root)
    monkeypatch.setattr(res, "read_segments", lambda r: [])  # the test jobs ran with no server (--no-ollama-check): test_open_triggers covers segments
    assert res.pack(root, work)["rows"] == 2 * (136 + 1)
    out = res.write_export(root)  # full-cold is still missing: Q, and so every later model, is held back
    assert out["files"] == 0 and out["models"] == [] and out["held_back"][Q] == "cells not complete: full-cold"
    assert lr.main(run + ["--cells", "full-cold"]) == 0
    res.pack(root, work)
    out = res.write_export(root)
    assert out["models"] == [Q] and out["files"] == 2 and out["rows"] == 56 + 80  # full's and full-cold's identical texts deduplicate against rag's
    assert out["held_back"][lc.MODELS["G"]].startswith("cells not complete")
    names = json.loads((root / res.MAPPING_FILE).read_text())["order"]
    before = {n: (root / lc.ANSWERS_DIR / n).read_text() for n in names}
    rows = res.read_calls(root)
    edited = [dict(r, answer={**r["answer"], "raw": r["answer"]["raw"] + " more"}) if r.get("cell") == "rag" and r.get("id") == "q001" else r for r in rows]
    al.write_gz(root / lc.CALLS_FILE, "".join(json.dumps(r, sort_keys=True) + "\n" for r in edited).encode())
    with pytest.raises(SystemExit, match="never rewritten"):
        res.write_export(root)
    assert {n: (root / lc.ANSWERS_DIR / n).read_text() for n in names} == before  # nothing was written
    al.write_gz(root / lc.CALLS_FILE, "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode())

    body = res.assemble(root)  # no judge file yet: the judged rows are missing, never moved to the smaller population
    v = {x["id"]: x for x in body["verdicts"]}
    assert body["judge"]["state"] == "not run" and body["bar_population"] == "136"
    assert v["V0"]["status"] == "incomplete: not computed (judge not run)"

    sets = []
    for name in names:
        rows_ = [json.loads(x) for x in (root / lc.ANSWERS_DIR / name).read_text().splitlines()]
        sets.append({"file": f"{lc.ANSWERS_DIR}/{name}", "rows": [{"id": r["id"], "correctness": {"label": "correct"}} for r in rows_]})
    want = {"verbatim": "correct", "truncated": "partial", "donor": "wrong", "over_inclusion": "correct"}
    for s in al.SANITY_SETS:
        rows_ = [json.loads(x) for x in (ROOT / al.ANSWERS_DIR / f"sanity_{s}.jsonl").read_text().splitlines()]
        sets.append({"file": f"{al.ANSWERS_DIR}/sanity_{s}.jsonl", "rows": [{"id": r["id"], "correctness": {"label": want[s]}} for r in rows_]})
    judge = {"judge": {"model": "gpt-oss:120b"}, "status": "complete", "gate": {"kappa": 1.0, "interval": [1, 1], "n": 160, "complete": True, "passes": True},
             "answer_sets": sets, "segments": []}
    (root / lc.JUDGE_FILE).write_text(json.dumps(judge))
    blob = res.write_results(root, root / lc.RESULTS_FILE)
    v = {x["id"]: x for x in blob["verdicts"]}
    assert blob["judge"]["plan"]["level"] == 1 and blob["judge"]["state"] == "level 1"
    assert v["V0"]["status"] == "computed" and v["V0"]["delta"] == 0 and v["V0"]["word"] == "covers zero"
    assert v["S0"]["status"] == "computed" and any("did not read as cold" in x and ": 0 of 136" in x for x in v["S0"]["reading_sentences"])
    assert v["V1"]["status"] == "incomplete: not computed" and v["G0"]["status"] == "incomplete: not computed"
    assert blob["header"]["m47_edits"].startswith("none") and blob["header"]["deviations"] == res.DEVIATIONS
    assert blob["header"]["m47_shas_merged"][0] == lc.M47_SHA and blob["header"]["judge_files"][0]["file"] == Path(lc.JUDGE_FILE).name
    assert blob["header"]["f2_disclosures"]["r_rounding"]["32k"]["r_f2"] == 3.9852
    assert blob["readme_block"][0].startswith("**qwen3.5:27b, reasoning off.** whole corpus in the prompt against RAG (V0, primary): no difference")
    assert any(x.startswith("**V0**") for x in blob["readme_block"])
    from app.eval import figures

    assert f"(doc/figures/{figures.LONG_CONTEXT_FIGURE})" in " ".join(blob["readme_block"])  # the chart make figures writes
    assert sum(1 for x in blob["readme_block"] if x.startswith("| ") and x.split(" | ")[0][2:] in v) == lc.N_DECLARED - 2  # every other row listed
    f = blob["warm_cold_flips"][Q]
    assert f["status"] == "computed" and f["bytes_differ"]["k"] == 0 and f["full_cold_not_cold"] == 0 and f["label_population"] == "136"
    assert blob["warm_cold_flips"][lc.MODELS["G"]] == {"status": "incomplete: not computed"}
    assert any(x.startswith(f"cache state ({Q}): 0 of 136 full replies") for x in blob["does_not_show"])
    g = blob["guards"][f"rag@{Q}"]
    assert g["sf_judged_n"] == 80 and g["sf_judge_agrees_with_em"] == 0 and g["content_only_n"] == 136
    assert g["single_value_n"] == sum(1 for q in GOLD if q.category != lc.SIMPLE and len(res.gold_values(q.answer)) == 1)
    d = blob["cells"][f"rag@{Q}"]["descriptive"]
    assert d["n"] == 136 and d["cites_a_distractor"] == 0 and d["cites_the_example_tag"] == 0 and d["determinism_n"] == 0
    c = blob["cells"][f"full-cold@{Q}"]["cost"]
    assert c["cold_ttft_s"]["n"] == 136 and c["warm_ttft_s"]["n"] == 0
    [row] = evidence._long_context_claims(root)  # the evidence row prints V0's stored reading; V1 is not computed, so no row
    assert row["claim"].startswith("Fixture v1 (136 questions), qwen3.5:27b reasoning off: the whole corpus in the prompt")
    assert row["not_shown"].startswith("reading: " + "; ".join(v["V0"]["reading_sentences"])) and row["n"] == 136
    monkeypatch.setattr(lc, "freeze_problems", lambda r, need, clean=True: [])
    monkeypatch.setattr(res, "judge_file_problems", lambda path, r: [])
    import hashlib

    assert hashlib.sha256(blob["bar"].encode("utf-8")).hexdigest() == lc.BAR_SHA256  # byte for byte, after scrub
    assert blob["not_blind"]["finding_9"].startswith("9. **The parent's twin outcomes were on disk.**")
    assert blob["header"]["slurm_jobs"]["retrieval_preflight"]["job"] == res.PREFLIGHT_JOB
    assert blob["header"]["m47_shas_merged"][-1].startswith("41439f8") and blob["header"]["origin_main_merged"][0].startswith("9875b17")
    assert blob["reading_notes"]["V0"][0].startswith(res.OVER_INCLUSION_DEFINITION)
    assert any(x.startswith("V0's paired counts: 0 questions where `full` succeeds") for x in blob["reading_notes"]["V0"])
    assert all(x in row["not_shown"] for x in blob["reading_notes"]["V0"])
    assert res.check(root) == []
    saved = json.loads(json.dumps(blob))
    blob["verdicts"][0]["delta"] = 0.5
    (root / lc.RESULTS_FILE).write_text(json.dumps(blob))
    assert res.check(root) == ["verdicts differs from a recomputation"]
    for key, change in (("bar", lambda b: b.update(bar=b["bar"] + " ")), ("distinct_values", lambda b: b["distinct_values"].clear()),
                        ("reading_notes", lambda b: b["reading_notes"]["V0"].pop()), ("not_blind", lambda b: b["not_blind"].pop("finding_9"))):
        b = json.loads(json.dumps(saved))
        change(b)
        (root / lc.RESULTS_FILE).write_text(json.dumps(b))
        assert len(res.check(root)) == 1 and key in res.check(root)[0], key


def test_the_level_3_fallback_moves_every_row_to_the_simple_factual_population():
    v = {x["id"]: x for x in res.compute_verdicts(_labels(), GOLD, {}, None, level3=True)}
    assert v["V0"]["status"] == "computed" and v["V0"]["n"] == 80 and v["V0"]["population"] == 80
    assert all(s.startswith("the bar (declared before any run); " + res.LEVEL3_LABEL) for s in v["V0"]["reading_sentences"])


# ---- the verifiers' fixes -------------------------------------------------------------------------------------------
def _row(cell, qid, *, calls=None, cold=True, reissue=False, served=None, failure=None, raw="An answer [results/x.csv:0-10]", attempt=1, model=Q,
         ttft=1.0, cached=0):
    call = {"role": "answer", "prompt_eval_count": 900, "eval_count": 9, "done_reason": "stop", "durations_ns": {"prompt_eval_duration": int(ttft * 1e9),
            "eval_duration": 10**8, "total_duration": 2 * 10**9, "load_duration": 0}, "cache_fields": {"prompt_eval_cached_count": cached}}
    return {"kind": "answer", "model": model, "cell": cell, "id": qid, "slot": 0, "reissue": reissue, "attempt": attempt, "failure": failure,
            "trigger": None, "served_from_call": served, "cold": None if served else cold, "answer": {"raw": raw, "shown": [0]},
            "calls": [] if served else (calls if calls is not None else [call])}


def test_a_served_row_is_scored_from_its_source_call():
    """A row served from an earlier identical call carries that call's records, so the cap rule reads them: a capped
    source scores 0, and so does its copy."""
    capped = _row("rag", "q001")
    capped["calls"][0]["done_reason"] = "length"
    served = _row("rag-8k", "q001", served={"cell": "rag", "id": "q001", "slot": 0, "attempt": 1})
    sc = res.scored_rows([capped, served])
    assert sc[(Q, "rag-8k", "q001")]["calls"] == capped["calls"]
    table = [{"id": "c", "path": "results/x.csv", "start": 0, "end": 10, "text": "x"}]
    assert res.check_row(sc[(Q, "rag-8k", "q001")], table)["failed"] == "truncated_call"
    orphan = res.scored_rows([_row("rag-8k", "q002", served={"cell": "rag", "id": "q002", "slot": 0, "attempt": 1})])
    assert res.check_row(orphan[(Q, "rag-8k", "q002")], table) == {"status": "defect", "why": "served_source_missing"}


def test_open_triggers_flag_an_unfollowed_timeout_and_a_failed_server_check():
    timeout = _row("full", "q001", failure={"class": "model_timeout", "kind": "client_timeout"})
    assert res.open_triggers([timeout], []) == [f"{Q}|full|client_timeout_not_rerun"]
    assert res.open_triggers([timeout, _row("full", "q001", attempt=2)], []) == []  # re-run: closed
    good = {"job": "7", "model": Q, "task": "T4", "ollama": {"version": al.OLLAMA_VERSION, "digest": al.MODELS[Q]["digest_prefix"] + "0"},
            "context_length_env": str(lc.CONTEXT), "cache_ram_env": "0", "num_parallel": "1", "threads": "8", "threads_batch": "8",
            "server_gates_at_start": {"full_offload": True, "offloaded": [[65, 65]], "cache_ram_enabled": False}, "server_gates_at_end": None}
    assert res.segment_problems(good) == []  # a job killed before its end check: no end gate, not a problem
    bad = {**good, "server_gates_at_end": {"full_offload": False, "offloaded": [[65, 65], [60, 65]], "cache_ram_enabled": False}}
    assert res.open_triggers([], [bad]) == [f"{Q}|T4|job 7: end gate: not a full offload [[65, 65], [60, 65]]"]
    assert res.segment_problems({**good, "context_length_env": "8192"}) == ["context 8192"]
    assert res.segment_entry(good)["end_gate"].startswith("not recorded")


def test_level_3_needs_every_judge_level_complete_and_failed():
    def j(judge, passes, status="complete"):
        return {"file": f"{judge}.json", "judge": judge, "family": al.family(judge), "status": status, "passes": passes, "gate": {"complete": True},
                "gate2": {}, "verdicts": {}}

    assert res.judge_state([])[1] == "not run"
    assert res.judge_state([j("gpt-oss:120b", True)])[1] == "level 1"
    assert res.judge_state([j("gpt-oss:120b", False)])[1] == "not run"  # the fallback judges have not run
    assert res.judge_state([j("gpt-oss:120b", False, "running")])[1] == "not run"
    failed = [j("gpt-oss:120b", False), j("gemma4:26b", False), j("qwen2.5:7b", False)]
    assert res.judge_state(failed)[1] == "level 3"
    assert res.judge_state([j("gpt-oss:120b", False), j("gemma4:26b", True), j("qwen2.5:7b", True)])[1] == "level 2"


def test_every_row_that_does_not_run_reads_its_reason():
    g = lc.MODELS["G"]
    reasons = {(g, c): "not run: budget (pilot projection, F2)" for c in ("pad-64k-start", "pad-64k-mid", "pad-64k-end")}
    reasons[(lc.MODELS["X"], "rag")] = "not run: X's pilot had not run by 2026-12-06 (date rule)"
    v = {x["id"]: x for x in res.compute_verdicts(_labels(), GOLD, {}, None, reasons=reasons, judge="level 1")}
    assert v["D-G-64k"]["status"] == "not run: budget (pilot projection, F2)" and v["X0"]["status"].startswith("not run: X's pilot")
    assert v["D-G-32k"]["status"] == "incomplete: not computed" and len(v) == lc.N_DECLARED
    labels = _labels()
    labels[(Q, "full", GOLD[-1].id)] = {"success": None, "content_only": None, "source": "judge_missing"}
    v = {x["id"]: x for x in res.compute_verdicts(labels, GOLD, {}, None, judge="not run")}
    assert v["V0"]["status"] == "incomplete: not computed (judge not run)"


def test_the_cost_columns_stay_aligned_and_the_cold_sample_has_the_reissues():
    """A missing row and a served row in the middle of a cell do not shift the cold and warm flags onto other questions;
    the cold sample is question 1 plus the cell's cold re-issues."""
    ids = [q.id for q in GOLD]
    rows = [_row("pad-8k-start", ids[0], ttft=30.0, cold=True), _row("rag", ids[2])]
    rows += [_row("pad-8k-start", ids[2], served={"cell": "rag", "id": ids[2], "slot": 0, "attempt": 1})]
    rows += [_row("pad-8k-start", i, ttft=2.0, cold=False, cached=850) for i in ids[3:]]
    rows += [_row("pad-8k-start", i, ttft=29.0, cold=True, reissue=True) for i in ids[5:8]]
    labels = {(Q, "pad-8k-start", i): {"success": 1.0, "source": "exact_match"} for i in ids}
    c = res.cell_table(labels, rows, GOLD)[f"pad-8k-start@{Q}"]["cost"]
    assert c["cold_ttft_s"] == {"median": 29.0, "n": 4} and c["warm_ttft_s"]["n"] == len(ids) - 3 and c["warm_ttft_s"]["median"] == 2.0
    assert c["served_from_call"] == 1 and c["n"] == len(ids) - 1


def test_gemma_label_flips_are_counted_on_the_simple_factual_questions():
    g = lc.MODELS["G"]
    rows = [_row(c, q.id, model=g) for c in ("full", "full-cold") for q in GOLD]
    labels = {(g, c, q.id): {"success": 1.0 if q.category == lc.SIMPLE or c == "full" else None} for c in ("full", "full-cold") for q in GOLD}
    f = res.warm_cold_flips(rows, labels, GOLD, g)
    assert f["label_flips"] == al.wilson(0, 80) and f["label_population"] == "80 simple_factual" and f["bytes_differ"]["n"] == 136
    f = res.warm_cold_flips([_row(c, q.id) for c in ("full", "full-cold") for q in GOLD], {(Q, c, q.id): {"success": 1.0 if c == "full" or q.category == lc.SIMPLE
                                                                                                       else None} for c in ("full", "full-cold") for q in GOLD}, GOLD, Q)
    assert f["label_flips"] == "incomplete: not computed"  # Q's labels are read on all 136


def test_the_paragraph_names_the_r_rows_direction_and_a_missing_warm_ratio():
    r = {"id": "R-Q-128k", "config": "pad-128k-avg", "reference": "rag-128k", "status": "computed", "delta": -0.02, "lo": -0.05, "hi": 0.01,
         "word": "covers zero", "sign_flip_p": 0.5, "established": False}
    cost = lambda tok, cold, cn, warm, wn: {"cost": {"prompt_tokens_median": tok, "cold_ttft_s": {"median": cold, "n": cn},  # noqa: E731
                                                     "warm_ttft_s": {"median": warm, "n": wn}}}
    cells = {f"rag@{Q}": cost(900, 1.0, 136, None, 0)} | {f"pad-128k-{p}@{Q}": cost(130000, 270.0, 4, 2.0, 132) for p in lc.POSITIONS}
    text = res.paragraph(Q, {"R-Q-128k": r}, cells)
    assert "the whole padded prompt minus RAG over the same 128k haystack (R-Q-128k, exploratory; Δ is `pad-128k-avg` − `rag-128k`)" in text
    assert "cold time to first token 270x RAG's (n 136 for rag, 4/4/4 for the three 128k cells)" in text
    assert "warm time to first token: rag has no warm call (n = 0), so no ratio" in text
    assert "RAG's times exclude its search" in text
    X = lc.MODELS["X"]
    xr = {**r, "id": "XR", "config": f"pad-128k-avg@{X}", "reference": f"rag@{X}"}
    cells_x = {f"rag@{X}": cost(900, 1.0, 136, None, 0)} | {f"pad-128k-{p}@{X}": cost(130000, 270.0, 4, 2.0, 132) for p in lc.POSITIONS}
    text = res.paragraph(X, {"XR": xr}, cells_x)  # XR's reference is rag (X ran no rag-L cell): never "the same 128k haystack"
    assert f"the whole padded prompt minus RAG over the fixture alone ({X} ran no rag-L cell) (XR, exploratory" in text
    assert "same 128k haystack" not in text


def test_does_not_show_reads_its_numbers_from_the_files():
    body = {"warm_cold_flips": {Q: {"status": "computed", "bytes_differ": al.wilson(3, 136), "label_flips": al.wilson(1, 136), "label_population": "136"},
                                lc.MODELS["G"]: {"status": "incomplete: not computed"}}, "cells": {}}
    out = res.does_not_show(ROOT, body)
    f1 = json.loads((ROOT / lc.DESIGN_FILE).read_text())["findings"]["1_corpus"]
    assert out[0].startswith(f"retrieval at real scale: the corpus is {f1['files']} files and one short prompt (about {f1['full_prompt_tokens_estimate']:,}")
    lay = json.loads((ROOT / lc.LAYOUTS_FILE).read_text())["cells"]
    assert f"pad-128k-mid-fiqa: '1' {lay['pad-128k-mid-fiqa']['short_gold_documents']['1']}" in out[1]
    assert any(x.startswith(f"cache state ({Q}): 3 of 136 full replies differ in bytes") for x in out)
    assert any("speculative decoding" in x for x in out) and out[-1].startswith(f"multiplicity: {lc.N_DECLARED} comparisons")


def test_a_decision_must_be_committed_before_its_models_first_export(tmp_path):
    import subprocess

    def git(*a):
        return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=tmp_path, capture_output=True, text=True, check=True).stdout

    git("init", "-q")
    dec = {"decisions": [{"trigger": f"{Q}|pad-128k-end|input_cut", "kind": "resize", "model": Q}]}
    (tmp_path / "bench" / "prereg").mkdir(parents=True)
    (tmp_path / lc.DECISIONS_FILE).write_text(json.dumps(dec))
    git("add", "-A")
    git("commit", "-q", "-m", "decision")
    (tmp_path / lc.ANSWERS_DIR).mkdir(parents=True)
    (tmp_path / lc.ANSWERS_DIR / f"{al.slug(Q)}_rag_ns.jsonl").write_text("{}\n")
    git("add", "-A")
    git("commit", "-q", "-m", "export")
    assert res.decisions_order_problems(tmp_path) == []
    late = {"trigger": f"{Q}|pad-64k-end|configuration_mismatch", "kind": "rerun", "model": Q}
    (tmp_path / lc.DECISIONS_FILE).write_text(json.dumps({"decisions": dec["decisions"] + [late]}))
    assert res.decisions_order_problems(tmp_path) == [f"decision {late['trigger']}: in no commit"]
    git("add", "-A")
    git("commit", "-q", "-m", "a late decision")
    [p] = res.decisions_order_problems(tmp_path)
    assert p.startswith(f"decision {late['trigger']}: committed after the first export or label of {Q}")
    deadline = {"kind": "not_run", "model": Q, "cells": ["pad-64k-end"], "reason": "incomplete: not computed (GPU deadline)"}
    (tmp_path / lc.DECISIONS_FILE).write_text(json.dumps({"decisions": dec["decisions"] + [deadline]}))
    git("add", "-A")
    git("commit", "-q", "-m", "a not-run decision after the export")
    assert res.decisions_order_problems(tmp_path) == []  # a row that does not run may be decided after labels


def test_pack_reads_gemmas_draft_settings_and_acceptance_from_the_kept_log(tmp_path):
    """The lines are the kept gemma4:26b pilot log's own (job 22155270; the model path shortened): the server command
    line's --spec-* options (the model path scrubbed) and two per-request acceptance lines, summed per job; acceptance lines stay out of the kept
    log lines."""
    work, logs, root = tmp_path / "work", tmp_path / "logs", tmp_path / "root"
    (work / "fixture" / "segments").mkdir(parents=True)
    (work / "fixture" / "chunks.json").write_text(json.dumps({"chunks": []}))
    (work / "fixture" / "segments" / "G-T3-9_0.json").write_text(json.dumps({"job": "9", "jobtag": "9_0", "model": lc.MODELS["G"]}))
    logs.mkdir()
    (logs / "ollama-9_0.log").write_text(
        'msg="starting runner" cmd="llama-server --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-backend-sampling '
        '--spec-draft-model /models/blobs/sha256-491f38afe0eb --flash-attn auto -b 2048 -ub 2048 --context-shift --keep 4"\n'
        "slot print_timing: id  0 | task 0 | draft acceptance = 0.00000 (    0 accepted /     2 generated), mean len =  1.00\n"
        "slot print_timing: id  0 | task 4 | draft acceptance = 0.90476 (   38 accepted /    42 generated), mean len =  3.71\n"
        "load_tensors: offloaded 31/31 layers to GPU\n"
        + "".join(f"slot create_check: id  0 | task {i} | created context checkpoint 1 of 32 (n_tokens = {i})\n" for i in range(7)))
    (root / "bench" / "results").mkdir(parents=True)
    res.pack(root, work, logs)
    [seg] = json.loads((root / res.SEGMENTS_FILE).read_text())
    assert seg["draft"] == {"settings": ["--spec-draft-backend-sampling", "--spec-draft-model <path>/sha256-491f38afe0eb",
                                         "--spec-draft-n-max 3", "--spec-type draft-mtp"],
                            "acceptance": {"accepted": 38, "generated": 44, "requests": 2}}
    assert not any("draft acceptance" in x for x in seg["server_log_lines"]) and any("offloaded 31/31" in x for x in seg["server_log_lines"])
    assert res.segment_entry(seg)["draft"] == seg["draft"]
    checkpoints = [x for x in seg["server_log_lines"] if "created context checkpoint" in x]  # one per request: counted, four kept
    assert seg["server_log_counts"] == {"created context checkpoint": 7, "draft-mtp: #calls": 0} and len(checkpoints) == 4
    assert checkpoints[0].endswith("(n_tokens = 0)")
