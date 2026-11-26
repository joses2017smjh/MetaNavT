"""M53's CPU side: the declared bar's bytes, the verdict list, the distractor pool's rules, the layouts, the re-issue
draws, the statistics and the local freeze check (no model, no BEIR text: the pool tests use a small synthetic corpus.jsonl)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import pytest

from app.agent.generate import source_tag
from app.eval import agent_loops as al
from app.eval import long_context as lc
from app.retrieval.types import Chunk

ROOT = Path(__file__).resolve().parents[2]
GOLD = lc.fixture_gold(ROOT)


# ---- the local freeze check (M47's files are used read-only) -------------------------------------------------------
def test_freeze_problems_reads_m53s_own_files(tmp_path):
    assert lc.freeze_problems(tmp_path, "F1", clean=False) == [f"{lc.FREEZE_FILE} is missing"]
    (tmp_path / "bench" / "prereg").mkdir(parents=True)
    (tmp_path / lc.FREEZE_FILE).write_text("{}")
    assert lc.freeze_problems(tmp_path, "F2", clean=False) == [f"F1 is not recorded in {lc.FREEZE_FILE}", f"F2 is not recorded in {lc.FREEZE_FILE}"]


# ---- the declared bar ---------------------------------------------------------------------------------------------
def test_bar_section_boundaries():
    text = "# t\n\nintro\n## The declared bar (x)\nline\n\n## Protocol\nrest\n"
    assert lc.bar_section(text) == "## The declared bar (x)\nline\n\n"


# ---- the verdict list -----------------------------------------------------------------------------------------------
def test_the_verdict_list_is_the_declared_49():
    assert lc.N_DECLARED == 49 == len({v["id"] for v in lc.VERDICTS})
    kinds = Counter(v["id"].split("-")[0] if "-" in v["id"] else v["id"] for v in lc.VERDICTS)
    assert kinds == Counter({"V0": 1, "V1": 1, "S0": 1, "D": 6, "R": 8, "P": 12, "B": 2, "T": 2, "C0": 2, "C1": 2, "G0": 1,
                             "G1": 1, "X0": 1, "X1": 1, "XD": 3, "XP": 2, "XC0": 1, "XC1": 1, "XR": 1})
    assert [v["id"] for v in lc.VERDICTS if v["role"] == "primary"] == ["V0", "V1"]
    for v in lc.VERDICTS:
        avg = v["a"].endswith("-avg") or v["b"].endswith("-avg")
        assert v["units"] == (3 if avg else 1), v["id"]
        assert v["population"] == (80 if v["metric"] == "content_only" else 136)
        for side in (v["a"], v["b"]):
            assert side in lc.CELLS or (side.endswith("-avg") and side.replace("-avg", "-start") in lc.CELLS)
    assert {v["model"] for v in lc.VERDICTS if v["id"].startswith("X")} == {"qwen3.5:122b"}


def test_cells_and_the_drop_ladder():
    assert len(lc.CELLS) == len(set(lc.CELLS)) == 21
    assert len(lc.PADDED_CELLS) == 14 and lc.PADDED_CELLS[0] == "pad-8k-start" and lc.PADDED_CELLS[11] == "pad-128k-end"
    dropped = {c for step in lc.DROP_LADDER for c in step}
    assert not dropped & set(lc.NEVER_DROPPED)
    assert set(lc.CELLS) == dropped | set(lc.NEVER_DROPPED) | {f"pad-{L}-{p}" for L in ("8k", "64k") for p in lc.POSITIONS}
    assert len(lc.X_CELLS) == 14


# ---- the re-issue draws -------------------------------------------------------------------------------------------
def test_reissue_draws_are_stratified_and_seeded():
    by_id = {q.id: q for q in GOLD}
    seen = []
    for cell in lc.PADDED_CELLS:
        ids = lc.reissue_draw(cell, GOLD)
        assert ids == lc.reissue_draw(cell, GOLD)
        cats = [by_id[i].category for i in ids]
        assert len(ids) == 3 and cats[2] == lc.SIMPLE and cats[0] != cats[1]
        assert set(cats[:2]) <= set(lc.NON_SIMPLE)
        seen.append(tuple(ids))
    assert len(set(seen)) > 1


# ---- the distractor pool --------------------------------------------------------------------------------------------
def _corpus(tmp_path: Path, rows: list[dict], source: str = "scifact") -> Path:
    d = tmp_path / source
    d.mkdir(parents=True)
    (d / "corpus.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def _doc(i: int, extra: str = "", n: int = 300) -> dict:
    body = (f"Plain words about soil microbes number {i}. " * 40)[:n]
    return {"_id": str(i), "title": f"Title {i}", "text": body + extra}


def test_the_pool_keeps_one_chunk_documents_of_the_declared_length(tmp_path):
    rows = [_doc(1), _doc(2, n=100), _doc(3, n=1300), _doc(4, extra=" uses a DINOv2 encoder"), _doc(5, extra=" see run_047"),
            _doc(6, extra="\n\n# a second heading\n\nmore text"), _doc(7, extra=" learning rate 3e-4")]
    filt = lc.LexicalFilter(["configs/run_047.yaml"], [g for g in GOLD if g.answer == "3e-4"])
    pool = lc.eligible_pool(_corpus(tmp_path, rows), "scifact", filt, keep_text=True)
    assert pool["sorted_docids"] == ["1"]
    assert pool["drops"] == {"length": 2, "not_one_chunk": 1, "filter": 3}
    assert pool["filter_rule_matches"]["word:dinov2"] == 1 and pool["filter_rule_matches"]["run_number"] == 1
    assert pool["filter_rule_matches"]["gold_answer"] == 1 and pool["filter_rule_matches"]["word:learning rate"] == 1
    c = pool["chunks"]["1"]
    assert c.path == "library/scifact-1.md" and c.start_byte == 0 and c.end_byte == pool["docs"]["1"]["bytes"]


def test_gold_values_and_short_golds():
    assert lc.gold_values("a, b; c") == ["a, b; c", "a", "b", "c"]
    assert lc.filterable("1e-04") and lc.filterable("src/x.py") and not lc.filterable("43") and not lc.filterable("clip")
    shorts = lc.short_golds(GOLD)
    assert "2" in shorts and "oak" in shorts and "1e-04" not in shorts
    assert lc.short_gold_counts(["Yes, 43 trees", "yesterday 430"], ["43", "yes"]) == {"43": 1, "yes": 1}


def test_seeded_order_is_a_permutation_of_the_sorted_ids():
    ids = [str(i) for i in (10, 2, 33, 4)]
    a = lc.seeded_order(ids, 53)
    assert sorted(a) == sorted(ids) and a == lc.seeded_order(list(reversed(ids)), 53)
    assert a != lc.seeded_order(ids, 54) or len(ids) < 3


# ---- layouts --------------------------------------------------------------------------------------------------------
def _distractors(n: int) -> list[Chunk]:
    out = []
    for i in range(n):
        text = f"# Doc {i}\n\n" + ("filler sentence about oceans. " * (5 + i % 7)) + "\n"
        out.append(lc.one_chunk(lc.distractor_path("scifact", str(i)), text))
    return out


def test_layouts_fit_nest_and_place_the_block():
    block = lc.m47_fixture_chunks(ROOT)
    q = lc.longest_question(GOLD).question
    dist = _distractors(400)
    base = len(lc.prompt_for(q, block))
    budgets = {"8k": base + 3000, "32k": base + 12000, "64k": base + 24000, "128k": base + 40000}
    lay = lc.build_layouts(block, {"scifact": dist}, budgets, q, extra=False)
    ks = []
    for L in lc.LENGTHS:
        k = lay[f"pad-{L}-start"]["k"]
        ks.append(k)
        assert len(lc.prompt_for(q, block + dist[:k])) <= budgets[L] < len(lc.prompt_for(q, block + dist[:k + 1]))
        lengths = set()
        for p in lc.POSITIONS:
            units = lay[f"pad-{L}-{p}"]["units"]
            first, last = lc.block_span(units, block)
            prompt = lc.prompt_for(q, units)
            lengths.add(len(prompt))
            assert prompt.count("\nSource ") + prompt.startswith("Source ") == len(units)
            if p == "start":
                assert first == 0
            elif p == "end":
                assert last == len(units)
            else:
                j = lay[f"pad-{L}-mid"]["j"]
                assert first == j
                chars = [len(c.text) for c in dist[:k]]
                assert sum(chars[:j]) >= sum(chars) / 2 > sum(chars[:j - 1])
        assert len(lengths) == 1
    assert ks == sorted(ks) and ks[0] > 0


def test_every_rag_source_appears_in_the_full_prompt():
    block = lc.m47_fixture_chunks(ROOT)
    rag = lc.rag_units(ROOT, GOLD, block=block)
    for q in GOLD:
        full = lc.prompt_for(q.question, block)
        assert 1 <= len(rag[q.id]) <= al.TOP_N  # up to 8: prefer_current can drop superseded chunks from the top 8
        for c in rag[q.id]:
            assert f"{source_tag(lc.hits_of([c])[0])}\n{c.text.strip()}" in full


def test_the_fixture_block_is_load_chunks_in_index_order():
    block = lc.m47_fixture_chunks(ROOT)
    chunker = lc.corpus_block(ROOT / "bench" / "corpus" / "files")
    assert len(block) == 71 and [(c.chunk_id, c.text) for c in block] == [(c.chunk_id, c.text) for c in chunker]
    assert [(c.path, c.start_byte) for c in block] == sorted((c.path, c.start_byte) for c in block)


def test_budget_and_resize_formulas():
    assert lc.budget("128k", 3.6) == math.floor(0.98 * 131072 * 3.6)
    assert lc.resized(1000) == 900 and lc.resized(999) == 899


# ---- statistics -----------------------------------------------------------------------------------------------------
def test_established_needs_the_word_and_the_sign_flip_test():
    assert lc.established("above zero", 0.04, 0.03) and not lc.established("above zero", 0.125, 0.03)
    assert lc.established("below zero", 0.01, -0.03) and not lc.established("covers zero", 0.0, 0.1)
    ex = lc.power_example()
    assert ex["word"] == "below zero" and ex["sign_flip_p"] == 0.125 and ex["established"] is False


def test_newcombe_paired_interval():
    tie = lc.newcombe_paired(60, 0, 0, 76)
    assert tie["delta"] == 0 and tie["lo"] < 0 < tie["hi"]
    a = lc.newcombe_paired(50, 10, 2, 74)
    assert a["delta"] == pytest.approx(8 / 136) and a["lo"] < a["delta"] < a["hi"]
    b = lc.newcombe_paired(50, 2, 10, 74)
    assert b["lo"] == pytest.approx(-a["hi"]) and b["hi"] == pytest.approx(-a["lo"])


def test_sentinel_golds_reach_no_prompt_and_layouts_never_read_gold():
    """Leakage check 1 (M47's sentinel pattern): with every gold answer and relevant path replaced by a sentinel that
    occurs nowhere in the corpus or the distractors, no rag, full or padded prompt holds a sentinel, and the layouts
    are the same as with the real gold (they never read relevant_paths)."""
    from dataclasses import replace

    sentinel = [replace(q, answer=f"SENTINEL-ANSWER-{q.id}", relevant_paths=[f"SENTINEL/{q.id}.txt"]) for q in GOLD]
    block = lc.m47_fixture_chunks(ROOT)
    rag = lc.rag_units(ROOT, sentinel, block=block)
    dist = _distractors(60)
    q = lc.longest_question(sentinel).question
    base = len(lc.prompt_for(q, block))
    budgets = {"8k": base + 2000, "32k": base + 4000, "64k": base + 6000, "128k": base + 8000}
    lay = lc.build_layouts(block, {"scifact": dist}, budgets, q, extra=False)
    real = lc.build_layouts(block, {"scifact": dist}, budgets, lc.longest_question(GOLD).question, extra=False)
    assert {c: [u.chunk_id for u in v["units"]] for c, v in lay.items()} == {c: [u.chunk_id for u in v["units"]] for c, v in real.items()}
    for g in sentinel:
        for units in (rag[g.id], block, lay["pad-32k-mid"]["units"]):
            prompt = lc.prompt_for(g.question, units)
            assert "SENTINEL" not in prompt


def test_the_committed_layouts_recompute_without_beir_text():
    """The F2 layouts file's structure (seeded prefixes, nesting, the block's place, j, prompt lengths) from the design
    file's sorted docids alone."""
    import json

    layouts = json.loads((ROOT / lc.LAYOUTS_FILE).read_text())
    design = json.loads((ROOT / lc.DESIGN_FILE).read_text())["findings"]["7_distractor_pool"]
    ids = {s: design[s]["sorted_docids"] for s in ("scifact", "fiqa")}
    block = lc.m47_fixture_chunks(ROOT)
    q = lc.longest_question(GOLD).question
    assert lc.layouts_problems(layouts, ids, block, q) == []
    broken = json.loads(json.dumps(layouts))
    broken["cells"]["pad-32k-mid"]["j"] += 1
    assert "pad-32k-mid: j is not the half-characters index" in lc.layouts_problems(broken, ids, block, q)
