"""M53's CPU side: the declared bar's bytes, the verdict list, the distractor pool's rules, the layouts, the re-issue
draws, the statistics and the local freeze check (no model, no BEIR text: the pool tests use a small synthetic corpus.jsonl)."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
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


def _git(cwd, *args):
    import subprocess

    out = subprocess.run(["git", "-c", "pack.threads=1", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=cwd, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return out.stdout.strip()


def _commit(repo, files, message):
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def test_the_committed_freeze_holds_at_head():
    """F1 and F2 recorded, both ancestors of HEAD, HEAD's prereg byte-identical to F2's, F1's a byte prefix of F2's."""
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    assert lc.freeze_problems(ROOT, "F2", clean=False) == []
    assert lc.freeze_problems(ROOT, "F1", clean=False) == []


def test_the_freeze_refuses_an_edited_prereg_and_an_f1_that_is_not_a_prefix(tmp_path):
    repo = tmp_path / "r"
    repo.mkdir()
    _git(repo, "init", "-q")
    f1 = _commit(repo, {lc.PREREG: "# p\nbar\n"}, "F1")
    f2 = _commit(repo, {lc.PREREG: "# p\nbar\n\n## Pilot-decided values\nB\n"}, "F2")
    _commit(repo, {lc.FREEZE_FILE: json.dumps({"F1": f1, "F2": f2})}, "freeze")
    assert lc.freeze_problems(repo, "F2") == [] and lc.freeze_problems(repo, "F1") == []
    (repo / lc.PREREG).write_text("# p\nbar\n\n## Pilot-decided values\nB, edited\n")  # an edit after F2, uncommitted
    assert lc.freeze_problems(repo, "F2") == ["the working tree is not clean", f"HEAD's {lc.PREREG} is not F2's"]
    _commit(repo, {}, "the edit, committed")
    assert lc.freeze_problems(repo, "F2") == [f"HEAD's {lc.PREREG} is not F2's"]
    assert lc.freeze_problems(repo, "F1") == []  # the pilot's check: F1's prereg is still a byte prefix
    # an F2 whose prereg does not start with F1's: F1's bytes were changed, not appended to
    repo2 = tmp_path / "r2"
    repo2.mkdir()
    _git(repo2, "init", "-q")
    g1 = _commit(repo2, {lc.PREREG: "# p\nbar\n"}, "F1")
    g2 = _commit(repo2, {lc.PREREG: "# p\nBAR\n\n## Pilot-decided values\n"}, "F2")
    _commit(repo2, {lc.FREEZE_FILE: json.dumps({"F1": g1, "F2": g2})}, "freeze")
    probs = lc.freeze_problems(repo2, "F2")
    assert f"F1's {lc.PREREG} is not a byte prefix of HEAD's" in probs and f"F1's {lc.PREREG} is not a byte prefix of F2's" in probs
    # a recorded commit that is not an ancestor of HEAD
    _git(repo2, "checkout", "-q", "-b", "other", g1)
    _commit(repo2, {lc.FREEZE_FILE: json.dumps({"F1": g1, "F2": g2})}, "freeze on a branch without F2")
    assert f"F2 {g2[:12]} is not an ancestor of HEAD" in lc.freeze_problems(repo2, "F2")


# ---- the declared bar ---------------------------------------------------------------------------------------------
def test_the_prereg_holds_the_declared_bar_byte_for_byte():
    """The test the frozen pre-registration names (it says this file): the prereg's section between "## The declared
    bar" and "## Protocol" hashes to BAR_SHA256, the value recorded in the milestone's notes before any M53 output."""
    text = (ROOT / lc.PREREG).read_text(encoding="utf-8")
    assert lc.bar_sha256(text) == lc.BAR_SHA256 == "31bd0dff4e7d85f42e6783af8718a71ee26ad350016aaa3a9f41f377b54d5ae8"
    section = lc.bar_section(text)
    assert section.startswith(lc.BAR_HEADING) and text[text.index(section) + len(section):].startswith(lc.BAR_END + "\n")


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


# Newcombe (1998), Stat Med 17:2635-2650, Table III: 95% limits of method 10 for (e, f, g, h), printed to 4 decimals.
# The rows where e*h > f*g are the ones where method 10's adjusted phi differs from method 8's (e.g. (30, 0, 0, 24):
# method 8 gives -0.0074 to 0.0074, method 10 -0.0358 to 0.0358).
NEWCOMBE_TABLE_III_METHOD_10 = [
    ((36, 12, 2, 0), (0.0569, 0.3404)), ((20, 12, 2, 16), (0.0562, 0.3292)), ((18, 12, 2, 18), (0.0562, 0.3290)),
    ((36, 14, 0, 0), (0.1528, 0.4167)), ((35, 14, 0, 1), (0.1461, 0.4175)), ((18, 14, 0, 18), (0.1441, 0.3963)),
    ((2, 97, 1, 0), (0.8721, 0.9854)), ((1, 97, 1, 1), (0.8736, 0.9850)), ((0, 29, 1, 0), (0.6666, 0.9882)),
    ((2, 98, 0, 0), (0.9178, 0.9945)), ((1, 98, 0, 1), (0.9171, 0.9916)), ((0, 30, 0, 0), (0.8395, 1.0)),
    ((54, 0, 0, 0), (-0.0664, 0.0664)), ((53, 0, 0, 1), (-0.0729, 0.0729)), ((30, 0, 0, 24), (-0.0358, 0.0358)),
    ((29, 0, 0, 25), (-0.0354, 0.0354)), ((28, 0, 0, 26), (-0.0352, 0.0352)), ((27, 0, 0, 27), (-0.0351, 0.0351)),
]


@pytest.mark.parametrize("table,limits", NEWCOMBE_TABLE_III_METHOD_10)
def test_newcombe_paired_interval_is_the_papers_method_10(table, limits):
    """(1, 97, 1, 1) prints 0.8736 in the paper's method-10 row and 0.8737 in its method-8 row although e*h < f*g makes
    the two methods the same there, so the paper's own rounding differs by 0.0001: hence abs=1e-4."""
    got = lc.newcombe_paired(*table)
    assert (got["lo"], got["hi"]) == pytest.approx(limits, abs=1e-4)
    assert got["delta"] == pytest.approx((table[1] - table[2]) / sum(table))


def test_the_sign_flip_p_equals_m47s_and_stays_exact_past_int64():
    """M47's counts were int64 when M53 ran; from 63 non-zero deltas on they could overflow (wrong when p * 2^m >= 2^63;
    D24: a gemma row read p = -0.114). Up to 62 the function is M47's; past it, the same exact count in Python
    integers, checked against binomial sums."""
    rng = np.random.RandomState(0)
    for units in (1, 3):
        for m in (1, 5, 20, 62):
            d = rng.choice([-1, 1] if units == 1 else [-3, -2, -1, 1, 2, 3], size=m) / units
            d = np.concatenate([d, np.zeros(136 - m)])
            assert lc.sign_flip_p(d, units) == al.sign_flip_p(d, units)
    lopsided = np.array([1.0] * 31 + [-1.0] * 35 + [0.0] * 70)  # 66 non-zero, S = -4: P(|2k - 66| >= 4), k ~ Bin(66, 1/2)
    want = 1 - sum(math.comb(66, k) for k in (32, 33, 34)) / 2 ** 66
    assert lc.sign_flip_p(lopsided, 1) == pytest.approx(want, rel=1e-12) and 0 < want < 1
    assert lc.sign_flip_p(np.ones(100), 1) == 2 / 2 ** 100
    assert lc.sign_flip_p(np.array([1.0, -1.0] * 40), 1) == 1.0
    thirds = np.array([2 / 3] * 40 + [-1 / 3] * 30)  # units 3, 70 non-zero
    assert 0 < lc.sign_flip_p(thirds, 3) < 1
    # M47's function counts in Python integers since its overflow fix: the two now agree, bit for bit, past 62 too.
    for d, units in ((lopsided, 1), (np.ones(100), 1), (np.array([1.0, -1.0] * 40), 1), (thirds, 3)):
        assert lc.sign_flip_p(d, units).hex() == al.sign_flip_p(d, units).hex()


def test_newcombe_paired_interval_is_symmetric_under_swapping_the_arms():
    a = lc.newcombe_paired(53, 8, 4, 15)
    b = lc.newcombe_paired(53, 4, 8, 15)
    assert b["lo"] == pytest.approx(-a["hi"]) and b["hi"] == pytest.approx(-a["lo"])
    assert (round(a["lo"], 4), round(a["hi"], 4)) == (-0.0383, 0.1384)  # method 10; method 8 gave [-0.0349, 0.1352]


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


# ---- F2's values: planned cells for later lane decisions, the exact pilot ratios -------------------------------------
def test_planned_cells_and_a_lane_decision_after_f2_use_them():
    assert lc.planned_cells("Q") == lc.CELLS
    g = lc.planned_cells("G")
    assert "pad-128k-mid-seedB" not in g and "pad-128k-mid-fiqa" not in g and len(g) == len(lc.CELLS) - 2
    assert lc.planned_cells("X") == lc.X_CELLS
    pilot = json.loads((ROOT / lc.PILOT_FILE).read_text())
    entry = next(e for e in pilot["models"].values() if e["model"] == lc.MODELS["G"])
    fit = pilot["f2"]["budgets"]
    f2 = lc.lane_entry(entry, fit)  # F2 as committed: every cell of CELLS
    later = lc.lane_entry(entry, fit, planned=True)
    assert f2["projected_total_hours"] == pilot["f2"]["lanes"]["gemma4:26b|rtx8000"]["projected_total_hours"]
    assert set(f2["projection_hours"]) - set(later["projection_hours"]) == {"pad-128k-mid-seedB", "pad-128k-mid-fiqa"}
    assert later["projected_total_hours"] == pytest.approx(sum(f2["_hours"][c] for c in g), abs=0.006)


def test_the_exact_pilot_ratios_round_to_f2s_values():
    """F2's r_Q,L is the median of per-call ratios already rounded to 4 decimals; the exact median from the sidecar
    differs from it by less than the rounding step, and its largest tokens per character is F2's t before rounding."""
    pilot = json.loads((ROOT / lc.PILOT_FILE).read_text())
    exact = lc.pilot_ratios_exact(ROOT)
    for L in lc.LENGTHS:
        assert abs(exact[L]["chars_per_token_median"] - pilot["f2"]["r_Q_L"][L]) < 2e-4
        assert round(exact[L]["tokens_per_char_max"], 6) == pilot["f2"]["budgets"][L]["fit"][lc.MODELS["Q"]]["t"]
        assert exact[L]["calls"] == next(e for e in pilot["models"].values() if e["model"] == lc.MODELS["Q"])["by_length"][L]["calls"]
