"""M53's F1 files: the pre-registration holds the declared bar byte for byte, and the design file stores the declared
draws, the verdict list, the flush and the power example as the code computes them (no model, no BEIR text)."""

from __future__ import annotations

import json
from pathlib import Path

from app.eval import long_context as lc

ROOT = Path(__file__).resolve().parents[2]
GOLD = lc.fixture_gold(ROOT)


def test_the_prereg_holds_the_declared_bar_byte_for_byte():
    text = (ROOT / lc.PREREG).read_text(encoding="utf-8")
    section = lc.bar_section(text)
    assert lc.bar_sha256(text) == lc.BAR_SHA256
    assert section.startswith(lc.BAR_HEADING)
    after = text[text.index(section) + len(section):]
    assert after.startswith(lc.BAR_END + "\n")
    assert text.count("\n" + lc.BAR_HEADING) == 1


def test_the_design_file_stores_the_draws_and_the_verdict_list():
    blob = json.loads((ROOT / lc.DESIGN_FILE).read_text())
    assert blob["reissue_draws"] == {c: lc.reissue_draw(c, GOLD) for c in lc.PADDED_CELLS}
    assert [v["id"] for v in blob["verdicts"]] == [v["id"] for v in lc.VERDICTS]
    assert blob["bar_sha256"] == lc.BAR_SHA256 and blob["flush"]["sha256"] == lc.FLUSH_SHA256
    assert blob["power_example"] == lc.power_example()


def test_finding_3_recomputes_from_m47s_fixture_episodes_only():
    """The design file's finding 3 is M47's P0 episodes at e163d3c; a later M47 stage appended to the trajectories
    sidecar must not move it."""
    blob = json.loads((ROOT / lc.DESIGN_FILE).read_text())
    f3 = blob["findings"]["3_prefill_decode_reuse"]
    now = lc._m47_rates(ROOT)
    assert now["episodes"] == f3["episodes"] and now["calls"] == f3["calls"] and now["models"] == f3["models"]


def test_the_prereg_numbers_rebuild_from_the_committed_files():
    """Every computed part of the pre-registration (the header and findings from the design file, "Declared at F1" and
    the verdict ids from the code, the F2 section from the pilot and layouts files) rebuilds byte for byte."""
    from app.eval.long_context_prereg import prereg_problems

    assert prereg_problems(ROOT) == []


def test_the_layouts_and_the_dev_distractors_pass_the_declared_filter_against_the_pinned_zips():
    """Leakage risk 2 with the pinned BEIR zips (skipped without BEIR_DATA_DIR): no distractor of any layout (fixture
    SciFact, seedB, FiQA; the dev pilot's, with dev corpus 201's own paths and golds) matches a filter rule, every
    distractor's sha256 is the zip's, each k_L is maximal, the layouts recompute, and the committed verify file is this
    recomputation."""
    import os

    import pytest

    from app.eval import long_context_results as res

    data = os.environ.get("BEIR_DATA_DIR")
    if not data:
        pytest.skip("BEIR_DATA_DIR (the pinned SciFact and FiQA zips) is not set")
    body = res.verify_body(ROOT, Path(data))
    assert all(c["filter_hits"] == [] and c["sha256_mismatches"] == 0 and c["missing_from_the_zips"] == 0 and c["k_maximal"] for c in body["cells"].values())
    dev = [v for k, v in body.items() if k.startswith("dev_")]
    assert dev and all(d["filter_hits"] == [] and d["sha256_mismatches"] == 0 and d["missing_from_the_zips"] == 0 for d in dev)
    assert body["layouts_recompute_equal"] and body["ok"]
    assert res.verify_problems(ROOT, Path(data)) == []
