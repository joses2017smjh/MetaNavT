"""harness._retrieve: the hits it returns and its paths, after staleness Tier 1 (the fix of M47's "found on the way").

Until this fix _retrieve applied prefer_current to a local list and returned the index's result, whose .hits it never
updated: the paths it returned were post-staleness, the hits (llm_eval's answer context, the e2e block's extractive
answer) were not. The jury configuration now hands its generator the post-staleness chunks. A configuration that does
not set `staleness_on_hits` (every row and every answer file recorded before the fix) still returns exactly the hits it
returned then, so `make bench-check` stays exact and a committed jury file's rescore rebuilds the context its answers
were generated from.
"""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from app.eval.gold import load_gold
from app.eval.harness import BenchConfig, StageTimer, _paths_from_hits, _retrieve
from app.eval.index_loader import build_index
from app.eval.llm_eval import DEFAULT_CONFIG, TOP_N
from app.graph.staleness import cluster_versions, prefer_current

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "bench" / "corpus" / "files"


@pytest.fixture(scope="module")
def env():
    """The jury configuration on the hash embedder and the overlap reranker (fallbacks: no model in the test suite)."""
    gold = load_gold(ROOT / "bench" / "gold" / "questions.jsonl")
    cfg = replace(DEFAULT_CONFIG, embedder="hash", reranker="overlap")
    index = build_index(FILES, embedder_name="hash", retrieve_k=cfg.retrieve_k, rerank_n=cfg.rerank_n, enable_router=cfg.enable_router,
                        enable_rerank=True, reranker="overlap", mtimes="manifest")
    return gold, cfg, index, cluster_versions(index.chunks)


def _ids(hits) -> list[str]:
    return [h.chunk.chunk_id for h in hits]


def test_the_jury_configuration_answers_from_the_chunks_its_paths_come_from(env):
    """The hits llm_eval hands its generator are the post-staleness list: their paths are the returned paths, and they
    are prefer_current over what the index returned, so no chunk Tier 1 dropped reaches the answer context."""
    gold, cfg, index, clusters = env
    differ = []
    for q in gold:
        paths, result = _retrieve(index, q.question, cfg, StageTimer(), clusters, None)
        raw = index.retrieve(q.question, timer=StageTimer(), k=cfg.retrieve_k, n=cfg.rerank_n)
        if _paths_from_hits(result.hits) != paths or _ids(result.hits) != _ids(prefer_current(raw.hits, clusters, q.question)):
            differ.append(q.id)
    assert not differ, f"hits and paths disagree after staleness on {len(differ)} questions: {differ[:10]}"


def test_a_committed_jury_files_configuration_returns_the_hits_it_was_generated_from(env):
    """A jury file's stored configuration has no staleness_on_hits: rebuilt as `--rescore` rebuilds it, it returns the
    hits the index returned (before Tier 1), as it did when the file was written, with the post-staleness paths."""
    gold, cfg, index, clusters = env
    stored = json.loads((ROOT / "bench" / "results" / "jury_v2.json").read_text())["config"]
    assert "staleness_on_hits" not in stored and stored["staleness_tier1"] is True
    legacy = replace(BenchConfig(**stored), embedder="hash", reranker="overlap")
    assert legacy.staleness_on_hits is False
    differ_top8 = 0
    for q in gold:
        paths, result = _retrieve(index, q.question, legacy, StageTimer(), clusters, None)
        raw = index.retrieve(q.question, timer=StageTimer(), k=cfg.retrieve_k, n=cfg.rerank_n)
        post = prefer_current(raw.hits, clusters, q.question)
        assert _ids(result.hits) == _ids(raw.hits), q.id
        assert paths == _paths_from_hits(post), q.id
        differ_top8 += _ids(result.hits[:TOP_N]) != _ids(post[:TOP_N])
    assert differ_top8 > 0  # the defect is real on this index too: the old context differs from the post-staleness one


def test_m47s_design_read_of_the_defect_still_reproduces():
    """agent_loops_design.json's finding 4 counts the questions whose pre-staleness top 8 (the old answer context)
    differs from the shared search's; it measures the old context on purpose, so it runs without the switch."""
    from app.eval import agent_loops

    design = json.loads((ROOT / "bench" / "results" / "agent_loops_design.json").read_text())["findings"]["finding_4_staleness_context"]
    gold = load_gold(ROOT / "bench" / "gold" / "questions.jsonl")
    cfg = replace(DEFAULT_CONFIG, embedder="hash", reranker="overlap", enable_rerank=False)
    index = build_index(FILES, embedder_name=cfg.embedder, retrieve_k=cfg.retrieve_k, rerank_n=cfg.rerank_n, enable_router=cfg.enable_router,
                        enable_rerank=cfg.enable_rerank, reranker=cfg.reranker, chunk_strategy=cfg.chunk_strategy)
    clusters = cluster_versions(index.chunks)
    assert agent_loops.staleness_context_finding(gold, index, cfg, clusters, agent_loops.search_fn(index, clusters)) == design


def test_the_switch_is_recorded_only_by_the_rows_that_set_it():
    """main.json's rows and every committed answer file leave it out (bench-check compares settings field by field);
    the jury configuration records it, so a file written after the fix says which context it was generated from."""
    from app.eval.harness import DEFAULT_CONFIGS, LATER_SETTINGS, bench_settings

    from app.eval.agent_loops import retrieval_settings

    assert "staleness_on_hits" in LATER_SETTINGS and BenchConfig().staleness_on_hits is False
    assert not any("staleness_on_hits" in bench_settings(c) for c in DEFAULT_CONFIGS)
    assert bench_settings(DEFAULT_CONFIG)["staleness_on_hits"] is True
    # M47's header names the jury configuration as it recorded it; its arms never called _retrieve
    assert retrieval_settings() == json.loads((ROOT / "bench" / "results" / "agent_loops.json").read_text())["retrieval"]


def test_the_relabel_mapping_names_every_answer_file_generated_with_the_defect():
    """report.STALENESS_PATHS_ONLY is exactly the committed llm_eval files whose stored configuration has staleness Tier 1
    after the reranker and no staleness_on_hits, and every answer set a committed judge file scores from such a run is one."""
    from app.eval.report import STALENESS_PATHS_ONLY, staleness_tag

    found, judged = set(), set()
    for path in sorted((ROOT / "bench" / "results").glob("*.json")):
        blob = json.loads(path.read_text())
        cfg = blob.get("config") if isinstance(blob, dict) else None
        if isinstance(cfg, dict) and "rows" in blob and cfg.get("staleness_tier1"):
            if not cfg.get("staleness_on_hits") and not cfg.get("staleness_before_rerank"):
                found.add(f"bench/results/{path.name}")
        if path.name.startswith("jury_v3_judge_"):
            judged |= {s["file"] for s in blob.get("answer_sets") or []} | {(blob.get("calibration") or {}).get("file")}
    assert found == set(STALENESS_PATHS_ONLY)
    assert judged - {None} <= found and all(staleness_tag(f) for f in judged - {None})


def test_every_row_printed_from_such_a_file_carries_the_note():
    """The README's jury blocks: every table row that links one of those answer files carries the note, a judge's gate row
    reading their calibration answers says so, and each block explains it; every evidence row built from them says so."""
    from app.eval import evidence, report

    blocks = report.render(json.loads((ROOT / "bench" / "results" / "main.json").read_text()), ROOT)
    for name in ("bench-jury", "bench-jury-v3"):
        text = blocks[name]
        assert f"Rows and tables marked *{report.STALENESS_PATHS_ONLY_NOTE}*" in text and "not re-run" in text, name
        rows = [line for line in text.splitlines() if line.startswith("| ")]
        for line in rows:
            if any(f"]({f})" in line.split(" | ")[0] + line.split(" | ")[1] for f in report.STALENESS_PATHS_ONLY):
                assert report.STALENESS_PATHS_ONLY_NOTE in line, line
            if "](bench/results/jury_v3_judge_" in line:
                assert f"calibration answers: {report.STALENESS_PATHS_ONLY_NOTE}" in line, line
    rows = [c for c in evidence.claims(ROOT) if c["source"].split(" @ ")[0] in report.STALENESS_PATHS_ONLY
            or "jury_v3_judge_" in c["source"]]
    assert rows and all(report.STALENESS_PATHS_ONLY_CLAUSE in c["not_shown"] for c in rows)


def test_the_switch_and_the_triples_log_are_not_combined(env):
    """bench_log_triples reads the reranker's labels off result.hits, which no longer holds the chunks Tier 1 dropped."""
    gold, cfg, index, clusters = env
    with pytest.raises(ValueError, match="log_triples"):
        _retrieve(index, gold[0].question, replace(cfg, log_triples=True), StageTimer(), clusters, None)
