"""M54: hierarchical summaries, measured or retired. Pins, the cluster tree, the trees' shared structure, the collapsed
index, the node-to-file rule, P0b, H0 and the gate, the scorers, both bootstraps, the verdict and the outcome, the
one-look rule, the cache, the leakage checks and the rescore round trip. Everything runs on toy data with a fake LLM and
the hash embedder (no fixture or test-seed row other than the committed P0 is ever computed here)."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from app.eval import hier_arms as arms
from app.eval import hier_bar as bar
from app.eval import hier_gen as gen
from app.eval import hier_parse
from app.eval import hier_score as _hier_score
from app.eval import hier_spec as spec
from app.retrieval.types import Chunk

REAL_GOLD_OF_FN = _hier_score.gold_of

ROOT = Path(__file__).resolve().parents[2]
REAL_P0_REPRODUCTION = gen.p0_reproduction
REAL_GOLD_OF = REAL_GOLD_OF_FN
TOY_SEEDS = (9001, 9002)  # outside every milestone's seeds (M44 1-32, M47 101-104/201-202, M54 dev 1001-1002, test 501-524)


# ---------------------------------------------------------------- pins


def test_pins():
    assert spec.NUM_PREDICT == {"summary": 256, "answer": 256}
    assert spec.PRESENCE_PENALTY is None
    assert spec.PROMPTS["summary_system"] == "You are a helpful assistant."
    assert spec.PROMPTS["summary"] == "Write a summary of the following, including as many key details as possible: {context}:"
    assert spec.RAPTOR["reg_covar"] == 1e-6 and spec.RAPTOR["cap_chars"] == 14000 and spec.RAPTOR["threshold"] == 0.1
    assert (spec.RAPTOR["reduction_dimension"], spec.RAPTOR["layer_stop_nodes"], spec.RAPTOR["num_layers"], spec.RAPTOR["k_cap"]) == (10, 11, 5, 50)
    assert spec.BAR_CHANCES == 4 and spec.BAR_ARMS == ("H1", "H2")
    assert spec.TEST_SEEDS == tuple(range(501, 525)) and spec.DEV_SEEDS == (1001, 1002)
    assert spec.GMM_SENSITIVITY_SEEDS == (1, 2) and spec.RAPTOR["gmm_seed"] == 0
    assert spec.TARGET_CATEGORIES == ("aggregation", "comparative", "conditional", "multi_hop")
    assert set(spec.CONSTANT_TEMPLATES) == {"aggregation.ablations_listed", "multi_hop.fusion_module_in_headline_run"}
    assert spec.VARIANT_SCORING["cut_date"] == "2026-12-10" and spec.VARIANT_SCORING["min_corpora"] == 12
    assert spec.MODELS[spec.MODEL_TAG]["digest"] == "64ae5b1d651fb2709d5928ccb8dcfb4bb2cc9c2c8001ac34497e36a6cf905b59"
    assert spec.EMBEDDER["revision"] == "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
    assert spec.READER_N == 8 and spec.READER_CUT == 1200
    assert spec.row_name("P0") == "hybrid@bge-small"
    assert spec.BAR_CONDITIONS["R"][3] == ("variants-other", "P0", "not below zero")
    assert spec.BAR_CONDITIONS["A"][3] == ("fixture-sf", "P0", "not below zero")


def test_constant_templates_are_the_builders_constants_on_the_fixture():
    from bench.corpus.build import V1, build_gold

    meta: list[dict] = []
    qs = build_gold(V1, meta)
    target = {m["template"]: (q.id, m["constant_answer"]) for q, m in zip(qs, meta) if q.category in spec.TARGET_CATEGORIES}
    assert len(target) == 34  # one id per template in the target slice: the template unit is the question position
    for name, pin in spec.CONSTANT_TEMPLATES.items():
        assert target[name] == (pin["fixture_id"], True)
    assert [t for t, (_, const) in target.items() if const] == list(spec.CONSTANT_TEMPLATES)


def test_row_names_do_not_collide_with_committed_rows():
    """No row except P0 has the name of a row in a committed results file (P0 is the committed row on purpose)."""
    names = {spec.row_name(r) for r in spec.ROWS if r != "P0"}
    found = set()
    for path in (ROOT / "bench" / "results").glob("*.json"):
        if path.name.startswith("hier_"):
            continue
        text = path.read_text(errors="ignore")
        found |= {n for n in names if f'"{n}"' in text}
    assert found == set()


def test_overflowed_on_both_kinds():
    for kind in spec.KINDS:
        assert not spec.overflowed(8192 - 256, kind)
        assert spec.overflowed(8192 - 255, kind)
        assert not spec.overflowed(None, kind)


def test_options_and_cache_keys():
    assert spec.options("summary") == {"temperature": 0, "seed": 0, "num_predict": 256}
    assert spec.options("answer", 0) == {"temperature": 0, "seed": 0, "num_predict": 256, "presence_penalty": 0}
    d = spec.MODELS[spec.MODEL_TAG]["digest"]
    # a summary entry cannot answer a reader call with the same prompt text (the system string is in the key)
    assert spec.cache_key(d, "summary", "same") != spec.cache_key(d, "answer", "same")
    assert spec.cache_key(d, "summary", "same") != spec.cache_key(d, "summary", "same", 0)
    assert spec.cache_key(d, "summary", "a") != spec.cache_key(d, "summary", "b")


def test_get_text_and_summary_prompt_are_raptors():
    assert spec.get_text(["a\nb", "c"]) == "a b\n\nc\n\n"
    p = spec.summary_prompt(["x\ny"])
    assert p == "Write a summary of the following, including as many key details as possible: x y\n\n:"


def test_summary_cleaning():
    assert hier_parse.clean_summary("  Here is a summary:\nRuns 61 and 62 used fusion.  ") == "Runs 61 and 62 used fusion."
    assert hier_parse.clean_summary("Runs as of 2024:\nx") == "Runs as of 2024:\nx"  # a digit: not a preamble
    assert hier_parse.clean_summary("Summary:") == ""
    assert hier_parse.clean_summary(None) == ""
    assert hier_parse.clean_summary("one line only") == "one line only"


# ---------------------------------------------------------------- the cluster tree on toy embeddings


def _blobs(sizes, dim=12, seed=0, spread=0.02):
    rng = np.random.RandomState(seed)
    pts = []
    for j, n in enumerate(sizes):
        centre = np.zeros(dim)
        centre[j % dim] = 1.0
        pts.append(centre + spread * rng.randn(n, dim))
    return np.vstack(pts)


class _Leaf:
    def __init__(self, i, text):
        self.text = text
        self.path = f"f{i:02d}.txt"
        self.chunk_id = f"f{i:02d}.txt::c"


def _embed_from(vectors, texts):
    lookup = {t: v for t, v in zip(texts, vectors)}

    def embed(xs):
        return np.stack([lookup[x] if x in lookup else np.ones(vectors.shape[1]) * (len(x) % 7 + 1) for x in xs])
    return embed


def test_k_max_and_the_eligibility_rule_on_a_toy_layer():
    from app.graph.raptor import cluster_layer, k_max

    assert k_max(71, 10) == 6 and k_max(20, 10) == 1 and k_max(10000, 10) == 50
    # three tight groups of 30, 30 and 3: an unconstrained BIC choice can keep the group of 3 (under d + 1 = 11)
    x = _blobs([30, 30, 3])
    rec = cluster_layer(x, seed=0)
    assert rec["d"] == 10 and rec["k_max"] == 5
    sizes = rec["sizes"]
    assert all(min(sizes[str(k)]) >= 11 for k in rec["eligible"] if k > 1)
    assert rec["chosen_k"] in rec["eligible"]
    if rec["unconstrained_k"] != rec["chosen_k"]:
        assert min(sizes[str(rec["unconstrained_k"])]) < 11
    # soft membership: every point is in its argmax cluster
    for i, h in enumerate(rec["hard"]):
        assert i in rec["soft_members"][h]


def test_a_skipped_k_is_recorded_and_k1_failure_raises(monkeypatch):
    from app.graph import raptor

    real = raptor.fit_ks

    def fake(z, d, ks, seed, params=spec.RAPTOR):
        out = real(z, d, ks, seed, params)
        if 2 in out:
            out[2] = {"skipped": "did not converge"}
        return out

    monkeypatch.setattr(raptor, "fit_ks", fake)
    rec = raptor.cluster_layer(_blobs([30, 30, 11]), seed=0)
    assert rec["skipped"] == {"2": "did not converge"} and 2 not in rec["eligible"]

    def broken(z, d, ks, seed, params=spec.RAPTOR):
        return {k: {"skipped": "ValueError: singular"} for k in ks}

    monkeypatch.setattr(raptor, "fit_ks", broken)
    with pytest.raises(raptor.ClusteringError):
        raptor.cluster_layer(_blobs([30, 30, 11]), seed=0)


def test_soft_membership_threshold():
    from app.graph.raptor import soft_members

    probs = np.array([[0.85, 0.15], [0.95, 0.05], [0.1, 0.9]])
    assert soft_members(probs, 0.1) == [[0, 1, 2], [0, 2]]


def test_contiguous_split_is_the_fewest_groups():
    from app.graph.raptor import contiguous_groups

    assert contiguous_groups([5, 5, 5, 5], 10) == [[0, 1], [2, 3]]
    assert contiguous_groups([11, 1], 10) == [[0], [1]]
    assert contiguous_groups([3, 3, 3], 100) == [[0, 1, 2]]


def test_cluster_tree_layers_root_and_stop():
    from app.graph.raptor import build_cluster_tree

    x = _blobs([24, 24, 24])
    leaves = [_Leaf(i, f"leaf {i} text") for i in range(len(x))]
    calls = []

    def summarize(bodies):
        calls.append(len(bodies))
        return f"summary of {len(bodies)}"

    tree = build_cluster_tree(leaves, _embed_from(x, [lf.text for lf in leaves]), summarize, spec.RAPTOR, 0)
    layer1 = [n for n in tree.nodes if n.layer == 1]
    assert len(layer1) == tree.layers[0]["chosen_k"] >= 2
    assert tree.root == tree.nodes[-1].node_id and tree.nodes[-1].label == "corpus"
    assert tree.nodes[-1].members == [n.node_id for n in layer1]
    assert tree.stop.startswith("layer 1 has")
    assert [n.node_id for n in tree.nodes] == [f"n{i:03d}" for i in range(len(tree.nodes))]
    assert sorted({i for n in layer1 for i in n.descendant_leaves}) == list(range(len(leaves)))
    assert not tree.single_cluster()


def test_k1_is_the_root_and_the_cap_splits_an_oversized_k1_cluster():
    from app.graph.raptor import build_cluster_tree

    rng = np.random.RandomState(1)
    x = rng.randn(40, 12) * 0.01 + 1.0  # one tight blob: k = 1
    leaves = [_Leaf(i, f"leaf {i}") for i in range(40)]
    tree = build_cluster_tree(leaves, _embed_from(x, [lf.text for lf in leaves]), lambda b: "s", spec.RAPTOR, 0)
    assert tree.layers[0]["chosen_k"] == 1 and len(tree.nodes) == 1 and tree.nodes[0].label == "corpus"
    assert tree.root == "n000" and tree.single_cluster()
    # the same layer with a small cap: the k = 1 cluster is over it, so it is re-clustered or split; no single root
    params = {**spec.RAPTOR, "cap_chars": 120}
    tree2 = build_cluster_tree(leaves, _embed_from(x, [lf.text for lf in leaves]), lambda b: "s", params, 0)
    assert tree2.layers[0]["chosen_k"] == 1 and tree2.layers[0]["cap_events"]
    assert not tree2.single_cluster()
    assert tree2.nodes[-1].label == "corpus" and len([n for n in tree2.nodes if n.layer == 1]) >= 2


def test_an_omitted_summary_keeps_its_children_and_the_root_summarises_the_rest():
    from app.graph.raptor import build_cluster_tree

    x = _blobs([24, 24, 24])
    leaves = [_Leaf(i, f"leaf {i} text") for i in range(len(x))]
    seen = {"n": 0}

    def summarize(bodies):
        seen["n"] += 1
        return None if seen["n"] == 1 else "body"

    tree = build_cluster_tree(leaves, _embed_from(x, [lf.text for lf in leaves]), summarize, spec.RAPTOR, 0)
    assert tree.omitted == ["n000"]
    assert "n000" not in tree.nodes[-1].members


# ---------------------------------------------------------------- toy corpora through the real loader


def _fake_post(payload_log=None):
    def post(base, payload):
        if payload_log is not None:
            payload_log.append(payload)
        p = payload["prompt"]
        h = hashlib.sha256((p + str(payload.get("system")) + json.dumps(payload["options"], sort_keys=True)).encode()).hexdigest()
        if payload.get("system"):
            reply = f"Here is a summary:\nThe files list runs {int(h[:2], 16)} and {int(h[2:4], 16)}."
        else:
            reply = f"{int(h[:1], 16)} [x:0-1]"
        return {"response": reply, "prompt_eval_count": len(p) // 4 + (8 if payload.get("system") else 0), "eval_count": 30,
                "done_reason": "stop"}, None
    return post


def _toy_root(tmp: Path) -> Path:
    root = tmp / "root"
    for d in ("bench/gold", "bench/hier", "bench/results"):
        (root / d).mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "bench/gold/questions.jsonl", root / "bench/gold/questions.jsonl")
    return root


def _build_toy(tmp: Path, seeds=TOY_SEEDS, post=None, embedder=None):
    from app.retrieval.embedders import HashEmbedder

    work = tmp / "work"
    root = _toy_root(tmp)
    gen.write_corpora(seeds, work / "corpora")
    emb = embedder or HashEmbedder()
    for seed in seeds:
        corpus = f"{seed:04d}"
        cache = gen.PromptRecordingCache(work / "cache" / "variants" / f"{corpus}.jsonl", dataset="variants", corpus=corpus, job="1", gpu="toy",
                                         code_sha="x", post=post or _fake_post(), base_url="http://fake")
        gen.build_corpus(root, "variants", corpus, work / "corpora" / f"variant_{seed:04d}" / "bench/corpus/files", gen.variant_questions(seed), emb,
                         cache, work / "out")
    return root, work


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("m54toy")
    root, work = _build_toy(tmp)
    gen.merge(root, work, datasets=("variants",))
    return root, work


def test_the_guarded_loader_refuses_a_stray_file_and_never_reads_the_gold(tmp_path):
    from app.rl.corpora import write_variants

    write_variants([9003], tmp_path)
    files = tmp_path / "variant_9003" / "bench" / "corpus" / "files"
    leaves, _ = arms.load_leaves(files)
    assert {c.path for c in leaves} == set(arms.manifest_paths(files))
    assert not any("questions.jsonl" in c.path or "MANIFEST" in c.path for c in leaves)
    (files / "stray.txt").write_text("a file the MANIFEST does not list\n")
    with pytest.raises(arms.LeafLoaderError):
        arms.load_leaves(files)


def test_no_gold_sentinel_reaches_a_leaf_prompt_or_summary(tmp_path):
    """Leakage risk 1: sentinel answers, categories, paths and template names in the gold file and in the questions never
    reach a leaf, a prompt or a summary (the driver's real loader on the real on-disk layout, fake LLM)."""
    from app.retrieval.embedders import HashEmbedder
    from app.rl.corpora import write_variants

    write_variants([9004], tmp_path / "corpora")
    vroot = tmp_path / "corpora" / "variant_9004"
    gold = vroot / "bench" / "gold" / "questions.jsonl"
    rows = [json.loads(x) for x in gold.read_text().splitlines() if x.strip()]
    for r in rows:
        r.update(answer="SENTINELANSWER", category="aggregation", relevant_paths=["SENTINELPATH/x.txt"], notes="SENTINELTEMPLATE")
    gold.write_text("".join(json.dumps(r) + "\n" for r in rows))
    log: list[dict] = []
    qs = [gen.Q(q.id, q.text, "aggregation", "SENTINELTEMPLATE") for q in gen.variant_questions(9004)][:6]
    cache = gen.PromptRecordingCache(tmp_path / "cache.jsonl", dataset="variants", corpus="9004", job="1", gpu="toy", code_sha="x",
                                     post=_fake_post(log), base_url="http://fake")
    out = gen.build_corpus(_toy_root(tmp_path), "variants", "9004", vroot / "bench/corpus/files", qs, HashEmbedder(), cache, tmp_path / "out")
    blob = json.loads((tmp_path / "out" / "variants" / "9004.json").read_text())
    text = json.dumps(log) + json.dumps(blob["summaries"])
    assert out.complete and log
    assert "SENTINEL" not in text


def test_trees_do_not_depend_on_the_questions(tmp_path):
    """Leakage risk 2: the tree build twice with different question sets gives identical prompts, keys and trees."""
    from app.retrieval.embedders import HashEmbedder
    from app.rl.corpora import write_variants

    write_variants([9005], tmp_path / "corpora")
    files = tmp_path / "corpora" / "variant_9005" / "bench/corpus/files"
    qs = gen.variant_questions(9005)
    results = []
    for k, subset in enumerate((qs[:5], qs[40:47])):
        log: list[dict] = []
        cache = gen.PromptRecordingCache(tmp_path / f"c{k}.jsonl", dataset="variants", corpus="9005", job="1", gpu="toy", code_sha="x",
                                         post=_fake_post(log), base_url="http://fake")
        gen.build_corpus(_toy_root(tmp_path / f"r{k}"), "variants", "9005", files, subset, HashEmbedder(), cache, tmp_path / f"out{k}")
        blob = json.loads((tmp_path / f"out{k}" / "variants" / "9005.json").read_text())
        results.append(([p["prompt"] for p in log if p.get("system")], [s["key"] for s in blob["summaries"]],
                        {n: t["tree_sha256"] for n, t in blob["trees"].items()}))
    assert results[0] == results[1]


def test_shared_tree_objects_and_tree_hashes(toy):
    root, work = toy
    blob = json.loads((work / "out" / "variants" / "9001.json").read_text())
    assert set(blob["trees"]) == {"path", "cluster"}
    # K2 and H4 sit on H2's tree object, K1 on H1's: one tree per family, one sha each
    leaves, _ = arms.load_leaves(work / "corpora" / "variant_9001" / "bench/corpus/files")
    pt = arms.path_tree(leaves)
    assert pt.sha256() == blob["trees"]["path"]["tree_sha256"]
    texts = arms.row_texts({"path": pt}, leaves, {})
    assert set(texts["H1"]) == set(texts["K1"]) == {n.node_id for n in pt.nodes}


def test_summary_nodes_are_opaque_chunks():
    leaves = [Chunk("configs/a.yaml::1", "configs/a.yaml", "lr: 1e-4", 0, 8), Chunk("logs/b.log::1", "logs/b.log", "rmse 0.05", 0, 9)]
    pt = arms.path_tree(leaves)
    chunks = arms.summary_chunks(pt, arms.paths_texts(pt))
    for c in chunks:
        assert re.fullmatch(r"__hier__/path/n\d{3}", c.path) and c.chunk_id == c.path
        assert c.start_byte == 0 and c.end_byte == len(c.text.encode("utf-8"))
        assert not c.metadata.get("search_context")
    assert [c.text for c in chunks][-1] == "corpus: configs/a.yaml logs/b.log"
    assert arms.paths_texts(pt)["n000"] == "configs/a.yaml: configs/a.yaml"


def test_collapsed_index_order_and_tie_order_through_retrieve():
    from app.retrieval.embedders import HashEmbedder

    leaves = [Chunk(f"f{i}.txt::1", f"f{i}.txt", "alpha beta", 0, 10) for i in range(3)]
    pt = arms.path_tree(leaves)
    nodes = arms.summary_chunks(pt, {n.node_id: "alpha beta" for n in pt.nodes})
    memo = arms.MemoEmbedder(HashEmbedder())
    index = arms.collapsed_index(leaves, nodes, memo)
    assert [c.chunk_id for c in index.chunks] == [c.chunk_id for c in leaves] + [c.chunk_id for c in nodes]
    hits = arms.ranked(index, "alpha beta", memo.query_vector("alpha beta"))
    # every unit has the same text: equal BM25 and dense scores, so the fused ties keep rrf_score_map's insertion order
    assert [h.chunk.chunk_id for h in hits] == [c.chunk_id for c in index.chunks]


def test_node_to_file_rule_and_its_rederivation():
    table = {"files": ["a", "b", "c", "d"],
             "nodes": [{"ref": "a1", "leaf": True, "file": 0}, {"ref": "b1", "leaf": True, "file": 1}, {"ref": "c1", "leaf": True, "file": 2},
                       {"ref": "S", "leaf": False, "files": [0, 2, 3]}, {"ref": "T", "leaf": False, "files": [1]}]}
    # S at rank 1: its files by best leaf rank (c at 2, a at 3), then d by path; then the leaves skip what is listed
    files, by_path = arms.expand([3, 2, 0, 1], table)
    assert files == ["c", "a", "d", "b"] and by_path == 1
    assert arms.expand([0, 4, 1], table) == (["a", "b"], 0)
    assert arms.expand(list(range(5)), table, depth=2) == (["a", "b"], 0)
    assert bar.retrieval_scores([3, 2, 0, 1], table, ["d"])["ndcg@10"] == pytest.approx(1 / np.log2(4))


def _hits(texts, prefix="f"):
    return [arms.hit(Chunk(f"{prefix}{i}::1", f"{prefix}{i}.txt", t, 0, len(t)), i + 1) for i, t in enumerate(texts)]


def test_p0b_fill_m():
    p0 = _hits(["x" * 50] * 60)
    prompt, info = arms.fill_prompt("q", p0, p0)
    assert info["m"] == 8 and prompt == arms.reader_prompt("q", p0)  # the arm's prompt equals P0's: P0b is P0
    short = _hits(["y"] * 8, prefix="s")
    _, info = arms.fill_prompt("q", short, p0)
    assert info["m"] < 8
    long_arm = _hits(["z" * 1200] * 8, prefix="z")
    _, info = arms.fill_prompt("q", long_arm, p0)
    assert info["m"] == 50 and info["budget_not_reached"]


def test_h0_routes_and_the_gate():
    assert arms.h0_level("what learning rate did run 47 use") == "chunk"
    assert arms.h0_level("give me an overview of this folder") == "corpus"
    assert arms.gate_fires("how many runs used fusion")
    assert not arms.gate_fires("what learning rate did run 47 use")


def test_h0_equals_p0_when_route_level_says_chunk(toy):
    root, work = toy
    blob = json.loads((work / "out" / "variants" / "9001.json").read_text())
    assert set(blob["h0_levels"].values()) == {"chunk"}
    assert blob["rankings"]["H0"] == blob["rankings"]["P0"]
    g1 = [blob["rankings"]["H1" if blob["gate"][q] else "P0"][i] for i, q in enumerate(blob["ids"])]
    assert blob["rankings"]["G1"] == g1


def test_llm_rows_do_not_use_the_extractive_summary(tmp_path, monkeypatch):
    """Leakage risk 9 (no silent fallback): with extractive_summary raising, the LLM trees and rows still build."""
    from app.graph import hierarchy
    from app.retrieval.embedders import HashEmbedder
    from app.rl.corpora import write_variants

    write_variants([9006], tmp_path / "corpora")
    leaves, _ = arms.load_leaves(tmp_path / "corpora" / "variant_9006" / "bench/corpus/files")
    pt = arms.path_tree(leaves)

    def boom(*a, **k):
        raise AssertionError("extractive_summary called")

    monkeypatch.setattr(hierarchy, "extractive_summary", boom)
    from app.graph.raptor import build_cluster_tree

    memo = arms.MemoEmbedder(HashEmbedder())
    ct = build_cluster_tree(leaves, memo.encode, lambda b: "a body", spec.RAPTOR, 0)
    tree = arms.cluster_tree(ct, leaves)
    texts = arms.llm_texts(tree, {n.node_id: n.body for n in ct.nodes})
    idx = arms.collapsed_index(leaves, arms.summary_chunks(tree, texts), memo)
    assert len(idx.chunks) == len(leaves) + len(tree.nodes)
    assert arms.llm_texts(pt, {n.node_id: "b" for n in pt.nodes})


# ---------------------------------------------------------------- answer scorers


def test_answer_labels():
    s = bar.answer_scores("Five runs [a:0-1]", "ok", "5", "how many runs used fusion")
    assert (s["em"], s["e0"], s["e1"]) == (0, 0, 1)
    s = bar.answer_scores("5 [a:0-1]", "ok", "5", "how many runs used fusion")
    assert (s["em"], s["e0"], s["e1"], s["e2"]) == (1, 1, 1, 1)
    # bounded match credits a list that contains the gold; E2 reads the first number not in the question
    s = bar.answer_scores("Runs 3, 5 and 8 used 2 pairs", "ok", "5", "how many runs used 2 pairs")
    assert s["em"] == 1 and s["e2"] == 0 and s["n_numbers"] == 4
    s = bar.answer_scores("dinov2 [a:0-1]", "ok", "dinov2", "which encoder")
    assert s["em"] == 1 and s["e2"] == 1 and s["e2_fallback"] == 1
    for reply, status in (("NOT IN SOURCES", "ok"), ("", "ok"), ("5", "failed"), ("5", "overflowed")):
        s = bar.answer_scores(reply, status, "5", "how many")
        assert s["em"] == s["e0"] == s["e1"] == s["e2"] == 0
    s = bar.answer_scores("runs 61 and 62", "ok", "61, 62", "which runs")
    assert s["all_parts"] == 1 and bar.answer_scores("run 61", "ok", "61, 62", "which runs")["all_parts"] == 0


# ---------------------------------------------------------------- the bootstraps and the word


def test_fixture_interval_is_stats_paired_bootstrap():
    from app.eval.stats import paired_delta_ci, resample_indices

    a = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1]
    b = [0, 0, 1, 0, 0, 1, 0, 0, 1, 0]
    raw = bar.fixture_interval([x - y for x, y in zip(a, b)])
    d, lo, hi = paired_delta_ci(a, b, resample_indices(10))
    assert (raw["delta_raw"], raw["lo_raw"], raw["hi_raw"]) == (d, lo, hi)
    assert raw["lo_bonf_raw"] <= raw["lo_raw"] and raw["hi_bonf_raw"] >= raw["hi_raw"]


def test_two_way_bootstrap_draw_order_and_known_answers():
    # a constant delta: every replicate is that constant
    out = bar.two_way_interval([0.5] * 6, [0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1], 3, 2)
    assert out["delta_raw"] == 0.5 and out["lo_raw"] == 0.5 and out["hi_raw"] == 0.5 and out["n_zero_weight_replicates"] == 0
    # the draw order: units first, then corpora, from one RandomState(0)
    rng = np.random.RandomState(0)
    u = rng.randint(0, 3, size=(2000, 3))
    c = rng.randint(0, 2, size=(2000, 2))
    d = np.array([1.0, 0.0, 2.0, 0.0, 3.0, 0.0])
    units, corpora = [0, 0, 1, 1, 2, 2], [0, 1, 0, 1, 0, 1]
    stats = []
    for b in range(2000):
        wu, wc = np.bincount(u[b], minlength=3), np.bincount(c[b], minlength=2)
        w = np.array([wu[x] * wc[y] for x, y in zip(units, corpora)], dtype=float)
        stats.append((w * d).sum() / w.sum())
    lo, hi = np.percentile(stats, [2.5, 97.5])
    got = bar.two_way_interval(list(d), units, corpora, 3, 2)
    assert got["lo_raw"] == pytest.approx(lo, abs=1e-12) and got["hi_raw"] == pytest.approx(hi, abs=1e-12)
    assert got["delta_raw"] == pytest.approx(1.0)


def test_a_zero_weight_replicate_is_dropped_and_counted():
    # only unit 0 in corpus 0 has a cell: a replicate that draws neither has no statistic
    out = bar.two_way_interval([1.0], [0], [0], 2, 2)
    assert out["n_zero_weight_replicates"] > 0 and out["lo_raw"] == out["hi_raw"] == 1.0


def test_verdict_word_display_and_structural_tie():
    assert bar.verdict_word(1e-9, 0.2) == "above zero"
    assert bar.verdict_word(0.0, 0.2) == "covers zero"
    assert bar.verdict_word(-0.2, -1e-9) == "below zero"
    assert bar.display_word("covers zero") == "covers zero: not shown at this n"
    assert bar.display_word("covers zero", structural_tie=True) == "structural tie (k = 1)"
    assert bar.display_word("above zero", structural_tie=True) == "above zero"
    assert bar.fmt_bound(4e-05) == "+4.0e-05" and bar.fmt_bound(0.01234) == "+0.0123"


# ---------------------------------------------------------------- chances and the outcome on toy verdicts


def _blob_with(words: dict, *, dataset: str, n_corpora: int = 24, bonf: dict | None = None, e: dict | None = None, extra=None):
    """A results blob whose comparisons give `words[(scope, row, other, metric, population)]`."""
    scopes: dict[str, dict] = {}
    for (scope, row, other, metric, pop), word in words.items():
        block = {"row": row, "other": other, "metric": metric, "population": pop, "kind": "bar", "word": word, "delta": 0.01,
                 "lo": 0.0, "hi": 0.02, "lo_raw": 0.001, "hi_raw": 0.02, "word_bonferroni4": (bonf or {}).get((scope, row, other), word)}
        scopes.setdefault(scope, {"comparisons": []})["comparisons"].append(block)
    for (scope, row, other, metric, pop), word in (e or {}).items():
        scopes.setdefault(scope, {"comparisons": []})["comparisons"].append(
            {"row": row, "other": other, "metric": metric, "population": pop, "kind": "sensitivity", "word": word})
    blob = {"scopes": scopes, "n_corpora": n_corpora, "h0_fired": {"variants": {"fired": 0, "n": 816}}}
    blob.update(extra or {})
    return blob


def _all_bar_words(word_v="above zero", word_f="covers zero", nh="covers zero", arm_words=None):
    v, f = {}, {}
    for arm in spec.BAR_ARMS:
        for role in ("R", "A"):
            m = spec.METRIC[role]
            for scope, ref, _ in spec.BAR_CONDITIONS[role]:
                other = "P0" if ref == "P0" else spec.CONTROL[(arm, role)]
                w = (arm_words or {}).get((arm, role, scope)) or (word_v if scope in ("variants",) else word_f)
                (v if scope.startswith("variants") else f)[(scope, arm, other, m, role)] = w
        f[("fixture-other", arm, "P0", "ndcg@10", "R")] = nh
    return v, f


def _no_digit_outside_code(text: str) -> bool:
    """test_plan_status's NUMBER rule: no typed number outside inline code ("M54" and "qwen3.5:27b" are not numbers)."""
    number = re.compile(r"(?<![\w.@#/+\-:=~])\d+(?:[.,]\d+)*(?![\w])")
    bare = re.sub(r"`[^`]*`|\]\([^)]*\)|\bTier \d\b", " ", text)
    return not number.findall(bare)


def test_outcome_pass_branch_and_clauses():
    v, f = _all_bar_words()
    blobs = {"variants": _blob_with(v, dataset="variants", bonf={("variants", "H2", "P0"): "covers zero"},
                                    e={("variants", "H1", "P0", "e1", "A"): "covers zero"}),
             "fixture": _blob_with(f, dataset="fixture")}
    out = bar.plan_outcome(blobs)
    assert out["word"] == "measured" and out["k"] == 4
    assert out["plan"].startswith("measured: `hybrid+hier[extractive]@bge-small` (extractive summaries as built")
    assert "four of four declared (arm, role) chances pass" in out["plan"] and "4 of 4 declared" in out["readme"]
    assert spec.PROVENANCE_QUALIFIER in out["plan"]
    assert any(c.startswith("at the Bonferroni width over the four chances, `variants-target:hybrid+raptor[qwen3.5-27b]@bge-small`")
               for c in out["clauses"])
    assert any(c.startswith("under number words read as digits the word for `variants-target:em:hybrid+hier[extractive]@bge-small`")
               for c in out["clauses"])
    assert spec.OUTCOME["router_none"] in out["clauses"]
    assert any(c.startswith("outside its role: `fixture-other:") for c in out["clauses"])
    assert _no_digit_outside_code(out["plan"])
    for clause in out["clauses"]:
        assert clause in out["plan"]


def test_outcome_not_adopted_and_chance_states():
    v, f = _all_bar_words(word_v="covers zero")
    out = bar.plan_outcome({"variants": _blob_with(v, dataset="variants"), "fixture": _blob_with(f, dataset="fixture")})
    assert out["word"] == "measured, not adopted, labelled a demo" and set(out["states"].values()) == {"fails"}
    assert "(none of four declared chances)" in out["plan"] and "(0 of 4 declared chances)" in out["readme"]
    assert _no_digit_outside_code(out["plan"])
    assert bar.chance_state(["above zero", "above zero", "covers zero", "covers zero"], ["above zero", "above zero", "not below zero", "not below zero"]) == "passes"
    assert bar.chance_state(["above zero", None, "below zero", None], ["above zero"] * 2 + ["not below zero"] * 2) == "fails"
    assert bar.chance_state(["above zero", None, "covers zero", None], ["above zero"] * 2 + ["not below zero"] * 2) == "open"


def test_outcome_open_branch_with_fewer_than_twelve_corpora():
    v, f = _all_bar_words()
    out = bar.plan_outcome({"variants": _blob_with(v, dataset="variants", n_corpora=11), "fixture": _blob_with(f, dataset="fixture")})
    assert out["word"] == "measured in part, bar open" and out["j"] == 4
    assert "four of four declared chances are open" in out["plan"]
    assert any("variants not measured (fewer than twelve corpora at the cut)" in c for c in out["clauses"])
    assert _no_digit_outside_code(out["plan"])


def test_outcome_not_measured_and_a_failed_no_harm_leg_and_a_loss_outside():
    out = bar.plan_outcome({}, not_measured_reason="the probe stopped (see NOTES)")
    assert out["word"] == "labelled a demo, not measured" and out["plan"].startswith("labelled a demo, not measured: the probe stopped")
    v, f = _all_bar_words(nh="below zero", arm_words={("H1", "R", "variants-other"): "below zero"})
    out = bar.plan_outcome({"variants": _blob_with(v, dataset="variants"), "fixture": _blob_with(f, dataset="fixture")})
    assert "`hybrid+hier[extractive]@bge-small` fails role R on its no-harm condition" in out["clauses"]
    assert any(c.startswith("with a recorded loss outside its role:") for c in out["clauses"])
    assert out["states"]["H1/R"] == "fails" and out["k"] == 3 and "three of four" in out["plan"]


def test_outcome_attempt_and_structural_tie_clauses():
    v, f = _all_bar_words()
    v2 = dict(v)
    v2[("variants", "H2", "P0", "ndcg@10", "R")] = "covers zero"
    first = {"variants": _blob_with(v, dataset="variants"), "fixture": _blob_with(f, dataset="fixture")}
    second = {"variants": _blob_with(v2, dataset="variants", extra={"single_cluster_all": True}), "fixture": _blob_with(f, dataset="fixture")}
    out = bar.plan_outcome(second, attempts={1: first, 2: second})
    assert any(c.endswith("covers zero (attempt two; attempt one: above zero)") for c in out["clauses"])
    assert "routing by the cluster tree is a structural tie (a single-cluster tree on every corpus)" in out["clauses"]
    assert any("(k = 1 on every corpus)" in c for c in out["readme_clauses"])
    assert _no_digit_outside_code(out["plan"])


def test_withheld_fixture_cells_are_missing():
    v, f = _all_bar_words()
    out = bar.plan_outcome({"variants": _blob_with(v, dataset="variants"),
                            "fixture": _blob_with(f, dataset="fixture", extra={"reproduction": {"withheld": True}})})
    assert out["states"]["H1/R"] == "open"
    assert any("withheld" in c for c in out["clauses"])


# ---------------------------------------------------------------- the round trip: merge, score, rescore, audit


def test_one_look_refusal_and_the_scoring_run_log(toy, monkeypatch):
    from app.eval import hier_score as sc

    root, _ = toy
    ok, corpora, why = sc.may_score_variants(["0501", "0502"], date(2026, 12, 1))
    assert not ok and "refused" in why
    ok, corpora, why = sc.may_score_variants(["0501", "0502", "0504"], date(2026, 12, 10))
    assert ok and corpora == ["0501", "0502"]
    monkeypatch.setattr(spec, "TEST_SEEDS", (*TOY_SEEDS, 9010))
    with pytest.raises(SystemExit):  # one toy seed not merged and the cut not come: refused
        sc.score(root, "variants", today=date(2026, 12, 1))
    monkeypatch.setattr(spec, "TEST_SEEDS", TOY_SEEDS)
    blob, side = sc.score(root, "variants", today=date(2026, 12, 1))  # all toy corpora merged: allowed before the cut
    log = json.loads((root / "bench/hier/declaration.json").read_text())["scoring_runs"]
    assert log[-1]["seeds"] == ["9001", "9002"] and log[-1]["attempt"] == spec.ATTEMPT


def test_rescore_round_trip_and_no_network(toy, monkeypatch):
    import urllib.request

    from app.eval import hier_score as sc

    root, _ = toy
    monkeypatch.setattr(spec, "TEST_SEEDS", TOY_SEEDS)

    def no_network(*a, **k):
        raise AssertionError("scoring opened a URL")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    blob, side = sc.score(root, "variants", today=date(2026, 12, 1))
    sc.write(root, "variants", blob, side)
    checked, problems = bar.rescore(root)
    assert checked == 1 and problems == []
    assert sc.rescore_display(root) == (1, [])
    assert blob["n_intervals_display"] == sum(len(s["display_comparisons"]) for s in blob["scopes"].values()) > 0
    assert blob["n_intervals"]["bar"] >= 1 and blob["outcome"]["word"]
    # a changed stored word is found
    path = root / bar.RESULTS["variants"]
    data = json.loads(path.read_text())
    c = data["scopes"]["variants"]["comparisons"][0]
    c["word"] = "above zero" if c["word"] != "above zero" else "below zero"
    path.write_text(json.dumps(data))
    assert bar.rescore(root)[1]
    sc.write(root, "variants", blob, side)


def test_design_findings_read_beir_from_the_data_dir_and_state_what_they_do_not_show(tmp_path):
    """hier_design.json: the SciFact/FiQA figures come from the BEIR data directory passed in (the Makefile's
    BEIR_DATA_DIR, default bench/external), never from a path typed into the code; without the files the exclusion is
    stated without figures; the file states what it does not show."""
    from app.eval import hier_design as hd

    source = (ROOT / "app" / "eval" / "hier_design.py").read_text()
    assert "/nfs/" not in source and "mnt_work" not in source
    assert "--data-dir $(BEIR_DATA_DIR)" in (ROOT / "Makefile").read_text().split("hier-design-findings:", 1)[1].split("\n\n", 1)[0]
    d = tmp_path / "beir" / "scifact"
    (d / "qrels").mkdir(parents=True)
    (d / "corpus.jsonl").write_text("".join(json.dumps({"_id": str(i), "title": "t", "text": "one two three"}) + "\n" for i in range(4)))
    (d / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\nq1\t0\t1\nq1\t1\t1\nq2\t2\t1\n")
    out = hd.beir_exclusion(ROOT, tmp_path / "beir")
    assert out["scifact"]["documents"] == 4 and out["scifact"]["test_queries"] == 2 and out["scifact"]["relevant_pairs"] == 3
    assert out["fiqa"] == {"figures": "not on disk; the exclusion is stated without figures"}
    assert str(tmp_path) not in json.dumps(out)
    assert hd.beir_exclusion(ROOT, tmp_path / "absent")["scifact"]["figures"].startswith("not on disk")
    assert hd.DOES_NOT_SHOW and all(isinstance(x, str) and x for x in hd.DOES_NOT_SHOW)


def test_generation_facts_count_node_records_requests_and_prompts_apart(toy):
    """The audit's generation block names its units: tree-node records, requests (distinct (corpus, key) pairs, one call
    each) and distinct prompts are separate counts, truncation is given per tree and level in node records and in
    requests, and latency is keyed per GPU type with keys a prose citation can point at."""
    import gzip

    from app.eval.hier_tools import generation_facts, gpu_slug

    root, _ = toy
    g = generation_facts(root)["datasets"]["variants"]
    with gzip.open(root / "bench" / "hier" / "summaries.jsonl.gz", "rt", encoding="utf-8") as fh:
        ss = [json.loads(x) for x in fh if x.strip()]
    s = g["summaries"]
    assert s["node_records"] == len(ss) == sum(t["nodes"] for t in s["by_tree"].values())
    assert s["requests"] == len({(x["corpus"], x["key"]) for x in ss}) and s["distinct_prompts"] == len({x["key"] for x in ss})
    for t in s["by_tree"].values():
        assert t["nodes"] == sum(lv["nodes"] for lv in t["by_level"].values()) and t["requests"] <= t["nodes"]
    assert set(s["by_tree"]) == {"path", "cluster"}
    for row in g["answers"]["by_row"].values():
        assert row["answers"] == sum(x["answers"] for x in row["by_gpu"].values())
        assert all(re.fullmatch(r"[a-z0-9-]+", k) for k in row["by_gpu"])
    assert gpu_slug("Quadro RTX 8000") == "quadro-rtx-8000" and gpu_slug("NVIDIA A40") == "nvidia-a40"
    assert "determinism" not in g or g["determinism"]["corpora"] == len(TOY_SEEDS)  # the fake LLM re-issues nothing


def test_the_committed_sidecar_check_allows_a_last_bit_but_no_word_or_real_move(toy, monkeypatch):
    """per_question.differences (the CI-run committed-sidecar test) re-derives the M54 files at hier_bar's 1e-12 float
    tolerance: the variants' two-way bootstrap multiplies matrices through OpenBLAS, whose dgemm kernel depends on the CPU,
    so a raw bound may differ in its last bit on another CPU. A moved bound beyond 1e-12, or any changed word, is still a
    difference (`make hier-rescore` stays exact, with the kernel pinned)."""
    import copy

    from app.eval import hier_score as sc
    from app.eval.per_question import differences

    root, _ = toy
    monkeypatch.setattr(spec, "TEST_SEEDS", TOY_SEEDS)
    blob, side = sc.score(root, "variants", today=date(2026, 12, 1), log=False)
    blob = json.loads(json.dumps(blob))
    assert differences(blob, side) == []
    i = next(i for i, c in enumerate(blob["scopes"]["variants"]["comparisons"]) if isinstance(c.get("lo_raw"), float) and c["lo_raw"] != 0.0)

    def edited(change):
        out = copy.deepcopy(blob)
        change(out["scopes"]["variants"]["comparisons"][i])
        return out

    assert differences(edited(lambda c: c.update(lo_raw=float(np.nextafter(c["lo_raw"], 1.0)))), side) == []
    assert differences(edited(lambda c: c.update(lo_raw=c["lo_raw"] + 1e-6)), side)
    assert differences(edited(lambda c: c.update(word="above zero" if c["word"] != "above zero" else "below zero")), side)


def _toy_copy_without(src: Path, dst: Path, *, drop_ranking=lambda r: False, drop_answer=lambda a: False) -> Path:
    """A copy of a toy root whose bench/hier rankings or answers lack the records the predicates select."""
    import gzip

    shutil.copytree(src, dst)
    for name, drop in (("rankings.jsonl.gz", drop_ranking), ("answers.jsonl.gz", drop_answer)):
        path = dst / "bench" / "hier" / name
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            rows = [json.loads(x) for x in fh if x.strip()]
        with gzip.open(path, "wt", encoding="utf-8") as fh:
            fh.writelines(json.dumps(r) + "\n" for r in rows if not drop(r))
    return dst


def test_a_missing_ranking_or_answer_stops_the_scoring_run_and_lists_it(toy, tmp_path, monkeypatch):
    """Pipeline, step 3 (Score): "A missing row or call stops the run and lists it." A ranking missing for one corpus, a row
    missing on every corpus (which no present-row list would notice) and one missing answer each stop the run, by name,
    before any value is computed; the complete toy root scores."""
    from app.eval import hier_score as sc

    root, _ = toy
    monkeypatch.setattr(spec, "TEST_SEEDS", TOY_SEEDS)
    assert sc.missing_records(root, "variants") == []
    one = _toy_copy_without(root, tmp_path / "one", drop_ranking=lambda r: (r["corpus"], r["row"]) == ("9002", "K1"))
    with pytest.raises(SystemExit, match=r"9002 ranking K1"):
        sc.score(one, "variants", today=date(2026, 12, 1), log=False)
    every = _toy_copy_without(root, tmp_path / "every", drop_ranking=lambda r: r["row"] == "G2")
    with pytest.raises(SystemExit, match=r"9001 ranking G2"):
        sc.sidecar_from_hier(every, "variants")
    qid = next(q.id for q in sc.gold_of(root, "variants", "9001")[0] if q.category in spec.TARGET_CATEGORIES)  # a reader question
    gone = _toy_copy_without(root, tmp_path / "answer", drop_answer=lambda a: (a["corpus"], a["row"], a["qid"]) == ("9001", "W", qid))
    with pytest.raises(SystemExit, match=rf"9001 answer W {qid}\b"):
        sc.sidecar_from_hier(gone, "variants")


def test_cache_miss_stops_and_entries_do_not_cross(tmp_path):
    cache = gen.Cache(tmp_path / "a.jsonl", dataset="variants", corpus="9001", job="1", gpu="toy", code_sha="x")
    with pytest.raises(RuntimeError):
        cache.get("answer", "a prompt")
    c1 = gen.Cache(tmp_path / "b.jsonl", dataset="variants", corpus="9001", job="1", gpu="toy", code_sha="x", post=_fake_post(), base_url="u")
    s = c1.get("summary", "same text")
    a = c1.get("answer", "same text")
    assert s["key"] != a["key"] and s["kind"] == "summary" and a["kind"] == "answer"
    other = gen.Cache(tmp_path / "c.jsonl", dataset="variants", corpus="9002", job="1", gpu="toy", code_sha="x")
    assert other.done == {}  # one log per corpus


def test_a_failed_call_is_retried_once_by_the_next_job_then_final(tmp_path):
    def down(base, payload):
        return None, "URLError: refused"

    c = gen.Cache(tmp_path / "x.jsonl", dataset="variants", corpus="9001", job="1", gpu="toy", code_sha="x", post=down, base_url="u")
    gen.RETRIES, saved = 0, gen.RETRIES
    try:
        with pytest.raises(gen.RetryLater):
            c.get("answer", "p")
        with pytest.raises(gen.RetryLater):  # failed in this job already
            c.get("answer", "p")
        c2 = gen.Cache(tmp_path / "x.jsonl", dataset="variants", corpus="9001", job="2", gpu="toy", code_sha="x", post=down, base_url="u")
        e = c2.get("answer", "p")
        assert e["final_failure"] and gen.call_status(e) == "failed"
    finally:
        gen.RETRIES = saved


def test_audit_binds_every_answer_to_its_ranking(toy):
    from app.eval import hier_tools

    root, work = toy
    problems = hier_tools.audit_prompts(root, work / "corpora", datasets=("variants",))
    assert problems == []


def test_reproduction_on_a_fake_llm_is_deterministic(tmp_path):
    r1, w1 = _build_toy(tmp_path / "a", seeds=(9001,))
    r2, w2 = _build_toy(tmp_path / "b", seeds=(9001,))
    b1 = json.loads((w1 / "out" / "variants" / "9001.json").read_text())
    b2 = json.loads((w2 / "out" / "variants" / "9001.json").read_text())
    assert b1["rankings"] == b2["rankings"] and b1["ranking_sha256"] == b2["ranking_sha256"]
    assert [a["key"] for a in b1["answers"]] == [a["key"] for a in b2["answers"]]


def test_every_row_of_the_results_file_appears_in_the_readme_block(toy, monkeypatch):
    from app.eval import hier_score as sc
    from app.eval.evidence import _hier_claims
    from app.eval.report import hier_summaries_table

    root, _ = toy
    monkeypatch.setattr(spec, "TEST_SEEDS", TOY_SEEDS)
    blob, side = sc.score(root, "variants", today=date(2026, 12, 1), log=False)
    sc.write(root, "variants", blob, side)
    text = hier_summaries_table(root)
    for row in blob["rows"]:
        assert f"`{spec.row_name(row)}`" in text, row
    assert blob["outcome"]["readme"] in text
    rows = _hier_claims(root)  # an open chance (fewer than twelve toy corpora) gives no evidence row
    assert rows == [] or all(r["value"] in ("passes the bar", "does not pass") for r in rows)


def test_evidence_cost_labels_a_latency_pooled_over_two_gpu_types():
    """A dataset whose corpora ran on two GPU types has one p50 over both: the evidence row says pooled, never one GPU's."""
    from app.eval.evidence import _hier_gpu_phrase

    assert _hier_gpu_phrase(["Quadro RTX 8000"]) == "on Quadro RTX 8000"
    two = _hier_gpu_phrase(["NVIDIA A40", "Quadro RTX 8000"])
    assert two.startswith("pooled over NVIDIA A40 and Quadro RTX 8000") and not two.startswith("on ")


# ---------------------------------------------------------------- the fixture path end to end (a toy corpus laid out as a fixture)


@pytest.fixture(scope="module")
def toy_fixture(tmp_path_factory, toy):
    """A toy variant (seed 9007) laid out as fixture v1 (bench/corpus/{files,MANIFEST.json}, bench/gold/questions.jsonl):
    the fixture build (three GMM seeds, the simple_factual readers, P0's reproduction), merge and score."""
    from app.eval import hier_score as sc
    from app.retrieval.embedders import HashEmbedder
    from app.rl.corpora import variant_spec, write_variants
    from bench.corpus.build import build_gold

    tmp = tmp_path_factory.mktemp("m54fx")
    write_variants([9007], tmp / "src")
    vroot = tmp / "src" / "variant_9007"
    root = tmp / "root"
    (root / "bench" / "gold").mkdir(parents=True)
    (root / "bench" / "results").mkdir(parents=True)
    (root / "bench" / "hier").mkdir(parents=True)
    shutil.copytree(vroot / "bench" / "corpus", root / "bench" / "corpus")
    shutil.copy(vroot / "bench" / "gold" / "questions.jsonl", root / "bench" / "gold" / "questions.jsonl")
    meta: list[dict] = []
    build_gold(variant_spec(9007), meta)
    templates = [m["template"] for m in meta]
    def gold_of(r, dataset, corpus):
        from app.eval.gold import load_gold

        if dataset != "fixture":
            return REAL_GOLD_OF(r, dataset, corpus)
        return load_gold(r / "bench" / "gold" / "questions.jsonl"), templates

    def patch(m):
        """The toy fixture's gold and questions in place of fixture v1's (applied only while a test needs them)."""
        m.setattr(gen, "fixture_questions", lambda r=None: gen.variant_questions(9007))
        m.setattr(sc, "gold_of", gold_of)
        m.setattr(gen, "p0_reproduction", lambda *a, **k: {"status": "reproduces", "withheld": False})

    mp = pytest.MonkeyPatch()
    patch(mp)
    work = tmp / "work"
    cache = gen.PromptRecordingCache(work / "cache" / "fixture" / "fixture.jsonl", dataset="fixture", corpus="fixture", job="1", gpu="toy",
                                     code_sha="x", post=_fake_post(), base_url="http://fake")
    gen.build_corpus(root, "fixture", "fixture", root / "bench" / "corpus" / "files", gen.variant_questions(9007), HashEmbedder(), cache,
                     work / "out", gmm_seeds=(0, 1, 2))
    gen.merge(root, work, datasets=("fixture",))
    blob, side = sc.score(root, "fixture", log=False)
    sc.write(root, "fixture", blob, side)
    mp.undo()
    return root, blob, side, patch


def test_the_fixture_path_scores_every_scope_and_rescores(toy_fixture, monkeypatch):
    root, blob, side, patch = toy_fixture
    patch(monkeypatch)
    assert set(blob["scopes"]) == {"fixture", "fixture-other", "fixture-sf", "fixture-held-out", "fixture-tune"}
    kinds = {c["kind"] for s in blob["scopes"].values() for c in s["comparisons"]}
    assert {"bar", "no-harm", "control", "secondary", "reference", "sensitivity"} <= kinds
    rows = {c["row"] for s in blob["scopes"].values() for c in s["comparisons"]}
    assert {"S1", "S2", "W", "P0b(H1)", "P0b(H2)"} <= rows | {c["other"] for s in blob["scopes"].values() for c in s["comparisons"]}
    assert blob["resampling_units"]["fixture-sf"]["A"]["cells"] == sum(1 for c in side["tables"]["A"]["category"] if c == "simple_factual")
    assert "outcome" not in blob  # the fixture file stores no outcome (it would go stale when the variants file lands)
    checked, problems = bar.rescore(root)
    assert checked == 1 and problems == []
    from app.eval.per_question import differences

    assert differences(json.loads((root / bar.RESULTS["fixture"]).read_text()), side) == []


def test_outcome_verdicts_and_block_from_computed_fixture_and_variant_files(toy_fixture, toy, monkeypatch):
    import importlib.util

    from app.eval import hier_score as sc
    from app.eval.report import hier_summaries_table

    root, blob, side, _ = toy_fixture
    vroot, _ = toy
    monkeypatch.setattr(spec, "TEST_SEEDS", TOY_SEEDS)
    vblob, vside = sc.score(vroot, "variants", today=date(2026, 12, 1), log=False)
    sc.write(root, "variants", vblob, vside)
    monkeypatch.setitem(spec.VARIANT_SCORING, "min_corpora", 1)
    blobs = bar.load_blobs(root)
    out = bar.plan_outcome(blobs)
    assert out["word"] in ("measured", "measured, not adopted, labelled a demo", "measured in part, bar open")
    assert _no_digit_outside_code(out["plan"])
    for clause in out["clauses"]:
        assert clause in out["plan"]
    spec_path = ROOT / "tests" / "eval" / "test_plan_status.py"
    mod_spec = importlib.util.spec_from_file_location("plan_status_for_m54", spec_path)
    plan = importlib.util.module_from_spec(mod_spec)
    mod_spec.loader.exec_module(plan)
    claims = plan.plan_claims("x\n## Status\n\n| Phase | Item | Status |\n|---|---|---|\n| 3.3 | h | " + out["plan"] + " |\n\n---\n")
    recorded = {(v["config"], v["reference"]): v["word"] for v in plan.hier_verdicts(root)}
    assert claims and all(recorded.get((row, ref)) == word for _, row, word, ref in claims)
    assert {(row, ref) for _, row, _, ref in claims} == set(recorded)
    text = hier_summaries_table(root)
    for row in set(blob["rows"]) | set(vblob["rows"]):
        assert f"`{spec.row_name(row)}`" in text, row
    # PLAN.md row 3.3 written from the files: the word first, no typed number, every claim recorded
    from app.eval.hier_tools import write_plan_cell

    (root / "PLAN.md").write_text("x\n## Status\n\n| Phase | Item | Status |\n|---|---|---|\n| 3.3 | Hierarchical summaries | old |\n\n---\n")
    write_plan_cell(root)
    status = plan.status_rows((root / "PLAN.md").read_text())["3.3"][1]
    assert status.startswith(out["word"]) and _no_digit_outside_code(status)
    assert all(recorded.get((row, ref)) == word for _, row, word, ref in plan.plan_claims((root / "PLAN.md").read_text()))
    # the withheld path: a fixture P0 that did not reproduce leaves every fixture cell open
    data = json.loads((root / bar.RESULTS["fixture"]).read_text())
    data["reproduction"] = {"status": "differs", "withheld": True}
    (root / bar.RESULTS["fixture"]).write_text(json.dumps(data))
    out2 = bar.plan_outcome(bar.load_blobs(root))
    assert all(c["word"] is None for ch in out2["bar"]["chances"].values() for c in ch["cells"] if c["scope"].startswith("fixture"))
    assert not [v for v in plan.hier_verdicts(root) if v["config"].startswith(("fixture-target:", "fixture-sf:", "fixture-other:"))]
    (root / bar.RESULTS["fixture"]).write_text(json.dumps(blob))


def test_p0_reproduction_reports_a_difference(toy_fixture, monkeypatch):
    root, _, _, _ = toy_fixture
    from app.eval.hier_score import read_gz_lines, read_trees

    trees = read_trees(root)
    c = trees["corpora"]["fixture/fixture"]
    p0 = next(r for r in read_gz_lines(root / "bench/hier/rankings.jsonl.gz") if r["row"] == "P0")
    rankings = dict(zip(p0["ids"], p0["rankings"]))
    from app.eval.gold import load_gold

    gold = load_gold(root / "bench/gold/questions.jsonl")
    zeros = {m: [0.0] * len(gold) for m in ("ndcg@10", "recall@10", "mrr@10", "recall@50")}
    monkeypatch.setattr(gen, "committed_p0", lambda r: {"ids": [g.id for g in gold], "scores": zeros,
                                                         "means": {m: 0.0 for m in zeros}})
    rep = REAL_P0_REPRODUCTION(root, [], rankings, c["table"])  # the module fixture patched gen.p0_reproduction
    assert rep["status"] == "differs" and rep["withheld"] and rep["n_per_query_differences"] > 0


def test_rederive_rebuilds_every_ranking_from_bench_hier(toy):
    """The optional CPU re-derivation on the toy corpora with the hash embedder: every tree and ranking hash is equal."""
    from app.eval import hier_tools
    from app.retrieval.embedders import HashEmbedder

    root, work = toy
    report = hier_tools.rederive(root, work / "corpora", embedder=HashEmbedder(), datasets=("variants",))
    assert report["summary"]["differ"] == 0 and report["summary"]["rows_equal"] == report["summary"]["rows"] > 0
    for c in report["corpora"].values():
        assert all(c["trees_equal"].values()) and c["summary_prompts_not_in_the_cache"] == []
