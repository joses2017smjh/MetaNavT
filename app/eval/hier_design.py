"""M54, part (e): the design findings, recomputed (make hier-design-findings -> bench/results/hier_design.json).

Findings 1 to 9 of milestones2/briefs/M54.md from committed files and pure functions (the fixture, its gold, the
committed per-query scores, the committed jury_v3 judge file, variant_spec(1001|1002) and build_gold; no corpus is
written, no test seed is generated, no model is called), the resampling units per scope and role, the fixture's k = 1
{context} length against the cap, the sidecar size estimate, and the SciFact and FiQA exclusion figures from the on-disk
BEIR files (each labelled; the cost figures are estimates). Finding 8's token counts and finding 10 (the cluster step on
the dev seeds) are measured by the probe, not here.

The BEIR files are read from the repository's BEIR data directory (`make hier-design-findings BEIR_DATA_DIR=...`, default
bench/external, the directory every BEIR target downloads into); without them the exclusion is stated without figures.
"""

from __future__ import annotations

import json
import math
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

from app.eval import hier_spec as spec

BEIR_DATA_DIR = Path("bench") / "external"  # the Makefile's BEIR_DATA_DIR default; relative paths are under the repository root
DOES_NOT_SHOW = (
    "Design findings only: nothing here is a result of M54's rows. No M54 row is scored, no LLM is called and no test "
    "seed is generated; the M54 results are bench/results/hier_summaries.json and hier_summaries_variants.json.",
    "The SciFact and FiQA cost figures are estimates from corpus sizes and M46's committed rates, labelled as such; no "
    "summary was generated on either corpus, and the rates are not M54's measured ones (the probe measured those later).",
    "Finding 8's token counts and the cluster step on the dev seeds are the probe's (bench/hier/probe.json), not this file's.",
)
M42_RATE = {"file": "bench/results/jury_v3_answers_qwen3.5-27b_think-off.json", "what": "qwen3.5:27b think-off build_prompt readers"}


def _sha(path: Path) -> str:
    from app.eval.provenance import sha256_file

    return sha256_file(path)


def findings(root: Path, beir_dir: Path | None = None) -> dict[str, Any]:
    from app.agent.generate import build_prompt
    from app.eval import hier_arms as arms
    from app.eval.gold import load_gold
    from app.eval.hier_gen import fixture_questions, variant_questions
    from app.eval.rerank_arms import split_questions
    from app.graph.hierarchy import build_hierarchy, route_level
    from app.retrieval.router import QueryRouter, RouteType
    from app.rl.corpora import normalise_question, variant_spec
    from app.rl.results import gold_form
    from bench.corpus.build import V1, build_gold

    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    qs = fixture_questions(root)
    target = [q for q in qs if q.category in spec.TARGET_CATEGORIES]
    gid = {g.id: g for g in gold}
    from app.eval.provenance import git_sha, working_tree_dirty

    out: dict[str, Any] = {"schema": "hier-design-v1", "about": __doc__.strip().splitlines()[0], "git_sha": git_sha(root),
                           "working_tree_dirty": working_tree_dirty(root, exclude=[root / "bench/results/hier_design.json"])}

    # 1. the as-built gate
    dev = {seed: variant_questions(seed) for seed in spec.DEV_SEEDS}
    out["1_route_level"] = {"fixture": dict(Counter(route_level(q.text) for q in qs)),
                            **{f"dev_{s}": dict(Counter(route_level(q.text) for q in v)) for s, v in dev.items()}}

    # 2. the extractive summaries are thin: the configs folder node
    leaves, _ = arms.load_leaves(root / "bench" / "corpus" / "files")
    nodes = build_hierarchy(leaves)
    cfg = nodes.get("configs")
    n_cfg = sum(1 for k, n in nodes.items() if n.level == "file" and k.startswith("configs/"))
    if cfg is not None:
        covered = [c for c in cfg.children[:6]]
        fields = {f: (f in cfg.text) for f in ("fusion", "pairs", "bark", "learning_rate", "lr", "rmse")}
        out["2_configs_folder_node"] = {"text": cfg.text, "config_files": n_cfg, "files_in_summary": covered, "n_files_in_summary": len(covered),
                                        "fields_present": fields}

    # 3. the path-prefix confound
    fn = json.loads((root / "bench/results/frontier_neural.json").read_text())
    ctx = next((r for r in fn["results"] if r["config"] == "hybrid+contextual@bge-small"), None)
    out["3_path_prefix"] = {"leaves_with_search_context": sum(1 for c in leaves if c.metadata.get("search_context")),
                            "summary_labels": "every summary node starts with its label (a path, 'folder <path>', 'corpus', 'cluster')",
                            "row_1_3": {"config": "hybrid+contextual@bge-small", "file": "bench/results/frontier_neural.json",
                                        "delta_vs_previous": (ctx or {}).get("delta_vs_previous")}}

    # 4. the target slice
    held = {gold[i].id for i in split_questions(gold)[1]}
    forms = Counter((q.category, gold_form(gid[q.id].answer)) for q in target)
    out["4_target_slice"] = {"by_category": dict(Counter(q.category for q in target)), "n": len(target),
                             "single_value_by_category": {c: forms[(c, "single_value")] for c in spec.TARGET_CATEGORIES},
                             "single_value": sum(v for (c, f), v in forms.items() if f == "single_value"),
                             "composite": sum(v for (c, f), v in forms.items() if f == "composite"),
                             "held_out": sum(1 for q in target if q.id in held),
                             "held_out_single_value": sum(1 for q in target if q.id in held and gold_form(gid[q.id].answer) == "single_value"),
                             "corpus_level_questions": sum(1 for q in qs if route_level(q.text) == "corpus")}

    # 5. the fixture alone cannot decide
    side = json.loads((root / "bench/results/small_rerankers.per_query.json").read_text())
    pos = {qid: i for i, qid in enumerate(side["ids"])}
    p0 = side["scores"][spec.P0]
    p1 = side["scores"]["hybrid+bge-rerank@bge-small/fp32-512/top20"]
    tix = [pos[q.id] for q in target]
    diffs = [p1["ndcg@10"][i] - p0["ndcg@10"][i] for i in tix]
    out["5_fixture_power"] = {"p0_ndcg@10_target": round(math.fsum(p0["ndcg@10"][i] for i in tix) / len(tix), 4),
                              "p0_recall@50_by_category": {c: round(math.fsum(p0["recall@50"][pos[q.id]] for q in target if q.category == c) /
                                                                    sum(1 for q in target if q.category == c), 4) for c in spec.TARGET_CATEGORIES},
                              "indicative_mde_ndcg@10": round(2.8 * statistics.stdev(diffs) / math.sqrt(len(diffs)), 4),
                              "mde_rule": "2.8 x SD (ddof 1) of the per-query P1 - P0 nDCG@10 differences / sqrt(n), the 34 target questions",
                              "source": "bench/results/small_rerankers.per_query.json"}

    # 6. room in the answers
    jury = root / "bench/results/jury_v3_judge_gpt-oss-120b.json"
    jb = json.loads(jury.read_text())
    think_off = next(s for s in jb["answer_sets"] if s["file"].endswith("jury_v3_answers_qwen3.5-27b_think-off.json"))
    agg = [r for r in think_off["rows"] if r["category"] == "aggregation"]
    out["6_room"] = {"reader": "build_prompt with n = 8 sources, each cut at 1,200 characters",
                     "max_relevant_files_aggregation": max(len(gid[q.id].relevant_paths) for q in target if q.category == "aggregation"),
                     "aggregation_correct_qwen3.5_27b_think_off": sum(1 for r in agg if (r.get("correctness") or {}).get("label") == "correct"),
                     "aggregation_n": len(agg), "file": "bench/results/jury_v3_judge_gpt-oss-120b.json", "file_sha256": _sha(jury),
                     "build_prompt_8_sources_example_chars": len(build_prompt("q", [arms.hit(c, i + 1) for i, c in enumerate(leaves[:8])], n=8))}

    # 7. the served router
    router = QueryRouter()
    agg_route = lambda text: router.route(text).route == RouteType.AGGREGATION  # noqa: E731
    out["7_router"] = {"target_routed_to_aggregation": sum(1 for q in target if agg_route(q.text)),
                       "by_category": {c: sum(1 for q in target if q.category == c and agg_route(q.text)) for c in spec.TARGET_CATEGORIES},
                       "others_routed_to_aggregation": sum(1 for q in qs if q.category not in spec.TARGET_CATEGORIES and agg_route(q.text))}

    # 8. the corpus is tiny
    files_root = root / "bench" / "corpus" / "files"
    lens = [len(c.text) for c in leaves]
    out["8_corpus"] = {"bytes": sum(p.stat().st_size for p in files_root.rglob("*") if p.is_file()), "files": len({c.path for c in leaves}),
                       "chunks": len(leaves), "chunk_chars_median": statistics.median(lens), "chunk_chars_max": max(lens),
                       "chunk_chars_total": sum(lens), "folders": sum(1 for n in nodes.values() if n.level == "folder"),
                       "k1_context_chars": len(spec.get_text([c.text for c in leaves])), "cap_chars": spec.RAPTOR["cap_chars"],
                       "token_counts": "measured by the probe (W's prompt_eval_count on the dev corpora) and the fixture job"}

    # 9. the variants are not unseen text (dev seeds only)
    fx_text = {normalise_question(q.text): i for i, q in enumerate(qs)}
    fx_answer = [g.answer.strip().lower() for g in gold]
    nine = {}
    for seed in spec.DEV_SEEDS:
        meta: list[dict] = []
        vg = build_gold(variant_spec(seed), meta)
        tgt = [(q, m) for q, m in zip(vg, meta) if q.category in spec.TARGET_CATEGORIES]
        same = [q for q, _ in tgt if normalise_question(q.question) in fx_text]
        pos = {q.id: i for i, q in enumerate(vg)}
        same_ans = [q.id for q, _ in tgt if q.answer.strip().lower() == fx_answer[pos[q.id]]]  # the fixture's answer, same template
        nine[str(seed)] = {"same_text": len(same), "same_answer_as_the_fixture": len(same_ans), "same_answer_ids": same_ans,
                           "same_text_and_answer": sum(1 for q in same if q.id in same_ans),
                           "constant_templates": [m["template"] for _, m in tgt if m["constant_answer"]],
                           "single_value": sum(1 for q, _ in tgt if gold_form(q.answer) == "single_value")}
    out["9_variants_not_unseen"] = nine

    # units per scope and role, the sidecar size estimate
    v1_meta: list[dict] = []
    build_gold(V1, v1_meta)
    other_units = len({m["template"] for q, m in zip(gold, v1_meta) if q.category not in spec.TARGET_CATEGORIES})
    dev_a_units = {}
    for s in spec.DEV_SEEDS:
        mm: list[dict] = []
        vq = build_gold(variant_spec(s), mm)
        dev_a_units[str(s)] = sum(1 for q, m in zip(vq, mm) if q.category in spec.TARGET_CATEGORIES and gold_form(q.answer) == "single_value"
                                  and m["template"] not in spec.ROLE_A_EXCLUDED_ON_VARIANTS)
    out["units"] = {"variants_R": len(target), "variants_other_R": other_units, "variants_A_dev_seeds": dev_a_units,
                    "fixture_R_questions": len(target), "fixture_A_questions": out["4_target_slice"]["single_value"]}
    cells = len(qs) * len(spec.TEST_SEEDS)
    out["sidecar_estimate"] = {"cells": cells, "ranked_rows": len([r for r in spec.RANKED_ROWS if r not in spec.FIXTURE_ONLY]),
                               "r_metrics": 5, "bytes_estimate": cells * 10 * 5 * 20, "rule": "over 8 MB for any file: stop and ask"}
    out["beir_exclusion"] = beir_exclusion(root, beir_dir)
    out["not_blind"] = "computed from fixture v1's gold (read at design) and the dev seeds' gold (pure functions); no test seed"
    out["does_not_show"] = list(DOES_NOT_SHOW)
    return out


def m46_rates(root: Path) -> dict[str, Any]:
    """Prefill and decode rates of qwen3.5:27b on an RTX 8000 from M46's committed fixture cache (medians)."""
    import gzip

    rel = "bench/llm_query/fixture.qwen3.5-27b.jsonl.gz"
    with gzip.open(root / rel, "rt", encoding="utf-8") as fh:
        rows = [json.loads(x) for x in fh if x.strip()]
    pre = [r["prompt_eval_count"] / (r["prompt_eval_duration"] / 1e9) for r in rows if r.get("prompt_eval_duration") and r.get("prompt_eval_count")]
    dec = [r["eval_count"] / (r["eval_duration"] / 1e9) for r in rows if r.get("eval_duration") and (r.get("eval_count") or 0) > 20]
    return {"file": rel, "prefill_tok_s": round(statistics.median(pre), 1), "decode_tok_s": round(statistics.median(dec), 1),
            "gpu": sorted({r.get("gpu") for r in rows if r.get("gpu")})}


def beir_exclusion(root: Path | None = None, beir_dir: Path | None = None) -> dict[str, Any]:
    """SciFact and FiQA: queries, relevant pairs per query, words per document, and the estimated cost of a cluster tree's
    first layer (labelled estimates, at M46's committed RTX 8000 rates), from `beir_dir` (default BEIR_DATA_DIR under the
    repository root; each dataset at <dir>/<name>/corpus.jsonl and qrels/test.tsv, the layout app/eval/beir.py downloads).
    Without the files the exclusion is stated without figures. The directory itself is not recorded."""
    base = Path(beir_dir) if beir_dir is not None else BEIR_DATA_DIR
    if not base.is_absolute():
        base = (root or Path(__file__).resolve().parents[2]) / base
    rates = m46_rates(root) if root is not None else {"prefill_tok_s": 400.0, "decode_tok_s": 23.0, "file": None}
    out: dict[str, Any] = {"rates": rates,"reason": ("no aggregation, multi-step or corpus-level question; single-document lookup with few relevant "
                                      "documents per query; a leaf already holds a whole abstract or post; the cost buys the wrong "
                                      "question; the no-harm conditions answer 'do summary nodes hurt ordinary lookups?'")}
    for name in ("scifact", "fiqa"):
        d = base / name
        if not (d / "corpus.jsonl").exists() or not (d / "qrels" / "test.tsv").exists():
            out[name] = {"figures": "not on disk; the exclusion is stated without figures"}
            continue
        words = []
        chars = 0
        with (d / "corpus.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    row = json.loads(line)
                    text = f"{row.get('title') or ''} {row.get('text') or ''}"
                    words.append(len(text.split()))
                    chars += len(text)
        lines = [x.split("\t") for x in (d / "qrels" / "test.tsv").read_text(encoding="utf-8").splitlines()[1:] if x.strip()]
        queries = Counter(x[0] for x in lines)
        n_docs = len(words)
        groups = max(1, math.ceil(chars / spec.RAPTOR["cap_chars"]))
        tokens = chars / 4
        seconds = groups * spec.NUM_PREDICT["summary"] / rates["decode_tok_s"] + tokens / rates["prefill_tok_s"]
        out[name] = {"corpus_sha256": _sha(d / "corpus.jsonl"), "qrels_test_sha256": _sha(d / "qrels" / "test.tsv"),
                     "test_queries": len(queries), "relevant_pairs": len(lines),
                     "pairs_per_query": round(len(lines) / max(1, len(queries)), 3), "documents": n_docs,
                     "words_per_document_mean": round(math.fsum(words) / n_docs, 1), "words_per_document_median": statistics.median(words),
                     "estimate": {"level_1_summaries_at_least": groups, "summary_prompt_tokens": round(tokens),
                                  "gpu_hours_level_1_only": round(seconds / 3600, 1),
                                  "label": ("estimate, not measured: level-1 clusters at least the corpus characters over the "
                                            "14,000-character cap, about 4 characters per token, each summary at the full 256-token "
                                            "cap, at the prefill and decode rates of M46's committed qwen3.5:27b RTX 8000 cache; the "
                                            "upper layers, the root and every reader call come on top")}}
    return out
