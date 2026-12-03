"""M54, part (e): the audit (prompt binding and memorisation), the probe report, the design findings, the D0/D1
declaration and `hier-check`, and the printed bar. Plumbing; every word it prints is hier_bar's.

    make hier-audit           -> bench/results/hier_summaries_audit.json (CPU; regenerates variant leaves from the seed)
    make hier-check           -> exit 1 unless the D0/D1/one-look assertions hold (bench/hier/declaration.json)
    make hier-bar             -> the declared bar and the outcome from the committed files
    make hier-design-findings -> bench/results/hier_design.json (CPU)
"""

from __future__ import annotations

import gzip
import json
import math
import tempfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.eval import hier_spec as spec

ROOT = Path(__file__).resolve().parents[2]
AUDIT = "bench/results/hier_summaries_audit.json"
DESIGN = "bench/results/hier_design.json"


# ---------------------------------------------------------------- rebuilding a corpus's rows from bench/hier


def _read(root: Path):
    from app.eval.hier_score import read_gz_lines, read_trees

    return (read_trees(root), read_gz_lines(root / "bench/hier/rankings.jsonl.gz"), read_gz_lines(root / "bench/hier/answers.jsonl.gz"),
            read_gz_lines(root / "bench/hier/summaries.jsonl.gz"))


def rebuild_trees(c: dict[str, Any], leaves: Sequence[Any]) -> dict[str, Any]:
    """The Tree objects of one corpus from trees.json.gz (path tree recomputed from the leaves; cluster trees from their
    records), each checked against its stored tree_sha256."""
    from app.eval import hier_arms as arms

    out: dict[str, Any] = {}
    for name, rec in c["trees"].items():
        if rec["kind"] == "path":
            t = arms.path_tree(leaves)
        else:
            nodes = []
            for n in rec["cluster"]["nodes"]:
                nodes.append(arms.SNode(tree=name, node_id=n["id"], level="corpus" if n["label"] == "corpus" else "cluster", label=n["label"],
                                        layer=n["layer"], members=list(n["members"]), summarised_leaves=list(n["descendant_leaves"]),
                                        descendant_leaves=list(n["descendant_leaves"]),
                                        descendant_files=sorted({leaves[i].path for i in n["descendant_leaves"]})))
            t = arms.Tree(name=name, kind="cluster", nodes=nodes, omitted=list(rec["cluster"]["omitted"]), record=rec["cluster"])
        if t.sha256() != rec["tree_sha256"]:
            raise RuntimeError(f"tree {name}: rebuilt sha256 differs from trees.json.gz")
        out[name] = t
    return out


def leaves_for(root: Path, dataset: str, corpus: str, corpora_dir: Path | None):
    from app.eval import hier_arms as arms
    from app.rl.corpora import variant_root

    if dataset == "fixture":
        return arms.load_leaves(root / "bench" / "corpus" / "files")[0]
    return arms.load_leaves(variant_root(Path(corpora_dir), int(corpus)) / "bench" / "corpus" / "files")[0]


def rebuilt_prompts(root: Path, dataset: str, corpus: str, c: dict[str, Any], leaves: Sequence[Any], rankings: dict[str, Any],
                    summaries: list[dict], questions: dict[str, str]) -> tuple[dict[tuple[str, str], str], dict[str, str]]:
    """({(row, qid): reader prompt}, {"<tree>/<node>": summary prompt}) rebuilt from the committed rankings, summaries,
    trees and the leaves."""
    from app.eval import hier_arms as arms

    if [lf.chunk_id for lf in leaves] != [e["ref"] for e in c["table"]["nodes"] if e["leaf"]]:
        raise RuntimeError(f"{dataset}/{corpus}: the leaves are not the node table's")
    trees = rebuild_trees(c, leaves)
    bodies: dict[str, dict[str, str | None]] = {}
    for s in summaries:
        bodies.setdefault(s["tree"], {})[s["node"]] = s.get("body")
    texts = arms.row_texts(trees, leaves, bodies)
    refs = [e["ref"] for e in c["table"]["nodes"]]
    leaf_chunk = {lf.chunk_id: lf for lf in leaves}
    chunks_by_row: dict[str, dict[str, Any]] = {}
    for row in spec.RANKED_ROWS:
        tname = spec.TREE_OF.get(row)
        cmap = dict(leaf_chunk)
        if row == "H0":
            ex = arms.extractive_texts(trees["path"], leaves)
            cmap.update({n.ref: arms.node_chunk(n, ex[n.node_id]) for n in trees["path"].nodes})
        elif row in texts and tname in trees:
            cmap.update({ch.chunk_id: ch for ch in arms.summary_chunks(trees[tname], texts[row])})
        chunks_by_row[row] = cmap
    ids = c["ids"]

    def hits(row: str, qid: str) -> list[Any]:
        src = row
        if row in ("G1", "G2"):
            src = ("H1" if row == "G1" else "H2") if c["gate"].get(qid) else "P0"
        ranking = rankings[src]["rankings"][ids.index(qid)]
        return [arms.hit(chunks_by_row[src][refs[i]], k + 1) for k, i in enumerate(ranking)]

    prompts: dict[tuple[str, str], str] = {}
    for row in spec.READER_ROWS:
        for qid in ids:
            q = questions[qid]
            if row == "W":
                prompts[(row, qid)] = arms.whole_corpus_prompt(q, leaves)
            elif row.startswith("P0b("):
                arm = row[4:-1]
                if arm in rankings:
                    prompts[(row, qid)] = arms.fill_prompt(q, hits(arm, qid), hits("P0", qid))[0]
            elif row in rankings:
                prompts[(row, qid)] = arms.reader_prompt(q, hits(row, qid))
    sprompts: dict[str, str] = {}
    contexts = arms.llm_context_leaves(trees["path"], leaves)
    for name, t in trees.items():
        for n in t.nodes:
            if name == "path":
                sprompts[f"{name}/{n.node_id}"] = spec.summary_prompt(contexts[n.node_id])
            else:
                member = [str(leaves[int(m[5:])].text) if m.startswith("leaf:") else str(bodies[name].get(m)) for m in n.members]
                sprompts[f"{name}/{n.node_id}"] = spec.summary_prompt(member)
    return prompts, sprompts


def audit_prompts(root: Path, corpora_dir: Path | None, datasets: Sequence[str] = ("fixture", "variants")) -> list[str]:
    """Every answer's prompt sha256 and cache key, and every summary's, against prompts rebuilt from bench/hier and the
    leaves. Returns the problems (empty: every answer is bound to its ranking)."""
    from app.eval.hier_score import gold_of

    trees, rankings, answers, summaries = _read(root)
    digest = spec.MODELS[spec.MODEL_TAG]["digest"]
    problems: list[str] = []
    for cid, c in trees["corpora"].items():
        dataset, corpus = cid.split("/", 1)
        if dataset not in datasets:
            continue
        leaves = leaves_for(root, dataset, corpus, corpora_dir)
        gold, _ = gold_of(root, dataset, corpus)
        questions = {g.id: g.question for g in gold}
        rk = {r["row"]: r for r in rankings if r["dataset"] == dataset and r["corpus"] == corpus}
        sm = [s for s in summaries if s["dataset"] == dataset and s["corpus"] == corpus]
        prompts, sprompts = rebuilt_prompts(root, dataset, corpus, c, leaves, rk, sm, questions)
        for a in (x for x in answers if x["dataset"] == dataset and x["corpus"] == corpus):
            p = prompts.get((a["row"], a["qid"]))
            if p is None:
                problems.append(f"{cid} {a['row']} {a['qid']}: no rebuilt prompt")
                continue
            if spec.prompt_sha256(p) != a["prompt_sha256"] or spec.cache_key(digest, "answer", p) != a["key"]:
                problems.append(f"{cid} {a['row']} {a['qid']}: prompt or key differs from the rebuilt one")
        for s in sm:
            p = sprompts.get(f"{s['tree']}/{s['node']}")
            if p is None or spec.prompt_sha256(p) != s["prompt_sha256"] or spec.cache_key(digest, "summary", p) != s["key"]:
                problems.append(f"{cid} summary {s['tree']}/{s['node']}: prompt or key differs from the rebuilt one")
    return problems


def memorisation(root: Path, corpora_dir: Path | None, datasets: Sequence[str] = ("fixture", "variants")) -> dict[str, Any]:
    """Descriptive: per dataset and row, split by (same text as a fixture question) x (same answer as the fixture), the
    share of single-value answers marked correct whose rendered sources do not contain the gold ("correct without
    evidence"), and the share whose sources do ("gold value in context"), with counts; also by category."""
    from app.eval.hier_score import gold_of, sidecar_from_hier
    from app.eval.judge import exact_match_label

    trees, rankings, answers, summaries = _read(root)
    out: dict[str, Any] = {}
    for dataset in datasets:
        corpora = [cid.split("/", 1)[1] for cid in trees["corpora"] if cid.split("/", 1)[0] == dataset]
        if not corpora:
            continue
        side = sidecar_from_hier(root, dataset)
        tab = side["tables"]["A"]
        cell_of = {(tab["corpus"][i], tab["id"][i]): i for i in range(len(tab["id"]))}
        acc: dict[str, dict[str, Counter]] = {}
        for corpus in corpora:
            c = trees["corpora"][f"{dataset}/{corpus}"]
            leaves = leaves_for(root, dataset, corpus, corpora_dir)
            gold, _ = gold_of(root, dataset, corpus)
            gq = {g.id: g for g in gold}
            rk = {r["row"]: r for r in rankings if r["dataset"] == dataset and r["corpus"] == corpus}
            sm = [s for s in summaries if s["dataset"] == dataset and s["corpus"] == corpus]
            prompts, _ = rebuilt_prompts(root, dataset, corpus, c, leaves, rk, sm, {g.id: g.question for g in gold})
            for (row, qid), prompt in prompts.items():
                i = cell_of.get((corpus, qid))
                if i is None or tab["form"][i] != "single_value" or row not in side["scores"]["A"]:
                    continue
                em = side["scores"]["A"][row]["em"][i]
                if em is None:
                    continue
                sources = prompt.split("\n\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
                in_ctx = exact_match_label(sources, gq[qid].answer, bounded=True) == "correct"
                split = f"text={'same' if tab['same_text'][i] else 'new'},answer={'same' if tab['same_answer'][i] else 'new'}"
                for key in (split, f"category={tab['category'][i]}", "all"):
                    cnt = acc.setdefault(row, {}).setdefault(key, Counter())
                    cnt["n"] += 1
                    cnt["correct"] += int(em)
                    cnt["gold_in_context"] += int(in_ctx)
                    cnt["correct_without_evidence"] += int(em and not in_ctx)
        out[dataset] = {row: {k: {**dict(v), "share_correct_without_evidence": round(v["correct_without_evidence"] / v["correct"], 4) if v["correct"] else None,
                                  "share_gold_in_context": round(v["gold_in_context"] / v["n"], 4) if v["n"] else None}
                              for k, v in sorted(by.items())} for row, by in acc.items()}
    return out


def gpu_slug(name: str | None) -> str:
    """A GPU name as a JSON key a prose citation can point at ("Quadro RTX 8000" -> "quadro-rtx-8000")."""
    import re

    return re.sub(r"[^a-z0-9]+", "-", (name or "unrecorded").lower()).strip("-")


def generation_facts(root: Path) -> dict[str, Any]:
    """Descriptive, from bench/hier alone (no gold, no metric; decides nothing): what generation cost and how often a call
    stopped at its token cap, with the units named. A summary *node record* is one tree node; a *request* is one call to
    the server: a corpus's cache holds one call per prompt, so nodes of one corpus with the same prompt (a cluster that is
    exactly one folder's chunks, say) share a request, and *distinct prompts* counts equal prompts on different corpora once.
    Per tree and level: nodes, nodes cut at the cap, the requests the tree's nodes used and their server seconds (the
    server's total_duration, prompt evaluation plus generation, summed). Per reader row: answers, median and p95 client
    latency and mean prompt tokens per GPU type (a corpus ran on one type; the results files pool the types). On the
    fixture's simple_factual questions: how many prompts and replies of each arm differ from P0's. The determinism
    re-issue per dataset (from the manifest). Per role A template unit of the variants, its cells (from the sidecar)."""
    from app.eval.hier_bar import RESULTS, sidecar_path

    trees, _, answers, summaries = _read(root)
    manifest = json.loads((root / "bench/hier/manifest.json").read_text())
    pct = lambda xs, q: round(float(np.percentile(xs, q)), 1)  # noqa: E731
    out: dict[str, Any] = {
        "about": generation_facts.__doc__.split("\n\n")[0].replace("\n    ", " ").strip(),
        "num_predict": dict(spec.NUM_PREDICT),
        "units": {"node_records": "one per tree node (summaries) or per (row, question) (answers)",
                  "requests": "calls to the server: distinct (corpus, prompt key) pairs",
                  "distinct_prompts": "distinct prompt keys over every corpus of the dataset",
                  "truncated": "done_reason 'length': the reply stopped at num_predict and is used as written",
                  "server_seconds": "the server's total_duration summed over requests (prompt evaluation and generation)",
                  "latency_ms": "the client's wall time per answer record (wall_ms); p50 and p95 per GPU type"},
        "datasets": {}}
    for dataset in ("fixture", "variants"):
        ss = [s for s in summaries if s["dataset"] == dataset]
        aa = [a for a in answers if a["dataset"] == dataset]
        if not ss and not aa:
            continue

        def requests(recs):
            first: dict[tuple[str, str], dict] = {}
            for r in recs:
                first.setdefault((r["corpus"], r["key"]), r)
            return first

        def sumsec(reqs):
            return round(math.fsum((r.get("total_duration") or 0) / 1e9 for r in reqs.values()), 1)

        req_all = requests(ss)
        by_tree: dict[str, Any] = {}
        for tree in sorted({s["tree"] for s in ss}):
            recs = [s for s in ss if s["tree"] == tree]
            reqs = requests(recs)
            others = {(s["corpus"], s["key"]) for s in ss if s["tree"] != tree}
            levels = {}
            for level in sorted({s.get("level") for s in recs}, key=str):
                lv = [s for s in recs if s.get("level") == level]
                levels[str(level)] = {"nodes": len(lv), "truncated": sum(1 for s in lv if s.get("done_reason") == "length")}
            by_tree[tree] = {"nodes": len(recs), "truncated": sum(1 for s in recs if s.get("done_reason") == "length"),
                             "by_level": levels, "requests": len(reqs), "requests_shared_with_another_tree": len(set(reqs) & others),
                             "server_seconds": sumsec(reqs)}
        rows: dict[str, Any] = {}
        for row in [r for r in spec.READER_ROWS if any(a["row"] == r for a in aa)]:
            recs = [a for a in aa if a["row"] == row]
            per_gpu = {}
            for gpu in sorted({a.get("gpu") for a in recs}, key=str):
                g = [a for a in recs if a.get("gpu") == gpu]
                ms = [float(a["wall_ms"]) for a in g if a.get("wall_ms") is not None]
                toks = [int(a["prompt_eval_count"]) for a in g if a.get("prompt_eval_count") is not None]
                per_gpu[gpu_slug(gpu)] = {"gpu": gpu, "answers": len(g), "corpora": len({a["corpus"] for a in g}),
                                          "latency_ms_p50": pct(ms, 50) if ms else None, "latency_ms_p95": pct(ms, 95) if ms else None,
                                          "mean_prompt_tokens": round(math.fsum(toks) / len(toks), 1) if toks else None}
            rows[row] = {"answers": len(recs), "truncated": sum(1 for a in recs if a.get("done_reason") == "length"), "by_gpu": per_gpu}
        req_ans = requests(aa)
        d: dict[str, Any] = {
            "summaries": {"node_records": len(ss), "distinct_prompts": len({s["key"] for s in ss}), "requests": len(req_all),
                          "truncated_node_records": sum(1 for s in ss if s.get("done_reason") == "length"),
                          "truncated_requests": sum(1 for r in req_all.values() if r.get("done_reason") == "length"),
                          "server_seconds": sumsec(req_all), "by_tree": by_tree},
            "answers": {"node_records": len(aa), "requests": len(req_ans), "server_seconds": sumsec(req_ans), "by_row": rows},
            "gpu_per_corpus": {cid.split("/", 1)[1]: m.get("gpu") for cid, m in manifest["corpora"].items() if cid.split("/", 1)[0] == dataset}}
        dets = [x for cid, m in manifest["corpora"].items() if cid.split("/", 1)[0] == dataset for x in (m.get("determinism") or [])]
        if dets:
            same = [int(x["byte_identical"]) for x in dets]
            d["determinism"] = {"rule": "each corpus re-issues n cached calls once at the end of its job and compares the replies byte for byte",
                                "corpora": len(dets), "n_per_corpus": sorted({int(x["n"]) for x in dets}),
                                "byte_identical_min": min(same), "byte_identical_max": max(same), "byte_identical_sum": sum(same),
                                "reissued_sum": sum(int(x["n"]) for x in dets)}
        if dataset == "fixture":
            c = trees["corpora"].get("fixture/fixture") or {}
            sf = {q for q, cat in zip(c.get("ids") or [], c.get("categories") or []) if cat == spec.SIMPLE_FACTUAL}
            by = {(a["row"], a["qid"]): a for a in aa if a["qid"] in sf}
            d["simple_factual_vs_p0"] = {
                row: {"questions": n, "prompt_differs": sum(1 for q in sf if by[(row, q)]["prompt_sha256"] != by[("P0", q)]["prompt_sha256"]),
                      "reply_differs": sum(1 for q in sf if by[(row, q)]["reply"] != by[("P0", q)]["reply"])}
                for row in spec.SIMPLE_FACTUAL_READER_ROWS if row != "P0"
                for n in [sum(1 for q in sf if (row, q) in by and ("P0", q) in by)] if n == len(sf)}
        path = root / RESULTS[dataset]
        if dataset == "variants" and path.exists() and sidecar_path(path).exists():
            side = json.loads(sidecar_path(path).read_text())
            idx = ((side.get("scopes") or {}).get("variants") or {}).get("A", {}).get("idx") or []
            cells = Counter(side["tables"]["A"]["unit"][i] for i in idx)
            d["role_a_units"] = {"template_units": len(cells), "cells": len(idx), "units_with_fewer_cells_than_corpora": sum(1 for v in cells.values() if v < len(side.get("corpora") or [])),
                                 "cells_per_unit": dict(sorted(cells.items(), key=lambda kv: (-kv[1], kv[0])))}
        out["datasets"][dataset] = d
    return out


def load_generation(root: Path) -> dict[str, Any]:
    """The audit file's generation block ({} before `make hier-audit` wrote one)."""
    path = root / AUDIT
    return (json.loads(path.read_text()).get("generation") or {}) if path.exists() else {}


def resampling_units_text(blob: dict[str, Any], scope: str, pop: str) -> str | None:
    """A scope's resampling units as its interval resamples them, from the stored method: the fixture's intervals are a
    paired bootstrap over questions (n questions); the variants' a two-way bootstrap over template units and corpora."""
    u = ((blob.get("resampling_units") or {}).get(scope) or {}).get(pop)
    if not u:
        return None
    method = next((c.get("method") for c in (((blob.get("scopes") or {}).get(scope) or {}).get("comparisons") or [])
                   if c.get("population") == pop and c.get("method")), "") or ""
    if "over questions" in method:
        return f"{u['cells']} questions (paired bootstrap over questions)"
    n = u["corpora"]
    return f"{u['template_units']} template units x {n} {'corpus' if n == 1 else 'corpora'}, {u['cells']} cells"


def build_cost_text(gen: dict[str, Any], arm: str) -> str:
    """What building an arm's summaries cost, per dataset, from the generation block: none for an extractive or paths
    body (no LLM call); for an LLM body, the requests its tree's nodes used (with those shared with another tree's nodes),
    their server seconds and the nodes cut at the summary cap."""
    row = spec.ROWS[arm]
    if row.get("body") != "llm":
        return f"building `{row['name']}`'s summaries: no LLM call ({row.get('body')} bodies written from the leaves)"
    parts = []
    for d, g in (gen.get("datasets") or {}).items():
        t = ((g.get("summaries") or {}).get("by_tree") or {}).get(row["tree"])
        if t:
            parts.append(f"{d}: {t['requests']} summary requests ({t['requests_shared_with_another_tree']} shared with another tree's nodes), "
                         f"{t['server_seconds']:,.1f} s of server time, {t['truncated']} of {t['nodes']} nodes cut at the "
                         f"{(gen.get('num_predict') or {}).get('summary')}-token cap")
    return f"building `{row['name']}`'s summaries: " + ("; ".join(parts) if parts else "not recorded (no generation block)")


def reader_latency_text(gen: dict[str, Any], dataset: str, row: str) -> str | None:
    """A reader row's median latency per GPU type (each corpus ran on one type), from the generation block."""
    r = ((((gen.get("datasets") or {}).get(dataset) or {}).get("answers") or {}).get("by_row") or {}).get(row)
    if not r:
        return None
    return ", ".join(f"p50 {x['latency_ms_p50'] / 1000:.2f} s on {x['gpu']} ({x['answers']} answers)" for x in r["by_gpu"].values()
                     if x.get("latency_ms_p50") is not None)


def regenerate_corpora(root: Path, tmp: Path) -> Path:
    """The variant leaves regenerated from their seeds into `tmp` (outside the repository), checked against
    bench/hier/corpora.json."""
    from app.rl.corpora import write_variants

    rows = json.loads((root / "bench/hier/corpora.json").read_text()) if (root / "bench/hier/corpora.json").exists() else []
    seeds = [r["seed"] for r in rows]
    again = write_variants(seeds, tmp)
    for want, got in zip(rows, again):
        if (want["corpus_sha256"], want["gold_sha256"]) != (got["corpus_sha256"], got["gold_sha256"]):
            raise RuntimeError(f"variant {want['seed']}: regenerated corpus differs from corpora.json")
    return tmp


def audit(root: Path, corpora_dir: Path | None = None) -> int:
    from app.eval.provenance import git_sha, scrub

    from app.eval.hier_bar import RESULTS

    # the memorisation audit reads exact match, so it covers the variants only once their one scoring run exists (no
    # variant metric before the one look); the prompt binding reads no gold and covers every merged corpus
    scored = tuple(d for d in ("fixture", "variants") if (root / RESULTS[d]).exists())
    with tempfile.TemporaryDirectory(prefix="m54-audit-") as tmp:
        cdir = corpora_dir or regenerate_corpora(root, Path(tmp))
        problems = audit_prompts(root, cdir)
        memo = memorisation(root, cdir, datasets=scored)
    blob = {"schema": "hier-summaries-audit-v1", "git_sha": git_sha(root), "timestamp": datetime.now(timezone.utc).isoformat(),
            "prompt_binding": {"rule": "every answer's and summary's prompt rebuilt from bench/hier and the leaves; sha256 and cache key equal",
                               "problems": problems[:50], "n_problems": len(problems), "status": "OK" if not problems else "FAILED"},
            "memorisation": memo,
            "generation": generation_facts(root),
            "does_not_show": ["Descriptive only: no interval, no decision. A count can be correct without the gold string in the "
                              "context because the reader counts; the split by category shows where.",
                              "Pretraining exposure of fixture v1 cannot be excluded; the split by same text and same answer bounds it only "
                              "on the variants.",
                              "The generation block counts calls, cuts and time; it scores nothing. Latency is on HPC GPUs, one request at "
                              "a time, per GPU type (each corpus ran on one type), not on the demo host. A summary cut at its token cap "
                              "is used as written, and how much a longer cap would change is not measured."]}
    (root / AUDIT).write_text(json.dumps(scrub(blob), indent=1) + "\n")
    print(json.dumps(blob["prompt_binding"], indent=1))
    return 1 if problems else 0


# ---------------------------------------------------------------- the probe report (dev seeds; no gold metric)


def _digit_tokens(text: str) -> set[str]:
    import re

    return {t.lower() for t in re.findall(r"[\w.\-:/]*\d[\w.\-:/]*", text or "")}


def probe_report(work: Path) -> dict[str, Any]:
    """From the dev outputs and caches: think-off, the system check, truncation and overflow per kind and level, prefill
    and decode rates, W's prompt_eval_count, tree shapes (BIC, eligibility, chosen k, sizes, cap events, omitted), fired
    counts, P0b's m, summary lengths, digit-token coverage and unsupported tokens, and the presence decision by its rule.
    Reads no gold: no answer, no relevant path, no metric."""
    from app.eval.llm_query_gen import read_jsonl

    out: dict[str, Any] = {"corpora": {}, "rule": spec.PRESENCE_RULE}
    pair_rows: list[dict[str, Any]] = []
    all_calls: list[dict] = []
    for f in sorted((Path(work) / "out" / "dev").glob("*.json")):
        if ".determinism-" in f.name:
            continue
        blob = json.loads(f.read_text())
        corpus = blob["corpus"]
        cache = read_jsonl(Path(work) / "cache" / "dev" / f"{corpus}.jsonl")
        by_key = {e["key"]: e for e in cache if e.get("error") is None}
        all_calls += [e for e in cache if e.get("error") is None]
        meta = blob["meta"]
        sums = blob["summaries"]
        levels: dict[str, Counter] = {}
        for s in sums:
            lvl = "file" if s["level"] == "file" else "folder_cluster_root"
            c = levels.setdefault(lvl, Counter())
            c["n"] += 1
            c["truncated"] += int(s.get("done_reason") == "length")
            c["overflowed"] += int(s["status"] == "overflowed")
            c["failed"] += int(s["status"] == "failed")
            c["empty_or_omitted"] += int(not s.get("body"))
            c["over_1200_chars"] += int(len(s.get("body") or "") > spec.READER_CUT)
        ans = blob["answers"]
        w = [a for a in ans if a["row"] == "W"]
        tree_shape = {}
        for name, t in blob["trees"].items():
            if "cluster" in t:
                cl = t["cluster"]
                tree_shape[name] = {"chosen_k": cl["chosen_k"], "stop": cl["stop"], "single_cluster": cl["single_cluster"], "omitted": cl["omitted"],
                                    "layers": [{k: L.get(k) for k in ("layer", "n", "d", "k_max", "bic", "skipped", "sizes", "min_size", "eligible",
                                                                      "unconstrained_k", "chosen_k", "members_per_cluster", "cap_events")}
                                               for L in cl["layers"]],
                                    "node_context_chars": [n["context_chars"] for n in cl["nodes"]],
                                    "soft_memberships": [len(n["members"]) for n in cl["nodes"]]}
        fills = [v for k, v in blob["fill"].items()]
        out["corpora"][corpus] = {
            "think": {"calls_with_thinking": sum(1 for e in cache if (e.get("thinking_chars") or 0) > 0), "calls": len(cache)},
            "system_check": meta.get("system_check"),
            "summaries_by_level": {k: dict(v) for k, v in levels.items()},
            "answers": {"n": len(ans), "truncated": sum(1 for a in ans if a.get("done_reason") == "length"),
                        "overflowed": sum(1 for a in ans if a["status"] == "overflowed"), "failed": sum(1 for a in ans if a["status"] == "failed")},
            "w_prompt_eval_count": {"max": max((a.get("prompt_eval_count") or 0) for a in w) if w else None,
                                    "min": min((a.get("prompt_eval_count") or 0) for a in w) if w else None, "limit": spec.CONTEXT_LENGTH},
            "trees": tree_shape, "fired": blob["fired"],
            "p0b": {"m": dict(sorted(Counter(v["m"] for v in fills).items())), "budget_not_reached": sum(1 for v in fills if v["budget_not_reached"]),
                    "budget_below_one_source": sum(1 for v in fills if v["budget_below_one_source"])},
            "summary_chars": {"p50": float(np.percentile([len(s.get("body") or "") for s in sums], 50)) if sums else None,
                              "max": max((len(s.get("body") or "") for s in sums), default=None)},
            "k1_context_chars_vs_cap": {"chars": meta.get("k1_context_chars"), "cap": spec.RAPTOR["cap_chars"]},
            "gpu": meta.get("gpu"), "jobs": meta.get("jobs")}
        # the presence pair: digit-token coverage and truncation, omitted option vs 0
        pairs = meta.get("presence_pair") or []
        trees = blob["trees"]
        for p in pairs:
            e0, e1 = by_key.get(p["omitted_key"]), by_key.get(p["zero_key"])
            if e0 is None or e1 is None:
                continue
            desc = _descendant_text(blob, p["tree"], p["node"], trees)
            d = _digit_tokens(desc)
            for which, e in (("omitted", e0), ("zero", e1)):
                body = e.get("reply") or ""
                toks = _digit_tokens(body)
                pair_rows.append({"corpus": corpus, "tree": p["tree"], "node": p["node"], "level": p["level"], "setting": which,
                                  "truncated": int(e.get("done_reason") == "length"),
                                  "coverage": (len(toks & d) / len(d)) if d else None, "unsupported": len(toks - d),
                                  "identical_to_other": (e0.get("reply") == e1.get("reply"))})
    rates: dict[str, Any] = {}
    for kind in spec.KINDS:
        es = [e for e in all_calls if e.get("kind") == kind and e.get("prompt_eval_duration") and e.get("eval_duration")]
        if es:
            pre = [e["prompt_eval_count"] / (e["prompt_eval_duration"] / 1e9) for e in es if e.get("prompt_eval_count")]
            dec = [e["eval_count"] / (e["eval_duration"] / 1e9) for e in es if e.get("eval_count")]
            ms = [e.get("wall_ms") or 0.0 for e in es]
            rates[kind] = {"calls": len(es), "prefill_tok_s_p50": round(float(np.median(pre)), 1) if pre else None,
                           "decode_tok_s_p50": round(float(np.median(dec)), 1) if dec else None,
                           "wall_s_mean": round(float(np.mean(ms)) / 1000, 2), "wall_s_total": round(float(np.sum(ms)) / 1000, 1),
                           "prompt_eval_count_max": max(e.get("prompt_eval_count") or 0 for e in es)}
    out["rates"] = rates
    out["presence_pair"] = {"rows": pair_rows}
    om = [r for r in pair_rows if r["setting"] == "omitted"]
    ze = [r for r in pair_rows if r["setting"] == "zero"]
    if om and ze:
        cov = lambda rs: math.fsum(r["coverage"] for r in rs if r["coverage"] is not None) / max(1, sum(1 for r in rs if r["coverage"] is not None))  # noqa: E731
        t_om, t_ze = sum(r["truncated"] for r in om), sum(r["truncated"] for r in ze)
        c_om, c_ze = cov(om), cov(ze)
        choose_zero = t_ze <= t_om and c_ze > c_om
        out["presence_pair"].update({"n_nodes": len(om), "truncated": {"omitted": t_om, "zero": t_ze},
                                     "mean_digit_token_coverage": {"omitted": c_om, "zero": c_ze},
                                     "identical_replies": sum(1 for r in om if r["identical_to_other"]),
                                     "decision": "presence_penalty 0" if choose_zero else "the params blob's value (option not sent)"})
    stops = []
    for corpus, rec in out["corpora"].items():
        if rec["think"]["calls_with_thinking"]:
            stops.append(f"{corpus}: thinking text in {rec['think']['calls_with_thinking']} calls")
        sc = rec.get("system_check") or {}
        if sc.get("dropped"):
            stops.append(f"{corpus}: the system string was dropped (equal prompt_eval_count)")
    loads = []
    for f in sorted((Path(work) / "jobs").glob("*.load.json")):
        m = json.loads(f.read_text())
        if m.get("dataset") == "dev":
            loads.append(m)
            if m.get("load_check") != "passed":
                stops.append(f"job {m.get('job')}: the load check failed")
    out["load_checks"] = loads
    out["stops"] = stops
    return out


def _descendant_text(blob: dict[str, Any], tree: str, node: str, trees: dict[str, Any]) -> str:
    """The text of a summary node's descendant leaves (for its digit tokens), from the corpus output."""
    t = trees[tree]
    if "cluster" in t:
        n = next(x for x in t["cluster"]["nodes"] if x["id"] == node)
        idx = n["descendant_leaves"]
    else:
        n = next(x for x in t["nodes"] if x["id"] == node)
        files = set(n["descendant_files"])
        idx = [i for i, e in enumerate(blob["table"]["nodes"]) if e["leaf"] and blob["table"]["files"][e["file"]] in files]
    return "\n".join(blob.get("leaf_texts", {}).get(str(i), "") for i in idx) if blob.get("leaf_texts") else ""


# ---------------------------------------------------------------- D0, D1 and hier-check


def _parts_files() -> list[str]:
    from app.eval.hier_gen import PARTS

    out = []
    for v in PARTS.values():
        out += list(v) if isinstance(v, tuple) else [v]
    return out


def _without_pins(source: str) -> str:
    """Part (a)'s syntax tree with the NUM_PREDICT and PRESENCE_PENALTY values blanked (the allowed D0..D1 changes)."""
    import ast

    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if any(getattr(t, "id", None) in ("NUM_PREDICT", "PRESENCE_PENALTY") for t in targets):
                node.value = ast.Constant(value=None)
    return ast.dump(tree, include_attributes=False)


def declare(root: Path, d0: str, d1: str) -> dict[str, Any]:
    from app.eval.llm_query_gen import _git, _show, changed_functions

    d0, d1 = _git(root, "rev-parse", d0).strip(), _git(root, "rev-parse", d1).strip()
    path = root / "bench/hier/declaration.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    files = [x for x in _git(root, "diff", "--name-only", d0, d1).splitlines() if x]
    changed = {}
    for rel in _parts_files():
        changed[rel] = changed_functions(_show(root, d0, rel), _show(root, d1, rel))
    earlier = list(old.get("earlier_D0") or [])
    if old.get("D0") and old["D0"] != d0:
        earlier.append(old["D0"])
    out = {**old, "D0": d0, "D1": d1, "D0_time": _git(root, "show", "-s", "--format=%cI", d0).strip(),
           "D1_time": _git(root, "show", "-s", "--format=%cI", d1).strip(), "earlier_D0": earlier,
           "d0_to_d1": {"files": files, "changed_functions": changed},
           "rule": ("between D0 and D1: (a) only NUM_PREDICT and PRESENCE_PENALTY (syntax tree), (b) cleaning fixes the probe showed, (c) "
                    "byte-identical, (d) only a bug the probe exposed with a failing test first, (e) plumbing; after D1 (a)-(d) are frozen")}
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def hier_check(root: Path) -> list[str]:
    """The five assertions of hier-check (the brief's Held-out discipline)."""
    from app.eval.llm_query_gen import _is_ancestor, _show

    path = root / "bench/hier/declaration.json"
    if not path.exists():
        return ["bench/hier/declaration.json is missing"]
    decl = json.loads(path.read_text())
    d0, d1 = decl.get("D0"), decl.get("D1")
    if not d0 or not d1:
        return ["D0 or D1 is not declared"]
    problems = []
    # 2. D1 descends from D0
    if not _is_ancestor(root, d0, d1):
        problems.append(f"D1 {d1[:12]} does not descend from D0 {d0[:12]}")
    # 3. between D0 and D1, (a) only NUM_PREDICT and PRESENCE_PENALTY, (c) not at all
    a0, a1 = _show(root, d0, "app/eval/hier_spec.py"), _show(root, d1, "app/eval/hier_spec.py")
    if a0 is None or a1 is None or _without_pins(a0) != _without_pins(a1):
        problems.append("part (a) differs between D0 and D1 beyond NUM_PREDICT and PRESENCE_PENALTY")
    if _show(root, d0, "app/eval/hier_bar.py") != _show(root, d1, "app/eval/hier_bar.py"):
        problems.append("part (c) is not byte-identical between D0 and D1")
    # 1. every fixture / test-corpus shard and every scoring run descends from D1 with (a)-(d) as at D1
    shas: dict[str, str] = {}
    manifest = root / "bench/hier/manifest.json"
    d1_time = datetime.fromisoformat(decl["D1_time"])
    if manifest.exists():
        m = json.loads(manifest.read_text())
        for cid, meta in (m.get("corpora") or {}).items():
            if cid.startswith("dev/"):
                continue
            for sha in meta.get("code_sha") or []:
                shas[sha] = f"build {cid}"
    for run in decl.get("scoring_runs") or []:
        if run.get("code_sha"):
            shas[run["code_sha"]] = f"scoring run {run['timestamp']}"
    for sha, what in sorted(shas.items()):
        if not _is_ancestor(root, d1, sha):
            problems.append(f"{what}: code {sha[:12]} does not descend from D1 {d1[:12]}")
            continue
        for rel in _parts_files():
            if _show(root, d1, rel) != _show(root, sha, rel):
                problems.append(f"{what}: {rel} differs from D1 at {sha[:12]}")
    # 4. no fixture or test-corpus call before D1's commit time; no test corpus written before it
    for rec in _gz_lines(root / "bench/hier/answers.jsonl.gz") + _gz_lines(root / "bench/hier/summaries.jsonl.gz"):
        ts = rec.get("ts")
        if ts and rec.get("dataset") in ("fixture", "variants") and datetime.fromisoformat(ts) < d1_time:
            problems.append(f"{rec['dataset']}/{rec['corpus']}: a call at {ts} precedes D1")
            break
    corpora = root / "bench/hier/corpora.json"
    if corpora.exists():
        for row in json.loads(corpora.read_text()):
            if row["seed"] in spec.TEST_SEEDS and row.get("written") and datetime.fromisoformat(row["written"]) < d1_time:
                problems.append(f"test corpus {row['seed']} was written at {row['written']}, before D1")
    # 5. the committed variant scores come from the first qualifying scoring run of their attempt
    var = root / "bench/results/hier_summaries_variants.json"
    if var.exists():
        blob = json.loads(var.read_text())
        runs = [r for r in decl.get("scoring_runs") or [] if r["dataset"] == "variants" and r.get("attempt") == blob.get("attempt")]
        if not runs:
            problems.append("the variants results file has no scoring run in declaration.json")
        elif blob.get("scoring_run") and blob["scoring_run"]["timestamp"] != runs[0]["timestamp"]:
            first = runs[0]
            if blob["scoring_run"]["seeds"] != first["seeds"]:
                problems.append("the committed variant scores are not from the first qualifying scoring run of their attempt")
    return problems


def _gz_lines(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(x) for x in fh if x.strip()]


# ---------------------------------------------------------------- the printed bar


def print_bar(root: Path) -> int:
    from app.eval import hier_bar as bar

    blobs = bar.load_blobs(root)
    out = bar.plan_outcome(blobs)
    print("M54's declared bar (hier_spec.BAR):")
    for role, conds in spec.BAR["conditions"].items():
        print(f"  role {role} ({spec.ROLE_NAMES[role]}): " + "; ".join(conds))
    for key, ch in out["bar"]["chances"].items():
        cells = "; ".join(f"{c['scope']} vs {spec.row_name(c['other'])}: {bar.fmt_block(c['block'])} {c['word'] or 'missing'}" for c in ch["cells"])
        print(f"  {key:6s} {ch['state']:6s} {cells}")
    total = sum((b.get("n_intervals") or {}).get("total", 0) + int(b.get("n_intervals_display") or 0) for b in blobs.values())
    print(f"uncorrected intervals in the M54 files: {total}")
    print(f"\noutcome: {out['readme']}")
    return 0


# ---------------------------------------------------------------- design findings (bench/results/hier_design.json)


def design_findings(root: Path, beir_dir: Path | None = None) -> dict[str, Any]:
    from app.eval.hier_design import findings

    out = findings(root, beir_dir)
    from app.eval.provenance import scrub

    (root / DESIGN).write_text(json.dumps(scrub(out), indent=1) + "\n")
    return out


# ---------------------------------------------------------------- PLAN.md row 3.3 (make hier-plan-cell)

PLAN_ROW = "3.3"
PLAN_LINK = "([routing and answer tables](README.md#bench-hier-summaries), [reference](doc/engineering-reference.md#hierarchical-summaries-measured))"


def plan_cell(root: Path) -> str:
    """Row 3.3's status cell from the committed files: plan_outcome's PLAN form (the outcome word first, the bar claims, the
    no-harm claims and every generated clause; counts and attempts in words), then the links. No typed number."""
    from app.eval import hier_bar as bar

    blobs = bar.load_blobs(root)
    if not blobs:
        return "built (extractive), not evaluated"
    out = bar.plan_outcome(blobs)
    return f"{out['plan']} {PLAN_LINK}"


def write_plan_cell(root: Path) -> str:
    """Replace row 3.3's status cell in PLAN.md (the item cell is kept)."""
    path = root / "PLAN.md"
    lines = path.read_text().split("\n")
    for i, line in enumerate(lines):
        cells = line.split("|")
        if len(cells) >= 5 and cells[1].strip() == PLAN_ROW:
            lines[i] = f"| {PLAN_ROW} | {cells[2].strip()} | {plan_cell(root)} |"
            path.write_text("\n".join(lines))
            return lines[i]
    raise ValueError(f"PLAN.md has no row {PLAN_ROW}")


# ---------------------------------------------------------------- the optional CPU re-derivation (make hier-rederive)


def rederive(root: Path, corpora_dir: Path | None, *, embedder: Any = None, datasets: Sequence[str] = ("fixture", "variants")) -> dict[str, Any]:
    """Every merged corpus rebuilt with no LLM: the leaves (variants regenerated from their seeds), bge-small re-embedding on
    this machine (a CPU), the trees re-clustered (PCA and GMM) with each summary body read back from summaries.jsonl.gz
    by its prompt, every collapsed index rebuilt and every question re-ranked; then each row's ranking sha256 against the
    committed one. M46's near-tie reading: a different hash with equal per-query metrics is a near tie, not a failure. A
    summary prompt the cache does not hold (a CPU embedding that moved a GMM assignment) is reported; the committed
    trees.json.gz stays the record."""
    from app.eval import hier_arms as arms
    from app.eval.hier_bar import retrieval_scores
    from app.eval.hier_gen import load_embedder
    from app.eval.hier_score import gold_of
    from app.graph.raptor import build_cluster_tree

    trees, rankings, _, summaries = _read(root)
    emb = embedder or load_embedder("bge-small")
    out: dict[str, Any] = {"corpora": {}}
    for cid, c in trees["corpora"].items():
        dataset, corpus = cid.split("/", 1)
        if dataset not in datasets:
            continue
        leaves = leaves_for(root, dataset, corpus, corpora_dir)
        memo = arms.MemoEmbedder(emb)
        gold, _ = gold_of(root, dataset, corpus)
        questions = [(g.id, g.question) for g in gold]
        sm = [s for s in summaries if s["dataset"] == dataset and s["corpus"] == corpus]
        by_prompt = {s["prompt_sha256"]: s for s in sm}
        misses: list[str] = []

        def summarize(bodies, name="?"):
            rec = by_prompt.get(spec.prompt_sha256(spec.summary_prompt(bodies)))
            if rec is None:
                misses.append(name)
                return None
            return rec.get("body")

        pt = arms.path_tree(leaves)
        rebuilt: dict[str, Any] = {"path": pt}
        bodies: dict[str, dict[str, str | None]] = {"path": {s["node"]: s.get("body") for s in sm if s["tree"] == "path"}}
        tree_match = {"path": pt.sha256() == c["trees"]["path"]["tree_sha256"]}
        for name, rec in c["trees"].items():
            if rec["kind"] != "cluster":
                continue
            ct = build_cluster_tree(leaves, memo.encode, lambda b, name=name: summarize(b, name), spec.RAPTOR, rec["cluster"]["seed"])
            rebuilt[name] = arms.cluster_tree(ct, leaves, name)
            bodies[name] = {n.node_id: n.body for n in ct.nodes}
            tree_match[name] = rebuilt[name].sha256() == rec["tree_sha256"]
        rows = [r["row"] for r in rankings if r["dataset"] == dataset and r["corpus"] == corpus]
        built = arms.build_rows(leaves, rebuilt, bodies, questions, memo, reader_questions={}, rows=rows)
        per_row = {}
        for r in rankings:
            if r["dataset"] != dataset or r["corpus"] != corpus:
                continue
            again = [built.rankings[r["row"]][qid] for qid in r["ids"]] if r["row"] in built.rankings else None
            same = again is not None and arms.ranking_sha256(again) == r["ranking_sha256"]
            state = "equal"
            if not same:
                if again is None:
                    state = "not rebuilt"
                else:
                    rel = {g.id: g.relevant_ids() for g in gold}
                    diff = sum(1 for qid, a, b in zip(r["ids"], again, r["rankings"])
                               if retrieval_scores(a, built.table, rel[qid]) != retrieval_scores(b, c["table"], rel[qid]))
                    state = "near tie (equal per-query metrics)" if diff == 0 else f"differs on {diff} questions"
            per_row[r["row"]] = state
        out["corpora"][cid] = {"trees_equal": tree_match, "summary_prompts_not_in_the_cache": misses, "rows": per_row}
    states = [s for c in out["corpora"].values() for s in c["rows"].values()]
    out["summary"] = {"rows_equal": sum(1 for s in states if s == "equal"), "near_ties": sum(1 for s in states if s.startswith("near tie")),
                      "differ": sum(1 for s in states if s.startswith("differs") or s == "not rebuilt"), "rows": len(states)}
    return out
