"""M54, part (e): the scoring run (make bench-hier, make bench-hier-variants). CPU, no model: it reads bench/hier
(rankings, answers, trees) and the gold (fixture: bench/gold; variants: build_gold(variant_spec(seed)), a pure function),
re-derives the node-to-file expansion, recomputes every metric, and writes the results file and its per-query sidecar.
Every decision (the populations, the comparisons, both bootstraps, the words, the chance states, the outcome) is
app/eval/hier_bar.py's; this module assembles the file around it (headers, provenance, descriptive blocks).

One look at the variants (hier_spec.VARIANT_SCORING): `--dataset variants` refuses to run unless all 24 test corpora are
merged, or the date is the cut date or later (then it scores the completed seed prefix). Every scoring run appends
(timestamp, code SHA, seeds present, attempt) to bench/hier/declaration.json. The module never imports an LLM client.
"""

from __future__ import annotations

import gzip
import json
import math
from collections import Counter
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.eval import hier_bar as bar
from app.eval import hier_spec as spec

ROOT = Path(__file__).resolve().parents[2]
HIER = "bench/hier"
DECLARATION = "bench/hier/declaration.json"


# ---------------------------------------------------------------- bench/hier readers


def read_gz_lines(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"{path.name} is missing")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def read_trees(root: Path) -> dict[str, Any]:
    path = root / HIER / "trees.json.gz"
    if not path.exists():
        raise FileNotFoundError("trees.json.gz is missing")
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def corpora_of(trees: dict[str, Any], dataset: str) -> list[str]:
    ids = [c.split("/", 1)[1] for c in trees["corpora"] if c.split("/", 1)[0] == dataset]
    return sorted(ids, key=lambda c: (c != "fixture", int(c) if c.isdigit() else 0))


# ---------------------------------------------------------------- gold


def gold_of(root: Path, dataset: str, corpus: str) -> tuple[list[Any], list[str]]:
    """(the corpus's gold questions in gold order, their template names)."""
    from bench.corpus.build import V1, build_gold

    meta: list[dict] = []
    if dataset == "fixture":
        from app.eval.gold import load_gold

        build_gold(V1, meta)
        return load_gold(root / "bench" / "gold" / "questions.jsonl"), [m["template"] for m in meta]
    from app.rl.corpora import variant_spec

    qs = build_gold(variant_spec(int(corpus)), meta)
    return qs, [m["template"] for m in meta]


def fixture_reference(root: Path) -> dict[str, Any]:
    from app.eval.gold import load_gold
    from app.rl.corpora import normalise_question

    gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
    return {"text": {normalise_question(q.question) for q in gold}, "answer_by_pos": [q.answer.strip().lower() for q in gold],
            "text_by_pos": [normalise_question(q.question) for q in gold]}


# ---------------------------------------------------------------- the sidecar from bench/hier


def _missing(root: Path, dataset: str, corpora: Sequence[str], rankings: dict, answers: dict) -> list[str]:
    """What the build writes for each corpus and bench/hier lacks: a ranking of every ranked row of the dataset (one list
    per gold question) and an answer for every (reader row, question) that hier_gen.reader_questions names. Expected from
    the dataset and the gold, never from the records present, so a row missing on every corpus is listed too."""
    from app.eval.hier_gen import reader_questions

    ranked = [r for r in spec.RANKED_ROWS if r in spec.rows_for(dataset)]
    out = []
    for corpus in corpora:
        gold, _ = gold_of(root, dataset, corpus)
        for row in ranked:
            rk = rankings.get((corpus, row))
            if rk is None:
                out.append(f"{dataset}/{corpus} ranking {row}")
            elif len(rk["rankings"]) != len(gold):
                out.append(f"{dataset}/{corpus} ranking {row}: {len(rk['rankings'])} lists for {len(gold)} questions")
        for row, qids in reader_questions(gold, dataset).items():
            out += [f"{dataset}/{corpus} answer {row} {qid}" for qid in qids if (corpus, row, qid) not in answers]
    return out


def missing_records(root: Path, dataset: str, seeds: Sequence[str] | None = None) -> list[str]:
    """The rankings and answers bench/hier lacks for `dataset` (default corpora: every merged one); [] when complete."""
    trees = read_trees(root)
    corpora = list(seeds) if seeds is not None else corpora_of(trees, dataset)
    rankings = {(r["corpus"], r["row"]): r for r in read_gz_lines(root / HIER / "rankings.jsonl.gz") if r["dataset"] == dataset}
    answers = {(a["corpus"], a["row"], a["qid"]) for a in read_gz_lines(root / HIER / "answers.jsonl.gz") if a["dataset"] == dataset}
    return _missing(root, dataset, corpora, rankings, answers)


def sidecar_from_hier(root: Path, dataset: str, seeds: Sequence[str] | None = None) -> dict[str, Any]:
    """The cell tables and every per-cell value of one dataset, recomputed from bench/hier and the gold. `seeds`: the
    corpora to include (default: every merged corpus of the dataset). A missing ranking or answer stops it and lists what
    is missing (Pipeline, step 3), so no cell becomes None by omission; the only None cells are the structural ones (a
    reader row with no answer for a question by design, e.g. the fixture's simple_factual questions outside P0, H1, H2)."""
    from app.rl.corpora import normalise_question
    from app.rl.results import gold_form

    trees = read_trees(root)
    corpora = list(seeds) if seeds is not None else corpora_of(trees, dataset)
    rankings = {(r["corpus"], r["row"]): r for r in read_gz_lines(root / HIER / "rankings.jsonl.gz") if r["dataset"] == dataset}
    answers = {(a["corpus"], a["row"], a["qid"]): a for a in read_gz_lines(root / HIER / "answers.jsonl.gz") if a["dataset"] == dataset}
    missing = _missing(root, dataset, corpora, rankings, answers)
    if missing:
        raise SystemExit(f"{dataset}: {len(missing)} rankings or answers missing from bench/hier (the run stops):\n  "
                         + "\n  ".join(missing[:200]))
    ref = fixture_reference(root)
    rcells: dict[str, list] = {k: [] for k in ("id", "unit", "corpus", "category", "form", "same_text", "same_answer")}
    acells: dict[str, list] = {k: [] for k in ("id", "unit", "corpus", "category", "form", "same_text", "same_answer")}
    r_scores: dict[str, dict[str, list]] = {}
    a_scores: dict[str, dict[str, list]] = {}
    units: list[str] = []
    r_rows = [r for r in spec.RANKED_ROWS if any((c, r) in rankings for c in corpora)]
    a_rows = [r for r in spec.READER_ROWS if any(k[1] == r for k in answers)]
    for corpus in corpora:
        c = trees["corpora"][f"{dataset}/{corpus}"]
        gold, templates = gold_of(root, dataset, corpus)
        if [g.id for g in gold] != c["ids"]:
            raise RuntimeError(f"{dataset}/{corpus}: the gold ids are not the build's")
        for t in templates:
            if t not in units:
                units.append(t)
        pos = {qid: i for i, qid in enumerate(c["ids"])}
        reader_ids = sorted({k[2] for k in answers if k[0] == corpus}, key=pos.get)
        for i, g in enumerate(gold):
            same_text = normalise_question(g.question) in ref["text"]
            # the fixture's answer at the same template position (the variants keep the fixture's template order),
            # independent of the text: the memorisation audit splits by text x answer
            same_answer = i < len(ref["answer_by_pos"]) and g.answer.strip().lower() == ref["answer_by_pos"][i]
            for k, v in (("id", g.id), ("unit", templates[i]), ("corpus", corpus), ("category", g.category), ("form", gold_form(g.answer)),
                         ("same_text", bool(same_text)), ("same_answer", bool(same_answer))):
                rcells[k].append(v)
            for row in r_rows:
                rk = rankings.get((corpus, row))
                vals = bar.retrieval_scores(rk["rankings"][i], c["table"], g.relevant_ids()) if rk else None
                for m in bar.R_METRICS:
                    r_scores.setdefault(row, {}).setdefault(m, []).append(None if vals is None else vals[m])
        for qid in reader_ids:
            i = pos[qid]
            g = gold[i]
            same_text = rcells["same_text"][len(rcells["id"]) - len(gold) + i]
            same_answer = rcells["same_answer"][len(rcells["id"]) - len(gold) + i]
            for k, v in (("id", qid), ("unit", templates[i]), ("corpus", corpus), ("category", g.category), ("form", gold_form(g.answer)),
                         ("same_text", same_text), ("same_answer", same_answer)):
                acells[k].append(v)
            for row in a_rows:
                a = answers.get((corpus, row, qid))
                vals = bar.answer_scores(a["reply"], a["status"], g.answer, g.question) if a else None
                for m in bar.A_METRICS:
                    a_scores.setdefault(row, {}).setdefault(m, []).append(None if vals is None else vals[m])
    held = None
    if dataset == "fixture":
        from app.eval.gold import load_gold
        from app.eval.rerank_arms import split_questions

        gold = load_gold(root / "bench" / "gold" / "questions.jsonl")
        held = {gold[i].id for i in split_questions(gold)[1]}
    return {"schema": bar.SIDECAR_SCHEMA, "dataset": dataset, "seeds": corpora, "corpora": corpora, "units": {"R": units, "A": units},
            "tables": {"R": rcells, "A": acells}, "scores": {"R": r_scores, "A": a_scores},
            "scopes": bar.scope_populations(dataset, rcells, acells, held)}


# ---------------------------------------------------------------- descriptive blocks (decide nothing)


def descriptive(root: Path, dataset: str, sidecar: dict[str, Any], corpora: Sequence[str]) -> dict[str, Any]:
    """Per row: tree shapes and tree_sha256, summary-node counts and omitted nodes, fired counts, files placed by path
    order, P0b's m distribution, prompt tokens and LLM ms on the named GPU, distinct numbers per answer; per category
    means; H0's fired counts per scope; the single-cluster corpora."""
    trees = read_trees(root)
    answers = [a for a in read_gz_lines(root / HIER / "answers.jsonl.gz") if a["dataset"] == dataset and a["corpus"] in corpora]
    summaries = [s for s in read_gz_lines(root / HIER / "summaries.jsonl.gz") if s["dataset"] == dataset and s["corpus"] in corpora]
    out: dict[str, Any] = {"corpora": {}, "rows": {}}
    single = 0
    for corpus in corpora:
        c = trees["corpora"][f"{dataset}/{corpus}"]
        shape = {}
        for name, t in c["trees"].items():
            rec = {"tree_sha256": t["tree_sha256"], "n_nodes": len(t["nodes"]), "omitted": t.get("omitted") or []}
            if "cluster" in t:
                cl = t["cluster"]
                rec.update(chosen_k=cl["chosen_k"], stop=cl["stop"], single_cluster=cl["single_cluster"],
                           layers=[{k: L.get(k) for k in ("layer", "n", "d", "k_max", "bic", "skipped", "sizes", "min_size", "eligible",
                                                          "unconstrained_k", "chosen_k", "members_per_cluster")} | {"cap_events": len(L.get("cap_events") or [])}
                                   for L in cl["layers"]])
            shape[name] = rec
        single += int(bool(c.get("single_cluster")))
        out["corpora"][corpus] = {"trees": shape, "fired": c.get("fired"), "h0_fired": sum(1 for v in c["h0_levels"].values() if v != "chunk"),
                                  "gate_fired": sum(1 for v in c["gate"].values() if v)}
    out["single_cluster_corpora"] = single
    out["path_tree_llm_omitted"] = sum(1 for s in summaries if s["tree"] == "path" and not s.get("body"))
    out["summary_counts"] = {"calls": len({s["key"] for s in summaries}), "failed": sum(1 for s in summaries if s["status"] == "failed"),
                             "overflowed": sum(1 for s in summaries if s["status"] == "overflowed"),
                             "truncated": sum(1 for s in summaries if s.get("done_reason") == "length"),
                             "thinking": sum(1 for s in summaries if (s.get("thinking_chars") or 0) > 0),
                             "over_1200_chars": sum(1 for s in summaries if len(s.get("body") or "") > spec.READER_CUT)}
    by_row: dict[str, list[dict]] = {}
    for a in answers:
        by_row.setdefault(a["row"], []).append(a)
    for row, recs in by_row.items():
        ms = [float(r["wall_ms"]) for r in recs if r.get("wall_ms") is not None]
        toks = [int(r["prompt_eval_count"]) for r in recs if r.get("prompt_eval_count") is not None]
        out["rows"][row] = {"name": spec.row_name(row), "answers": len(recs),
                            "failed": sum(1 for r in recs if r["status"] == "failed"), "overflowed": sum(1 for r in recs if r["status"] == "overflowed"),
                            "truncated": sum(1 for r in recs if r.get("done_reason") == "length"),
                            "thinking": sum(1 for r in recs if (r.get("thinking_chars") or 0) > 0),
                            "mean_prompt_tokens": round(math.fsum(toks) / len(toks), 1) if toks else None,
                            "llm_ms": {"p50": round(float(np.percentile(ms, 50)), 1), "p95": round(float(np.percentile(ms, 95)), 1)} if ms else None,
                            "gpu": sorted({r.get("gpu") for r in recs if r.get("gpu")})}
    fills = {}
    for corpus in corpora:
        for key, info in trees["corpora"][f"{dataset}/{corpus}"]["fill"].items():
            row = key.split("/", 1)[0]
            fills.setdefault(row, []).append(info)
    for row, infos in fills.items():
        ms = [i["m"] for i in infos]
        out["rows"].setdefault(row, {"name": spec.row_name(row)})["fill"] = {
            "m": dict(sorted(Counter(ms).items())), "m_mean": round(math.fsum(ms) / len(ms), 2),
            "budget_not_reached": sum(1 for i in infos if i["budget_not_reached"]),
            "budget_below_one_source": sum(1 for i in infos if i["budget_below_one_source"])}
    a_tab = sidecar["tables"]["A"]
    for row, vals in sidecar["scores"]["A"].items():
        nn = [v for v in vals["n_numbers"] if v is not None]
        e2fb = [v for v in vals["e2_fallback"] if v is not None]
        out["rows"].setdefault(row, {"name": spec.row_name(row)})["numbers_per_answer"] = {
            "mean": round(math.fsum(nn) / len(nn), 3) if nn else None, "share_two_or_more": round(sum(1 for v in nn if v >= 2) / len(nn), 4) if nn else None}
        out["rows"][row]["e2_fallbacks"] = int(sum(e2fb))
    r_tab = sidecar["tables"]["R"]
    for row, vals in sidecar["scores"]["R"].items():
        po = [v for v in vals["path_order"] if v is not None]
        out["rows"].setdefault(row, {"name": spec.row_name(row)})["files_placed_by_path_order"] = int(sum(po))
    cats = {}
    for cat in spec.TARGET_CATEGORIES:
        cats[cat] = {}
        for row, vals in sidecar["scores"]["R"].items():
            xs = [vals["ndcg@10"][i] for i in range(len(r_tab["id"])) if r_tab["category"][i] == cat and vals["ndcg@10"][i] is not None]
            if xs:
                cats[cat].setdefault(row, {})["ndcg@10"] = round(math.fsum(xs) / len(xs), 4)
        for row, vals in sidecar["scores"]["A"].items():
            xs = [vals["em"][i] for i in range(len(a_tab["id"])) if a_tab["category"][i] == cat and a_tab["form"][i] == "single_value"
                  and vals["em"][i] is not None]
            if xs:
                cats[cat].setdefault(row, {})["em"] = round(math.fsum(xs) / len(xs), 4)
    out["per_category_means"] = cats
    return out


def decompose_role_r(root: Path, dataset: str, corpora: Sequence[str], sidecar: dict[str, Any]) -> dict[str, Any]:
    """Descriptive, CPU only (decides nothing): per ranked row, the target-scope nDCG@10 delta against P0 (a) as scored,
    (b) re-scored with the row's summary nodes dropped from its ranked list (leaf re-ordering only), and (c) split by the
    type of the node that first credits a gold file (leaf, file, folder or cluster, root); the fired counts (a summary
    node in the top 10, summed over corpora) beside each arm's paths control, with the generated caveat when a control's
    count is under half its arm's."""
    from app.eval.hier_arms import expand
    from app.eval.metrics import score_query

    trees = read_trees(root)
    rankings = {(r["corpus"], r["row"]): r for r in read_gz_lines(root / HIER / "rankings.jsonl.gz") if r["dataset"] == dataset}
    out: dict[str, Any] = {"rows": {}, "fired_top10": {}, "caveats": []}
    rows = [r for r in spec.RANKED_ROWS if r != "P0" and any((c, r) in rankings for c in corpora)]
    acc: dict[str, dict[str, list[float]]] = {r: {"as_scored": [], "leaves_only": [], "p0": []} for r in rows}
    by_type: dict[str, Counter] = {r: Counter() for r in rows}
    n_type: dict[str, Counter] = {r: Counter() for r in rows}
    for corpus in corpora:
        c = trees["corpora"][f"{dataset}/{corpus}"]
        table = c["table"]
        level = {}
        for name, t in c["trees"].items():
            for n in t["nodes"]:
                lv = n["level"] if t["kind"] == "path" else ("root" if n["label"] == "corpus" else "cluster")
                level[f"__hier__/{name}/{n['id']}"] = {"corpus": "root", "folder": "folder or cluster", "cluster": "folder or cluster"}.get(lv, lv)
        gold, _ = gold_of(root, dataset, corpus)
        p0 = rankings[(corpus, "P0")]["rankings"]
        for i, g in enumerate(gold):
            if g.category not in spec.TARGET_CATEGORIES:
                continue
            rel = set(g.relevant_ids())
            base = score_query(expand(p0[i], table)[0], list(rel))["ndcg@10"]
            for row in rows:
                rk = rankings.get((corpus, row))
                if rk is None:
                    continue
                ranking = rk["rankings"][i]
                full = score_query(expand(ranking, table)[0], list(rel))["ndcg@10"]
                leaves = [j for j in ranking if table["nodes"][j]["leaf"]]
                only = score_query(expand(leaves, table)[0], list(rel))["ndcg@10"]
                acc[row]["as_scored"].append(full)
                acc[row]["leaves_only"].append(only)
                acc[row]["p0"].append(base)
                first = "none"
                for j in ranking:
                    e = table["nodes"][j]
                    files = {table["files"][e["file"]]} if e["leaf"] else {table["files"][f] for f in e["files"]}
                    if files & rel:
                        first = "leaf" if e["leaf"] else level.get(e["ref"], "summary")
                        break
                by_type[row][first] += full - base
                n_type[row][first] += 1
    for row in rows:
        a = acc[row]
        n = len(a["p0"])
        if not n:
            continue
        mean = lambda xs: math.fsum(xs) / len(xs)  # noqa: E731
        out["rows"][row] = {"name": spec.row_name(row), "n": n, "delta_as_scored": round(mean(a["as_scored"]) - mean(a["p0"]), 4),
                            "delta_leaves_only": round(mean(a["leaves_only"]) - mean(a["p0"]), 4),
                            "delta_by_first_crediting_node": {k: {"sum_of_deltas_over_n": round(v / n, 4), "questions": n_type[row][k]}
                                                              for k, v in sorted(by_type[row].items())}}
    fired: dict[str, int] = {}
    for corpus in corpora:
        for row, f in (trees["corpora"][f"{dataset}/{corpus}"].get("fired") or {}).items():
            fired[row] = fired.get(row, 0) + int(f.get("summary_in_top10", 0))
    out["fired_top10"] = fired
    for arm, ctrl in (("H1", "K1"), ("H2", "K2")):
        if arm in fired and ctrl in fired and fired[ctrl] < fired[arm] / 2:
            out["caveats"].append(f"`{spec.row_name(ctrl)}` puts a summary node in the top 10 on {fired[ctrl]} questions against "
                                  f"{fired[arm]} for `{spec.row_name(arm)}`: \"content beyond names\" is not separated from how readily a node ranks")
    return out


DISPLAY_ROWS = {"R": ("H3", "H4", "K1", "K2"), "A": ("H3", "H4", "P0b(H1)", "P0b(H2)")}


def display_comparisons(sidecar: dict[str, Any], scope: str) -> list[dict[str, Any]]:
    """The README tables' "delta vs P0" for the rows the declared comparisons do not set against P0 (H3, H4, K1, K2 in
    role R; H3, H4 and the P0b controls in role A): secondary intervals computed by hier_bar.comparison_block, stored
    apart from the declared comparisons (`display_comparisons`), counted in `n_intervals_display`, and recomputed by
    `make hier-rescore` (rescore_display). They decide nothing."""
    out = []
    pops = sidecar["scopes"][scope]
    for role in spec.SCOPES[scope]["roles"]:
        if role not in pops:
            continue
        have = sidecar["scores"]["R" if role == "R" else "A"]
        for row in DISPLAY_ROWS[role]:
            if row in have and "P0" in have:
                out.append(bar.comparison_block(sidecar, scope, row, "P0", spec.METRIC[role], role, "secondary"))
    return [c for c in out if c.get("word") is not None]


def rescore_display(root: Path) -> tuple[int, list[str]]:
    """(files checked, differences) of the display comparisons, from each results file's sidecar."""
    checked, problems = 0, []
    for dataset, rel in bar.RESULTS.items():
        path = root / rel
        if not path.exists():
            continue
        blob = json.loads(path.read_text())
        side = json.loads(bar.sidecar_path(path).read_text())
        for scope, block in (blob.get("scopes") or {}).items():
            again = display_comparisons(side, scope)
            bar._differences(f"{rel}: {scope}.display_comparisons", block.get("display_comparisons") or [], again, problems)
        n = sum(len(b.get("display_comparisons") or []) for b in (blob.get("scopes") or {}).values())
        if n != blob.get("n_intervals_display", 0):
            problems.append(f"{rel}: n_intervals_display {blob.get('n_intervals_display')} but {n} display comparisons")
        checked += 1
    return checked, problems


def h0_fired_by_scope(sidecar: dict[str, Any], trees: dict[str, Any], dataset: str) -> dict[str, dict[str, int]]:
    tab = sidecar["tables"]["R"]
    out = {}
    for scope, pops in sidecar["scopes"].items():
        if "R" not in pops:
            continue
        idx = pops["R"]["idx"]
        fired = sum(1 for i in idx if trees["corpora"][f"{dataset}/{tab['corpus'][i]}"]["h0_levels"].get(tab["id"][i], "chunk") != "chunk")
        out[scope] = {"fired": fired, "n": len(idx)}
    return out


def not_blind(root: Path, dataset: str, sidecar: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "read_at_design": ["all 136 fixture v1 questions with answers and gold paths",
                           "the committed per-query scores of hybrid@bge-small and hybrid+bge-rerank@bge-small/fp32-512/top20",
                           "M47's design findings from the committed jury_v3 judge files",
                           "the aggregation questions and answers of dev seeds 1001 and 1002",
                           "answer-form counts of variant seeds 401-424 (not used)",
                           "gold-free dev-seed checks at review (fixture overlap, a CPU GMM fit, the W prompt's token count)"],
        "test_seeds_generated_before_D1": False}
    if dataset == "variants":
        tab = sidecar["tables"]["R"]
        per_seed: dict[str, dict[str, int]] = {}
        per_template: dict[str, dict[str, int]] = {}
        for i in range(len(tab["id"])):
            if tab["category"][i] not in spec.TARGET_CATEGORIES:
                continue
            s = per_seed.setdefault(tab["corpus"][i], {"same_text": 0, "same_answer": 0, "same_text_and_answer": 0})
            t = per_template.setdefault(tab["unit"][i], {"same_text": 0, "same_answer": 0, "same_text_and_answer": 0})
            for d in (s, t):
                d["same_text"] += int(tab["same_text"][i])
                d["same_answer"] += int(tab["same_answer"][i])
                d["same_text_and_answer"] += int(tab["same_text"][i] and tab["same_answer"][i])
        out["target_questions_with_fixture_text"] = {"per_seed": per_seed, "per_template": per_template}
    return out


def served_differences() -> dict[str, Any]:
    from app.eval.served_stack import COMPOSE_API_ENV

    return {"compose_api_env": {k: v for k, v in COMPOSE_API_ENV.items()},
            "parent_here": "plain hybrid@bge-small: router off, no reranker, no staleness, retrieve_k 50, reader n 8 at the 1,200-character cut"}


# ---------------------------------------------------------------- the declaration log and the one-look rule


def declaration(root: Path) -> dict[str, Any]:
    path = root / DECLARATION
    return json.loads(path.read_text()) if path.exists() else {}


def variant_prefix(merged: Sequence[str]) -> list[str]:
    """The completed seed prefix: 501, 502, ... while merged."""
    have = set(merged)
    out = []
    for s in spec.TEST_SEEDS:
        if f"{s:04d}" not in have:
            break
        out.append(f"{s:04d}")
    return out


def may_score_variants(merged: Sequence[str], today: date | None = None) -> tuple[bool, list[str], str]:
    """(allowed, the corpora to score, why) under VARIANT_SCORING."""
    today = today or date.today()  # the local date: the cut opens at local midnight
    prefix = variant_prefix(merged)
    if len(prefix) == len(spec.TEST_SEEDS):
        return True, prefix, "all 24 test corpora merged"
    cut = date.fromisoformat(spec.VARIANT_SCORING["cut_date"])
    if today >= cut:
        return True, prefix, f"the cut ({cut.isoformat()}): the completed seed prefix of {len(prefix)} corpora"
    return False, prefix, (f"refused: {len(prefix)} of {len(spec.TEST_SEEDS)} test corpora merged and the cut date "
                           f"{cut.isoformat()} has not come (one look at the variants)")


def log_scoring_run(root: Path, dataset: str, corpora: Sequence[str], code_sha: str | None, why: str) -> dict[str, Any]:
    path = root / DECLARATION
    decl = declaration(root)
    entry = {"timestamp": datetime.now(timezone.utc).isoformat(), "dataset": dataset, "code_sha": code_sha, "seeds": list(corpora),
             "attempt": spec.ATTEMPT, "why": why}
    decl.setdefault("scoring_runs", []).append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decl, indent=1) + "\n")
    return entry


# ---------------------------------------------------------------- the scoring run


def score(root: Path, dataset: str, *, today: date | None = None, log: bool = True) -> tuple[dict[str, Any], dict[str, Any]]:
    """(the results blob, its sidecar) of one dataset."""
    from app.eval.provenance import command_line, git_sha, git_state, run_provenance, scrub

    started = git_state(root)
    trees = read_trees(root)
    merged = corpora_of(trees, dataset)
    why = "fixture merged"
    corpora = merged
    if dataset == "variants":
        ok, corpora, why = may_score_variants(merged, today)
        if not ok:
            raise SystemExit(why)
    elif not merged:
        raise SystemExit("the fixture is not merged")
    sidecar = sidecar_from_hier(root, dataset, corpora)
    blob: dict[str, Any] = {"schema": bar.SCHEMA, "git_sha": git_sha(root), **run_provenance(root=root, started=started),
                            "timestamp": datetime.now(timezone.utc).isoformat(), "command": command_line(), "dataset": dataset,
                            "corpora": corpora, "n_corpora": len(corpora), "attempt": spec.ATTEMPT}
    decl = declaration(root)
    blob["declaration"] = {k: decl.get(k) for k in ("D0", "D1", "D0_time", "D1_time")}
    h0 = h0_fired_by_scope(sidecar, trees, dataset)
    blob["h0_fired"] = h0
    blob["h0_fires"] = any(v["fired"] for v in h0.values())
    if dataset == "fixture":
        manifest = json.loads((root / HIER / "manifest.json").read_text())
        blob["reproduction"] = (manifest["corpora"].get("fixture/fixture") or {}).get("reproduction")
    desc = descriptive(root, dataset, sidecar, corpora)
    desc["role_r_decomposition"] = decompose_role_r(root, dataset, corpora, sidecar)
    blob["single_cluster_corpora"] = desc["single_cluster_corpora"]
    blob["single_cluster_all"] = dataset == "variants" and bool(corpora) and desc["single_cluster_corpora"] == len(corpora)
    blob["scopes"] = {}
    for scope in sidecar["scopes"]:
        pops = sidecar["scopes"][scope]
        blob["scopes"][scope] = {"populations": {k: len(v["idx"]) for k, v in pops.items()},
                                 "comparisons": bar.scope_comparisons(sidecar, scope, blob["h0_fires"]),
                                 "means": bar.row_means(sidecar, scope),
                                 "display_comparisons": display_comparisons(sidecar, scope)}
    blob["n_intervals"] = bar.count_intervals(blob)
    blob["n_intervals_display"] = sum(len(b["display_comparisons"]) for b in blob["scopes"].values())
    blob["bar_chances"] = spec.BAR_CHANCES
    blob["bar"] = spec.BAR
    blob["rows"] = {r: spec.ROWS[r] for r in spec.rows_for(dataset)}
    blob["descriptive"] = desc
    blob["presence_penalty"] = {"value": spec.PRESENCE_PENALTY, "rule": spec.PRESENCE_RULE}
    blob["gpu_per_corpus"] = {c: (json.loads((root / HIER / "manifest.json").read_text())["corpora"].get(f"{dataset}/{c}") or {}).get("gpu")
                              for c in corpora}
    blob["resampling_units"] = {scope: {k: {"cells": len(v["idx"]),
                                            "template_units": len({sidecar["tables"][v["table"]]["unit"][i] for i in v["idx"]}),
                                            "corpora": len({sidecar["tables"][v["table"]]["corpus"][i] for i in v["idx"]})}
                                        for k, v in pops.items()} for scope, pops in sidecar["scopes"].items()}
    blob["not_blind"] = not_blind(root, dataset, sidecar)
    blob["served_differences"] = served_differences()
    blob["does_not_show"] = list(spec.DOES_NOT_SHOW)
    blob["raptor_departures"] = list(spec.RAPTOR_DEPARTURES)
    blob["scoring_run"] = log_scoring_run(root, dataset, corpora, started.get("git_head"), why) if log else None
    blobs = {d: b for d, b in bar.load_blobs(root).items() if d != dataset}
    blobs[dataset] = blob
    if dataset == "variants":
        out = bar.plan_outcome(blobs)
        blob["outcome"] = {k: out[k] for k in ("word", "plan", "readme", "states", "k", "j")}
    sidecar.update({"git_sha": blob["git_sha"], "timestamp": blob["timestamp"],
                    "about": "per-question values of the results file with the same name (.json), unrounded: `make hier-rescore` recomputes "
                             "every comparison block, mean and the outcome from them, and every value from bench/hier"})
    return scrub(blob), sidecar


def write(root: Path, dataset: str, blob: dict[str, Any], sidecar: dict[str, Any]) -> None:
    path = root / bar.RESULTS[dataset]
    path.write_text(json.dumps(blob, indent=1, ensure_ascii=False) + "\n")
    bar.sidecar_path(path).write_text(json.dumps(sidecar, separators=(",", ":"), ensure_ascii=False) + "\n")


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", choices=("fixture", "variants"))
    p.add_argument("--rescore-display", action="store_true", help="recompute the README's display comparisons from the sidecars")
    args = p.parse_args(argv)
    if args.rescore_display:
        checked, problems = rescore_display(ROOT)
        for line in problems[:40]:
            print(f"  - {line}")
        print(f"hier display comparisons: {'OK' if not problems else f'{len(problems)} differences'}, {checked} files")
        return 1 if problems else 0
    if not args.dataset:
        p.error("pass --dataset or --rescore-display")
    blob, sidecar = score(ROOT, args.dataset)
    write(ROOT, args.dataset, blob, sidecar)
    print(json.dumps({"dataset": args.dataset, "corpora": blob["n_corpora"], "n_intervals": blob["n_intervals"],
                      "outcome": (blob.get("outcome") or {}).get("readme")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
