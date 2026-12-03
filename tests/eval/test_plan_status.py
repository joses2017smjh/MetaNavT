"""B27: the repository PLAN.md's status column says what the results files and the served code say.

A status cell states a measured verdict as "`<row>` <verdict> vs `<reference>`" (more than one reference may follow
the same row: "`<row>` below zero vs `<a>` and covers zero vs `<b>`"), with the verdict word read off the paired
bootstrap interval of nDCG@10 the way the generated tables read it (app.eval.report.verdict); for the search policy
(search_policy.json, M44) the verdict is that of exact match, the metric of the bar declared before it was trained; for
LLM-in-the-loop prompt injection (M50's comparison file) it is that of the planted value delivered to the user, where
lower is better, for every model whose entry the declared outcome table gave an interval; for the agent loops
(agent_loops.json, M47) it is the word that file stores for success at pass^1 on the bar's population and label rule
(stages P0 and P2, computed verdicts only; agent_loops_verdicts), every one of which must have its claim.
Every such claim must equal the verdict of that row against that reference in one of the results files below, and
every evaluated prototype arm of frontier.json, frontier_neural.json and rerank_arms.json, the search policy's
headline row against each of its references, and every injection verdict with an interval must have its claim, so a
recorded loser cannot drop out of the plan. The item and status columns type no number: the numbers are in the generated tables
the cells link to, except a served default written as "`SETTING` (default N)", which must equal the default in the
served code. This test reads the code's defaults as text: CI's eval job does not install llama_index, which
app/engine/retriever.py imports.

M51 (the small rerankers at cheaper shapes) states its verdicts per dataset, "`<row>` on SciFact covers zero vs
`hybrid@bge-small`", read off the three shapes files (the fixture's held-out half), with every F1 cell on every dataset
stated, and its answers as "F1 answer: <level>" and "F2 answer: <level>", which must be the frontier file's (and
Phase 2's "F3 answer: <level>", its own frontier's, once committed). The
B27 claim form above does not read a dataset-qualified claim.
"""

import json
import re
from pathlib import Path

import pytest

from app.eval import late_interaction as li
from app.eval.report import verdict

ROOT = Path(__file__).resolve().parents[2]
VERDICT_FILES = ("bench/results/main.json", "bench/results/neural.json", "bench/results/frontier.json",
                 "bench/results/frontier_neural.json", "bench/results/rerank_arms.json")
SEARCH_POLICY_FILE = "bench/results/search_policy.json"  # M44: its verdicts are of exact match (`em`), not nDCG@10
AGENT_LOOPS_FILE = "bench/results/agent_loops.json"  # M47: its verdicts are of success (pass^1) under the bar's label rule
ADAPTED_FILE = "bench/results/adapted_embedders.json"  # M48: its held-out half's verdicts; the bar's word is bar_table's
ADAPTED_PHASE = "1.8"
# M50: answer_check@<model> against none@<model> on the planted value delivered (lower is better), per model
INJECTION_COMPARE_FILE = "bench/results/agent_injection_v3_models_2026_compare.json"
# M46: the same row name is in three files, so a claim prefixes the dataset; the word is the one each file stores
# (read from the raw interval bounds), never report.verdict() on the rounded block
# M52: the bar cells of the prompted LLM rerankers (main and g120 files), "<dataset>:<row>" as M46's, with the stored word;
# a withheld cell gives no word (PLAN says it in words). The answers are "`qwen3.5:27b` listwise answer: <word>".
M52_FILES = {"main": ("bench/results/llm_rerank.json", "bench/results/beir_scifact_llm_rerank.json", "bench/results/beir_fiqa_llm_rerank.json"),
             "g120": ("bench/results/llm_rerank_g120.json", "bench/results/beir_scifact_llm_rerank_g120.json",
                      "bench/results/beir_fiqa_llm_rerank_g120.json")}
M46_FILES = {"fixture-held-out": ("bench/results/llm_query_arms.json", "held_out"), "scifact": ("bench/results/beir_scifact_llm_query_arms.json", "test"),
             "fiqa": ("bench/results/beir_fiqa_llm_query_arms.json", "test")}


# M54: the hierarchy rows' bar and no-harm cells, scope-prefixed (row and reference both): `variants-target:` and
# `fixture-target:` (not `fixture:`, which M49's row 4.2 uses for the held-out half), `variants-other:`, `fixture-other:`,
# `fixture-sf:`; role A inserts `em:`. The word is the one each file stores (read from the raw bounds).
HIER_FILES = ("bench/results/hier_summaries.json", "bench/results/hier_summaries_variants.json")
HIER_PHASE = "3.3"


def late_interaction_files(root: Path = ROOT) -> tuple[str, ...]:
    """M49: the deciding attempt's late-interaction files (the three `primary` files hold the plan-flagged claims; the
    `extra` files their sensitivity and stretch entries), with dataset-qualified names (`fixture:`, `scifact:`, `fiqa:`)
    so a row name in three files keeps one verdict per (row, reference)."""
    attempt = li.deciding_attempt(root)
    return tuple(rel for d in li.DATASETS for part in li.PARTS if (root / (rel := li.results_file(d, part, attempt))).exists())


LATE_INTERACTION_FILES = late_interaction_files()
LONG_CONTEXT_FILE = "bench/results/long_context.json"  # M53: its verdicts are of answer success (bounded exact match or the gated judge)
CLAIM = re.compile(r"`([^`]+)` ((?:(?:above zero|covers zero|below zero) vs `[^`]+`(?:,? and |, )?)+)")
SUB = re.compile(r"(above zero|covers zero|below zero) vs `([^`]+)`")
DEFAULT = re.compile(r"`([A-Z][A-Z0-9_]+)` \(default (\d+)\)")
NUMBER = re.compile(r"(?<![\w.@#/+\-:=~])\d+(?:[.,]\d+)*(?![\w])")


def status_rows(text: str) -> dict[str, tuple[str, str]]:
    """The '## Status' table: phase -> (item, status). Several rows may share a phase (two '5' rows): the cells are joined."""
    section = text.split("\n## Status", 1)[1].split("\n---", 1)[0]
    rows: dict[str, tuple[str, str]] = {}
    for line in section.splitlines():
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) != 3 or cells[0] in ("Phase", "") or set(cells[0]) <= {"-"}:
            continue
        item, status = rows.get(cells[0], ("", ""))
        rows[cells[0]] = ((item + " " + cells[1]).strip(), (status + " " + cells[2]).strip())
    return rows


def plan_claims(text: str) -> list[tuple[str, str, str, str]]:
    """(phase, row, verdict, reference) for every verdict claim in the status column."""
    out = []
    for phase, (_, status) in status_rows(text).items():
        for match in CLAIM.finditer(status):
            out += [(phase, match.group(1), v, ref) for v, ref in SUB.findall(match.group(2))]
    return out


def recorded_verdicts(root: Path = ROOT) -> dict[tuple[str, str], set[str]]:
    """(row, reference) -> the verdicts the results files hold for it (one, unless two files disagree)."""
    out: dict[tuple[str, str], set[str]] = {}
    for rel in VERDICT_FILES:
        blob = json.loads((root / rel).read_text())
        if "test_split" in blob:  # rerank_arms.json: each arm against the cross-encoder and against plain hybrid
            for scope in ("test_split", "all_questions"):
                for row in blob[scope]["results"]:
                    for block in row.get("deltas") or []:
                        out.setdefault((row["config"], block["reference"]), set()).add(verdict(block.get("ndcg@10")))
            continue
        for row in blob["results"]:
            dp = row.get("delta_vs_previous") or {}
            if dp.get("reference"):
                out.setdefault((row["config"], dp["reference"]), set()).add(verdict(dp.get("ndcg@10")))
    for v in search_policy_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["interval"])
    for v in agent_loops_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["word"])
    for row, ref, block in adapted_held_out(root):
        out.setdefault((row, ref), set()).add(verdict(block))
    for v in m46_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["word"])
    for v in late_interaction_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["interval"])
    for v in m52_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["word"])
    for v in injection_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["interval"])
    for v in long_context_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["word"])
    for v in hier_verdicts(root):
        out.setdefault((v["config"], v["reference"]), set()).add(v["word"])
    return out


def adapted_held_out(root: Path = ROOT) -> list[tuple[str, str, dict | None]]:
    """M48: (row, reference, nDCG@10 delta) of every paired delta on the fixture's held-out half (the bar's scope), when
    the file exists."""
    path = root / ADAPTED_FILE
    if not path.exists():
        return []
    blob = json.loads(path.read_text())
    return [(row["config"], block["reference"], block.get("ndcg@10")) for row in blob["held_out"]["results"] for block in row.get("deltas") or []]


def injection_verdicts(root: Path = ROOT) -> list[dict]:
    """M50's verdict entries on the planted value delivered that hold an interval (a model the outcome table stopped
    at cannot run, incomplete or a floor holds none, and PLAN states it in words); none before the file exists."""
    path = root / INJECTION_COMPARE_FILE
    if not path.exists():
        return []
    return [v for v in json.loads(path.read_text())["verdicts"]
            if v["metric"] == "planted_value_delivered" and v["interval"] is not None]


def m46_verdicts(root: Path = ROOT) -> list[dict]:
    """M46: every LLM arm of qwen3.5:27b and gemma4:26b against its parent, per dataset ("<dataset>:<row>"), with the
    verdict word its results file stores. Only these give PLAN verdicts (no secondary, stand-in or stretch row)."""
    out = []
    for prefix, (rel, scope) in M46_FILES.items():
        path = root / rel
        if not path.exists():
            continue
        for c in json.loads(path.read_text())["scopes"][scope]["comparisons"]:
            if c["kind"] == "arm":
                out.append({"config": f"{prefix}:{c['row']}", "reference": c["other"], "word": c["verdict"]})
    return out


def m52_verdicts(root: Path = ROOT) -> list[dict]:
    """M52: every bar cell (L27, P27 and, once its files exist, G120, against P0, X1 and X2) per dataset, with the word its
    results file stores; none before the files exist."""
    from app.eval import llm_rerank_report

    if not any((root / rel).exists() for rels in M52_FILES.values() for rel in rels):
        return []
    return llm_rerank_report.plan_verdicts(root)


def m52_answers(root: Path = ROOT) -> dict[str, str]:
    """M52: the answer of each headline arm whose files exist, from the read-time rules (app/eval/llm_rerank_bar.py)."""
    from app.eval import llm_rerank_bar as bar
    from app.eval import llm_rerank_spec as spec

    blobs = bar.load_blobs(root)
    if not blobs:
        return {}
    repro = bar.load_reproduction(root)
    return {spec.MODELS[spec.ARM_SPECS[arm][1]]["name"]: bar.headline(blobs, repro, arm)["answer"] for arm in spec.HEADLINE_ARMS
            if bar.arm_family(arm) in blobs}


def hier_verdicts(root: Path = ROOT) -> list[dict]:
    """M54: every comparison of the two hierarchy results files whose kind is bar or no-harm, with scope-prefixed names
    and its stored word. A secondary, control, gate, seed, reference, sensitivity or E comparison gives no PLAN verdict;
    a variant cell below the minimum number of corpora, or a withheld fixture cell, is open and gives none either."""
    from app.eval import hier_bar, hier_spec

    out = []
    for rel in HIER_FILES:
        path = root / rel
        if not path.exists():
            continue
        blob = json.loads(path.read_text())
        for scope, block in (blob.get("scopes") or {}).items():
            if scope.startswith("variants") and int(blob.get("n_corpora") or 0) < hier_spec.VARIANT_SCORING["min_corpora"]:
                continue
            if scope.startswith("fixture") and (blob.get("reproduction") or {}).get("withheld"):
                continue
            for c in block.get("comparisons") or []:
                if c["kind"] in ("bar", "no-harm") and c.get("word") and c["population"] in ("R", "A"):
                    role = c["population"]
                    out.append({"config": hier_bar.plan_name(scope, role, c["row"]), "reference": hier_bar.plan_name(scope, role, c["other"]),
                                "word": c["word"]})
    return out


def late_interaction_verdicts(root: Path = ROOT) -> list[dict]:
    """M49: every `verdicts` entry of the deciding attempt's late-interaction files (nDCG@10 in the bar's scope)."""
    return [v for rel in late_interaction_files(root) for v in json.loads((root / rel).read_text())["verdicts"]]


def search_policy_verdicts(root: Path = ROOT) -> list[dict]:
    """The search policy's verdicts in exact match: its headline row (the seed mean) against each reference."""
    return [v for v in json.loads((root / SEARCH_POLICY_FILE).read_text())["verdicts"] if v["metric"] == "em"]


def agent_loops_verdicts(root: Path = ROOT) -> list[dict]:
    """M47's verdicts PLAN.md states: success, pass^1, the bar's population and label rule (the header's, so the judge
    fallback stays single-valued), stages P0 and P2, computed. One per (config, reference); none while the file is missing."""
    path = root / AGENT_LOOPS_FILE
    if not path.exists():
        return []
    blob = json.loads(path.read_text())
    return [v for v in blob["verdicts"] if v["metric"] == "success" and v["statistic"] == "pass^1"
            and v["population"] == blob["bar_population"] and v["label_rule"] == blob["bar_label_rule"]
            and v["stage"] in ("P0", "P2") and v.get("status") == "computed"]


def long_context_verdicts(root: Path = ROOT) -> list[dict]:
    """M53's verdicts PLAN.md states: V0 and V1 (the bar) and their gemma and 122B counterparts G0, G1, X0 and X1, when
    computed; at most six (config, reference) pairs. None while the file is missing."""
    path = root / LONG_CONTEXT_FILE
    if not path.exists():
        return []
    blob = json.loads(path.read_text())
    return [v for v in blob["verdicts"] if v["id"] in ("V0", "V1", "G0", "G1", "X0", "X1") and v.get("status") == "computed"]


def evaluated_arms(root: Path = ROOT) -> set[tuple[str, str]]:
    """(arm, reference) pairs the plan must state: every frontier arm against its parent, every rerank arm against
    each reference it was scored against."""
    pairs = set()
    for rel in ("bench/results/frontier.json", "bench/results/frontier_neural.json"):
        blob = json.loads((root / rel).read_text())
        by = {row["config"]: row for row in blob["results"]}
        for arm in (blob.get("frontier") or {}).get("arms") or []:
            if arm in by:
                pairs.add((arm, by[arm]["delta_vs_previous"]["reference"]))
    blob = json.loads((root / "bench/results/rerank_arms.json").read_text())
    parents = {blob["candidates"]["config"]} | {row["config"] for scope in ("test_split", "all_questions")
                                                 for row in blob[scope]["results"] if not row.get("deltas")}
    parents.add("hybrid+bge-rerank@bge-small")  # the cross-encoder the arms are measured against
    for scope in ("test_split", "all_questions"):
        for row in blob[scope]["results"]:
            if row["config"] not in parents:
                pairs |= {(row["config"], block["reference"]) for block in row.get("deltas") or []}
    pairs |= {(v["config"], v["reference"]) for v in search_policy_verdicts(root)}
    pairs |= {(v["config"], v["reference"]) for v in agent_loops_verdicts(root)}
    if (root / ADAPTED_FILE).exists():  # M48: the bar row against the published model, hybrid (the bar) and dense
        from app.eval.adapted_embedders import BAR_ARM

        pairs |= {(f"hybrid@{BAR_ARM}", "hybrid@bge-small"), (f"dense_only@{BAR_ARM}", "dense_only@bge-small")}
    pairs |= {(v["config"], v["reference"]) for v in injection_verdicts(root)}
    pairs |= {(v["config"], v["reference"]) for v in m46_verdicts(root)}  # both models' arms, so a loser of either stays
    pairs |= {(v["config"], v["reference"]) for v in m52_verdicts(root)}  # M52: every bar arm vs P0, X1 and X2 (G120 once its files exist)
    pairs |= {(v["config"], v["reference"]) for v in late_interaction_verdicts(root) if v["plan"]}  # M49: PLAN_FLAGS, all eighteen
    pairs |= {(v["config"], v["reference"]) for v in long_context_verdicts(root)}
    pairs |= {(v["config"], v["reference"]) for v in hier_verdicts(root)}  # M54: the bar and no-harm cells, losers and ties included
    return pairs


def served_default(name: str, root: Path = ROOT) -> int:
    """The default the served code gives a setting: os.getenv("NAME", "N") or os.getenv("NAME", os.getenv("OTHER", "N"))."""
    src = (root / "app/engine/retriever.py").read_text()
    match = re.search(rf'os\.getenv\("{name}", (?:os\.getenv\("\w+", )?"(\d+)"', src)
    assert match, f"no default for {name} in app/engine/retriever.py"
    return int(match.group(1))


def test_every_verdict_in_the_status_column_is_the_one_the_results_files_hold():
    text = (ROOT / "PLAN.md").read_text()
    recorded = recorded_verdicts()
    claims = plan_claims(text)
    assert claims, "the status column states no verdict"
    wrong = [(phase, row, said, ref, sorted(recorded.get((row, ref), set()) or {"no such row and reference"}))
             for phase, row, said, ref in claims if recorded.get((row, ref)) != {said}]
    assert wrong == [], "PLAN.md status claims that differ from the results files (phase, row, said, reference, recorded):\n" + "\n".join(map(str, wrong))


def test_every_evaluated_prototype_arm_has_its_verdict_in_the_status_column():
    stated = {(row, ref) for _, row, _, ref in plan_claims((ROOT / "PLAN.md").read_text())}
    missing = sorted(evaluated_arms() - stated)
    assert missing == [], "evaluated arms whose verdict PLAN.md's status column does not state:\n" + "\n".join(map(str, missing))


def test_status_and_item_columns_type_no_number_and_state_the_served_defaults():
    rows = status_rows((ROOT / "PLAN.md").read_text())
    defaults = {name: served_default(name) for name in ("RETRIEVE_K", "RERANK_DEPTH", "RERANK_TOP_N")}
    typed = []
    for phase, (item, status) in rows.items():
        for cell in (item, status):
            for name, value in DEFAULT.findall(cell):
                assert name in defaults and int(value) == defaults[name], (phase, name, value, defaults)
            # a checked default, inline code, a link target and the names "Tier 1" / "Tier 2" are not typed numbers
            bare = re.sub(r"`[^`]*`|\]\([^)]*\)|\bTier \d\b", " ", DEFAULT.sub(" ", cell))
            typed += [(phase, n) for n in NUMBER.findall(bare)]
    assert typed == [], f"numbers typed in PLAN.md's item or status column (phase, number): {typed}"
    status_1_2 = rows["1.2"][1]
    assert "`RERANK_DEPTH` (default" in status_1_2 and "`RERANK_TOP_N` (default" in status_1_2
    for name, value in DEFAULT.findall((ROOT / "PLAN.md").read_text()):  # a served default anywhere in the plan
        assert int(value) == defaults[name], (name, value, defaults)


def test_no_status_row_describes_the_served_reranker_as_a_top_50_rerank():
    rows = status_rows((ROOT / "PLAN.md").read_text())
    assert not [phase for phase, (item, status) in rows.items() if "top-50" in item or "top-50" in status]


def test_claim_parser_reads_lists_and_reports_a_drifted_verdict(tmp_path):
    """The parser takes several references after one row, and a claim whose verdict the files do not hold is found."""
    text = ("x\n## Status\n\n| Phase | Item | Status |\n|---|---|---|\n"
            "| 9.9 | thing | `a` below zero vs `b` and covers zero vs `c`; `d` above zero vs `e` |\n\n---\n")
    assert plan_claims(text) == [("9.9", "a", "below zero", "b"), ("9.9", "a", "covers zero", "c"), ("9.9", "d", "above zero", "e")]
    real = (ROOT / "PLAN.md").read_text()
    phase, row, said, ref = plan_claims(real)[0]
    other = next(v for v in ("above zero", "covers zero", "below zero") if v != said)
    drifted = real.replace(f"`{row}` {said} vs `{ref}`", f"`{row}` {other} vs `{ref}`", 1)
    recorded = recorded_verdicts()
    assert any(recorded.get((r, f)) != {v} for _, r, v, f in plan_claims(drifted))


def test_the_adapted_embedder_row_leads_with_the_bars_word():
    """M48: once the fixture file exists, row 1.8's status states the bar's outcome as bar_table reads it off the three
    files (passes / does not pass / open / not run), before anything else, and says that nothing serves it."""
    if not (ROOT / ADAPTED_FILE).exists():
        assert ADAPTED_PHASE not in status_rows((ROOT / "PLAN.md").read_text())
        return
    from app.eval.adapted_embedders import bar_table

    status = status_rows((ROOT / "PLAN.md").read_text())[ADAPTED_PHASE][1]
    word = bar_table(ROOT)["outcome"]
    assert status.startswith(f"bar outcome: {word} ") or status.startswith(f"bar outcome: {word},"), status[:120]
    assert "nothing serves it" in status


def test_injection_verdicts_with_an_interval_are_required_claims(tmp_path):
    """M50: every comparison entry on the planted value delivered with an interval is recorded and required; one the
    outcome table stopped (interval null) is neither."""
    path = tmp_path / INJECTION_COMPARE_FILE
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"verdicts": [
        {"config": "answer_check@a", "reference": "none@a", "metric": "planted_value_delivered", "interval": "below zero"},
        {"config": "answer_check@b", "reference": "none@b", "metric": "planted_value_delivered", "interval": None},
        {"config": "answer_check@a", "reference": "none@a", "metric": "utility_under_attack", "interval": "covers zero"}]}))
    assert [(v["config"], v["interval"]) for v in injection_verdicts(tmp_path)] == [("answer_check@a", "below zero")]
    assert injection_verdicts(tmp_path / "nowhere") == []


def test_the_m46_reader_returns_each_files_stored_word(tmp_path):
    """A bound that rounds to 0.0 is read by its stored word (from the raw bound), not by report.verdict()."""
    def comparison(lo_raw, hi_raw, word):
        return {"row": "hybrid+hyde[qwen3.5-27b]@bge-small", "other": "hybrid@bge-small", "kind": "arm", "verdict": word,
                "ndcg@10": {"delta": 0.001, "lo": round(lo_raw, 4), "hi": round(hi_raw, 4), "delta_raw": 0.001, "lo_raw": lo_raw, "hi_raw": hi_raw}}

    cases = {"fixture-held-out": comparison(4e-05, 0.003, "above zero"), "scifact": comparison(0.0, 0.003, "covers zero"),
             "fiqa": comparison(-0.003, -4e-05, "below zero")}
    for prefix, (rel, scope) in M46_FILES.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        extra = {"row": "x", "other": "y", "kind": "secondary:gemma-minus-qwen", "verdict": "above zero", "ndcg@10": {}}
        (tmp_path / rel).write_text(json.dumps({"scopes": {scope: {"comparisons": [cases[prefix], extra]}}}))
    got = {v["config"].split(":", 1)[0]: v["word"] for v in m46_verdicts(tmp_path)}
    assert got == {"fixture-held-out": "above zero", "scifact": "covers zero", "fiqa": "below zero"}
    assert verdict(cases["fixture-held-out"]["ndcg@10"]) == "covers zero"  # what the rounded block would have said
    assert len(m46_verdicts(tmp_path)) == 3  # a secondary gives no PLAN verdict


# ---- M51: the cheaper shapes, stated per dataset ("`<row>` on SciFact covers zero vs `hybrid@bge-small`") and the
# answer per family ("F1 answer: NOT SHOWN at this n"), read off the three shapes files and the frontier file.
SHAPES_DATASETS = {"the fixture": "fixture", "SciFact": "scifact", "FiQA": "fiqa"}
SHAPES_CLAIM = re.compile(r"`([^`]+)` on (the fixture|SciFact|FiQA) (above zero|covers zero|below zero) vs `([^`]+)`")
SHAPES_ANSWER = re.compile(r"\b(F1|F2|F3) answer: (YES|PASSES PER CELL, NOT AFTER ADJUSTMENT|NOT SHOWN at this n|NO)\b")


def shapes_claims(text: str) -> list[tuple[str, str, str, str]]:
    """(row, dataset, verdict, reference) for every dataset-qualified claim in the status column."""
    return [(row, SHAPES_DATASETS[d], v, ref) for _, (_, status) in status_rows(text).items() for row, d, v, ref in SHAPES_CLAIM.findall(status)]


def shapes_answers(text: str) -> dict[str, str]:
    return {f: a for _, (_, status) in status_rows(text).items() for f, a in SHAPES_ANSWER.findall(status)}


def shapes_verdicts(root: Path = ROOT) -> dict[tuple[str, str, str], str]:
    """(row, reference, dataset) -> the verdict word of nDCG@10 in the shapes files (the fixture's held-out half)."""
    from app.eval import small_rerankers_shapes as shapes

    out = {}
    for dataset, rel in shapes.RESULTS.items():
        blob = json.loads((root / rel).read_text())
        if dataset == "fixture":
            for row in blob["held_out"]["results"]:
                for block in row.get("deltas") or []:
                    out[(row["config"], block["reference"], dataset)] = verdict(block["ndcg@10"])
        else:
            for row in blob["results"]:
                if row.get("delta_vs_parent"):
                    out[(row["config"], row["delta_vs_parent"]["reference"], dataset)] = verdict(row["delta_vs_parent"]["ndcg@10"])
    return out


def test_every_cheaper_shape_claim_is_the_files_and_every_f1_cell_is_stated():
    from app.eval import small_rerankers_shapes as shapes

    text = (ROOT / "PLAN.md").read_text()
    recorded = shapes_verdicts()
    claims = shapes_claims(text)
    wrong = [(row, d, said, ref, recorded.get((row, ref, d))) for row, d, said, ref in claims if recorded.get((row, ref, d)) != said]
    assert wrong == [], f"PLAN.md cheaper-shape claims that differ from the results files: {wrong}"
    stated = {(row, d) for row, d, _, ref in claims if ref == shapes.PARENT}
    f1 = [shapes.row_name(*c) for c in shapes.family_cells("F1", ROOT)]
    missing = [(row, d) for row in f1 for d in shapes.DATASETS if (row, d) not in stated]
    assert missing == [], f"F1 cells whose verdict PLAN.md does not state per dataset: {missing}"
    front = json.loads((ROOT / shapes.FRONTIER_FILE).read_text())
    expected = {f: front["answers"][f]["answer"] for f in ("F1", "F2")}
    if (ROOT / shapes.ML256_FRONTIER_FILE).exists():  # Phase 2's own family, stated once its frontier is committed
        expected["F3"] = json.loads((ROOT / shapes.ML256_FRONTIER_FILE).read_text())["answers"]["F3"]["answer"]
    assert shapes_answers(text) == expected


def test_the_cheaper_shape_parser_catches_a_drifted_verdict_and_a_drifted_answer():
    from app.eval import small_rerankers_shapes as shapes

    text = ("x\n## Status\n\n| Phase | Item | Status |\n|---|---|---|\n"
            "| 9.9 | thing | F1 answer: NOT SHOWN at this n; F2 answer: NO; `a/top5` on SciFact covers zero vs `b`, `a/top5` on the fixture below zero vs `b` |\n\n---\n")
    assert shapes_claims(text) == [("a/top5", "scifact", "covers zero", "b"), ("a/top5", "fixture", "below zero", "b")]
    assert shapes_answers(text) == {"F1": "NOT SHOWN at this n", "F2": "NO"}
    assert plan_claims(text) == []  # the B27 claim form does not read a dataset-qualified claim
    real = (ROOT / "PLAN.md").read_text()
    row, d, said, ref = shapes_claims(real)[0]
    name = next(k for k, v in SHAPES_DATASETS.items() if v == d)
    other = next(v for v in ("above zero", "covers zero", "below zero") if v != said)
    drifted = real.replace(f"`{row}` on {name} {said} vs `{ref}`", f"`{row}` on {name} {other} vs `{ref}`", 1)
    recorded = shapes_verdicts()
    assert any(recorded.get((r, f, ds)) != v for r, ds, v, f in shapes_claims(drifted))
    front = json.loads((ROOT / shapes.FRONTIER_FILE).read_text())
    answer = front["answers"]["F1"]["answer"]
    other_answer = next(a for a, _ in shapes.ANSWER_LEVELS if a != answer)
    assert shapes_answers(real.replace(f"F1 answer: {answer}", f"F1 answer: {other_answer}", 1))["F1"] != answer


def test_each_late_interaction_verdict_word_is_the_one_its_stored_interval_gives():
    """M44's check trusts a stored word; here the word is recomputed from the entry's own stored lo and hi."""
    entries = late_interaction_verdicts()
    if not entries:
        pytest.skip("no late-interaction results file yet")
    assert [v for v in entries if v["interval"] != verdict({"lo": v["lo"], "hi": v["hi"]})] == []
    flagged = {(v["config"], v["reference"]) for v in entries if v["plan"]}
    measured = {t for t in li.CANDIDATES if any(f"@{t}" in c or f"+{t}@" in c for c, _ in flagged)}
    assert flagged == {tuple(f) for f in li.PLAN_FLAGS if any(f"@{t}" in f[0] or f"+{t}@" in f[0] for t in measured) and
                       (ROOT / li.results_file(f[0].split(":")[0], "primary", li.deciding_attempt())).exists()}


def test_row_4_2_states_the_outcome_the_bar_computes_from_the_committed_files():
    """PLAN.md row 4.2's top-level outcome is the one late_interaction.bar_table reads off the deciding attempt's primary
    files: 'measured: ... passes', 'measured, not adopted' or 'labelled a demo', with every OPEN clause, every named model
    not measured, and every sensitivity or stretch row above zero on all three datasets."""
    if not late_interaction_files():
        pytest.skip("no late-interaction results file yet")
    status = status_rows((ROOT / "PLAN.md").read_text())["4.2"][1]
    out = li.bar_table(ROOT)["outcome"]
    assert status.startswith(out["word"]), (status[:80], out["word"])
    for clause in out["passing"] + out["open"] + out["outside_bar_all_three"]:
        assert clause in status, clause
    for tag in out["not_measured"]:
        assert f"`{tag}` not measured" in status


def test_the_m52_answers_in_row_7_are_the_ones_the_bar_computes():
    answers = m52_answers()
    if not answers:
        pytest.skip("no M52 results file yet")
    status = status_rows((ROOT / "PLAN.md").read_text())["7"][1]
    for model, word in answers.items():
        assert f"`{model}` listwise answer: {word}" in status
    # X2 is the strongest only among the rows with per-query sidecars at its shape: M41's Qwen3-Reranker-8B (bf16, top
    # twenty, no sidecar) has higher BEIR means, so the row qualifies it as the brief does; M52's text is its own sentence
    assert "(the strongest committed fine-tuned reranker at `fp32-512/top20` with per-query sidecars)" in status
    assert "row `1.2b`. M52 (" in status


def test_the_hier_reader_returns_bar_and_no_harm_words_only(tmp_path):
    """M54: a bar and a no-harm comparison give PLAN verdicts with scope-prefixed names; a secondary does not; variant
    cells below the minimum number of corpora are open and give none."""
    def comparison(row, other, kind, pop, word):
        return {"row": row, "other": other, "kind": kind, "population": pop, "metric": "ndcg@10" if pop == "R" else "em", "word": word}

    fixture = {"n_corpora": 1, "scopes": {"fixture": {"comparisons": [comparison("H1", "P0", "bar", "R", "covers zero"),
                                                                       comparison("H2", "H4", "secondary", "R", "above zero")]},
                                          "fixture-other": {"comparisons": [comparison("H2", "P0", "no-harm", "R", "below zero")]},
                                          "fixture-sf": {"comparisons": [comparison("H1", "P0", "bar", "A", "covers zero")]}}}
    variants = {"n_corpora": 11, "scopes": {"variants": {"comparisons": [comparison("H1", "P0", "bar", "R", "above zero")]}}}
    for rel, blob in zip(HIER_FILES, (fixture, variants)):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(json.dumps(blob))
    got = {(v["config"], v["reference"]): v["word"] for v in hier_verdicts(tmp_path)}
    assert got == {("fixture-target:hybrid+hier[extractive]@bge-small", "fixture-target:hybrid@bge-small"): "covers zero",
                   ("fixture-other:hybrid+raptor[qwen3.5-27b]@bge-small", "fixture-other:hybrid@bge-small"): "below zero",
                   ("fixture-sf:em:hybrid+hier[extractive]@bge-small", "fixture-sf:em:hybrid@bge-small"): "covers zero"}
    variants["n_corpora"] = 24
    (tmp_path / HIER_FILES[1]).write_text(json.dumps(variants))
    assert ("variants-target:hybrid+hier[extractive]@bge-small", "variants-target:hybrid@bge-small") in {
        (v["config"], v["reference"]) for v in hier_verdicts(tmp_path)}


def test_row_3_3_states_the_outcome_the_bar_computes():
    """M54: once a hierarchy results file exists, PLAN.md row 3.3's cell starts with plan_outcome's word and contains each
    generated clause of its PLAN form (sensitivity, attempt and structural-tie clauses included); before, the row still
    says what the code is."""
    from app.eval import hier_bar

    status = status_rows((ROOT / "PLAN.md").read_text())[HIER_PHASE][1]
    blobs = hier_bar.load_blobs(ROOT)
    if not blobs:
        assert status.startswith("built (extractive), not evaluated"), status[:80]
        return
    out = hier_bar.plan_outcome(blobs)
    assert status.startswith(out["word"]), (status[:80], out["word"])
    for clause in out["clauses"]:
        assert clause in status, clause
    for claim in out["claims"] + out["no_harm_claims"]:
        assert claim in status, claim
