"""M52, part (c): the outcome and answer rules, the two test families and their BH q-values at read time, the
generated sentences, and the re-score of every interval from the per-query sidecars.

    python -m app.eval.llm_rerank_bar --bar       # make llm-rerank-bar: cells, outcomes, answers, q-values, from the committed files
    python -m app.eval.llm_rerank_bar --rescore   # make llm-rerank-rescore: CPU, no model, no dataset

Byte-identical from the pre-probe commit D0 to the declaration commit D1, frozen after it. The verdict word of a cell
is the stored word of its comparison block (llm_query_bar.verdict_word on the raw bounds, at scoring time); every reader
(README, evidence, the PLAN test, --bar) comes here for outcomes, answers and q-values, which are never stored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.eval import llm_query_bar as qb
from app.eval import llm_rerank_spec as spec
from app.eval.llm_rerank import REPRODUCTION, SCHEMA, SIDECAR_SCHEMA, blocks_from_cache, withheld_for

DATASET_NAMES = {"fixture": "the fixture", "scifact": "SciFact", "fiqa": "FiQA"}

# ---------------------------------------------------------------- the rules (spec.OUTCOME, spec.ANSWER)


def outcome(words: dict[str, str | None], withheld: dict[str, bool] | None = None) -> str:
    """The outcome of one (arm, reference) from its three stored cell words (None: missing), first match wins."""
    withheld = withheld or {}
    if any(withheld.get(d) or words.get(d) == "withheld" for d in spec.DATASETS):
        return "withheld"
    if any(words.get(d) is None for d in spec.DATASETS):
        return "open"
    f, s, q = (spec.LETTER[words[d]] for d in spec.DATASETS)
    if s == "A" and q == "A" and f != "B":
        return "better"
    if s == "B" and q == "B" and f != "A":
        return "worse"
    if {s, q} == {"A", "B"}:
        return "split on BEIR"
    if s == "A" and q == "A" and f == "B":
        return spec.RULE5
    if s == "B" and q == "B" and f == "A":
        return spec.RULE6
    if "A" in (f, s, q) and "B" in (f, s, q):
        return "mixed"
    return "not separated"


def answer(o2: str, o1: str) -> str:
    """The answer of one headline arm from its outcome vs X2 (o2) and vs X1 (o1), first match wins."""
    sfx = spec.SUFFIX_FIXTURE
    if "withheld" in (o2, o1):
        return "withheld"
    if "open" in (o2, o1):
        return "open"
    if o2 == "better" and o1 not in ("worse", spec.RULE6):
        return "YES"
    if o2 == spec.RULE5 and o1 not in ("worse", spec.RULE6):
        return "YES" + sfx
    if o1 == "better":
        return "ONLY AGAINST THE SERVED CROSS-ENCODER"
    if o1 == spec.RULE5:
        return "ONLY AGAINST THE SERVED CROSS-ENCODER," + sfx
    if o1 == "worse":
        return "NO"
    if o1 == spec.RULE6:
        return "NO" + sfx
    if o2 == "worse":
        return "NO, NOT AGAINST THE STRONGEST"
    if o2 == spec.RULE6:
        return "NO, NOT AGAINST THE STRONGEST," + sfx
    if "split on BEIR" in (o2, o1):
        return "THE BEIR SETS DISAGREE"
    if "mixed" in (o2, o1):
        return "THE DATASETS DISAGREE"
    return "NOT SHOWN AT THIS N"


def banned(text: str) -> list[str]:
    """The banned words a generated text contains (a test asserts none)."""
    low = text.lower()
    return [w for w in spec.BANNED_WORDS if w in low]


# ---------------------------------------------------------------- reading the committed files


def load_blobs(root: Path) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {}
    for family, files in spec.RESULTS.items():
        for dataset, rel in files.items():
            path = root / rel
            if path.exists():
                out.setdefault(family, {})[dataset] = json.loads(path.read_text())
    return out


def load_reproduction(root: Path) -> dict | None:
    path = root / REPRODUCTION
    return json.loads(path.read_text()) if path.exists() else None


def _ref_key(row: str) -> str | None:
    return next((k for k, v in spec.REFERENCES.items() if v == row), None)


def interval_withheld(repro: dict | None, dataset: str, row: str, other: str) -> bool:
    """A comparison on a dataset whose P0/X1 gate failed is withheld; one with X2 on either side is withheld where
    X2's gate failed."""
    if withheld_for(repro, dataset, "P0"):
        return True
    return spec.X2 in (row, other) and withheld_for(repro, dataset, "X2")


def stored_cell(blobs: dict, repro: dict | None, family: str, dataset: str, scope: str, row: str, other: str) -> dict[str, Any]:
    """{"word": stored verdict | "withheld" | None, "block", "missing"} of one comparison."""
    if interval_withheld(repro, dataset, row, other):
        return {"word": "withheld", "block": None}
    blob = (blobs.get(family) or {}).get(dataset)
    if blob is None:
        return {"word": None, "block": None, "missing": "no results file"}
    block = qb.find_block((blob.get("scopes") or {}).get(scope) or {}, row, other)
    if block is None:
        why = (blob.get("not_run") or {}).get(row) or (blob.get("not_run") or {}).get(other) or "no row"
        return {"word": None, "block": None, "missing": why}
    return {"word": block.get("verdict"), "block": block}


def arm_family(arm: str) -> str:
    return "g120" if arm == "G120" else "main"


def bar_cell(blobs: dict, repro: dict | None, arm: str, ref: str, dataset: str) -> dict[str, Any]:
    return stored_cell(blobs, repro, arm_family(arm), dataset, spec.BAR_SCOPE[dataset], spec.ARMS[arm], spec.REFERENCES[ref])


def arm_outcomes(blobs: dict, repro: dict | None, arm: str) -> dict[str, dict[str, Any]]:
    """Per reference: the three cells and the outcome."""
    out = {}
    for ref in spec.REFERENCE_KEYS:
        cells = {d: bar_cell(blobs, repro, arm, ref, d) for d in spec.DATASETS}
        words = {d: c["word"] for d, c in cells.items()}
        out[ref] = {"cells": cells, "words": words, "outcome": outcome(words)}
    return out


def headline(blobs: dict, repro: dict | None, arm: str) -> dict[str, Any]:
    """The answer of one headline arm (L27, G120) and its generated sentence."""
    oc = arm_outcomes(blobs, repro, arm)
    o2, o1, o0 = oc["X2"]["outcome"], oc["X1"]["outcome"], oc["P0"]["outcome"]
    word = answer(o2, o1)
    model = spec.MODELS[spec.ARM_SPECS[arm][1]]["name"]
    return {"arm": arm, "row": spec.ARMS[arm], "o2": o2, "o1": o1, "o0": o0, "answer": word, "outcomes": oc,
            "sentence": spec.SENTENCE.format(model=model, o2=o2, o1=o1, o0=o0, answer=word)}


def beside(blobs: dict, repro: dict | None, arm: str, decl: dict | None = None, m41: dict | None = None) -> dict[str, Any]:
    """What is printed beside an answer, all from committed files: the strict reader's fallback label per dataset, the
    repaired reading's cell words vs X2, X2's reproduction label, the unpaired M41 means, the cost per dataset, and (for
    'NOT SHOWN AT THIS N') the declared minimum detectable delta per dataset."""
    family = arm_family(arm)
    row = spec.ARMS[arm]
    rep_row = spec.L27_REPAIRED if arm == "L27" else spec.G120_REPAIRED if arm == "G120" else None
    out: dict[str, Any] = {"fallback": {}, "repaired_vs_x2": {}, "x2_label": {}, "cost": {}, "m41": m41 or {}}
    for d in spec.DATASETS:
        blob = (blobs.get(family) or {}).get(d) or {}
        r = next((x for x in blob.get("rows") or [] if x["config"] == row), None)
        out["fallback"][d] = ((r or {}).get("llm") or {}).get("fallback_label")
        out["cost"][d] = (r or {}).get("cost")
        if rep_row:
            out["repaired_vs_x2"][d] = stored_cell(blobs, repro, family, d, spec.BAR_SCOPE[d], rep_row, spec.X2)["word"]
        x2 = (((repro or {}).get("datasets") or {}).get(d) or {}).get("x2") or {}
        if x2.get("label"):
            out["x2_label"][d] = x2["label"]
    if decl is not None:
        out["minimum_detectable"] = decl.get("minimum_detectable")
    return out


def m41_means(root: Path) -> dict[str, dict[str, float | None]]:
    """The unpaired M41 means (A40, bf16 for Qwen3-Reranker-8B), labelled spec.M41_LABEL wherever printed."""
    out = {}
    for d, rel in spec.M41_FILES.items():
        path = root / rel
        if not path.exists():
            continue
        rows = {r["config"]: r for r in json.loads(path.read_text()).get("results", [])}
        out[d] = {name: ((rows.get(name) or {}).get("retrieval") or {}).get("ndcg@10") for name in (spec.QWEN3_RERANK_8B, spec.X2_M41)}
    return out


# ---------------------------------------------------------------- the two families and BH (read time)


def family_cells(blobs: dict, repro: dict | None) -> dict[str, list[dict[str, Any]]]:
    """Every declared nDCG@10 interval with its permutation p (1 for a cut, not-run, missing or withheld cell) and its
    BH q within its family ('bar': the 27; 'secondary': the rest)."""
    fam: dict[str, list[dict[str, Any]]] = {"bar": [], "secondary": []}
    families_of = {rel: f for f, files in spec.RESULTS.items() for rel in files.values()}
    for c in spec.declared_intervals():
        cell = stored_cell(blobs, repro, families_of[c["file"]], c["dataset"], c["scope"], c["row"], c["other"])
        block = cell.get("block")
        p = float(block["permutation_p"]) if block and "permutation_p" in block else 1.0
        fam[c["test_family"]].append({**c, "word": cell["word"], "p": p})
    for cells in fam.values():
        for cell, q in zip(cells, qb.bh_qvalues([x["p"] for x in cells])):
            cell["q"] = q
    return fam


def qvalue_index(blobs: dict, repro: dict | None) -> dict[tuple[str, str, str, str], float]:
    """(dataset, scope, row, other) -> BH q within its family."""
    out = {}
    for cells in family_cells(blobs, repro).values():
        for c in cells:
            out[(c["dataset"], c["scope"], c["row"], c["other"])] = c["q"]
    return out


# ---------------------------------------------------------------- every interval again, from the sidecars


def rescore_blob(blob: dict, sidecar: dict) -> list[str]:
    """llm_query_bar.rescore_blob (every scope's rows, comparisons, words, changed counts, permutation p, bootstrap and
    n_intervals) plus M52's checks: the schemas, and every stored comparison is a declared pair of the file's family."""
    out = []
    if blob.get("schema") != SCHEMA or sidecar.get("schema") != SIDECAR_SCHEMA:
        out.append(f"schema {blob.get('schema')!r} / sidecar {sidecar.get('schema')!r}, expected {SCHEMA!r} / {SIDECAR_SCHEMA!r}")
    out += qb.rescore_blob(blob, sidecar)
    family, dataset = blob.get("family"), blob.get("dataset")
    if family in spec.FAMILIES and dataset in spec.DATASETS:
        declared = set(spec.family_pairs(family, dataset))
        for scope_name, scope in (blob.get("scopes") or {}).items():
            for c in scope.get("comparisons") or []:
                if (c["row"], c["other"], c["kind"]) not in declared:
                    out.append(f"{scope_name}: {c['row']} - {c['other']} ({c['kind']}) is not a declared pair of {family}/{dataset}")
    else:
        out.append(f"unknown family/dataset {family!r}/{dataset!r}")
    return out


def rescore(root: Path) -> tuple[int, list[str]]:
    """(files checked, differences) over every committed M52 results file: every interval from its sidecar; every LLM
    and cost block (cost ratios included) from bench/llm_rerank; the reproduction readings it was scored under against
    reproduction.json; the determinism counts against determinism.json."""
    from app.eval import llm_rerank_gen as gen
    from app.eval import per_question

    checked, problems = 0, []
    repro = load_reproduction(root)
    for family, files in spec.RESULTS.items():
        for dataset, rel in files.items():
            path = root / rel
            if not path.exists():
                continue
            side = per_question.sidecar_path(path)
            if not side.exists():
                problems.append(f"{rel}: no sidecar {side.name}")
                continue
            blob, sidecar = json.loads(path.read_text()), json.loads(side.read_text())
            problems += [f"{rel}: {d}" for d in rescore_blob(blob, sidecar)]
            if repro is not None and blob.get("reproduction") != (repro.get("datasets") or {}).get(dataset):
                problems.append(f"{rel}: its reproduction readings differ from {REPRODUCTION}")
            try:
                again = blocks_from_cache(root, blob)
            except (FileNotFoundError, KeyError, ValueError) as e:
                problems.append(f"{rel}: the LLM blocks could not be recomputed: {e}")
                again = {}
            stored = {r["config"]: r for r in blob.get("rows") or []}
            for name, blocks in again.items():
                for key, value in blocks.items():
                    diffs: list[str] = []
                    qb._differences(f"{name}.{key}", (stored.get(name) or {}).get(key), value, diffs)
                    problems += [f"{rel}: {d}" for d in diffs]
            checked += 1
    problems += gen.determinism_problems(root)
    return checked, problems


# ---------------------------------------------------------------- the printed bar (make llm-rerank-bar)


def fmt_cell(cell: dict[str, Any], q: float | None) -> str:
    if cell["word"] in (None, "withheld"):
        return cell["word"] or f"open ({cell.get('missing')})"
    return f"{qb.fmt_block(cell['block'])} {cell['word']} (q {q:.3f})" if q is not None else f"{qb.fmt_block(cell['block'])} {cell['word']}"


def print_bar(root: Path) -> int:
    blobs, repro = load_blobs(root), load_reproduction(root)
    decl_path = root / "bench/llm_rerank/declaration.json"
    decl = json.loads(decl_path.read_text()) if decl_path.exists() else None
    qidx = qvalue_index(blobs, repro)
    print(f"{spec.BAR['name']}: {spec.BAR['metric']}")
    for d in spec.DATASETS:
        entry = ((repro or {}).get("datasets") or {}).get(d)
        if entry:
            print(f"reproduction {d}: P0/X1 {entry['p0_x1']['reading']}; X2 {entry['x2']['reading']}{(' - ' + entry['x2']['label']) if entry['x2'].get('label') else ''}")
        else:
            print(f"reproduction {d}: not yet read")
    for arm in ("L27", "G120", "P27"):
        print(f"\n{spec.ARMS[arm]}")
        for ref, oc in arm_outcomes(blobs, repro, arm).items():
            cells = "; ".join(f"{d} {fmt_cell(oc['cells'][d], qidx.get((d, spec.BAR_SCOPE[d], spec.ARMS[arm], spec.REFERENCES[ref])))}" for d in spec.DATASETS)
            print(f"  vs {ref} ({spec.REFERENCES[ref]}): {oc['outcome']}: {cells}")
    m41 = m41_means(root)
    for arm in spec.HEADLINE_ARMS:
        h = headline(blobs, repro, arm)
        print(f"\n{h['sentence']}")
        side = beside(blobs, repro, arm, decl, m41)
        for d in spec.DATASETS:
            print(f"  {d}: {side['fallback'].get(d) or '-'}; {spec.REPAIRED_LABEL} vs X2: {side['repaired_vs_x2'].get(d) or '-'}"
                  + (f"; {side['x2_label'][d]}" if d in side["x2_label"] else ""))
        for d in spec.DATASETS:
            c = side["cost"].get(d) or {}
            if c:
                print(f"  {d} cost on {', '.join(c.get('gpu') or [])}: LLM s per query {c.get('llm_s_per_query')}, GPU-s per query "
                      f"{c.get('gpu_s_per_query')}, generated tokens per query {c.get('generated_tokens_per_query')}, vs X1/X2 {c.get('vs_rerankers')}")
        for d, means in m41.items():
            print(f"  {d} ({spec.M41_LABEL}): " + ", ".join(f"{k} {v}" for k, v in means.items()))
        if h["answer"] == "NOT SHOWN AT THIS N" and decl:
            print(f"  declared minimum detectable delta: {decl.get('minimum_detectable')}")
    fam = family_cells(blobs, repro)
    print(f"\n{len(fam['bar'])} bar intervals, uncorrected; {len(fam['secondary'])} secondary intervals")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rescore", action="store_true", help="recompute every interval and block of the committed M52 files (no model, no dataset)")
    p.add_argument("--bar", action="store_true", help="print the declared bar, the outcomes and the answers from the committed files")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if args.rescore:
        checked, problems = rescore(root)
        for line in problems[:80]:
            print(f"  - {line}")
        print(f"llm-rerank intervals: {'OK' if not problems else f'{len(problems)} differences'}, {checked} results files recomputed "
              "from their per-query sidecars and bench/llm_rerank")
        return 1 if problems else 0
    if args.bar:
        return print_bar(root)
    p.error("pass --rescore or --bar")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
