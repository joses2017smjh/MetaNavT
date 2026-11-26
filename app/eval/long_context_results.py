"""M53's results, on a CPU with no model and no BEIR text: pack the rows into sidecars, score them under the bar's label
rule, export the judge's input sets, compute the 49 declared comparisons with their words, sign-flip p, `established`
flags, Newcombe intervals and reading sentences (the bar's decision table), and assemble bench/results/long_context.json;
`--check` recomputes every value of that file from the committed sidecars and judge files and exits 1 on any difference.

    python -m app.eval.long_context_results --pack --work DIR      # rows, chunk table, segments -> the sidecars
    python -m app.eval.long_context_results --export               # the judge's input sets (refuses while a decision is open)
    python -m app.eval.long_context_results --assemble             # bench/results/long_context.json (refuses likewise)
    python -m app.eval.long_context_results --check
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from app.agent.generate import strip_citations
from app.eval import agent_loops as al
from app.eval import long_context as lc
from app.eval.gold import GoldQuestion
from app.eval.harness import project_root
from app.eval.judge import exact_match_label
from app.eval.llm_query_bar import fmt_bound, verdict_word
from app.eval.provenance import command_line, git_sha, git_state, run_provenance, scrub
from app.eval.stats import resample_indices

SEGMENTS_FILE = "bench/results/long_context.segments.json"
MAPPING_FILE = "bench/results/long_context_answers/mapping.json"
MODEL_ORDER = ("qwen3.5:27b", "gemma4:26b", "qwen3.5:122b")
JUDGE_SETS = {  # model key -> cells whose non-simple answers are judged (the bar's sets, in cell-table order)
    "Q": tuple(c for c in lc.CELLS if c != "full-cold"),
    "G": tuple(c for c in lc.CELLS if c not in ("full-cold", "pad-128k-mid-seedB", "pad-128k-mid-fiqa")),
    "X": lc.X_CELLS,
}
SF_GUARD_CELLS = ("rag", "full", "pad-128k-start", "pad-128k-mid", "pad-128k-end")  # Q's judged simple_factual sets


# ---- pack ------------------------------------------------------------------------------------------------------------
def pack(root: Path, work: Path, logs: Path | None = None) -> dict[str, Any]:
    """Every fixture row (flushes, re-issues and every attempt included), the chunk table and the job segments from
    WORK/fixture into the sidecars, gzip mtime 0. Refuses to drop a row an earlier pack holds. With `logs` (the kept
    server logs, outside the repository), each segment also carries its server-log lines the results rely on (offload,
    cache-RAM, checkpoints, fit, n_ubatch, the draft model's settings and acceptance) and its nvidia-smi peak."""
    from app.eval.agent_loops_run import read_rows

    d = Path(work) / "fixture"
    rows: list[dict] = []
    for p in sorted((d / "calls" / "fixture").glob("*/*.jsonl")):
        rows += read_rows(p)
    order = {c: i for i, c in enumerate(lc.CELLS)}
    rows.sort(key=lambda r: (MODEL_ORDER.index(r["model"]), order[r["cell"]]))  # stable: file order within a cell
    old = root / lc.CALLS_FILE
    if old.exists():
        before = {json.dumps(r, sort_keys=True) for r in read_calls(root)}
        now = {json.dumps(r, sort_keys=True) for r in rows}
        if before - now:
            raise SystemExit(f"refusing to pack: {len(before - now)} rows of the committed sidecar are not in {d}")
    al.write_gz(root / lc.CALLS_FILE, "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8"))
    table = json.loads((d / "chunks.json").read_text())["chunks"]
    al.write_gz(root / lc.CHUNKS_FILE, json.dumps({"fixture": table}, sort_keys=True).encode("utf-8"))
    segs = [json.loads(p.read_text()) for p in sorted((d / "segments").glob("*.json"))]
    for seg in segs if logs else []:
        tag = seg.get("jobtag") or seg.get("job")
        lp, sp = Path(logs) / f"ollama-{tag}.log", Path(logs) / f"smi-{tag}.csv"
        if lp.exists():
            seg["server_log_lines"] = [x[-300:] for x in lp.read_text(errors="replace").splitlines() if lc.PILOT_LOG_RE.search(x) or "accept" in x.lower()]
        if sp.exists():
            vals = [int(r.split(",")[-1]) for r in sp.read_text().splitlines() if r.strip() and r.split(",")[-1].strip().isdigit()]
            seg["smi_peak_mib"] = max(vals) if vals else None
    (root / SEGMENTS_FILE).write_text(json.dumps(scrub(segs, root=root), indent=1) + "\n")
    return {"rows": len(rows), "segments": len(segs), "chunks": len(table)}


def read_calls(root: Path) -> list[dict]:
    return [json.loads(x) for x in al.read_gz(root / lc.CALLS_FILE).decode("utf-8").splitlines() if x.strip()]


def read_table(root: Path) -> list[dict]:
    return json.loads(al.read_gz(root / lc.CHUNKS_FILE))["fixture"]


# ---- scoring -----------------------------------------------------------------------------------------------------------
def scored_rows(rows: Sequence[dict], *, reissue: bool = False) -> dict[tuple[str, str, str], dict]:
    """(model, cell, id) -> the last attempt of its answer row (re-issues kept apart, never a replacement)."""
    out: dict[tuple[str, str, str], dict] = {}
    for r in rows:
        if r.get("kind") == "answer" and bool(r.get("reissue")) == reissue:
            out[(r["model"], r["cell"], r["id"])] = r
    return out


def gold_values(text: str) -> list[str]:
    return [p.strip() for semi in (text or "").replace(" and ", ",").split(";") for p in semi.split(",") if p.strip()]


def check_row(row: dict, table: Sequence[dict]) -> dict[str, Any]:
    """The bar's failure rules on one scored row: "defect" (a configuration defect: an input cut, a client timeout
    that was not re-run, a trigger; never a 0), "missing" (an infrastructure failure not re-run), or M47's
    scored_answer on the raw reply (empty, truncated call, uncited, abstention, valid citations)."""
    fail = row.get("failure") or {}
    if row.get("trigger") or fail.get("class") == "model_timeout":
        return {"status": "defect", "why": (row.get("trigger") or {}).get("kind") or "client_timeout"}
    if fail.get("class") == "infrastructure":
        return {"status": "missing", "why": fail.get("kind")}
    if any(al.call_truncation(c, lc.CONTEXT) == "input_cut" for c in row.get("calls") or []):
        return {"status": "defect", "why": "input_cut"}
    s = al.scored_answer(row, table, lc.CONTEXT)
    return {"status": "scored", **s}


def lenient_citations(raw: str, shown_tags: set[tuple[str, int, int]]) -> bool:
    """The descriptive lenient column: a bracket holding several comma-separated tags is split, each validated."""
    import re

    for m in re.finditer(r"\[([^\[\]]+)\]", raw or ""):
        for part in m.group(1).split(","):
            t = re.fullmatch(r"\s*([^\s:]+):(\d+)-(\d+)\s*", part)
            if t and (t.group(1), int(t.group(2)), int(t.group(3))) in shown_tags:
                return True
    return False


def label(q: GoldQuestion, s: dict, verdict: str | None, raw: str) -> dict[str, Any]:
    """success under the bar's rule: simple_factual by bounded exact match on strip_citations(raw), the others by the
    gated judge's verdict (None while it is missing); failures and an abstention alone score 0. content_only: bounded
    exact match ignoring citation validity (truncations and empty replies still fail)."""
    content = None
    if s["status"] == "scored" and s.get("failed") in (None, "uncited_answer") and q.category == lc.SIMPLE:
        content = float(exact_match_label(strip_citations(raw), q.answer, bounded=True) == "correct")
    elif s["status"] == "scored" and q.category == lc.SIMPLE:
        content = 0.0
    if s["status"] != "scored":
        return {"success": None, "content_only": content, "source": s["status"]}
    if s.get("failed"):
        return {"success": 0.0, "content_only": content, "source": s["failed"]}
    if not s["citations"]:
        return {"success": 0.0, "content_only": content, "source": "abstention_only"}
    if q.category == lc.SIMPLE:
        ok = exact_match_label(strip_citations(raw), q.answer, bounded=True) == "correct"
        return {"success": float(ok), "content_only": content, "source": "exact_match"}
    if verdict is None:
        return {"success": None, "content_only": content, "source": "judge_missing"}
    return {"success": float(verdict == "correct"), "content_only": content, "source": "judge", "verdict": verdict}


def over_included(q: GoldQuestion, raw: str) -> bool:
    return len(gold_values(strip_citations(raw))) > len(gold_values(q.answer))


# ---- export (the judge's inputs) ----------------------------------------------------------------------------------
def export_sets(rows: Sequence[dict], table: Sequence[dict], gold: Sequence[GoldQuestion]) -> tuple[dict[str, str], dict[str, Any]]:
    """(file name -> JSONL, mapping). Q's bar sets in cell-table order, then Q's full-cold, then Q's simple_factual guard
    sets, then G, then X; uncited non-empty answers in their own sets. Dedup key: id + strip_citations(raw), first wins."""
    by_id = {q.id: q for q in gold}
    sc = scored_rows(rows)
    plan: list[tuple[str, str, str]] = []
    for key, model in (("Q", lc.MODELS["Q"]),):
        plan += [(model, c, "ns") for c in JUDGE_SETS["Q"]] + [(model, "full-cold", "ns")] + [(model, c, "sf") for c in SF_GUARD_CELLS]
    plan += [(lc.MODELS["G"], c, "ns") for c in JUDGE_SETS["G"]] + [(lc.MODELS["X"], c, "ns") for c in JUDGE_SETS["X"]]
    seen: dict[tuple[str, str], str] = {}
    files: dict[str, str] = {}
    mapping: dict[str, Any] = {}
    for model, cell, part in plan:
        ids = [q.id for q in gold if (q.category == lc.SIMPLE) == (part == "sf")]
        if not all((model, cell, i) in sc for i in ids):
            continue  # a cell is exported whole, once complete
        for kind in ("cited", "uncited"):
            name = f"{al.slug(model)}_{cell}_{part}{'_uncited' if kind == 'uncited' else ''}.jsonl"
            out = []
            for i in ids:
                r = sc[(model, cell, i)]
                s = check_row(r, table)
                key = f"{model}|{cell}|{i}|{part}"
                if s["status"] != "scored" or s.get("failed") not in (None, "uncited_answer"):
                    mapping.setdefault(key, {"verdict": None, "reason": s.get("failed") or s["status"]})
                    continue
                uncited = s.get("failed") == "uncited_answer"
                if uncited != (kind == "uncited") or (not uncited and not s["citations"]):
                    if not uncited and not s["citations"]:
                        mapping.setdefault(key, {"verdict": None, "reason": "abstention_only"})
                    continue
                dkey = (i, strip_citations(r["answer"]["raw"]))
                if dkey in seen:
                    mapping[key] = {"verdict": seen[dkey], "reason": "deduplicated"}
                    continue
                seen[dkey] = name
                mapping[key] = {"verdict": name, "reason": "exported_uncited" if uncited else "exported"}
                q = by_id[i]
                cited = s["cited_paths"] if not uncited else s["shown_paths"]
                out.append({"id": i, "category": q.category, "question": q.question, "gold": q.answer, "answer": r["answer"]["raw"],
                            "cited_paths": cited, "retrieved_paths": s["shown_paths"]})
            if out:
                files[name] = "".join(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n" for x in out)
    return files, {"mapping": mapping, "order": list(files)}


def decisions_open(root: Path) -> list[str]:
    """Recorded triggers (rows with a trigger, or a row failed by a client timeout with no later attempt) without a
    committed decision in the decisions file: export and assemble refuse while any is open."""
    rows = read_calls(root) if (root / lc.CALLS_FILE).exists() else []
    trig = sorted({f"{r['model']}|{r['cell']}|{(r.get('trigger') or {}).get('kind')}" for r in rows if r.get("trigger")})
    path = root / lc.DECISIONS_FILE
    done = {d.get("trigger") for d in json.loads(path.read_text()).get("decisions", [])} if path.exists() else set()
    return [t for t in trig if t not in done]


def write_export(root: Path) -> dict[str, Any]:
    if decisions_open(root):
        raise SystemExit("refusing to export while a recorded trigger has no committed decision: " + ", ".join(decisions_open(root)))
    gold = lc.fixture_gold(root)
    files, meta = export_sets(read_calls(root), read_table(root), gold)
    d = root / lc.ANSWERS_DIR
    d.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        p = d / name
        if p.exists() and p.read_text() != text:
            raise SystemExit(f"{name} exists with other content: an exported set is written once, whole, never rewritten")
        p.write_text(text)
    (root / MAPPING_FILE).write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return {"files": len(files), "rows": sum(t.count("\n") for t in files.values())}


def answer_files(root: Path) -> list[str]:
    """The judge's --answers list: M47's four sanity sets (gate 2), then M53's sets in the mapping's order."""
    sanity = [f"{al.ANSWERS_DIR}/sanity_{s}.jsonl" for s in al.SANITY_SETS]
    meta = json.loads((root / MAPPING_FILE).read_text()) if (root / MAPPING_FILE).exists() else {"order": []}
    return sanity + [f"{lc.ANSWERS_DIR}/{n}" for n in meta["order"]]


# ---- verdicts and readings -----------------------------------------------------------------------------------------
def vector(labels: dict[tuple[str, str, str], dict], model: str, side: str, ids: Sequence[str], metric: str) -> list[float] | None:
    """Per-question scores of one side: a cell, or pad-L-avg (each question's mean over the three positions). None
    when any score is missing (the comparison is then "incomplete: not computed", never imputed)."""
    cells = [side.replace("-avg", f"-{p}") for p in lc.POSITIONS] if side.endswith("-avg") else [side]
    out = []
    for i in ids:
        vals = [(labels.get((model, c, i)) or {}).get(metric) for c in cells]
        if any(v is None for v in vals):
            return None
        out.append(sum(vals) / len(vals))
    return out


def _fmt(x: float) -> str:
    return fmt_bound(x)


def reading_sentences(v: dict, col: str, extra: dict) -> list[str]:
    """The bar's decision table for a row with a reading column (V0 column: V0, S0, G0, X0; V1 column: V1, G1, X1)."""
    iv = f"Δ {_fmt(v['delta'])} [{_fmt(v['lo'])}, {_fmt(v['hi'])}], p = {v['sign_flip_p']:.4g}"
    word, p, est = v["word"], v["sign_flip_p"], v["established"]
    margin = True
    if est and word == "above zero":
        first, margin = (f"full context answers more questions than RAG: {iv}" if col == "V0" else f"padding raised success: {iv}"), False
    elif est and word == "below zero":
        first, margin = (f"full context answers fewer questions than RAG: {iv}" if col == "V0" else f"context rot detected: {iv}"), False
    elif word in ("above zero", "below zero"):
        first = lc.NOT_ESTABLISHED.format(p=f"{p:.4g}") + f" ({iv})"
    else:
        first = (f"no difference established: {iv}" if col == "V0" else f"no decay established: {iv}")
    out = [first]
    if margin:
        if col == "V0":
            m = min(v["lo"], v["newcombe"]["lo"])
            out.append("full context can replace RAG here (no worse than −0.05 at 95%)" if v["lo"] > -lc.MARGIN and v["newcombe"]["lo"] > -lc.MARGIN
                       else f"replacement not shown: a loss up to {abs(m):.4f} is not excluded")
        else:
            out.append(("no decay beyond 0.05 at 128k (bootstrap bound)" if v["lo"] > -lc.MARGIN else f"a decay up to {abs(v['lo']):.4f} is not excluded")
                       + "; this rests on the bootstrap alone (no score interval applies to a mean of three positions)")
        out.append(f"over-inclusion counts: {extra['over_inclusion']}")
    if col == "V0" and "category_counts" in extra:
        out.append(extra["category_counts"])
    if v["role"] != "primary" or LEVEL3_LABEL in v.get("label", ""):
        out = [f"{v['label']}: {s}" for s in out]
    return out


LEVEL3_LABEL = "judge failed its gates; a smaller population"


def compute_verdicts(labels: dict, gold: Sequence[GoldQuestion], over: dict[tuple[str, str], int], fixture_tokens: int | None,
                     level3: bool = False) -> list[dict]:
    """The 49 declared comparisons. level3 (the judge plan's level 3, no judge passed its gates): every row's population
    becomes the 80 simple_factual questions (bounded exact match), and every reading carries LEVEL3_LABEL."""
    ids136 = [q.id for q in gold]
    ids80 = [q.id for q in gold if q.category == lc.SIMPLE]
    idx = {n: resample_indices(n, lc.N_BOOT, lc.BOOT_SEED) for n in (136, 80)}
    by_id = {q.id: q for q in gold}
    out = []
    for spec in lc.VERDICTS:
        v = {k: spec[k] for k in ("id", "config", "reference", "model", "population", "role", "units", "metric", "kind")}
        role_word = lc.EXPLORATORY if spec["role"] == "exploratory" else lc.SENSITIVITY
        v["label"] = "the bar (declared before any run)" if spec["role"] == "primary" else role_word.format(n=lc.N_DECLARED)
        ids = ids80 if spec["population"] == 80 or level3 else ids136
        if level3:
            v["label"] = f"{v['label']}; {LEVEL3_LABEL}"
            v["population"] = 80
        metric = "content_only" if spec["metric"] == "content_only" else "success"
        a = vector(labels, spec["model"], spec["a"], ids, metric)
        b = vector(labels, spec["model"], spec["b"], ids, metric)
        if a is None or b is None:
            out.append({**v, "status": "incomplete: not computed"})
            continue
        d = np.asarray(a) - np.asarray(b)
        delta, lo, hi = lc.boot_interval(d, idx[len(ids)])
        word = verdict_word(lo, hi)
        p = lc.sign_flip_p(d, spec["units"])
        v.update(status="computed", n=len(ids), delta=lc._r(delta), lo=lc._r(lo), hi=lc._r(hi), lo_raw=lo, hi_raw=hi, word=word,
                 sign_flip_p=lc._r(p, 6), counts={"positive": int((d > 1e-9).sum()), "negative": int((d < -1e-9).sum()),
                                                  "zero": int((np.abs(d) <= 1e-9).sum())},
                 established=lc.established(word, p, delta))
        v["reading"] = "" if v["established"] or word == "covers zero" else lc.NOT_ESTABLISHED.format(p=f"{p:.4g}")
        if spec["kind"] == "V0" and spec["metric"] == "success":
            aa = sum(1 for x, y in zip(a, b) if x == 1 and y == 1)
            bb = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
            cc = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
            dd = len(a) - aa - bb - cc
            nc = lc.newcombe_paired(aa, bb, cc, dd)
            v["newcombe"] = {k: (lc._r(x) if isinstance(x, float) else x) for k, x in nc.items()}
        col = lc.READING_IDS.get(spec["id"])
        if col:
            extra = {"over_inclusion": {f"{spec['a']}@{spec['model']}": over.get((spec["model"], spec["a"])),
                                        f"{spec['b']}@{spec['model']}": over.get((spec["model"], spec["b"]))}}
            if col == "V0":
                parts = []
                for cat in ("aggregation", "staleness"):
                    dc = [x for x, i in zip(d, ids) if by_id[i].category == cat]
                    parts.append(f"{cat} +{sum(1 for x in dc if x > 0)}/−{sum(1 for x in dc if x < 0)}/0 {sum(1 for x in dc if x == 0)}")
                extra["category_counts"] = ("; ".join(parts) + (f"; the fixture is about {fixture_tokens:,} prompt tokens" if fixture_tokens else ""))
            v["reading_sentences"] = reading_sentences(v, col, extra)
        out.append(v)
    return out


# ---- assemble ---------------------------------------------------------------------------------------------------------
def labelled(root: Path, rows: Sequence[dict], table: Sequence[dict], gold: Sequence[GoldQuestion], judges: list[dict] | None = None
             ) -> tuple[dict, dict, dict[str, Any]]:
    """labels[(model, cell, id)] and over-inclusion counts per (model, cell), with the judge plan applied."""
    by_id = {q.id: q for q in gold}
    meta = json.loads((root / MAPPING_FILE).read_text()) if (root / MAPPING_FILE).exists() else {"mapping": {}}
    judges = judges if judges is not None else al.load_judges(sorted(root.glob("bench/results/long_context_judge_*.json")), root)
    plan = al.judge_plan(judges, sorted({al.family(m) for m in lc.MODELS.values()}))
    by_name = {j["file"]: j for j in judges}
    refused: Counter = Counter()
    labels: dict = {}
    over: Counter = Counter()
    for (model, cell, i), r in scored_rows(rows).items():
        q = by_id[i]
        s = check_row(r, table)
        verdict = None
        if q.category != lc.SIMPLE:
            m = meta["mapping"].get(f"{model}|{cell}|{i}|ns") or {}
            if m.get("verdict"):
                verdict, _ = al.judged_verdict(model, (m["verdict"], i), by_name, plan, refused)
        lab = label(q, s, verdict, r["answer"]["raw"])
        labels[(model, cell, i)] = lab
        if lab.get("success") == 1.0 and over_included(q, r["answer"]["raw"]):
            over[(model, cell)] += 1
    return labels, dict(over), {"plan": plan, "refused": dict(refused), "judges": [{k: j[k] for k in ("file", "judge", "passes", "gate", "gate2")} for j in judges]}


def cell_table(labels: dict, rows: Sequence[dict], gold: Sequence[GoldQuestion]) -> dict[str, Any]:
    """Per (model, cell): success with mean_ci, per category, failures by kind, costs with n."""
    from app.eval.stats import mean_ci

    out: dict[str, Any] = {}
    sc = scored_rows(rows)
    cats = sorted({q.category for q in gold})
    for model in MODEL_ORDER:
        for cell in lc.CELLS:
            keys = [(model, cell, q.id) for q in gold]
            if not any(k in labels for k in keys):
                continue
            vals = [labels.get(k, {}).get("success") for k in keys]
            entry: dict[str, Any] = {"n_scored": sum(v is not None for v in vals)}
            if all(v is not None for v in vals):
                m, lo, hi = mean_ci(vals, resample_indices(len(vals), lc.N_BOOT, lc.BOOT_SEED))
                entry["success"] = {"mean": lc._r(m), "lo": lc._r(lo), "hi": lc._r(hi), "n": len(vals)}
                entry["by_category"] = {}
                for c in cats:
                    cv = [v for v, q in zip(vals, gold) if q.category == c]
                    m, lo, hi = mean_ci(cv, resample_indices(len(cv), lc.N_BOOT, lc.BOOT_SEED))
                    entry["by_category"][c] = {"mean": lc._r(m), "lo": lc._r(lo), "hi": lc._r(hi), "n": len(cv)}
            else:
                entry["success"] = "incomplete: not computed"
            entry["sources"] = dict(Counter(labels.get(k, {}).get("source") for k in keys if k in labels))
            calls = [sc[k]["calls"][-1] for k in keys if k in sc and sc[k].get("calls")]
            pe = [c.get("prompt_eval_count") for c in calls if c.get("prompt_eval_count") is not None]
            unc = [c["prompt_eval_count"] - ((c.get("cache_fields") or {}).get("prompt_eval_cached_count") or 0) for c in calls if c.get("prompt_eval_count") is not None]
            cold = [c["durations_ns"]["prompt_eval_duration"] / 1e9 for c, k in zip(calls, keys) if (sc[k].get("cold") is True) and c.get("durations_ns", {}).get("prompt_eval_duration")]
            warm = [c["durations_ns"]["prompt_eval_duration"] / 1e9 for c, k in zip(calls, keys) if (sc[k].get("cold") is False) and c.get("durations_ns", {}).get("prompt_eval_duration")]
            entry["descriptive"] = descriptive(model, cell, rows, sc, keys, table_paths=None)
            entry["cost"] = {"prompt_tokens_median": _med(pe), "uncached_tokens_median": _med(unc), "n": len(pe),
                             "cold_ttft_s": _stat(cold), "warm_ttft_s": _stat(warm),
                             "total_seconds": lc._r(sum((c.get("durations_ns") or {}).get("total_duration") or 0 for c in calls) / 1e9, 1)}
            out[f"{cell}@{model}"] = entry
    return out


def descriptive(model: str, cell: str, rows: Sequence[dict], sc: dict, keys: Sequence[tuple], table_paths=None) -> dict[str, Any]:
    """Descriptive columns (no verdict word): the distractor-citation rate, replies citing the prompt's example tag,
    the lenient-citation count, answer length, and the determinism count (cold re-issue byte-identical to the scored
    reply) for the cells with re-issues."""
    import re

    raws = [sc[k]["answer"]["raw"] for k in keys if k in sc and sc[k].get("calls")]
    cites = [re.findall(r"\[([^\[\]\s]+?):\d+-\d+\]", r) for r in raws]
    lib = sum(1 for c in cites if any(p.startswith("library/") for p in c))
    example = sum(1 for r in raws if lc.EXAMPLE_TAG in r)
    multi = sum(1 for r in raws if re.search(r"\[[^\[\]]*,[^\[\]]*:\d+-\d+\]", r))
    lengths = [len(strip_citations(r)) for r in raws]
    re_rows = scored_rows(rows, reissue=True)
    det = [(re_rows[k]["answer"]["raw"] == sc[(k[0], k[1], k[2])]["answer"]["raw"]) for k in re_rows
           if k[0] == model and k[1] == cell and (k[0], k[1], k[2]) in sc]
    return {"n": len(raws), "cites_a_distractor": lib, "cites_the_example_tag": example, "combined_bracket_replies": multi,
            "answer_chars_median": _med(lengths), "determinism_identical": sum(det), "determinism_n": len(det)}


def guards(root: Path, rows: Sequence[dict], table: Sequence[dict], gold: Sequence[GoldQuestion], judge: dict) -> dict[str, Any]:
    """The bar's guard columns, per cell (not in the bar): bounded exact match on the non-simple single-value golds
    and its agreement with the judge; the judge's agreement with bounded exact match on Q's judged simple_factual
    sets; content-only success over all 136 (exact match on simple_factual, the judge's verdict on the uncited sets
    and the cited ones for the rest) and the lenient-citation count. Descriptive; no word."""
    meta = json.loads((root / MAPPING_FILE).read_text()) if (root / MAPPING_FILE).exists() else {"mapping": {}}
    judges = al.load_judges(sorted(root.glob("bench/results/long_context_judge_*.json")), root)
    by_name = {j["file"]: j for j in judges}
    refused: Counter = Counter()
    single = {q.id for q in gold if q.category != lc.SIMPLE and len(gold_values(q.answer)) == 1}
    out: dict[str, Any] = {}
    for (model, cell, i), r in scored_rows(rows).items():
        q = next(g for g in gold if g.id == i)
        s = check_row(r, table)
        raw = r["answer"]["raw"]
        e = out.setdefault(f"{cell}@{model}", Counter())
        if s["status"] != "scored" or s.get("failed") not in (None, "uncited_answer"):
            continue
        em = exact_match_label(strip_citations(raw), q.answer, bounded=True) == "correct"
        part = "sf" if q.category == lc.SIMPLE else "ns"
        m = meta["mapping"].get(f"{model}|{cell}|{i}|{part}") or {}
        verdict = al.judged_verdict(model, (m["verdict"], i), by_name, judge["plan"], refused)[0] if m.get("verdict") else None
        shown = {(table[k]["path"], table[k]["start"], table[k]["end"]) for k in r["answer"]["shown"]}
        e["lenient_cited"] += int(lenient_citations(raw, shown))
        if i in single and verdict is not None:
            e["single_value_n"] += 1
            e["single_value_em_correct"] += int(em)
            e["single_value_em_agrees_with_judge"] += int(em == (verdict == "correct"))
        if q.category == lc.SIMPLE and verdict is not None:
            e["sf_judged_n"] += 1
            e["sf_judge_agrees_with_em"] += int(em == (verdict == "correct"))
        content = em if q.category == lc.SIMPLE else (verdict == "correct" if verdict is not None else None)
        if content is not None:
            e["content_only_n"] += 1
            e["content_only_correct"] += int(content)
    return {k: dict(v) for k, v in sorted(out.items())}


def warm_cold_flips(rows: Sequence[dict], labels: dict, gold: Sequence[GoldQuestion], model: str) -> dict[str, Any]:
    """full against full-cold: replies that differ in bytes (all 136) and in label (Wilson 95%), per model."""
    sc = scored_rows(rows)
    pairs = [(sc.get((model, "full", q.id)), sc.get((model, "full-cold", q.id)), q) for q in gold]
    pairs = [(a, b, q) for a, b, q in pairs if a and b]
    if len(pairs) < len(gold):
        return {"status": "incomplete: not computed"}
    bytes_diff = sum(1 for a, b, _ in pairs if a["answer"]["raw"] != b["answer"]["raw"])
    lab = [(labels.get((model, "full", q.id)) or {}).get("success") != (labels.get((model, "full-cold", q.id)) or {}).get("success")
           for _, _, q in pairs]
    return {"status": "computed", "bytes_differ": al.wilson(bytes_diff, len(pairs)), "label_flips": al.wilson(sum(lab), len(pairs))}


def twin_identity(root: Path, rows: Sequence[dict]) -> dict[str, Any]:
    """Finding 9's cross-check, computed after F2 from bytes only: qwen3.5:27b's `rag` replies against M47's twin rows
    (P0, single-shot, trial 0, the same search cache and prompt; only the server context and the answer cap differ)."""
    path = root / lc.M47_TRAJECTORIES
    sc = scored_rows(rows)
    mine = {i: r for (m, c, i), r in sc.items() if m == lc.MODELS["Q"] and c == "rag" and r.get("calls")}
    if not path.exists() or not mine:
        return {"status": "incomplete: not computed"}
    twins = {}
    for line in al.read_gz(path).decode("utf-8").splitlines():
        t = json.loads(line)
        if t.get("stage") == "P0" and t.get("model") == lc.MODELS["Q"] and t.get("arm") == "single-shot" and t.get("trial") == 0:
            twins[t["id"]] = t
    same_prompt = sum(1 for i, r in mine.items() if i in twins and (twins[i]["calls"] or [{}])[-1].get("prompt_sha256") == r["prompt_sha256"])
    same_reply = sum(1 for i, r in mine.items() if i in twins and (twins[i].get("answer") or {}).get("raw") == r["answer"]["raw"])
    return {"status": "computed", "n": len(mine), "twin_rows": len(twins), "same_prompt_sha256": same_prompt, "same_reply_bytes": same_reply}


def paragraph(model: str, v: dict, cells: dict) -> str:
    """The generated answer to "do we still need RAG?" for one model, from its V0-type and V1-type rows, its R row at
    128k and the cost ratios, by the decision table's sentences and nothing else; two separate sentences, never one
    joint conclusion."""
    key = lc.MODEL_KEY[model]
    v0, v1 = {"Q": ("V0", "V1"), "G": ("G0", "G1"), "X": ("X0", "X1")}[key]
    r128 = v.get({"Q": "R-Q-128k", "G": "R-G-128k", "X": "XR"}[key])
    out = []
    for vid, what in ((v0, "whole corpus in the prompt against RAG"), (v1, "128k of padding against the whole corpus alone")):
        x = v.get(vid) or {}
        role = "primary" if vid in lc.PRIMARY_IDS else "exploratory"
        out.append(f"{what} ({vid}, {role}): " + ("; ".join(x["reading_sentences"]) if x.get("status") == "computed" else x.get("status", "not run")) + ".")
    if r128 and r128.get("status") == "computed":
        out.append(f"RAG over the same 128k haystack ({r128['id']}, exploratory): Δ {_fmt(r128['delta'])} [{_fmt(r128['lo'])}, {_fmt(r128['hi'])}], "
                   f"{r128['word']}, sign-flip p {r128['sign_flip_p']:.4g}, established {'yes' if r128['established'] else 'no'}.")
    rag = cells.get(f"rag@{model}", {}).get("cost") or {}
    pads = [cells.get(f"pad-128k-{p}@{model}", {}).get("cost") or {} for p in lc.POSITIONS]
    if rag.get("prompt_tokens_median") and all(p.get("prompt_tokens_median") for p in pads):
        tok = statistics.median(p["prompt_tokens_median"] for p in pads) / rag["prompt_tokens_median"]
        parts = [f"input tokens per question {tok:.0f}x RAG's"]
        for kind in ("cold_ttft_s", "warm_ttft_s"):
            r, pv = rag.get(kind, {}).get("median"), [p.get(kind, {}).get("median") for p in pads]
            if r and all(pv):
                parts.append(f"{kind.split('_')[0]} time to first token {statistics.median(pv) / r:.0f}x RAG's")
        out.append("Cost at 128k (descriptive): " + ", ".join(parts) + ".")
    return " ".join(out)


def _med(xs: Sequence[float]) -> float | None:
    return lc._r(statistics.median(xs), 1) if xs else None


def _stat(xs: Sequence[float]) -> dict[str, Any]:
    out: dict[str, Any] = {"median": lc._r(statistics.median(xs), 3) if xs else None, "n": len(xs)}
    if len(xs) >= 10:
        out["p90"] = lc._r(float(np.percentile(xs, 90)), 3)
    return out


def assemble(root: Path) -> dict[str, Any]:
    if decisions_open(root):
        raise SystemExit("refusing to assemble while a recorded trigger has no committed decision: " + ", ".join(decisions_open(root)))
    gold = lc.fixture_gold(root)
    rows, table = read_calls(root), read_table(root)
    labels, over, judge = labelled(root, rows, table, gold)
    design = json.loads((root / lc.DESIGN_FILE).read_text())
    level3 = judge["plan"]["level"] == 3
    verdicts = compute_verdicts(labels, gold, over, design["findings"]["1_corpus"]["full_prompt_tokens_estimate"], level3=level3)
    return {"labels_sha256": lc.sha256_text(json.dumps(sorted((list(k), v) for k, v in labels.items()), default=str)),
            "judge": judge, "cells": cell_table(labels, rows, gold), "verdicts": verdicts, "n_declared": lc.N_DECLARED,
            "bar_population": "80 simple_factual" if level3 else "136",
            "bar_label_rule": (f"bounded exact match ({LEVEL3_LABEL})" if level3
                               else "simple_factual by bounded exact match; the other 56 by the gated judge's correctness verdict"),
            "warm_cold_flips": {m: warm_cold_flips(rows, labels, gold, m) for m in MODEL_ORDER[:2]},
            "over_inclusion": {f"{c}@{m}": n for (m, c), n in sorted(over.items())}, "twin_identity": twin_identity(root, rows),
            "guards": guards(root, rows, table, gold, judge)}


def write_results(root: Path, out: Path) -> dict[str, Any]:
    started = git_state(root)
    body = assemble(root)
    v = {x["id"]: x for x in body["verdicts"]}
    block = readme_block(body)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started), "timestamp": datetime.now(timezone.utc).isoformat(),
            "command": command_line(),
            "what": "M53: long context against RAG, and context rot with off-topic distractors (bench/prereg/long_context.md)",
            "header": header(root), "bar_sha256": lc.BAR_SHA256, **body, "readme_block": block,
            "does_not_show": DOES_NOT_SHOW, "primaries": {k: v[k].get("status") for k in lc.PRIMARY_IDS}}
    blob = scrub(blob, root=root)
    out.write_text(json.dumps(blob, indent=1, default=str) + "\n")
    return blob


def header(root: Path) -> dict[str, Any]:
    freeze = json.loads((root / lc.FREEZE_FILE).read_text()) if (root / lc.FREEZE_FILE).exists() else {}
    return {"F1": freeze.get("F1"), "F2": freeze.get("F2"), "prereg_sha256": lc.sha256_text((root / lc.PREREG).read_text()),
            "m47_sha": lc.M47_SHA, "m47_edits": "none: M47's modules are used read-only",
            "answer_cap": "num_predict 1024, added to answer calls by long_context_run.Client (a subclass of M47's MeteredClient)",
            "freeze_check": "M53's own (long_context.freeze_problems)", "context": lc.CONTEXT, "request": {**lc.ANSWER_OPTIONS, **lc.ANSWER_EXTRA_OPTIONS},
            "think": lc.THINK, "cache_ram": lc.CACHE_RAM_ENV, "first_fixture_job": freeze.get("first_fixture_job"),
            "segments": SEGMENTS_FILE, "m47_shas_merged": list(M47_SHAS_MERGED), "deviations": DEVIATIONS}


# Every departure from the brief, each recorded in the milestone's notes before it was acted on.
M47_SHAS_MERGED = ("e163d3cfcd68de0b4fab33080f9573e09ebd0696", "634569cc")  # day 1; the tip re-merged before the first report (data only)
DEVIATIONS = [
    "M47's modules are used read-only (the coordinator's rule): the brief's declared fallback for the freeze (an M53-local "
    "check), and the answer cap kept without editing M47, through long_context_run.Client, a subclass of MeteredClient that "
    "adds num_predict 1024 to an answer call's options before the request (the brief's fallback would have dropped the cap)",
    "the runner and the Slurm scripts landed in commits after F1 that keep F1's pre-registration unchanged, before any M53 model "
    "call (M47's precedent); the pilot refused unless the F1 freeze held",
    "a third CPU module, app/eval/long_context_results.py, holds pack, scoring, export, assemble and --check",
    "the generation queue order (D17): the tasks needing no rag-L cache were submitted at the F2 freeze commit while the "
    "retrieval preflight waited for a GPU; T1 (rag, full, full-cold, rag-L) followed at the commit adding the cache",
    "M47's branch was merged twice: e163d3c on day 1 and its tip 634569c before the first report (data only; the modules "
    "M53 uses and the fixture chunk table are unchanged)",
]


DOES_NOT_SHOW = [
    "retrieval at real scale: the corpus is 61 files and one short prompt; the padding is off-topic, not a bigger corpus of the same kind",
    "long context as such on aggregation: a full-context gain there measures RAG's k = 8 in the one jury configuration",
    "hard distractors: abstracts and forum posts on other topics, labelled by their paths; near-duplicate on-topic distractors usually hurt more",
    "per-question needle placement: the whole block moves; a gold file's depth is reported, not controlled",
    "position at 8k, where the block is most of the prompt",
    "reasoning modes, other prompts, other runtimes: reasoning off, one prompt (with its example tag), Q4_K_M, f16 KV, Ollama 0.40.16, one request at a time",
    "sampling variance: one greedy decode per question and cell",
    "what a V1 decline contains: any sensitivity to prompt perturbation at the ceiling, not only distraction",
    "production cost: server token counts and seconds on one GPU type per model; no dollars, no served latency under load",
    "memory for a given prompt: the runs allocate KV for the full server context in every cell",
    "judge correctness beyond its gates, and grounding (a correct answer citing a non-gold source counts)",
    "over-inclusion: both label rules credit it; measured, not removed",
    "citation-format robustness: gemma's combined-bracket tags count as uncited under the app's contract",
    "staleness under long context in general: full context shows archived files without dates",
    "the strength of the intervals: percentile bootstrap intervals are anti-conservative with few discordant questions",
    "multiplicity: 49 comparisons are declared; only V0 and V1 are the bar, two separate claims",
]


def readme_block(body: dict) -> list[str]:
    """The README block's lines: per model the paragraph ("do we still need RAG?"), the cells with success, tokens and
    time to first token, the position rows with no headline; the primaries with their reading sentences, every other
    computed comparison with its label; what the result does not show. No word or sentence is made here that the
    verdicts do not store."""
    lines = []
    v = {x["id"]: x for x in body["verdicts"]}
    for model in MODEL_ORDER:
        cells = {k: e for k, e in body["cells"].items() if k.endswith("@" + model)}
        if not cells:
            continue
        lines += [f"**{model}, reasoning off.** " + paragraph(model, v, body["cells"]), "",
                  "| cell | nominal | prompt tokens (median) | success [95% interval] | cold / warm time to first token, s (n) |", "|---|---|---|---|---|"]
        for cell in lc.CELLS:
            e = cells.get(f"{cell}@{model}")
            if not e:
                continue
            sv = e["success"]
            succ = f"{sv['mean']:.3f} [{sv['lo']:.3f}, {sv['hi']:.3f}]" if isinstance(sv, dict) else sv
            c = e["cost"]
            nominal = cell.split("-")[1] if cell.startswith(("pad-", "rag-")) else "-"
            lines.append(f"| `{cell}` | {nominal} | {c['prompt_tokens_median']} | {succ} | {c['cold_ttft_s']['median']} ({c['cold_ttft_s']['n']}) / "
                         f"{c['warm_ttft_s']['median']} ({c['warm_ttft_s']['n']}) |")
        lines.append("")
        pos = [x for x in body["verdicts"] if x["kind"] == "P" and x["model"] == model and x.get("status") == "computed"]
        if pos:
            lines += ["Position rows (exploratory, uncorrected; no headline is drawn from them):", "",
                      "| id | comparison | Δ [95% interval] | word | sign-flip p |", "|---|---|---|---|---|"]
            lines += [f"| {x['id']} | `{x['config']}` − `{x['reference']}` | {_fmt(x['delta'])} [{_fmt(x['lo'])}, {_fmt(x['hi'])}] | {x['word']} | "
                      f"{x['sign_flip_p']:.4g} |" for x in pos]
            lines.append("")
    for pid in lc.PRIMARY_IDS:
        x = v[pid]
        lines.append(f"**{pid}** (`{x['config']}` − `{x['reference']}`, the bar declared before any run): "
                     + ("; ".join(x["reading_sentences"]) if x.get("status") == "computed" else x.get("status", "not run")))
        lines.append("")
    other = [x for x in body["verdicts"] if x["id"] not in lc.PRIMARY_IDS and x.get("status") == "computed"]
    if other:
        lines.append(f"Every other row is {lc.EXPLORATORY.format(n=lc.N_DECLARED)} (or a sensitivity, likewise):")
        lines.append("")
        lines.append("| id | comparison | Δ [95% interval] | word | sign-flip p | established |")
        lines.append("|---|---|---|---|---|---|")
        for x in other:
            lines.append(f"| {x['id']} | `{x['config']}` − `{x['reference']}` | {_fmt(x['delta'])} [{_fmt(x['lo'])}, {_fmt(x['hi'])}] | {x['word']} | "
                         f"{x['sign_flip_p']:.4g} | {'yes' if x['established'] else 'no'} |")
        lines.append("")
    lines.append("What this does not show: " + "; ".join(DOES_NOT_SHOW) + ".")
    return lines


def check(root: Path) -> list[str]:
    """Recompute the results file's body from the committed sidecars and judge files; every difference is listed."""
    probs = lc.freeze_problems(root, "F2", clean=False)
    design = json.loads((root / lc.DESIGN_FILE).read_text())["findings"]["7_distractor_pool"]
    layouts = json.loads((root / lc.LAYOUTS_FILE).read_text())
    if layouts.get("cells"):
        gold = lc.fixture_gold(root)
        probs += lc.layouts_problems(layouts, {s: design[s]["sorted_docids"] for s in ("scifact", "fiqa")}, lc.m47_fixture_chunks(root),
                                     lc.longest_question(gold).question)
    blob = json.loads((root / lc.RESULTS_FILE).read_text())
    body = assemble(root)
    for k in ("labels_sha256", "cells", "verdicts", "n_declared", "warm_cold_flips", "over_inclusion", "twin_identity", "bar_population", "bar_label_rule", "guards"):
        if json.loads(json.dumps(body[k], default=str)) != blob[k]:
            probs.append(f"{k} differs from a recomputation")
    if readme_block(body) != blob["readme_block"]:
        probs.append("readme_block differs")
    return probs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--server-logs", type=Path, default=None, help="the kept server logs (pack)")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--answer-files", action="store_true", help="print the judge's --answers list")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    root = project_root()
    if args.pack:
        print(json.dumps(pack(root, args.work, args.server_logs)))
    if args.export:
        print(json.dumps(write_export(root)))
    if args.answer_files:
        print(" ".join(answer_files(root)))
    if args.assemble:
        blob = write_results(root, root / lc.RESULTS_FILE)
        print(json.dumps(blob["primaries"]))
    if args.check:
        probs = check(root)
        print("check:", "OK" if not probs else "; ".join(probs))
        return 1 if probs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
