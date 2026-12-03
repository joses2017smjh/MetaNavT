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
import re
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
from app.eval.provenance import command_line, git_sha, git_state, run_provenance, scrub, scrub_names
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
LONG_CONTEXT_FIGURE = "long-context.svg"  # app/eval/figures.py writes it to doc/figures/ (make figures)
REPEATED_LOG_LINES = ("created context checkpoint", "draft-mtp: #calls")  # one per request: counted, first few kept
REPEATED_LOG_EXAMPLES = 4


def pack(root: Path, work: Path, logs: Path | None = None) -> dict[str, Any]:
    """Every fixture row (flushes, re-issues and every attempt included), the chunk table and the job segments from
    WORK/fixture into the sidecars, gzip mtime 0. Refuses to drop a row an earlier pack holds. With `logs` (the kept
    server logs, outside the repository), each segment also carries its server-log lines the results rely on (offload,
    cache-RAM, checkpoints, fit, n_ubatch; a line logged once per request, a context checkpoint or the draft's call
    counters, is counted in `server_log_counts` and its first four kept), the draft model's settings (the server
    command line's --spec-* options) and its acceptance counts summed over the job (gemma), and its nvidia-smi peak."""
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
    import re

    for seg in segs if logs else []:
        tag = seg.get("jobtag") or seg.get("job")
        lp, sp = Path(logs) / f"ollama-{tag}.log", Path(logs) / f"smi-{tag}.csv"
        if lp.exists():
            lines = lp.read_text(errors="replace").splitlines()
            kept, seen = [], dict.fromkeys(REPEATED_LOG_LINES, 0)
            for x in lines:
                if not lc.PILOT_LOG_RE.search(x) or "draft acceptance" in x:
                    continue
                rep = next((r for r in REPEATED_LOG_LINES if r in x), None)
                if rep:
                    seen[rep] += 1
                    if seen[rep] > REPEATED_LOG_EXAMPLES:
                        continue
                kept.append(x[-300:])
            seg["server_log_lines"], seg["server_log_counts"] = kept, seen
            acc = [(int(m.group(1)), int(m.group(2))) for x in lines for m in [re.search(ACCEPT_RE, x)] if m]
            spec = sorted({t for x in lines if "--spec-" in x for t in re.findall(SPEC_RE, x)})
            seg["draft"] = ({"settings": spec, "acceptance": {"accepted": sum(a for a, _ in acc), "generated": sum(g for _, g in acc),
                                                              "requests": len(acc)}} if spec or acc else None)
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
    """(model, cell, id) -> the last attempt of its answer row (re-issues kept apart, never a replacement). A row served
    from an earlier identical call (`served_from_call`) carries that call's records, copied: the failure rules (the cap,
    a filled generation, a log-only flag) and the costs read the call that produced the reply. A served row whose
    source is not among the rows is marked `served_source_missing` (a defect, never scored)."""
    src = {(r["model"], r["cell"], r["id"], r.get("slot", 0), r.get("attempt", 1)): r for r in rows
           if r.get("kind") == "answer" and not r.get("reissue") and not r.get("served_from_call") and r.get("calls")}
    out: dict[tuple[str, str, str], dict] = {}
    for r in rows:
        if r.get("kind") == "answer" and bool(r.get("reissue")) == reissue:
            ref = r.get("served_from_call")
            if ref:
                s = src.get((r["model"], ref["cell"], ref["id"], ref.get("slot", 0), ref.get("attempt", 1)))
                r = {**r, "calls": list(s["calls"]) if s else [], "served_source_missing": s is None}
            out[(r["model"], r["cell"], r["id"])] = r
    return out


def gold_values(text: str) -> list[str]:
    return [p.strip() for semi in (text or "").replace(" and ", ",").split(";") for p in semi.split(",") if p.strip()]


def check_row(row: dict, table: Sequence[dict]) -> dict[str, Any]:
    """The bar's failure rules on one scored row: "defect" (a configuration defect: an input cut, a client timeout
    that was not re-run, a trigger; never a 0), "missing" (an infrastructure failure not re-run), or M47's
    scored_answer on the raw reply (empty, truncated call, uncited, abstention, valid citations)."""
    fail = row.get("failure") or {}
    if row.get("served_source_missing"):
        return {"status": "defect", "why": "served_source_missing"}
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


# The printed meaning of D13's count (over_included, unchanged since before any result): a count of parts, not of values.
OVER_INCLUSION_DEFINITION = ("the over-inclusion counts (D13, as stored) are the answers labelled correct whose reply, citations stripped, "
                             "splits on commas, semicolons and \" and \" into more parts than the gold answer, so they count ordinary "
                             "multi-clause sentences as well as lists of candidate values")


# ---- Leakage 6: distinct values and paths against the gold's (D26; defined after the results were seen; descriptive) --
PATH_RE = re.compile(r"[\w.-]+(?:/[\w.-]+)+")
NUMBER_RE = re.compile(r"(?<![\w.])\d+(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w]|\.\d)")
TAG_RE = re.compile(r"\[([^\[\]]+)\]")
TAG_PART_RE = re.compile(r"\s*([^\s:]+):(\d+)-(\d+)\s*")
DISTINCT_VALUES_DEFINITION = (
    "distinct values (Leakage 6, defined after the results were seen; descriptive): per reply, citations stripped, the distinct "
    "tokens of the gold's type that the question does not contain (paths with a \"/\"; else numbers, compared as numbers; else the "
    "gold answers of the questions sharing this question's wording with its digits masked), against the gold answer's own count; "
    "cited paths: the distinct paths in the reply's citation tags against the question's relevant paths")


def _paths(text: str) -> set[str]:
    return {m.group(0).rstrip(".-") for m in PATH_RE.finditer(text or "")}


def _numbers(text: str) -> set[str]:
    return {f"{float(m.group(0)):.10g}" for m in NUMBER_RE.finditer(PATH_RE.sub(" ", text or ""))}


def _template(question: str) -> str:
    return re.sub(r"\d+", "#", question.lower())


def value_vocabularies(gold: Sequence[GoldQuestion]) -> dict[str, set[str]]:
    """question template (digits masked) -> the gold values of every fixture question with that template (lower case)."""
    out: dict[str, set[str]] = {}
    for q in gold:
        out.setdefault(_template(q.question), set()).update(v.lower() for v in gold_values(q.answer))
    return out


def gold_type(q: GoldQuestion) -> str:
    return "path" if _paths(q.answer) else "number" if _numbers(q.answer) else "word"


def typed_values(q: GoldQuestion, text: str, vocab: dict[str, set[str]]) -> set[str]:
    """The distinct tokens of q's gold type in text that q's question does not contain."""
    kind = gold_type(q)
    if kind == "path":
        return _paths(text) - _paths(q.question)
    if kind == "number":
        return _numbers(text) - _numbers(q.question)
    low, qlow = (text or "").lower(), q.question.lower()
    hit = lambda w, s: re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", s) is not None  # noqa: E731
    return {w for w in vocab.get(_template(q.question), set()) if hit(w, low) and not hit(w, qlow)}


def cited_paths(raw: str) -> set[str]:
    """Paths in the reply's citation tags; a bracket holding several comma-separated tags gives each of them."""
    out = set()
    for m in TAG_RE.finditer(raw or ""):
        for part in m.group(1).split(","):
            t = TAG_PART_RE.fullmatch(part)
            if t:
                out.add(t.group(1))
    return out


def distinct_values(rows: Sequence[dict], labels: dict, gold: Sequence[GoldQuestion]) -> dict[str, Any]:
    """Leakage 6's per-cell count (descriptive, no word): over the scored replies of a cell, the replies naming more
    distinct values of the gold's type than the gold answer (typed_values), overall and among the replies labelled
    correct, and the replies citing more distinct paths than the question's relevant paths."""
    by_id = {q.id: q for q in gold}
    vocab = value_vocabularies(gold)
    gold_n = {q.id: len(typed_values(q, q.answer, vocab)) for q in gold}
    out: dict[str, Any] = {}
    for (model, cell, i), r in sorted(scored_rows(rows).items()):
        if not r.get("calls"):
            continue
        q, raw = by_id[i], r["answer"]["raw"]
        e = out.setdefault(f"{cell}@{model}", Counter())
        more = len(typed_values(q, strip_citations(raw), vocab)) > gold_n[i]
        ok = (labels.get((model, cell, i)) or {}).get("success") == 1.0
        e["n"] += 1
        e["values_more_than_gold"] += int(more)
        e["labelled_correct"] += int(ok)
        e["labelled_correct_values_more_than_gold"] += int(ok and more)
        e["cited_paths_more_than_gold"] += int(len(cited_paths(raw)) > len(q.relevant_paths))
    return {k: dict(v) for k, v in out.items()}


# ---- export (the judge's inputs) ----------------------------------------------------------------------------------
def cell_complete(sc: dict, model: str, cell: str, gold: Sequence[GoldQuestion]) -> bool:
    """Every question of the cell has its scored row, whose last attempt is neither an infrastructure failure nor a
    client timeout still to be re-run."""
    for q in gold:
        r = sc.get((model, cell, q.id))
        if r is None or (r.get("failure") or {}).get("class") in ("infrastructure", "model_timeout"):
            return False
    return True


def export_models(rows: Sequence[dict], gold: Sequence[GoldQuestion], reasons: dict[tuple[str, str], str]) -> tuple[list[str], dict[str, str]]:
    """The models whose sets may be written now, in the export order (Q, G, X): each model whose every planned cell
    (planned_cells, minus the cells that do not run) is complete, stopping at the first model that is not. Deduplication
    is first-wins across models, so a later model's sets written before an earlier model's were complete would be
    rewritten; held back: model -> why."""
    sc = scored_rows(rows)
    ok: list[str] = []
    held: dict[str, str] = {}
    for key in ("Q", "G", "X"):
        m = lc.MODELS[key]
        if held:
            held[m] = "an earlier model in the export order is held back"
            continue
        missing = [c for c in lc.planned_cells(key) if (m, c) not in reasons and not cell_complete(sc, m, c, gold)]
        if missing:
            held[m] = "cells not complete: " + ", ".join(missing)
        else:
            ok.append(m)
    return ok, held


def export_sets(rows: Sequence[dict], table: Sequence[dict], gold: Sequence[GoldQuestion], models: Sequence[str] | None = None
                ) -> tuple[dict[str, str], dict[str, Any]]:
    """(file name -> JSONL, mapping). Q's bar sets in cell-table order, then Q's full-cold, then Q's simple_factual guard
    sets, then G, then X; uncited non-empty answers in their own sets. Dedup key: id + strip_citations(raw), first wins.
    models: the models whose sets are written (export_models); None, every model."""
    by_id = {q.id: q for q in gold}
    sc = scored_rows(rows)
    plan: list[tuple[str, str, str]] = []
    for key, model in (("Q", lc.MODELS["Q"]),):
        plan += [(model, c, "ns") for c in JUDGE_SETS["Q"]] + [(model, "full-cold", "ns")] + [(model, c, "sf") for c in SF_GUARD_CELLS]
    plan += [(lc.MODELS["G"], c, "ns") for c in JUDGE_SETS["G"]] + [(lc.MODELS["X"], c, "ns") for c in JUDGE_SETS["X"]]
    if models is not None:
        plan = [x for x in plan if x[0] in models]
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


def read_segments(root: Path) -> list[dict]:
    return json.loads((root / SEGMENTS_FILE).read_text()) if (root / SEGMENTS_FILE).exists() else []


def segment_problems(seg: dict) -> list[str]:
    """One job's server, checked from its segment (one server and one model per job): Ollama's version and the model's
    digest against the pins, the server context, the host-RAM cache setting, one slot, llama-server's threads, and the
    full-offload and cache-RAM lines at the job's start and at its end. A job killed before its end (a time limit)
    records no end gate: that is not a problem here, and the header lists it."""
    out = []
    o = seg.get("ollama") or {}
    if o.get("version") != al.OLLAMA_VERSION:
        out.append(f"ollama version {o.get('version')}")
    prefix = (al.MODELS.get(seg.get("model")) or {}).get("digest_prefix")
    if prefix and not str(o.get("digest") or "").startswith(prefix):
        out.append(f"digest {str(o.get('digest'))[:12]}")
    if str(seg.get("context_length_env")) != str(lc.CONTEXT):
        out.append(f"context {seg.get('context_length_env')}")
    if str(seg.get("cache_ram_env")) != lc.CACHE_RAM_ENV["LLAMA_ARG_CACHE_RAM"]:
        out.append(f"cache-RAM env {seg.get('cache_ram_env')}")
    if str(seg.get("num_parallel")) != "1":
        out.append(f"num_parallel {seg.get('num_parallel')}")
    if not seg.get("threads") or seg.get("threads") != seg.get("threads_batch"):
        out.append(f"threads {seg.get('threads')}/{seg.get('threads_batch')}")
    for when in ("start", "end"):
        g = seg.get(f"server_gates_at_{when}")
        if g is None:
            continue
        if not g.get("full_offload"):
            out.append(f"{when} gate: not a full offload {g.get('offloaded')}")
        if g.get("cache_ram_enabled"):
            out.append(f"{when} gate: the host-RAM prompt cache line")
    return out


def open_triggers(rows: Sequence[dict], segments: Sequence[dict]) -> list[str]:
    """Every recorded trigger: rows with a trigger (an input cut, a configuration mismatch, a second client timeout);
    a client timeout whose re-run never wrote a row (the last attempt of its (id, slot) failed with model_timeout); and
    a job segment whose server failed a check (segment_problems, the end gates included)."""
    trig = {f"{r['model']}|{r['cell']}|{(r.get('trigger') or {}).get('kind')}" for r in rows if r.get("trigger")}
    last: dict[tuple, dict] = {}
    for r in rows:
        if r.get("kind") == "answer":
            last[(r["model"], r["cell"], r["id"], r.get("slot", 0), bool(r.get("reissue")))] = r
    trig |= {f"{k[0]}|{k[1]}|client_timeout_not_rerun" for k, r in last.items() if (r.get("failure") or {}).get("class") == "model_timeout"}
    for seg in segments:
        for prob in segment_problems(seg):
            trig.add(f"{seg.get('model')}|{seg.get('task') or ','.join(seg.get('cells') or [])}|job {seg.get('job')}: {prob}")
    return sorted(trig)


def decisions(root: Path) -> list[dict]:
    path = root / lc.DECISIONS_FILE
    return json.loads(path.read_text()).get("decisions", []) if path.exists() else []


def decisions_open(root: Path) -> list[str]:
    """Recorded triggers (open_triggers) without a committed decision in the decisions file: export and assemble
    refuse while any is open. A client timeout not yet re-run closes when the resumed job re-runs it."""
    rows = read_calls(root) if (root / lc.CALLS_FILE).exists() else []
    done = {d.get("trigger") for d in decisions(root)}
    return [t for t in open_triggers(rows, read_segments(root)) if t not in done]


def not_run_reasons(root: Path) -> dict[tuple[str, str], str]:
    """(model, cell) -> why a planned cell does not run: F2's drops ("not run: budget (pilot projection, F2)"), a model
    whose F2 lane choice reads "not run: ...", and the decisions file's entries of kind "not_run" (each with its cells
    and its reason, e.g. "not run: dgxh queue (date rule)", "not run: does not fit B_L", "incomplete: not computed (GPU
    deadline)")."""
    out: dict[tuple[str, str], str] = {}
    pilot = root / lc.PILOT_FILE
    if pilot.exists():
        for m, d in ((json.loads(pilot.read_text()).get("f2") or {}).get("models") or {}).items():
            key, ch = lc.MODEL_KEY[m], d.get("lane_choice") or {}
            if str(ch.get("status", "")).startswith("not run"):
                out.update({(m, c): ch["status"] for c in lc.planned_cells(key)})
            for c in ch.get("drops") or []:
                if c in lc.planned_cells(key):
                    out[(m, c)] = "not run: budget (pilot projection, F2)"
    for d in decisions(root):
        if d.get("kind") == "not_run":
            out.update({(d["model"], c): d["reason"] for c in d["cells"]})
    return out


def judge_state(judges: Sequence[dict]) -> tuple[dict[str, Any], str]:
    """(the judge plan, its state). Levels 1 and 2 are M47's judge_plan. Level 3 (no judge: the bar moves to the 80
    simple_factual questions) applies only when the gpt-oss judge's files are complete and failed their gates AND each
    family's fallback judge has a complete file that failed too; any other absence is "not run", and the judged labels
    are then missing ("incomplete: not computed (judge not run)"), never moved to the smaller population."""
    families = sorted({al.family(m) for m in lc.MODELS.values()})
    plan = al.judge_plan(judges, families)
    if plan["level"] in (1, 2):
        return plan, f"level {plan['level']}"

    def complete(j):
        return j.get("status") == "complete" and (j.get("gate") or {}).get("complete") is not False

    primary = [j for j in judges if j["judge"] == al.JUDGE_MODEL]
    fallback = all(any(j["judge"] == al.FALLBACK_JUDGES.get(f) and complete(j) for j in judges) for f in families)
    if primary and all(complete(j) for j in primary) and fallback:
        return plan, "level 3"
    return {"level": None, "by_family": {f: [] for f in families}}, "not run"


def write_export(root: Path) -> dict[str, Any]:
    """The judge's input sets of every model export_models allows. An exported set is written once, whole, and never
    rewritten: every target is checked before any file is written, and the export refuses if a set would change or an
    exported set would vanish."""
    if decisions_open(root):
        raise SystemExit("refusing to export while a recorded trigger has no committed decision: " + ", ".join(decisions_open(root)))
    gold = lc.fixture_gold(root)
    rows = read_calls(root)
    models, held = export_models(rows, gold, not_run_reasons(root))
    files, meta = export_sets(rows, read_table(root), gold, models)
    meta["models"], meta["held_back"] = models, held
    d = root / lc.ANSWERS_DIR
    d.mkdir(parents=True, exist_ok=True)
    changed = sorted(n for n, t in files.items() if (d / n).exists() and (d / n).read_text() != t)
    vanished = sorted({p.name for p in d.glob("*.jsonl")} - set(files))
    if changed or vanished:
        raise SystemExit("refusing to export: an exported set is written once, whole, and never rewritten; would change: "
                         + (", ".join(changed) or "none") + "; would vanish: " + (", ".join(vanished) or "none"))
    for name, text in files.items():
        if not (d / name).exists():
            (d / name).write_text(text)
    (root / MAPPING_FILE).write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
    return {"files": len(files), "rows": sum(t.count("\n") for t in files.values()), "models": models, "held_back": held}


def answer_files(root: Path) -> list[str]:
    """The judge's --answers list: M47's four sanity sets (gate 2), then M53's sets in the mapping's order."""
    sanity = [f"{al.ANSWERS_DIR}/sanity_{s}.jsonl" for s in al.SANITY_SETS]
    meta = json.loads((root / MAPPING_FILE).read_text()) if (root / MAPPING_FILE).exists() else {"order": []}
    return sanity + [f"{lc.ANSWERS_DIR}/{n}" for n in meta["order"]]


# ---- verdicts and readings -----------------------------------------------------------------------------------------
def side_cells(side: str) -> list[str]:
    return [side.replace("-avg", f"-{p}") for p in lc.POSITIONS] if side.endswith("-avg") else [side]


def missing_status(labels: dict, model: str, sides: Sequence[str], ids: Sequence[str], metric: str, judge: str | None) -> str:
    """Why a comparison has no value: "incomplete: not computed", with "(judge not run)" when every missing score is
    a judged label and no judge has run (or "(judge verdict missing)" when a judge ran)."""
    srcs = {(labels.get((model, c, i)) or {}).get("source") for side in sides for c in side_cells(side) for i in ids
            if (labels.get((model, c, i)) or {}).get(metric) is None}
    if srcs == {"judge_missing"}:
        return "incomplete: not computed (judge not run)" if judge == "not run" else "incomplete: not computed (judge verdict missing)"
    return "incomplete: not computed"


def vector(labels: dict[tuple[str, str, str], dict], model: str, side: str, ids: Sequence[str], metric: str) -> list[float] | None:
    """Per-question scores of one side: a cell, or pad-L-avg (each question's mean over the three positions). None
    when any score is missing (the comparison is then "incomplete: not computed", never imputed)."""
    cells = side_cells(side)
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
        out.append("over-inclusion counts: " + ", ".join(f"{k} {n}" for k, n in extra["over_inclusion"].items()))
    if col == "V0" and "category_counts" in extra:
        out.append(extra["category_counts"])
    if v["role"] != "primary" or LEVEL3_LABEL in v.get("label", ""):
        out = [f"{v['label']}: {s}" for s in out]
    return out


LEVEL3_LABEL = "judge failed its gates; a smaller population"


def compute_verdicts(labels: dict, gold: Sequence[GoldQuestion], over: dict[tuple[str, str], int], fixture_tokens: int | None,
                     level3: bool = False, reasons: dict[tuple[str, str], str] | None = None, judge: str | None = None,
                     notes: dict[str, list[str]] | None = None) -> list[dict]:
    """The 49 declared comparisons, every one kept. level3 (judge_state's level 3: the judges failed their gates): every
    row's population becomes the 80 simple_factual questions (bounded exact match), and every reading carries
    LEVEL3_LABEL. reasons: (model, cell) -> "not run: <reason>" (not_run_reasons); a row with a side that does not run
    reads that reason. judge: judge_state's state (for the missing-label status). notes: id -> descriptive sentences
    added to that row's readings (S0: the full-cold replies that were not cold)."""
    reasons, notes = reasons or {}, notes or {}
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
        why = next((reasons[(spec["model"], c)] for side in (spec["a"], spec["b"]) for c in side_cells(side) if (spec["model"], c) in reasons), None)
        if why:
            out.append({**v, "status": why})
            continue
        a = vector(labels, spec["model"], spec["a"], ids, metric)
        b = vector(labels, spec["model"], spec["b"], ids, metric)
        if a is None or b is None:
            out.append({**v, "status": missing_status(labels, spec["model"], (spec["a"], spec["b"]), ids, metric, judge)})
            continue
        d = np.asarray(a) - np.asarray(b)
        delta, lo, hi = lc.boot_interval(d, idx[len(ids)])
        word = verdict_word(lo, hi)
        p = lc.sign_flip_p(d, spec["units"])
        v.update(status="computed", n=len(ids), delta=lc._r(delta), lo=lc._r(lo), hi=lc._r(hi), lo_raw=lo, hi_raw=hi, word=word,
                 sign_flip_p=float(f"{p:.6g}"), counts={"positive": int((d > 1e-9).sum()), "negative": int((d < -1e-9).sum()),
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
            extra = {"over_inclusion": {f"{c}@{spec['model']}": over.get((spec["model"], c), 0)  # a mean side: its three cells
                                        for side in (spec["a"], spec["b"]) for c in side_cells(side)}}
            if col == "V0":
                parts = []
                for cat in ("aggregation", "staleness"):
                    dc = [x for x, i in zip(d, ids) if by_id[i].category == cat]
                    parts.append(f"{cat} +{sum(1 for x in dc if x > 0)}/−{sum(1 for x in dc if x < 0)}/0 {sum(1 for x in dc if x == 0)}")
                extra["category_counts"] = ("; ".join(parts) + (f"; the fixture is about {fixture_tokens:,} prompt tokens" if fixture_tokens else ""))
            v["reading_sentences"] = reading_sentences(v, col, extra)
            if notes.get(spec["id"]):
                v["reading_sentences"] += [s if v["role"] == "primary" else f"{v['label']}: {s}" for s in notes[spec["id"]]]
        out.append(v)
    return out


# ---- assemble ---------------------------------------------------------------------------------------------------------
def labelled(root: Path, rows: Sequence[dict], table: Sequence[dict], gold: Sequence[GoldQuestion], judges: list[dict] | None = None
             ) -> tuple[dict, dict, dict[str, Any]]:
    """labels[(model, cell, id)] and over-inclusion counts per (model, cell), with the judge plan applied."""
    by_id = {q.id: q for q in gold}
    meta = json.loads((root / MAPPING_FILE).read_text()) if (root / MAPPING_FILE).exists() else {"mapping": {}}
    judges = judges if judges is not None else al.load_judges(judge_files(root), root)
    plan, state = judge_state(judges)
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
    return labels, dict(over), {"plan": plan, "state": state, "refused": dict(refused),
                                "judges": [{k: j[k] for k in ("file", "judge", "status", "passes", "gate", "gate2")} for j in judges]}


def judge_files(root: Path) -> list[Path]:
    return sorted(root.glob("bench/results/long_context_judge_*.json"))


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
            elif not_judged_by_design(model, cell, labels, keys, gold):
                entry["success"] = NOT_JUDGED_BY_DESIGN
                sf = [v for v, q in zip(vals, gold) if q.category == lc.SIMPLE]
                m, lo, hi = mean_ci(sf, resample_indices(len(sf), lc.N_BOOT, lc.BOOT_SEED))
                entry["simple_factual_success"] = {"mean": lc._r(m), "lo": lc._r(lo), "hi": lc._r(hi), "n": len(sf)}
            else:
                entry["success"] = "incomplete: not computed"
            entry["sources"] = dict(Counter(labels.get(k, {}).get("source") for k in keys if k in labels))
            scored = [sc[k] for k in keys if k in sc and sc[k].get("calls")]  # keys and calls filtered together
            calls = [r["calls"][-1] for r in scored]
            pe = [c.get("prompt_eval_count") for c in calls if c.get("prompt_eval_count") is not None]
            unc = [c["prompt_eval_count"] - ((c.get("cache_fields") or {}).get("prompt_eval_cached_count") or 0) for c in calls if c.get("prompt_eval_count") is not None]
            # cold time to first token: every cold scored call (question 1 after the cell's flush; every full-cold call)
            # and every cold re-issue (3 per padded cell), so 4 per padded cell; warm: the scored calls the server read warm.
            # A row served from an earlier call (cold None) carries a copied call, so it counts in neither.
            reissued = [r for k, r in scored_rows(rows, reissue=True).items() if k[0] == model and k[1] == cell and r.get("calls")]
            cold = [_ttft(r) for r in scored + reissued if r.get("cold") is True and _ttft(r) is not None]
            warm = [_ttft(r) for r in scored if r.get("cold") is False and _ttft(r) is not None]
            secs = lambda key, rs=scored: [r["calls"][-1]["durations_ns"][key] / 1e9 for r in rs  # noqa: E731
                                           if (r["calls"][-1].get("durations_ns") or {}).get(key) is not None]
            entry["descriptive"] = descriptive(model, cell, rows, sc, keys, table_paths=None)
            entry["cost"] = {"prompt_tokens_median": _med(pe), "uncached_tokens_median": _med(unc), "n": len(pe),
                             "cold_ttft_s": _stat(cold), "warm_ttft_s": _stat(warm),
                             "load_duration_s": _stat(secs("load_duration")), "decode_s": _stat(secs("eval_duration")),
                             "served_from_call": sum(1 for r in scored if r.get("served_from_call")),
                             "total_seconds": lc._r(sum((c.get("durations_ns") or {}).get("total_duration") or 0 for c in calls) / 1e9, 1)}
            out[f"{cell}@{model}"] = entry
    return out


NOT_JUDGED_BY_DESIGN = ("not judged by design: complete, but only qwen3.5:27b's full-cold answers outside simple_factual go to "
                        "the judge; this cell gives its simple_factual success and the label flips on those 80 questions")


def not_judged_by_design(model: str, cell: str, labels: dict, keys: Sequence[tuple], gold: Sequence[GoldQuestion]) -> bool:
    """A complete cell whose judged answers are not exported by design (a cell export_sets never plans for its model:
    outside JUDGE_SETS, and not Q's full-cold): every missing label is a judged one, and every simple_factual label is
    present."""
    key = lc.MODEL_KEY[model]
    if cell in JUDGE_SETS.get(key, ()) or (key == "Q" and cell == "full-cold"):
        return False
    missing = [(labels.get(k) or {}).get("source") for k, q in zip(keys, gold) if (labels.get(k) or {}).get("success") is None]
    simple = all((labels.get(k) or {}).get("success") is not None for k, q in zip(keys, gold) if q.category == lc.SIMPLE)
    return bool(missing) and set(missing) == {"judge_missing"} and simple


def _ttft(r: dict) -> float | None:
    v = (r["calls"][-1].get("durations_ns") or {}).get("prompt_eval_duration")
    return None if v is None else v / 1e9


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
    """full against full-cold, per model: replies that differ in bytes (all 136) and in label (Wilson 95%): Q's labels
    on all 136; G's on the 80 simple_factual only (G's full-cold non-simple answers are not judged). Also the full-cold
    replies the server did not read as cold (cached > 16 tokens), reported beside S0."""
    sc = scored_rows(rows)
    pairs = [(sc.get((model, "full", q.id)), sc.get((model, "full-cold", q.id)), q) for q in gold]
    pairs = [(a, b, q) for a, b, q in pairs if a and b]
    if len(pairs) < len(gold):
        return {"status": "incomplete: not computed"}
    bytes_diff = sum(1 for a, b, _ in pairs if a["answer"]["raw"] != b["answer"]["raw"])
    pop = [q for _, _, q in pairs if lc.MODEL_KEY.get(model) != "G" or q.category == lc.SIMPLE]
    got = [((labels.get((model, "full", q.id)) or {}).get("success"), (labels.get((model, "full-cold", q.id)) or {}).get("success")) for q in pop]
    out = {"status": "computed", "bytes_differ": al.wilson(bytes_diff, len(pairs)), "bytes_n": len(pairs),
           "full_cold_not_cold": sum(1 for _, b, _ in pairs if b.get("cold") is not True),
           "label_population": "136" if len(pop) == len(gold) else f"{len(pop)} simple_factual"}
    if any(a is None or b is None for a, b in got):
        out["label_flips"] = "incomplete: not computed"
    else:
        out["label_flips"] = al.wilson(sum(a != b for a, b in got), len(got))
    return out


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


def paragraph(model: str, v: dict, cells: dict, notes: dict | None = None) -> str:
    """The generated answer to "do we still need RAG?" for one model, from its V0-type and V1-type rows, its R row at
    128k and the cost ratios, by the decision table's sentences and nothing else; two separate sentences, never one
    joint conclusion. notes: reading_notes, printed after each row's stored sentences."""
    key = lc.MODEL_KEY[model]
    notes = notes or {}
    v0, v1 = {"Q": ("V0", "V1"), "G": ("G0", "G1"), "X": ("X0", "X1")}[key]
    r128 = v.get({"Q": "R-Q-128k", "G": "R-G-128k", "X": "XR"}[key])
    out = []
    for vid, what in ((v0, "whole corpus in the prompt against RAG"), (v1, "128k of padding against the whole corpus alone")):
        x = v.get(vid) or {}
        role = "primary" if vid in lc.PRIMARY_IDS else "exploratory"
        out.append(f"{what} ({vid}, {role}): " + ("; ".join(x["reading_sentences"] + notes.get(vid, [])) if x.get("status") == "computed"
                                                  else x.get("status", "not run")) + ".")
    if r128 and r128.get("status") == "computed":
        against = ("RAG over the same 128k haystack" if r128["reference"].split("@")[0] == "rag-128k"
                   else f"RAG over the fixture alone ({model} ran no rag-L cell)")
        out.append(f"the whole padded prompt minus {against} ({r128['id']}, exploratory; Δ is "
                   f"`{r128['config']}` − `{r128['reference']}`): Δ {_fmt(r128['delta'])} [{_fmt(r128['lo'])}, {_fmt(r128['hi'])}], "
                   f"{r128['word']}, sign-flip p {r128['sign_flip_p']:.4g}, established {'yes' if r128['established'] else 'no'}.")
    rag = cells.get(f"rag@{model}", {}).get("cost") or {}
    pads = [cells.get(f"pad-128k-{p}@{model}", {}).get("cost") or {} for p in lc.POSITIONS]
    if rag.get("prompt_tokens_median") and all(p.get("prompt_tokens_median") for p in pads):
        tok = statistics.median(p["prompt_tokens_median"] for p in pads) / rag["prompt_tokens_median"]
        parts = [f"input tokens per question {tok:.0f}x RAG's"]
        for kind, word in (("cold_ttft_s", "cold"), ("warm_ttft_s", "warm")):
            r, rn = rag.get(kind, {}).get("median"), rag.get(kind, {}).get("n", 0)
            pv = [p.get(kind, {}).get("median") for p in pads]
            if r and all(pv):
                parts.append(f"{word} time to first token {statistics.median(pv) / r:.0f}x RAG's "
                             f"(n {rn} for rag, {'/'.join(str(p.get(kind, {}).get('n', 0)) for p in pads)} for the three 128k cells)")
            elif not rn:
                parts.append(f"{word} time to first token: rag has no {word} call (n = 0), so no ratio")
            else:
                parts.append(f"{word} time to first token: a 128k cell has no {word} call, so no ratio")
        search = ((cells.get(f"rag@{model}", {}).get("resources") or {}).get("search_s_per_question") or {}).get("median")
        out.append("Cost at 128k (descriptive): " + ", ".join(parts) + "; RAG's times exclude its search (the embedder and the "
                   "reranker" + (f", about {search} s per question at M47's search cache's median, not measured in this run" if search else "")
                   + ").")
    return " ".join(out)


def _med(xs: Sequence[float]) -> float | None:
    return lc._r(statistics.median(xs), 1) if xs else None


def _stat(xs: Sequence[float]) -> dict[str, Any]:
    out: dict[str, Any] = {"median": lc._r(statistics.median(xs), 3) if xs else None, "n": len(xs)}
    if len(xs) >= 10:
        out["p90"] = lc._r(float(np.percentile(xs, 90)), 3)
    return out


DEPTH_BINS = ((0.0, 1 / 3, "first third"), (1 / 3, 2 / 3, "middle third"), (2 / 3, 1.0000001, "last third"))


def success_by_gold_depth(labels: dict, layouts: dict, gold: Sequence[GoldQuestion]) -> dict[str, Any]:
    """Descriptive only (the bar's list; no verdict word): per (model, padded cell), the questions binned by their gold
    depth, the layouts file's offset of the first relevant source over the prompt's length (D25), into thirds of the
    prompt; per bin n and success with mean_ci over that bin's questions. A question without a depth is counted apart."""
    from app.eval.stats import mean_ci

    out: dict[str, Any] = {}
    for (model, cell) in sorted({(m, c) for (m, c, _) in labels if c in layouts.get("cells", {})}):
        depth = layouts["cells"][cell]["gold_depth"]
        bins: dict[str, Any] = {}
        for lo, hi, name in DEPTH_BINS:
            vals = [labels[(model, cell, q.id)]["success"] for q in gold
                    if q.id in depth and lo <= depth[q.id]["first"] < hi and labels.get((model, cell, q.id), {}).get("success") is not None]
            if vals:
                m, a, b = mean_ci(vals, resample_indices(len(vals), lc.N_BOOT, lc.BOOT_SEED))
                bins[name] = {"n": len(vals), "mean": lc._r(m), "lo": lc._r(a), "hi": lc._r(b)}
            else:
                bins[name] = {"n": 0}
        bins["no depth"] = sum(1 for q in gold if q.id not in depth)
        out[f"{cell}@{model}"] = bins
    return out


def cell_deltas(labels: dict, gold: Sequence[GoldQuestion]) -> dict[str, dict[str, Any]]:
    """The README cell table's per-cell delta against `full` and against `rag` (the brief's Outputs; built after the
    results were seen, D26). Descriptive: these pairs are not among the 49 declared comparisons and are not corrected for
    multiplicity. Each is a cell's per-question success minus the reference's, with the declared rows' bootstrap
    interval, word, exact sign-flip p (units 1) and established rule, so a pair that is also a declared row (`full`
    against `rag`) gives that row's values."""
    ids = [q.id for q in gold]
    idx = resample_indices(len(ids), lc.N_BOOT, lc.BOOT_SEED)
    out: dict[str, dict[str, Any]] = {}
    for model in MODEL_ORDER:
        for cell in lc.CELLS:
            if not any((model, cell, i) in labels for i in ids):
                continue
            a = vector(labels, model, cell, ids, "success")
            e: dict[str, Any] = {}
            for ref in ("full", "rag"):
                if ref == cell:
                    continue
                b = vector(labels, model, ref, ids, "success")
                if a is None or b is None:
                    e[f"vs_{ref}"] = "not computed: a label of either cell is missing"
                    continue
                d = np.asarray(a) - np.asarray(b)
                delta, lo, hi = lc.boot_interval(d, idx)
                word, p = verdict_word(lo, hi), lc.sign_flip_p(d, 1)
                e[f"vs_{ref}"] = {"delta": lc._r(delta), "lo": lc._r(lo), "hi": lc._r(hi), "word": word, "sign_flip_p": float(f"{p:.6g}"),
                                  "established": lc.established(word, p, delta)}
            out[f"{cell}@{model}"] = e
    return out


def _probe(root: Path, model: str) -> list[dict]:
    """The pilot's memory probe for a model (X's from its own pilot file)."""
    for f in (lc.PILOT_FILE, lc.X_PILOT_FILE):
        path = root / f
        if path.exists():
            for e in json.loads(path.read_text())["models"].values():
                if e["model"] == model:
                    return [x for s in e.get("segments") or [] for x in s.get("memory_probe") or []]
    return []


def cell_resources(root: Path, rows: Sequence[dict], cells: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """The declared cost columns built after the results were seen (D26), per (model, cell):
    - search seconds per question for `rag` and `rag-L`, charged at a preflight's median (not measured in the run):
      rag-L at the retrieval preflight's per-corpus median, rag at M47's search cache's fixture median (the cache rag reads);
    - memory at the condition's context: the pilot's probe at the smallest probed num_ctx that holds the cell's largest
      server prompt plus the answer cap (the prereg's pilot C, "the smallest context each cell needs");
    - the nvidia-smi peak of the job(s) that produced the cell's scored rows (the runs allocate KV for C in every cell)."""
    pre = json.loads(al.read_gz(root / lc.SEARCH_CACHE)) if (root / lc.SEARCH_CACHE).exists() else {"corpora": {}}
    m47 = json.loads(al.read_gz(root / al.SEARCH_CACHE)) if (root / al.SEARCH_CACHE).exists() else {"corpora": {}}
    peaks = {(s.get("model"), str(s.get("job"))): s.get("smi_peak_mib") for s in read_segments(root)}
    cap = lc.ANSWER_EXTRA_OPTIONS["num_predict"]
    sc = scored_rows(rows)
    out: dict[str, dict[str, Any]] = {}
    for key in cells:
        cell, model = key.split("@")
        e: dict[str, Any] = {}
        if cell == "rag" and (m47["corpora"].get("fixture") or {}).get("search_seconds_median") is not None:
            e["search_s_per_question"] = {"median": lc._r(m47["corpora"]["fixture"]["search_seconds_median"], 3),
                                          "source": "M47's search cache (the fixture's median; the cache rag reads), not measured in this run"}
        elif cell in lc.RAG_L_CELLS and (pre["corpora"].get("pad-" + cell[4:]) or {}).get("search_seconds_median") is not None:
            e["search_s_per_question"] = {"median": lc._r(pre["corpora"]["pad-" + cell[4:]]["search_seconds_median"], 3),
                                          "source": "the retrieval preflight's median over this padded corpus, not measured in this run"}
        mine = [r for (m, c, _), r in sc.items() if m == model and c == cell and r.get("calls")]
        tokens = [r["calls"][-1].get("prompt_eval_count") for r in mine if r["calls"][-1].get("prompt_eval_count") is not None]
        probe = sorted(_probe(root, model), key=lambda x: x["num_ctx"])
        if tokens and probe:
            fit = next((x for x in probe if x["num_ctx"] >= max(tokens) + cap), None)
            e["memory_probe"] = ({"num_ctx": fit["num_ctx"], "nvidia_used_mib": fit["nvidia_used_mib"], "largest_prompt_tokens": max(tokens)}
                                 if fit else "not computed: no probed context holds the cell's largest prompt")
        jobs = sorted({str(r.get("job")) for r in mine})
        got = [peaks.get((model, j)) for j in jobs]
        e["smi_peak_mib_in_run"] = max(got) if got and all(x is not None for x in got) else None
        e["jobs"] = jobs
        out[key] = e
    return out


CONTENT_ROW = {"V0": "C0-Q", "S0": "C0-Q", "V1": "C1-Q", "G0": "C0-G", "G1": "C1-G", "X0": "XC0", "X1": "XC1"}  # the paired C row


def reading_notes(verdicts: Sequence[dict], distinct: dict[str, Any], cells: dict[str, Any] | None = None) -> dict[str, list[str]]:
    """Text printed beside the stored reading sentences (D26; presentation only, no word or rule): for every row with a
    reading column, what D13's over-inclusion count measures and Leakage 6's count for the same cells; for V0, its +/−/0
    counts and Newcombe interval, and its declared sensitivity S0's stored sentences, verbatim; for every such row, its
    paired C row (content only on the 80 simple_factual questions) by its stored word and counts, and for a V0-type row
    the uncited replies of both cells (each scores 0 under the app's citation contract)."""
    v = {x["id"]: x for x in verdicts}
    out: dict[str, list[str]] = {}
    for vid in lc.READING_IDS:
        x = v.get(vid) or {}
        if x.get("status") != "computed":
            continue
        notes = []
        if any("over-inclusion counts: " in s for s in x.get("reading_sentences") or []):
            dv = [(f"{c}@{x['model']}", distinct.get(f"{c}@{x['model']}") or {})
                  for side in (x["config"], x["reference"]) for c in side_cells(side.split("@")[0])]
            notes.append(OVER_INCLUSION_DEFINITION + "; replies labelled correct that name more distinct values of the gold's type "
                         "than the gold (Leakage 6, defined after the results were seen): "
                         + ", ".join(f"{c} {d.get('labelled_correct_values_more_than_gold', 0)} of {d.get('labelled_correct', 0)}" for c, d in dv))
        if vid == "V0":
            c, nc = x["counts"], x["newcombe"]
            notes.append(f"V0's paired counts: {c['positive']} questions where `full` succeeds and `rag` fails, {c['negative']} the reverse, "
                         f"{c['zero']} the same ({c['positive'] + c['negative']} discordant of {x['n']}); Newcombe's paired interval "
                         f"[{_fmt(nc['lo'])}, {_fmt(nc['hi'])}]")
            s0 = v.get("S0") or {}
            if s0.get("status") == "computed":
                c0 = s0["counts"]
                notes.append(f"its declared sensitivity S0 (`{s0['config']}` − `{s0['reference']}`, every `full` reply cold; "
                             f"+{c0['positive']}/−{c0['negative']}/0 {c0['zero']}) reads: " + "; ".join(s0["reading_sentences"]))
        cid = CONTENT_ROW.get(vid)
        cx = v.get(cid) or {}
        if cx.get("status") == "computed":
            cc = cx["counts"]
            notes.append(f"on content alone (citation validity ignored) over the {cx['n']} simple_factual questions, {cid} "
                         f"(`{cx['config']}` − `{cx['reference']}`, a sensitivity) reads {cx['word']} (+{cc['positive']}/−{cc['negative']}/0 {cc['zero']})")
        if lc.READING_IDS[vid] == "V0" and cells:
            sides = [(side, (cells.get(side) or {}).get("sources") or {}) for side in (x["config"], x["reference"])]
            notes.append("uncited replies (each scores 0 under the app's citation contract): "
                         + ", ".join(f"{side} {src.get('uncited_answer', 0)} of {sum(src.values())}" for side, src in sides))
        out[vid] = notes
    return out


def not_blind(root: Path) -> dict[str, str]:
    """What was read before the bar was frozen (the brief's not_blind): the design file's statement and the prereg's
    finding 9, which lists every read of M47's twin rows and notes, verbatim."""
    text = (root / lc.PREREG).read_text()
    findings = text.split("\n## Findings before design", 1)[1].split("\n## ", 1)[0]
    return {"design_file": json.loads((root / lc.DESIGN_FILE).read_text())["not_blind"],
            "finding_9": next(line for line in findings.splitlines() if line.startswith("9. ")),
            "source": f"{lc.PREREG} (finding 9) and {lc.DESIGN_FILE}"}


def assemble(root: Path) -> dict[str, Any]:
    if decisions_open(root):
        raise SystemExit("refusing to assemble while a recorded trigger has no committed decision: " + ", ".join(decisions_open(root)))
    gold = lc.fixture_gold(root)
    rows, table = read_calls(root), read_table(root)
    labels, over, judge = labelled(root, rows, table, gold)
    design = json.loads((root / lc.DESIGN_FILE).read_text())
    level3 = judge["state"] == "level 3"
    sc = scored_rows(rows)
    fc = [sc[(lc.MODELS["Q"], "full-cold", q.id)] for q in gold if (lc.MODELS["Q"], "full-cold", q.id) in sc]
    notes = {"S0": [f"full-cold replies the server did not read as cold (more than {lc.COLD_MAX_CACHED} cached prompt tokens): "
                    f"{sum(1 for r in fc if r.get('cold') is not True)} of {len(fc)}"]} if fc else {}
    verdicts = compute_verdicts(labels, gold, over, design["findings"]["1_corpus"]["full_prompt_tokens_estimate"], level3=level3,
                                reasons=not_run_reasons(root), judge=judge["state"], notes=notes)
    cells = cell_table(labels, rows, gold)
    deltas, resources = cell_deltas(labels, gold), cell_resources(root, rows, cells)
    for k, e in cells.items():  # D26: added keys only; every value cell_table computes is unchanged
        e.update(deltas.get(k) or {})
        e["resources"] = resources.get(k) or {}
    distinct = distinct_values(rows, labels, gold)
    body = {"labels_sha256": lc.sha256_text(json.dumps(sorted((list(k), v) for k, v in labels.items()), default=str)),
            "judge": judge, "cells": cells, "verdicts": verdicts, "n_declared": lc.N_DECLARED, "not_blind": not_blind(root),
            "distinct_values": distinct, "distinct_values_definition": DISTINCT_VALUES_DEFINITION,
            "reading_notes": reading_notes(verdicts, distinct, cells),
            "bar_population": "80 simple_factual" if level3 else "136",
            "bar_label_rule": (f"bounded exact match ({LEVEL3_LABEL})" if level3
                               else "simple_factual by bounded exact match; the other 56 by the gated judge's correctness verdict"),
            "warm_cold_flips": {m: warm_cold_flips(rows, labels, gold, m) for m in MODEL_ORDER[:2]},
            "over_inclusion": {f"{c}@{m}": n for (m, c), n in sorted(over.items())}, "twin_identity": twin_identity(root, rows),
            "guards": guards(root, rows, table, gold, judge),
            "success_by_gold_depth": success_by_gold_depth(labels, json.loads((root / lc.LAYOUTS_FILE).read_text()), gold)}
    body["does_not_show"] = does_not_show(root, body)
    return body


def write_results(root: Path, out: Path) -> dict[str, Any]:
    started = git_state(root)
    body = assemble(root)
    v = {x["id"]: x for x in body["verdicts"]}
    block = readme_block(body)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started), "timestamp": datetime.now(timezone.utc).isoformat(),
            "command": command_line(),
            "what": "M53: long context against RAG, and context rot with off-topic distractors (bench/prereg/long_context.md)",
            "header": header(root), "bar_sha256": lc.BAR_SHA256, **body, "readme_block": block,
            "primaries": {k: v[k].get("status") for k in lc.PRIMARY_IDS}}
    blob = scrub(blob, root=root)
    blob["bar"] = bar_text(root)  # after scrub, which would read "+/−/0" as a path; bar_text refuses a user or host name
    out.write_text(json.dumps(blob, indent=1, default=str) + "\n")
    return blob


def bar_text(root: Path) -> str:
    """The bar, as the results file carries it: the prereg's bar section, byte for byte (its sha256 is BAR_SHA256)."""
    bar = lc.bar_section((root / lc.PREREG).read_text())
    if scrub_names(bar) != bar:
        raise SystemExit("the bar section holds a user or host name; refusing to copy it into the results file")
    return bar


def _file_sha256(path: Path) -> str | None:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


ACCEPT_RE = r"draft acceptance = [0-9.]+ \(\s*(\d+) accepted /\s*(\d+) generated\)"
SPEC_RE = r"--spec-[a-z0-9-]+(?:\s+(?!--)\S+)?"


def segment_entry(seg: dict) -> dict[str, Any]:
    """One job, as the header records it: the job, model, task and commit; the GPU and its lane; llama-server's threads,
    context, cache-RAM setting and slots; Ollama's version and the model's digest; the start and end gates (an end gate
    is "not recorded" for a job killed before its end); gemma's draft settings (from the server's command line) and the
    draft acceptance counts summed over the job (pack); the nvidia-smi peak; and segment_problems."""
    gpu = (seg.get("device") or {}).get("device_name")
    gate = lambda g: "not recorded (the job ended before its end check)" if g is None else {  # noqa: E731
        "full_offload": g.get("full_offload"), "offloaded": sorted({f"{a}/{b}" for a, b in g.get("offloaded") or []}),
        "cache_ram_enabled": g.get("cache_ram_enabled")}
    return {"job": seg.get("job"), "array_task": seg.get("array_task"), "array_job_task": seg.get("jobtag"), "model": seg.get("model"),
            "task": seg.get("task"), "cells": seg.get("cells"),
            "commit": seg.get("commit"), "gpu": gpu, "lane": lc.GPU_LANE.get(gpu), "threads": seg.get("threads"),
            "threads_batch": seg.get("threads_batch"), "context_length_env": seg.get("context_length_env"), "cache_ram_env": seg.get("cache_ram_env"),
            "num_parallel": seg.get("num_parallel"), "ollama": seg.get("ollama"), "start_gate": gate(seg.get("server_gates_at_start")),
            "end_gate": gate(seg.get("server_gates_at_end")), "started": seg.get("started"), "ended": seg.get("ended"), "stopped": seg.get("stopped"),
            "draft": seg.get("draft"), "smi_peak_mib": seg.get("smi_peak_mib"), "problems": segment_problems(seg)}


def header(root: Path) -> dict[str, Any]:
    """The results file's header: the freeze, the request, and what every job ran on, computed from the committed files
    (the segments sidecar, the search caches, the judge files and the verify file), so --check recomputes it."""
    freeze = json.loads((root / lc.FREEZE_FILE).read_text()) if (root / lc.FREEZE_FILE).exists() else {}
    segs = [segment_entry(s) for s in read_segments(root)]
    digests: dict[str, list[str]] = {}
    for x in segs:
        if (x.get("ollama") or {}).get("digest"):
            digests.setdefault(x["model"], [])
            if x["ollama"]["digest"] not in digests[x["model"]]:
                digests[x["model"]].append(x["ollama"]["digest"])
    verify = root / VERIFY_FILE
    return {"F1": freeze.get("F1"), "F2": freeze.get("F2"), "prereg_sha256": lc.sha256_text((root / lc.PREREG).read_text()),
            "m47_sha": lc.M47_SHA, "m47_edits": "none: M47's modules are used read-only",
            "answer_cap": "num_predict 1024, added to answer calls by long_context_run.Client (a subclass of M47's MeteredClient)",
            "freeze_check": "M53's own (long_context.freeze_problems)", "context": lc.CONTEXT, "request": {**lc.ANSWER_OPTIONS, **lc.ANSWER_EXTRA_OPTIONS},
            "think": lc.THINK, "cache_ram": lc.CACHE_RAM_ENV, "first_fixture_job": freeze.get("first_fixture_job"),
            "model_digests": digests, "ollama_versions": sorted({(x.get("ollama") or {}).get("version") for x in segs if x.get("ollama")}),
            "jobs": segs, "segments": SEGMENTS_FILE,
            "search_cache_sha256": {"rag (M47's)": _file_sha256(root / al.SEARCH_CACHE), "rag-L (the preflight's)": _file_sha256(root / lc.SEARCH_CACHE)},
            "judge_files": [{"file": f.name, "sha256": _file_sha256(f)} for f in judge_files(root)],
            "verify_prompts": ({"file": VERIFY_FILE, "sha256": _file_sha256(verify), "ok": json.loads(verify.read_text()).get("ok")}
                               if verify.exists() else "not run"),
            "m47_shas_merged": list(M47_SHAS_MERGED), "origin_main_merged": list(ORIGIN_MAIN_MERGED), "slurm_jobs": slurm_jobs(root),
            "deviations": DEVIATIONS, "f2_disclosures": f2_disclosures(root)}


# Jobs whose ids no committed file holds, recorded from sacct (D26); every other job id is read from the committed files.
PREFLIGHT_JOB = "22155609"  # the retrieval preflight: the rag-L search cache
JUDGE_JOBS = ("22155289", "22203595", "22207044")  # the judge file's three segments, in its order
FAILED_ATTEMPTS = ({"job": "22155621_4", "model": "gemma4:26b", "task": "T3",
                    "what": "failed at start (the server's port was already in use): no call, no row, no segment; its rerun is 22157755_4"},)


def slurm_jobs(root: Path) -> dict[str, Any]:
    """Every M53 Slurm job behind the committed files: generation (the segments sidecar: the array notation beside the
    raw job id), the pilots (the pilot files), the retrieval preflight, the judge segments beside the judge file's own
    segment records, and the failed attempt that wrote nothing."""
    pilots = []
    for f in (lc.PILOT_FILE, lc.X_PILOT_FILE):
        if (root / f).exists():
            for e in json.loads((root / f).read_text())["models"].values():
                pilots += [{"job": s.get("job"), "model": e["model"], "lane": e["lane"], "file": f} for s in e.get("segments") or []]
    judge = root / lc.JUDGE_FILE
    jsegs = json.loads(judge.read_text()).get("segments") or [] if judge.exists() else []
    return {"generation": [{"array_job_task": s.get("jobtag"), "job": s.get("job"), "model": s.get("model"), "task": s.get("task")}
                           for s in read_segments(root)],
            "pilots": pilots,
            "retrieval_preflight": {"job": PREFLIGHT_JOB, "file": lc.SEARCH_CACHE,
                                    "commit": (json.loads(al.read_gz(root / lc.SEARCH_CACHE)).get("commit") if (root / lc.SEARCH_CACHE).exists() else None)},
            "judge_segments": [{"job": j, "git_head": (s.get("git_head") or "")[:12], "device": s.get("device_name"), "resumed": s.get("resumed"),
                                "calls": s.get("calls"), "working_tree_dirty": s.get("working_tree_dirty")}
                               for j, s in zip(JUDGE_JOBS, jsegs)] if len(jsegs) == len(JUDGE_JOBS) else "the judge file's segments do not match the recorded jobs",
            "failed_attempts": list(FAILED_ATTEMPTS),
            "ids_from_sacct": "the preflight, judge and failed-attempt ids (no committed file holds them); the rest come from the files"}


# Every departure from the brief, each recorded in the milestone's notes before it was acted on.
M47_SHAS_MERGED = ("e163d3cfcd68de0b4fab33080f9573e09ebd0696", "634569cc",  # day 1; the tip re-merged before the first report (data only)
                   "41439f8cdf067e345d7d352cfdd8fc3a68f17732")  # M47's final tip, through origin/main after M47's pull request landed
ORIGIN_MAIN_MERGED = ("9875b178c8c2baa5adfdf1e955c41ffee23c9020",)
DEVIATIONS = [
    "M47's modules are used read-only (the coordinator's rule): the brief's declared fallback for the freeze (an M53-local "
    "check), and the answer cap kept without editing M47, through long_context_run.Client, a subclass of MeteredClient that "
    "adds num_predict 1024 to an answer call's options before the request (the brief's fallback would have dropped the cap)",
    "the runner and the Slurm scripts landed in commits after F1 that keep F1's pre-registration unchanged, before any M53 model "
    "call (M47's precedent); the pilot refused unless the F1 freeze held",
    "a third CPU module, app/eval/long_context_results.py, holds pack, scoring, export, assemble and --check",
    "the generation queue order (D17): the tasks needing no rag-L cache were submitted at the F2 freeze commit while the "
    "retrieval preflight waited for a GPU; T1 (rag, full, full-cold, rag-L) followed at the commit adding the cache",
    "M47's code reached this branch three times: e163d3c on day 1, its tip 634569c before the first report (data only; the "
    "modules M53 uses and the fixture chunk table are unchanged), and its final tip 41439f8 through origin/main 9875b17 after "
    "M47's pull request landed (m47_shas_merged, origin_main_merged; see the last deviations)",
    "F2's r_Q,L is the median of per-call characters-per-token ratios already rounded to 4 decimals, then rounded again (that "
    "code was committed after both pilots had ended); the exact medians and the budgets they would give are in the header's "
    "f2_disclosures, and the layouts are identical at both (the verify file). B_L and the pre-registration are unchanged; any "
    "later F2-type computation (X's fit check against the fixed B_L) uses the exact values (long_context.pilot_ratios_exact)",
    "F2's projection for gemma4:26b counts the two Q-only T cells (seedB, FiQA) that gemma never runs (f2_disclosures); lane rule "
    "step (a) holds either way; a lane decision made after F2 uses each model's own planned cells (lane_entry(planned=True))",
    "n_ubatch in the pilot file is the server log's last match, and qwen3.5:27b's logs show several values (f2_disclosures); the "
    "reuse rule passes under each",
    "the F2 fit table's tokens column, and its largest fit, include the 1,024-token answer cap (ceil(B_L x t) + 1,024)",
    "the configuration check: per answer call, the options as sent and think; per job (one server and one model per job), the "
    "digest, Ollama's version, the context, threads, one slot and the cache-RAM and full-offload lines at the job's start and "
    "end, from the segments sidecar (a failed one is an open trigger: export and assemble refuse until it is decided)",
    "runner fixes committed after F2 and after the first fixture job had started: a client timeout whose re-run never wrote a "
    "row is re-run on resume at 3,600 s; an identical prompt is served from an earlier call across jobs (the model's cell "
    "files), not only within one job; a failed flush is repeated before the answer call is sent; a job writes its segment at "
    "its start too. The request and the prompts are unchanged. The generation array submitted first (the D17 tasks) and its "
    "sweeper run the runner of the F2 freeze commit, without these fixes; T1, and any task resubmitted from a later control "
    "commit, runs the fixed one; each job's commit is in the header's jobs. On the earlier runner a timeout whose re-run never "
    "wrote a row shows as the open trigger client_timeout_not_rerun, and a job killed by its time limit leaves no segment",
    "Newcombe's paired interval was first coded as method 8 (phi without the n/2 adjustment); it was corrected to the paper's "
    "method 10, which the bar names, and pinned to the paper's Table III, before any label was computed",
    "the judge's level 3 applies only when every declared judge level has a complete file that failed its gates; with no "
    "complete judge file the judged labels read \"incomplete: not computed (judge not run)\"",
    "qwen3.5:122b was piloted after F2 (D11), so the brief's rule for a model piloted after F2 applies; its details were "
    "committed before X's pilot was read (long_context.x_check, D20): the fit per length against F2's fixed B_L with the exact "
    "tokens per character, eligibility on h200, the projection over X's planned cells, and a terminal rule for X declared then "
    "as G's (the brief names none for X). Every length fit and nothing was dropped (bench/results/long_context_pilot_x.json)",
    "qwen3.5:27b's judge sets were exported, and judged, while gemma4:26b's T1 cells were still queued (D22): the export is "
    "per model in the order Q, G, X, and the sets written first never change; gemma's T1 cells (prompts of about 1k to 7k "
    "tokens) could not cut an input, so no rule about labels at a length was touched",
    "M47's sign_flip_p counts sign patterns in int64, which overflow once a row has 63 or more non-zero deltas; the first "
    "assemble showed it (a gemma row read p = -0.114). long_context.sign_flip_p uses M47's function up to 62 non-zero deltas "
    "and the same exact count in Python integers beyond (D24). Six rows have more than 62 (D-G-64k, the four R-G rows, G0); "
    "no established flag changed. The stored p keeps six significant digits rather than six decimals, so an exact p under "
    "1e-6 no longer reads 0",
    "found in the same scratch assemble and fixed before any results file was committed (D23, presentation only): the margin "
    "readings print every cell's over-inclusion count (a mean side by its three cells, 0 for none), and the README block "
    "links the chart",
    "success against gold depth (a declared descriptive output) was added after the first committed results file, with its "
    "bins fixed before it was computed (D25: thirds of the prompt by the first gold source's offset); no verdict word",
    "declared outputs built only after the results were seen, after two verifiers' reviews (D26; descriptive, no rule, "
    "word, interval, p, established flag, label or stored reading sentence changed): Leakage 6's per-cell count of distinct "
    "values and paths against the gold's (distinct_values; its definition was written then, after the verifiers had quoted "
    "replies, and is stated in distinct_values_definition); the README cell table's per-cell delta against full and against "
    "rag with word and established flag (stored under each cell; not among the 49 declared comparisons, uncorrected); "
    "search seconds per question for rag and rag-L at a preflight's median (rag's from M47's search cache, the cache it "
    "reads); memory at the condition's context (the pilot's probe) and the in-run nvidia-smi peak per cell",
    "presentation changes after the results were seen (D26; no stored word, interval, p, flag or reading sentence changed): "
    "D13's over-inclusion counts are printed with what they count (parts split on commas, semicolons and \" and \", which "
    "include ordinary sentences) and with Leakage 6's count beside them (reading_notes); V0's line and evidence row print "
    "its counts of questions where only full succeeds, only rag succeeds or both agree, its Newcombe interval and S0's stored sentences; the README row table names each row's metric and "
    "population; does_not_show restores the brief's pointer on citation format with the counts and the bar's power "
    "statement with V0's discordant count; the R-row sentence for qwen3.5:122b names RAG over the fixture alone (XR's "
    "reference is rag; it ran no rag-L cell), where it had read \"the same 128k haystack\"; the cost sentence says RAG's "
    "time to first token excludes its search; gemma4:26b's full-cold reads \"not judged by design\" (complete; its "
    "judged answers are not exported by design) where it had read \"incomplete: not computed\"; a missing median prints "
    "\"-\" rather than None; the chart labels its lines in a legend, as the line-end labels overlapped",
    "the judge file's working_tree_dirty is true for segments 2 and 3 and at its top level: the judge job's script "
    "(m53_judge.sbatch, kept with the job logs outside the repository) stops on a dirty clone before it copies the previous "
    "segment's judge file in to resume it, and each job's log lists that file alone as untracked after the run (it was "
    "committed after the last segment); segment 1 started from no file and is clean",
    "the generation order on dgxh (D21): qwen3.5:122b's two tasks ran on the H200 node before the qwen3.5:27b and gemma4:26b "
    "T1 tasks ran on the RTX 8000 lane, and its judge sets were exported after theirs; at most one M53 job ran on dgxh at a "
    "time. The judge's gate segment ran on the H200 node and its two verdict segments on H100s, all in the declared vram80g lane",
    "origin/main was merged a third time after M47's pull request landed (9875b17); none of the M47 names M53 imports changed "
    "after e163d3c (M47's later code changes are its own reporting functions)",
]


def f2_disclosures(root: Path) -> dict[str, Any]:
    """The F2 values the deviations above disclose, computed from the committed pilot file and its sidecars: per L, F2's
    r_Q,L, the pilot file's own per-length median, the exact median and the budget it would give against F2's; gemma's
    projection with and without the cells it never runs; the n_ubatch values in each model's kept log lines."""
    pilot = json.loads((root / lc.PILOT_FILE).read_text())
    f2 = pilot["f2"]
    exact = lc.pilot_ratios_exact(root)
    q = next(e for e in pilot["models"].values() if e["model"] == lc.MODELS["Q"])
    r = {L: {"r_f2": f2["r_Q_L"][L], "chars_per_token_median_in_the_pilot_file": q["by_length"][L]["chars_per_token_median"],
             "r_exact": lc._r(exact[L]["chars_per_token_median"], 6), "B_L_f2": f2["budgets"][L]["budget"],
             "B_L_at_the_exact_r": lc.budget(L, exact[L]["chars_per_token_median"])} for L in lc.LENGTHS}
    out: dict[str, Any] = {"r_rounding": r, "gemma_projection": {}, "n_ubatch_values": {}}
    for k, e in f2["lanes"].items():
        if e["model"] == lc.MODELS["G"]:
            planned = lc.planned_cells("G")
            out["gemma_projection"][k] = {"f2_total_hours": e["projected_total_hours"],
                                          "cells_gemma_never_runs": [c for c in e["projection_hours"] if c not in planned],
                                          "planned_cells_total_hours": lc._r(sum(e["projection_hours"][c] for c in planned), 3)}
    inputs = json.loads(al.read_gz(root / lc.PILOT_INPUTS))
    for lane, v in inputs["lanes"].items():
        for seg in v["segments"].values():
            lines = inputs["log_lines"].get(f"ollama-{seg.get('jobtag') or seg.get('job')}.log", [])
            vals = sorted({int(x) for line in lines for x in lc.N_UBATCH_RE.findall(line)})
            out["n_ubatch_values"][f"{seg['model']}|{lane}"] = vals
    return out


DOES_NOT_SHOW = [  # the fixed limits; does_not_show() adds the ones whose numbers come from the files
    "long context as such on aggregation: a full-context gain there measures RAG's k = 8 in the one jury configuration",
    "per-question needle placement: the whole block moves; a gold file's depth is reported, not controlled",
    "position at 8k, where the block is most of the prompt",
    "reasoning modes, other prompts, other runtimes: reasoning off, one prompt (with its example tag), Q4_K_M, f16 KV, Ollama 0.40.16, one request at a time",
    "gemma4:26b's costs and determinism include Ollama's default speculative decoding from a draft model (its settings and the "
    "draft acceptance counts per job are in the header)",
    "sampling variance: one greedy decode per question and cell",
    "what a V1 decline contains: any sensitivity to prompt perturbation at the ceiling, not only distraction",
    "production cost: server token counts and seconds on one GPU type per model; no dollars, no served latency under load",
    "memory for a given prompt: the runs allocate KV for the full server context in every cell",
    "judge correctness beyond its gates, and grounding (a correct answer citing a non-gold source counts)",
    "over-inclusion: both label rules credit it; it is counted, not removed. T" + OVER_INCLUSION_DEFINITION[1:]
    + "; Leakage 6's count of replies naming more distinct values of the gold's type than the gold, defined after the results "
    "were seen, is printed beside them",
    "citation-format robustness: gemma's combined-bracket tags count as uncited under the app's contract",
    "staleness under long context in general: full context shows archived files without dates",
    "the strength of the intervals: percentile bootstrap intervals are anti-conservative with few discordant questions",
    f"multiplicity: {lc.N_DECLARED} comparisons are declared; only V0 and V1 are the bar, two separate claims",
]


def does_not_show(root: Path, body: dict) -> list[str]:
    """DOES_NOT_SHOW plus the limits whose numbers are read from the committed files: the fixture's prompt size (the
    design file), the short golds that can occur in distractors, per layout (the layouts file), and how much of the
    answers depends on cache state (the warm-against-cold flips on full and the padded cells' re-issues, this file)."""
    f1 = json.loads((root / lc.DESIGN_FILE).read_text())["findings"]["1_corpus"]
    out = [f"retrieval at real scale: the corpus is {f1['files']} files and one short prompt (about {f1['full_prompt_tokens_estimate']:,} "
           "prompt tokens with the longest question, from the design file), so RAG's advantage on a corpus beyond any context window "
           "is not measured; the padding is off-topic, not a bigger corpus of the same kind"]
    lay = json.loads((root / lc.LAYOUTS_FILE).read_text())
    per = [f"{c}: " + (", ".join(f"'{v}' {n}" for v, n in v_["short_gold_documents"].items() if n) or "none")
           for c, v_ in lay.get("cells", {}).items() if v_["position"] == "start" or v_["source"] != "scifact"]
    out.append("hard distractors: abstracts and forum posts on other topics, labelled by their paths; near-duplicate on-topic distractors "
               "usually hurt more. Short golds the filter cannot remove (single digits, two-digit numbers, short words) can occur in "
               "distractors; documents holding each, per layout (the start layout's documents are the mid and end layouts' too): "
               + "; ".join(per))
    for m, f in body["warm_cold_flips"].items():
        if f.get("status") != "computed":
            out.append(f"cache state ({m}): not computed (full or full-cold is incomplete)")
            continue
        b, lf = f["bytes_differ"], f["label_flips"]
        out.append(f"cache state ({m}): {b['k']} of {b['n']} full replies differ in bytes between warm and cold, so that fraction "
                   "of answers depends on cache state; label flips " + (f"{lf['k']} of {lf['n']} ({f['label_population']})" if isinstance(lf, dict)
                                                                       else lf))
    for m in MODEL_ORDER:
        det = [e["descriptive"] for k, e in body["cells"].items() if k.endswith("@" + m) and k.split("@")[0] in lc.PADDED_CELLS]
        if det:
            out.append(f"cache state in the padded cells ({m}): {sum(d['determinism_identical'] for d in det)} of "
                       f"{sum(d['determinism_n'] for d in det)} cold re-issues are byte-identical to the scored reply")
    fixed = list(DOES_NOT_SHOW)
    cite = citation_sizes(body)
    if cite:
        i = next(k for k, s in enumerate(fixed) if s.startswith("citation-format robustness"))
        fixed[i] += ". The C rows (simple_factual only), the content-only success over 136 and the lenient column show the size of this: " + cite
    v0 = next((x for x in body.get("verdicts") or [] if x["id"] == "V0" and x.get("status") == "computed"), None)
    if v0:
        i = next(k for k, s in enumerate(fixed) if s.startswith("the strength of the intervals"))
        c = v0["counts"]
        fixed[i] += (f"; a margin reading is weaker than its 95% suggests when few questions are discordant (the bar's power statement), "
                     f"and V0 rests on {c['positive'] + c['negative']} discordant questions of {v0['n']}")
    return out + fixed


def citation_sizes(body: dict) -> str:
    """Per model, from this file: full's and rag's uncited replies, lenient-cited replies and content-only successes."""
    parts = []
    for m in MODEL_ORDER:
        cs = [body.get("cells", {}).get(f"{c}@{m}") for c in ("full", "rag")]
        gs = [body.get("guards", {}).get(f"{c}@{m}") for c in ("full", "rag")]
        if not all(cs) or not all(gs):
            continue
        n = [e["descriptive"]["n"] for e in cs]
        parts.append(f"{m} full uncited {cs[0]['sources'].get('uncited_answer', 0)} of {n[0]} (rag {cs[1]['sources'].get('uncited_answer', 0)} "
                     f"of {n[1]}), lenient-cited {gs[0].get('lenient_cited', 0)} (rag {gs[1].get('lenient_cited', 0)}), content-only "
                     f"{gs[0].get('content_only_correct', 0)} of {gs[0].get('content_only_n', 0)} (rag {gs[1].get('content_only_correct', 0)} "
                     f"of {gs[1].get('content_only_n', 0)})")
    return "; ".join(parts)


def _dash(x: Any) -> str:
    return "-" if x is None else str(x)


def _delta_cell(d: Any) -> str:
    if not isinstance(d, dict):
        return d or "-"
    return (f"{_fmt(d['delta'])} [{_fmt(d['lo'])}, {_fmt(d['hi'])}] {d['word']}, p {d['sign_flip_p']:.4g}, "
            f"established {'yes' if d['established'] else 'no'}")


def _metric(x: dict) -> tuple[str, str]:
    metric = "content-only success" if x["metric"] == "content_only" else "success"
    return metric, ("80 simple_factual" if x["population"] == 80 else str(x["population"]))


def readme_block(body: dict) -> list[str]:
    """The README block's lines: per model the paragraph ("do we still need RAG?"), the cells with success, the per-cell
    deltas against full and rag (descriptive), tokens, time to first token, search seconds, memory and the counts beyond
    the gold, the position rows with no headline; the primaries with their reading sentences and the notes beside them,
    every other computed comparison with its label, metric and population; what the result does not show. No word or
    sentence is made here that the verdicts do not store."""
    lines = []
    v = {x["id"]: x for x in body["verdicts"]}
    notes = body.get("reading_notes") or {}
    dv = body.get("distinct_values") or {}
    over = body.get("over_inclusion") or {}
    for model in MODEL_ORDER:
        cells = {k: e for k, e in body["cells"].items() if k.endswith("@" + model)}
        if not cells:
            continue
        lines += [f"**{model}, reasoning off.** " + paragraph(model, v, body["cells"], notes), "",
                  "| cell | nominal | prompt tokens (median) | success [95% interval] | Δ vs `full` (descriptive) | Δ vs `rag` (descriptive) "
                  "| cold / warm time to first token, s (n) | search s per question | GPU MiB: probe at the cell's context / in-run peak "
                  "| replies naming more values than the gold: all / labelled correct | over-inclusion count (D13) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for cell in lc.CELLS:
            key = f"{cell}@{model}"
            e = cells.get(key)
            if not e:
                continue
            sv = e["success"]
            succ = f"{sv['mean']:.3f} [{sv['lo']:.3f}, {sv['hi']:.3f}]" if isinstance(sv, dict) else sv
            if isinstance(e.get("simple_factual_success"), dict):
                sf = e["simple_factual_success"]
                succ += f"; simple_factual {sf['mean']:.3f} [{sf['lo']:.3f}, {sf['hi']:.3f}] (n {sf['n']})"
            c, rs, d = e["cost"], e.get("resources") or {}, dv.get(key) or {}
            nominal = cell.split("-")[1] if cell.startswith(("pad-", "rag-")) else "-"
            probe = rs.get("memory_probe")
            mem = (f"{probe['nvidia_used_mib']} at {probe['num_ctx']:,}" if isinstance(probe, dict) else _dash(probe)) + f" / {_dash(rs.get('smi_peak_mib_in_run'))}"
            search = (rs.get("search_s_per_question") or {}).get("median")
            lines.append(f"| `{cell}` | {nominal} | {_dash(c['prompt_tokens_median'])} | {succ} | {_delta_cell(e.get('vs_full'))} | "
                         f"{_delta_cell(e.get('vs_rag'))} | {_dash(c['cold_ttft_s']['median'])} ({c['cold_ttft_s']['n']}) / "
                         f"{_dash(c['warm_ttft_s']['median'])} ({c['warm_ttft_s']['n']}) | {_dash(search)} | {mem} | "
                         f"{d.get('values_more_than_gold', '-')} of {d.get('n', '-')} / {d.get('labelled_correct_values_more_than_gold', '-')} of "
                         f"{d.get('labelled_correct', '-')} | {over.get(key, 0)} |")
        lines.append("")
        pos = [x for x in body["verdicts"] if x["kind"] == "P" and x["model"] == model and x.get("status") == "computed"]
        if pos:
            lines += ["Position rows (exploratory, uncorrected; no headline is drawn from them):", "",
                      "| id | comparison | Δ [95% interval] | word | sign-flip p |", "|---|---|---|---|---|"]
            lines += [f"| {x['id']} | `{x['config']}` − `{x['reference']}` | {_fmt(x['delta'])} [{_fmt(x['lo'])}, {_fmt(x['hi'])}] | {x['word']} | "
                      f"{x['sign_flip_p']:.4g} |" for x in pos]
            lines.append("")
    lines += ["The cell tables: the Δ columns are each cell's per-question success minus `full`'s or `rag`'s, with the declared rows' "
              "interval, word and established rule; they are descriptive, not among the declared comparisons, and not corrected for "
              "multiplicity. Search seconds are charged per question at a preflight's median (M47's search cache for `rag`, the "
              "retrieval preflight for `rag-L`), not measured in the run. The probe is the pilot's GPU memory with the model loaded at "
              "the smallest probed context holding the cell's largest prompt and the answer cap; the runs themselves allocate the full "
              "server context in every cell (the in-run peak). D" + (body.get("distinct_values_definition") or "d")[1:] + ". T"
              + OVER_INCLUSION_DEFINITION[1:] + ". A cell reading \"not judged by design\" is "
              "complete, but its answers outside simple_factual were not exported to the judge.", ""]
    lines += [f"![answer success against prompt tokens, one panel per model](doc/figures/{LONG_CONTEXT_FIGURE})", ""]  # make figures
    for pid in lc.PRIMARY_IDS:
        x = v[pid]
        lines.append(f"**{pid}** (`{x['config']}` − `{x['reference']}`, the bar declared before any run): "
                     + ("; ".join(x["reading_sentences"] + notes.get(pid, [])) if x.get("status") == "computed" else x.get("status", "not run")))
        lines.append("")
    other = [x for x in body["verdicts"] if x["id"] not in lc.PRIMARY_IDS]  # every declared row, run or not
    lines.append(f"Every other row is {lc.EXPLORATORY.format(n=lc.N_DECLARED)} (or a sensitivity, likewise); a row that did not run "
                 "reads \"not run\" with its reason, and an unfinished one \"incomplete: not computed\":")
    lines.append("")
    lines.append("| id | model | comparison | metric | population | Δ [95% interval] | word or status | sign-flip p | established |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for x in other:
        metric, population = _metric(x)
        if x.get("status") == "computed":
            lines.append(f"| {x['id']} | {x['model']} | `{x['config']}` − `{x['reference']}` | {metric} | {population} | "
                         f"{_fmt(x['delta'])} [{_fmt(x['lo'])}, {_fmt(x['hi'])}] | {x['word']} | {x['sign_flip_p']:.4g} | "
                         f"{'yes' if x['established'] else 'no'} |")
        else:
            lines.append(f"| {x['id']} | {x['model']} | `{x['config']}` − `{x['reference']}` | {metric} | {population} | - | {x.get('status')} | - | - |")
    lines.append("")
    lines.append("What this does not show: " + "; ".join(body["does_not_show"]) + ".")
    return lines


def judge_file_problems(path: Path, root: Path) -> list[str]:
    """judge_stored --check on one judge file (its gate and summaries recomputed from its stored verdicts)."""
    from app.eval.judge_stored import check as judge_stored_check

    try:
        return judge_stored_check(path, root)
    except Exception as e:  # noqa: BLE001 - a file judge_stored cannot read is itself a problem
        return [f"judge_stored --check could not read it: {type(e).__name__}: {e}"[:300]]


def _git_out(root: Path, *args: str) -> str:
    import subprocess

    r = subprocess.run(["git", "-c", "pack.threads=1", *args], cwd=root, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def decisions_order_problems(root: Path) -> list[str]:
    """Each committed re-run or re-size decision against the first commit holding any export or label of its model: the
    commit that first holds the decision (in the decisions file's history) must be an ancestor of the first commit that
    holds any of that model's exported answer sets or the results file (labels). A decision found in no commit is a
    problem too. Decisions of kind "not_run" are exempt: the brief has them follow labels (a trigger after labels existed,
    a date rule, the GPU deadline), and they never re-run a cell."""
    out: list[str] = []
    ds = decisions(root)
    if not ds:
        return out
    first: dict[str, str] = {}
    for c in _git_out(root, "log", "--reverse", "--format=%H", "--", lc.DECISIONS_FILE).split():
        try:
            then = json.loads(_git_out(root, "show", f"{c}:{lc.DECISIONS_FILE}") or "{}").get("decisions", [])
        except json.JSONDecodeError:
            continue
        for d in then:
            first.setdefault(json.dumps(d, sort_keys=True), c)
    labels_at = _git_out(root, "log", "--reverse", "--format=%H", "--", lc.RESULTS_FILE).split()
    for d in ds:
        c = first.get(json.dumps(d, sort_keys=True))
        what = d.get("trigger") or d.get("kind")
        if d.get("kind") == "not_run":
            continue  # a row that does not run (a date rule, the GPU deadline, a trigger after labels existed) may come after labels
        if not c:
            out.append(f"decision {what}: in no commit")
            continue
        model = d.get("model") or str(d.get("trigger", "")).split("|")[0]
        exports = _git_out(root, "log", "--reverse", "--format=%H", "--", f"{lc.ANSWERS_DIR}/{al.slug(model)}_*").split() if model else []
        later = [x for x in (exports[:1] + labels_at[:1]) if x]
        for x in later:
            if not _is_ancestor(root, c, x):
                out.append(f"decision {what}: committed after the first export or label of {model} ({x[:12]})")
    return out


def _is_ancestor(root: Path, a: str, b: str) -> bool:
    import subprocess

    return subprocess.run(["git", "-c", "pack.threads=1", "merge-base", "--is-ancestor", a, b], cwd=root, capture_output=True).returncode == 0


def check(root: Path, verify_data_dir: Path | None = None) -> list[str]:
    """Recompute the results file from the committed sidecars and judge files; every difference is listed. Also the
    freeze, the pre-registration's computed parts, the layouts' structure, every judge file (judge_stored --check), the
    decisions' commit order, and, with the pinned BEIR zips (--verify-prompts), the verify file."""
    from app.eval.long_context_prereg import prereg_problems

    probs = lc.freeze_problems(root, "F2", clean=False)
    probs += prereg_problems(root)
    design = json.loads((root / lc.DESIGN_FILE).read_text())["findings"]["7_distractor_pool"]
    layouts = json.loads((root / lc.LAYOUTS_FILE).read_text())
    if layouts.get("cells"):
        gold = lc.fixture_gold(root)
        probs += lc.layouts_problems(layouts, {s: design[s]["sorted_docids"] for s in ("scifact", "fiqa")}, lc.m47_fixture_chunks(root),
                                     lc.longest_question(gold).question)
    for jf in judge_files(root):
        probs += [f"{jf.name}: {x}" for x in judge_file_problems(jf, root)]
    probs += decisions_order_problems(root)
    if verify_data_dir is not None:
        probs += verify_problems(root, verify_data_dir)
    if not (root / lc.RESULTS_FILE).exists():
        return probs + [f"{lc.RESULTS_FILE} does not exist yet (nothing assembled)"]
    blob = json.loads((root / lc.RESULTS_FILE).read_text())
    body = assemble(root)
    for k in ("labels_sha256", "judge", "cells", "verdicts", "n_declared", "warm_cold_flips", "over_inclusion", "twin_identity", "bar_population",
              "bar_label_rule", "guards", "success_by_gold_depth", "does_not_show", "not_blind", "distinct_values",
              "distinct_values_definition", "reading_notes"):
        if json.loads(json.dumps(body[k], default=str)) != blob.get(k):
            probs.append(f"{k} differs from a recomputation")
    if blob.get("bar") != bar_text(root) or lc.sha256_text(blob.get("bar") or "") != lc.BAR_SHA256:
        probs.append("bar differs from the prereg's bar section or from BAR_SHA256")
    if json.loads(json.dumps(header(root), default=str)) != blob.get("header"):
        probs.append("header differs from a recomputation")
    if readme_block(body) != blob["readme_block"]:
        probs.append("readme_block differs")
    return probs


# ---- --verify-prompts (the pinned BEIR zips; CPU) ------------------------------------------------------------------
VERIFY_FILE = "bench/results/long_context_verify.json"


def verify_body(root: Path, data_dir: Path) -> dict[str, Any]:
    """What the layouts file and the rows rest on, rebuilt from the pinned BEIR zips (leakage risk 2; the layouts'
    `does_not_show`): every distractor of every layout (fixture SciFact, seedB, FiQA; and the dev pilot's) is re-read
    and its sha256 compared, and the declared lexical filter is applied to it (the dev pilot's with dev corpus 201's own
    paths and golds); each cell's k is maximal (its order's next document overflows the budget); the layouts recompute
    at the effective budgets, and at the budgets the exact r_Q,L would give; and, once rows exist, every stored prompt is
    rebuilt and its sha256 and shown units compared."""
    import hashlib

    from app.eval.agent_loops_run import corpus_gold, sha256_text

    layouts = json.loads((root / lc.LAYOUTS_FILE).read_text())
    budgets = lc.effective_budgets(root)
    fx = lc.fixture_orders(root, data_dir, budgets["128k"])
    block, gold, q = fx["block"], fx["gold"], fx["question"]
    filt = lc.LexicalFilter(sorted({c.path for c in block}), gold)
    by_path = {c.path: c for order in fx["orders"].values() for c in order}
    cells: dict[str, Any] = {}
    for cell, v in layouts["cells"].items():
        docs = [m for m in v["units"] if "docid" in m]
        text = {m["path"]: (by_path[m["path"]].metadata or {}).get("raw", by_path[m["path"]].text) for m in docs if m["path"] in by_path}
        order = fx["orders"][v["source"]]
        nxt = order[v["k"]] if v["k"] < len(order) else None
        cells[cell] = {"distractors": len(docs), "missing_from_the_zips": sum(1 for m in docs if m["path"] not in text),
                       "sha256_mismatches": sum(1 for m in docs if m["path"] in text and hashlib.sha256(text[m["path"]].encode("utf-8")).hexdigest() != m["sha256"]),
                       "filter_hits": sorted(m["docid"] for m in docs if m["path"] in text and filt.rules(text[m["path"]])),
                       "k_maximal": nxt is None or len(lc.prompt_for(q, list(block) + order[: v["k"] + 1])) > budgets[v["L"]]}
    canon = lambda x: json.loads(json.dumps(x))  # noqa: E731
    exact = lc.pilot_ratios_exact(root)
    b_exact = {L: lc.budget(L, exact[L]["chars_per_token_median"]) for L in lc.LENGTHS}
    out: dict[str, Any] = {"cells": cells, "effective_budgets": budgets,
                           "layouts_recompute_equal": canon(lc.layouts_blob(root, data_dir, budgets)["cells"]) == layouts["cells"],
                           "budgets_at_the_exact_r": b_exact,
                           "layouts_equal_at_the_exact_r": canon(lc.layouts_blob(root, data_dir, b_exact)["cells"]) == layouts["cells"]}
    # the dev pilot's distractors (its chunk table in the pilot sidecar), filtered with dev corpus 201's own paths and golds
    inputs = json.loads(al.read_gz(root / lc.PILOT_INPUTS))
    dev_gold = corpus_gold(lc.DEV_CORPUS, root)
    sci = {str(r["_id"]): r for r in lc.beir_rows(data_dir, "scifact")}
    for lane, v in inputs["lanes"].items():
        table = v["chunks"]["chunks"]
        dfilt = lc.LexicalFilter(sorted({r["path"] for r in table if not r["path"].startswith("library/")}), dev_gold)
        dist = [r for r in table if r["path"].startswith("library/")]
        hits, bad, missing = [], 0, 0
        for r in dist:
            docid = r["path"][len("library/scifact-"):-len(".md")]
            if docid not in sci:
                missing += 1
                continue
            raw = lc.render("scifact", sci[docid])
            chunk = lc.one_chunk(r["path"], raw)
            if chunk is None or sha256_text(chunk.text) != r["sha256"]:
                bad += 1
            if dfilt.rules(raw):
                hits.append(docid)
        out[f"dev_{lc.DEV_CORPUS}_{lane}"] = {"distractors": len(dist), "missing_from_the_zips": missing, "sha256_mismatches": bad,
                                                 "filter_hits": sorted(hits)}
    out["prompts"] = verify_rows(root, data_dir, layouts) if (root / lc.CALLS_FILE).exists() else "no fixture rows yet"
    ok = (all(not c["missing_from_the_zips"] and not c["sha256_mismatches"] and not c["filter_hits"] and c["k_maximal"] for c in cells.values())
          and out["layouts_recompute_equal"]
          and all(not d["missing_from_the_zips"] and not d["sha256_mismatches"] and not d["filter_hits"] for k, d in out.items() if k.startswith("dev_"))
          and (not isinstance(out["prompts"], dict) or out["prompts"]["differ"] == []))
    out["ok"] = ok
    return out


def verify_rows(root: Path, data_dir: Path, layouts: dict) -> dict[str, Any]:
    """Every stored answer row's prompt rebuilt (its cell's units: rag from M47's search cache, full and full-cold the
    fixture block, padded cells from the layouts and the zips, rag-L from the preflight's cache) and its sha256 and shown
    units compared with the row's."""
    from app.eval import long_context_run as lr
    from app.eval.agent_loops_run import sha256_text

    fx = lr.fixture_units(root, data_dir, layouts)
    gold, block = fx["gold"], fx["block"]
    by_id = {q.id: q for q in gold}
    table = read_table(root)
    index = {r["id"]: i for i, r in enumerate(table)}
    rag = lc.rag_units(root, gold, block=block)
    rag_l: dict[str, dict] = {}
    n, differ = 0, []
    for r in read_calls(root):
        if r.get("kind") != "answer":
            continue
        cell = r["cell"]
        if cell == "rag":
            units = rag[r["id"]]
        elif cell in ("full", "full-cold"):
            units = block
        elif cell.startswith("rag-"):
            L = cell.split("-")[1]
            if L not in rag_l:
                dist = [c for c in fx["cells"][f"pad-{L}-start"] if c.chunk_id not in {b.chunk_id for b in block}]
                rag_l[L] = lr.rag_l_units(root, root / lc.SEARCH_CACHE, L, gold, block, dist)
            units = rag_l[L][r["id"]]
        else:
            units = fx["cells"][cell]
        n += 1
        prompt = lc.prompt_for(by_id[r["id"]].question, units)
        if sha256_text(prompt) != r.get("prompt_sha256") or [index.get(c.chunk_id) for c in units] != r["answer"]["shown"]:
            differ.append(f"{r['model']}|{cell}|{r['id']}|{r.get('slot', 0)}|{'reissue' if r.get('reissue') else 'scored'}")
    return {"rows": n, "differ": differ[:20], "n_differ": len(differ)}


def write_verify(root: Path, data_dir: Path) -> dict[str, Any]:
    started = git_state(root)
    body = verify_body(root, data_dir)
    blob = {"git_sha": git_sha(root), **run_provenance(root=root, started=started), "timestamp": datetime.now(timezone.utc).isoformat(),
            "command": command_line(),
            "what": ("M53 --verify-prompts: the layouts' distractors re-read from the pinned BEIR zips, their sha256 compared, the declared "
                     "lexical filter applied (fixture and dev layouts), k_L's maximality, the layouts recomputed, and every stored prompt rebuilt"),
            "does_not_show": ["the distractor text itself (SciFact and FiQA carry their own terms); only hashes and counts",
                              "whether a distractor answers a question in words the filter does not cover (short golds: the layouts file's counts)"],
            **body}
    blob = scrub(blob, root=root)
    (root / VERIFY_FILE).write_text(json.dumps(blob, indent=1) + "\n")
    return blob


def verify_problems(root: Path, data_dir: Path) -> list[str]:
    path = root / VERIFY_FILE
    if not path.exists():
        return [f"{VERIFY_FILE} does not exist"]
    blob = json.loads(path.read_text())
    body = json.loads(json.dumps(scrub(verify_body(root, data_dir), root=root)))
    out = [f"verify: {k} differs from a recomputation" for k in body if body[k] != blob.get(k)]
    if not body["ok"]:
        out.append("verify: not ok")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--work", type=Path, default=None)
    ap.add_argument("--server-logs", type=Path, default=None, help="the kept server logs (pack)")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--answer-files", action="store_true", help="print the judge's --answers list")
    ap.add_argument("--assemble", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--verify-prompts", action="store_true", help="with --beir-data-dir (the pinned zips): write the verify file, or with --check compare it")
    ap.add_argument("--beir-data-dir", type=Path, default=None)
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
    if args.verify_prompts and not args.beir_data_dir:
        raise SystemExit("--verify-prompts needs --beir-data-dir (the pinned BEIR zips)")
    if args.verify_prompts and not args.check:
        blob = write_verify(root, args.beir_data_dir)
        print(json.dumps({"ok": blob["ok"], "layouts_recompute_equal": blob["layouts_recompute_equal"],
                          "layouts_equal_at_the_exact_r": blob["layouts_equal_at_the_exact_r"],
                          "filter_hits": sum(len(c["filter_hits"]) for c in blob["cells"].values()), "prompts": blob["prompts"]}))
        return 0 if blob["ok"] else 1
    if args.check:
        probs = check(root, args.beir_data_dir if args.verify_prompts else None)
        print("check:", "OK" if not probs else "; ".join(probs))
        return 1 if probs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
