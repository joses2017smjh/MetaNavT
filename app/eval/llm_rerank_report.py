"""M52's readers for the docs: the README block `bench-llm-rerank`, the evidence rows and the PLAN verdicts, all from the
committed results files, bench/llm_rerank/ (reproduction.json, declaration.json, ce_timing.json) and the read-time rules of
app/eval/llm_rerank_bar.py. Nothing here computes an interval or stores an outcome.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.eval import llm_query_bar as qb
from app.eval import llm_rerank_bar as bar
from app.eval import llm_rerank_spec as spec
from app.eval.llm_rerank import CE_TIMING, DECLARATION

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"fixture": "fixture v1, held-out half", "scifact": "BEIR SciFact test", "fiqa": "BEIR FiQA test"}
SHORT = {"fixture": "fixture held-out", "scifact": "SciFact", "fiqa": "FiQA"}
EVERY = {"fixture": "fixture v1, all questions", "scifact": "SciFact", "fiqa": "FiQA"}  # cost and fallbacks: every query generated
# each results file is scored once, so the pre-flight refuses the bare target over a committed file: the command a reader
# runs re-derives the file beside it, under the ignored bench/external/ (compare it with the committed one)
COMMANDS = {(f, d): f"make bench-llm-rerank FAMILY={f} DATASET={d} LLM_RERANK_OUT=bench/external/llm_rerank/{Path(spec.RESULTS[f][d]).name}"
            for f in spec.FAMILIES for d in spec.DATASETS}
REF_SHORT = {spec.X2: "X2", spec.X1: "X1", spec.P0: "P0"}


def _load(root: Path, rel: str) -> Any:
    p = root / rel
    return json.loads(p.read_text()) if p.exists() else None


def _mean(row_ci: dict | None) -> str:
    if not row_ci:
        return "—"
    c = row_ci["ndcg@10"]
    return f"{c['mean']:.4f} [{c['lo']:.4f}, {c['hi']:.4f}]"


def _cell(blobs, repro, qidx, family: str, dataset: str, row: str, other: str) -> str:
    c = bar.stored_cell(blobs, repro, family, dataset, spec.BAR_SCOPE[dataset], row, other)
    if c["word"] == "withheld":
        return "withheld"
    if c["word"] is None:
        return "—"
    q = qidx.get((dataset, spec.BAR_SCOPE[dataset], row, other))
    return f"{qb.fmt_block(c['block'])} {c['word']}" + (f" (q {q:.3f})" if q is not None else "")


PROBE_RULES_NOT_APPLIED = "probe rules not applied"  # the brief's label for G120 and the stretch when D1 was cut past probe B's deadline


def probe_label(decl: dict | None, model_name: str | None) -> str | None:
    """'probe rules not applied' on the gpt-oss:120b and qwen3.5:122b rows when declaration.json says probe B was past its
    deadline at D1 (those rows then ran with D0's values)."""
    late = (decl or {}).get("probe_b") == "past its deadline"
    return PROBE_RULES_NOT_APPLIED if late and model_name in (spec.MODELS[spec.SECOND]["name"], spec.MODELS[spec.STRETCH]["name"]) else None


def is_p27(name: str) -> bool:
    """P27 or its path variant: qwen3.5:27b pointwise, whose prompt and model M46 already scored on these test queries."""
    meta = spec.LLM_ROW.get(name) or {}
    return meta.get("model") == spec.MAIN and meta.get("method") == "pointwise"


def row_labels(name: str, decl: dict | None) -> str:
    """The labels a row's name carries on every line that names it: 'probe rules not applied' (G120 and the stretch, D1
    cut past probe B's deadline) and P27's."""
    meta = spec.LLM_ROW.get(name) or {}
    model = spec.MODELS[meta["model"]]["name"] if meta.get("model") in spec.MODELS else None
    return "; ".join(x for x in (probe_label(decl, model), is_p27(name) and spec.P27_LABEL) if x)


def _times(v: float | None) -> str:
    return "—" if v is None else f"{v}x"


def cost_text(c: dict | None) -> str | None:
    """One row's cost block in words: calls and tokens per query (mean), seconds and GPU-seconds per query (p50) on the
    named GPU, and the LLM's p50 over X1's and X2's p50 on the same GPU type (ce_timing.json); None when there is none."""
    if not c or not c.get("llm_s_per_query"):
        return None
    ratios = "; ".join(f"the LLM's p50 is {_times(r.get('llm_over_x1'))} X1's and {_times(r.get('llm_over_x2'))} X2's on {g}"
                       for g, r in (c.get("vs_rerankers") or {}).items())
    return (f"on {', '.join(c.get('gpu') or ['?'])}: {c['calls_per_query']['mean']:.2f} calls, {c['prompt_tokens_per_query']['mean']:.0f} prompt and "
            f"{c['generated_tokens_per_query']['mean']:.0f} generated tokens per query (mean); {c['llm_s_per_query']['p50']:.2f} s and "
            f"{c['gpu_s_per_query']['p50']:.2f} GPU-s per query (p50)" + (f", {ratios}" if ratios else ", no fine-tuned reranker timed on that GPU"))


def _row_note(row: dict, family: str, decl: dict | None = None) -> str:
    llm = row.get("llm") or {}
    bits = [x for x in (llm.get("label"), row.get("label"), row.get("pairing_only") and "for pairing only", probe_label(decl, llm.get("model"))) if x]
    if llm.get("fallback_label"):
        bits.append(llm["fallback_label"])
    if llm.get("reading") == "strict" and llm.get("identity_permutations") is not None:
        bits.append(f"identity permutations {llm['identity_permutations']}")
    if llm.get("pointwise_mode"):
        bits.append(f"pointwise mode {llm['pointwise_mode']}; units {llm.get('unit_statuses')}")
    if llm.get("m46_agreement"):
        a = llm["m46_agreement"]
        bits.append(f"first word agrees with M46 on {a['first_word_agrees']} of {a['prompts_also_in_m46']} identical prompts")
    if llm.get("effort"):
        bits.append(f"reasoning effort {llm['effort']}")
    return "; ".join(str(b) for b in bits)


def table(root: Path | None = None) -> str:
    root = Path(root) if root is not None else ROOT
    blobs = bar.load_blobs(root)
    repro = bar.load_reproduction(root)
    decl = _load(root, DECLARATION)
    if not blobs:
        return ("_No M52 results file yet: `make llm-rerank-parents`, `make llm-rerank-reproduce`, then the probes and D1, the worklists "
                "(`make llm-rerank-worklist`), the generation (`make llm-rerank-generate`) and the merge (`make llm-rerank-merge`); "
                "`make bench-llm-rerank FAMILY=main|g120|extra DATASET=fixture|scifact|fiqa` scores the merged caches with no LLM "
                "and no reranker. The bar is declared in `app/eval/llm_rerank_spec.py`._")
    qidx = bar.qvalue_index(blobs, repro)
    fam = bar.family_cells(blobs, repro)
    d0 = ((decl or {}).get("D0") or "?")[:10]
    d1 = ((decl or {}).get("D1") or "?")[:10]
    lines = [
        "Prompted, zero-shot open LLMs as rerankers (M52), against fine-tuned rerankers at the same depth. Every reranker here reorders "
        f"exactly the 20 units of `{spec.P0}`'s fused top 20 (P0), the tail in fused order: X1 is `{spec.X1}` (bge-reranker-v2-m3, an "
        f"encoder cross-encoder, the served reranker) and X2 is `{spec.X2}` (mxbai-rerank-large-v2, a 1.54B Qwen2 decoder fine-tuned for "
        "pointwise reranking). On the fixture every bar row reads the chunk text only, as X1 and X2 do; on BEIR, title + text "
        "(the LLMs cut at 2,000 characters, the fine-tuned rerankers at 512 tokens). Every LLM output was generated once, cached in "
        "`bench/llm_rerank/` and read back; scoring calls no LLM and no reranker. **The bar was declared before any LLM call** "
        f"(`app/eval/llm_rerank_spec.py`, D0 `{d0}`, D1 `{d1}`). Each cell is the paired nDCG@10 delta [95% CI] with the word stored "
        "in its results file (from the raw bounds) and its Benjamini-Hochberg q within its declared family (descriptive; the decision "
        f"uses the uncorrected words): {len(fam['bar'])} bar intervals, uncorrected; {len(fam['secondary'])} secondary intervals.",
        "",
    ]
    for d in spec.DATASETS:
        e = ((repro or {}).get("datasets") or {}).get(d)
        if e:
            x2 = e["x2"]
            lines.append(f"- Reproduction, {SHORT[d]}: P0 and X1 {e['p0_x1']['reading']}; X2 {x2['reading']}"
                         + (f" ({x2['label']})" if x2.get("label") else "") + ".")
    lines.append("")
    m41 = bar.m41_means(root)
    for arm in spec.HEADLINE_ARMS:
        h = bar.headline(blobs, repro, arm)
        side = bar.beside(blobs, repro, arm, decl, m41)
        lines.append(f"**{h['sentence']}**")
        lines.append("")
        label = probe_label(decl, spec.MODELS[spec.ARM_SPECS[arm][1]]["name"])
        if label:
            lines.append(f"- {label}: probe B had not finished 48 hours after its submission, so this model ran with D0's values.")
        for d in spec.DATASETS:
            fb = side["fallback"].get(d)
            rep = side["repaired_vs_x2"].get(d)
            c = cost_text(side["cost"].get(d))
            cost = f"; cost ({EVERY[d]}) {c}" if c else ""
            lines.append(f"- {SHORT[d]}: {fb or 'not run'}; {spec.REPAIRED_LABEL} vs X2: {rep or '—'}{cost}"
                         + (f"; {side['x2_label'][d]}" if d in side["x2_label"] else ""))
        for d, means in m41.items():
            lines.append(f"- {SHORT[d]}, {spec.M41_LABEL}: `{spec.QWEN3_RERANK_8B}` {means.get(spec.QWEN3_RERANK_8B)}, "
                         f"`{spec.X2_M41}` {means.get(spec.X2_M41)} (nDCG@10, M41 files)")
        if h["answer"] == "NOT SHOWN AT THIS N" and decl:
            mde = decl.get("minimum_detectable") or {}
            lines.append("- declared minimum detectable nDCG@10 delta (X2 minus X1, M43 sidecars): "
                         + ", ".join(f"{SHORT[d]} {v['mde']:.4f}" for d, v in mde.items()))
        lines.append("")
    lines += ["| arm | outcome vs X2 | outcome vs X1 | outcome vs P0 |", "|---|---|---|---|"]
    for arm in ("L27", "G120", "P27"):
        oc = bar.arm_outcomes(blobs, repro, arm)
        label = row_labels(spec.ARMS[arm], decl)
        lines.append(f"| `{spec.ARMS[arm]}`{f' ({label})' if label else ''} | " + " | ".join(oc[r]["outcome"] for r in spec.REFERENCE_KEYS) + " |")
    lines.append("")
    for d in spec.DATASETS:
        lines += [f"**{NAMES[d]}** (n {next((b['scopes'][spec.BAR_SCOPE[d]]['n'] for f in spec.FAMILIES if (b := (blobs.get(f) or {}).get(d))), '—')})",
                  "", "| row | nDCG@10 [95% CI] | vs X2 | vs X1 | vs P0 | notes |", "|---|---|---|---|---|---|"]
        seen = set()
        for family in spec.FAMILIES:
            blob = (blobs.get(family) or {}).get(d)
            if not blob:
                continue
            cis = {r["config"]: r["ci"] for r in blob["scopes"][spec.BAR_SCOPE[d]]["rows"]}
            for row in blob["rows"]:
                name = row["config"]
                if name in seen:
                    continue
                seen.add(name)
                cells = [_cell(blobs, repro, qidx, family, d, name, ref) if name not in spec.REFS else "—" for ref in (spec.X2, spec.X1, spec.P0)]
                lines.append(f"| `{name}` | {_mean(cis.get(name))} | " + " | ".join(cells) + f" | {_row_note(row, family, decl)} |")
            for name, why in (blob.get("not_run") or {}).items():
                if name not in seen:
                    seen.add(name)
                    lines.append(f"| `{name}` | {why} | — | — | — | {row_labels(name, decl)} |")
        others = []
        for family in spec.FAMILIES:
            blob = (blobs.get(family) or {}).get(d)
            if not blob:
                continue
            for c in blob["scopes"][spec.BAR_SCOPE[d]]["comparisons"]:
                if c["other"] not in spec.REFS or c["row"] == spec.X2:
                    q = qidx.get((d, spec.BAR_SCOPE[d], c["row"], c["other"]))
                    word = "withheld" if bar.interval_withheld(repro, d, c["row"], c["other"]) else c["verdict"]
                    others.append(f"`{c['row']}` minus `{c['other']}` {qb.fmt_block(c)} {word}" + (f" (q {q:.3f})" if q is not None else "")
                                  + (f" ({spec.P27_LABEL})" if is_p27(c["row"]) or is_p27(c["other"]) else ""))
        if others:
            lines += ["", "Secondary, verdict words only: " + "; ".join(others) + "."]
        lines.append("")
    lines += cost_table(blobs, _load(root, CE_TIMING) or [], decl)
    files = [rel for f in spec.FAMILIES for d, rel in spec.RESULTS[f].items() if (root / rel).exists()]
    lines.append("Results: " + " · ".join(f"[{rel}]({rel})" for rel in files) + " (each with its per-query sidecar). "
                 "`make llm-rerank-rescore` recomputes every interval, word, changed count, permutation p, LLM and cost block on a CPU with "
                 "no model and no dataset; `make llm-rerank-bar` prints the outcomes, answers and q-values; `make llm-rerank-check` checks "
                 "the declaration. What the rows do not show: " + " ".join(spec.DOES_NOT_SHOW))
    return "\n".join(lines)


COST_HEAD = ("| row | dataset | GPU | calls | prompt tokens | generated tokens | s per query (p50, p95) | GPU-s per query (p50) | LLM over X1 | "
             "LLM over X2 |")


def _ratios(c: dict, key: str) -> str:
    """The stored ratio per GPU of a cost block (the GPU named when the row ran on more than one type)."""
    gpus = c.get("gpu") or []
    vs = c.get("vs_rerankers") or {}
    return ", ".join(_times((vs.get(g) or {}).get(key)) + (f" ({g})" if len(gpus) > 1 else "") for g in gpus) or "—"


def cost_table(blobs: dict, timing: list[dict], decl: dict | None = None) -> list[str]:
    """Every LLM row with a cost block, per dataset and GPU (calls and tokens per query as means; s and GPU-s per query as
    the sum of the query's sequential calls), and X1 and X2 from ce_timing.json. A ratio is the LLM's p50 over the
    reranker's p50 on the same GPU type, as stored in the row's cost block; cost is never part of the bar."""
    out = ["**Cost per query** (each LLM row's cost block; X1 and X2 from `bench/llm_rerank/ce_timing.json`, one warm-up, then "
           "per list). Seconds are the sum of a query's sequential calls, and GPU-seconds count every GPU a call held. Every "
           "LLM-to-reranker ratio is within one GPU type. Cost is never part of the bar.", "", COST_HEAD, "|" + "---|" * 10]
    seen = set()
    for d in spec.DATASETS:
        for family in spec.FAMILIES:
            for row in ((blobs.get(family) or {}).get(d) or {}).get("rows") or []:
                c = row.get("cost")
                if not c or not c.get("llm_s_per_query") or (row["config"], d) in seen:
                    continue
                seen.add((row["config"], d))
                gpus = c.get("gpu") or []
                s, gs = c["llm_s_per_query"], c["gpu_s_per_query"]
                label = row_labels(row["config"], decl)
                out.append(f"| `{row['config']}`{f' ({label})' if label else ''} | {EVERY[d]} | {', '.join(gpus) or '?'} | {c['calls_per_query']['mean']:.2f} | "
                           f"{c['prompt_tokens_per_query']['mean']:.0f} | {c['generated_tokens_per_query']['mean']:.0f} | {s['p50']:.2f}, {s['p95']:.2f} | "
                           f"{gs['p50']:.2f} | {_ratios(c, 'llm_over_x1')} | {_ratios(c, 'llm_over_x2')} |")
    for e in timing:
        for key, ref in (("x1", "X1"), ("x2", "X2")):
            t = e[key]
            out.append(f"| {ref} | {EVERY.get(e['dataset'], e['dataset'])} ({e['step']}, {e['n_lists']} lists) | {e['gpu']} | — | — | — | "
                       f"{t['p50'] / 1000:.3f}, {t['p95'] / 1000:.3f} | {t['p50'] / 1000:.3f} | — | — |")
    return out + [""]


def claims(root: Path | None = None) -> list[dict]:
    """Evidence rows: one per (bar arm, reference) whose outcome is better, worse or rule 5 or 6, and one per headline
    answer from (b) to (e'). 'split on BEIR', 'mixed', 'not separated', 'open' and 'withheld' give none."""
    root = Path(root) if root is not None else ROOT
    blobs = bar.load_blobs(root)
    if not blobs:
        return []
    repro = bar.load_reproduction(root)
    qidx = bar.qvalue_index(blobs, repro)
    decl = _load(root, DECLARATION)
    out = []
    for arm in ("L27", "G120", "P27"):
        family = bar.arm_family(arm)
        oc = bar.arm_outcomes(blobs, repro, arm)
        side = bar.beside(blobs, repro, arm)
        label = probe_label(decl, spec.MODELS[spec.ARM_SPECS[arm][1]]["name"])
        if label:
            side["x2_label"] = {**side["x2_label"], "probe": label}
        if is_p27(spec.ARMS[arm]):
            side["x2_label"] = {**side["x2_label"], "p27": spec.P27_LABEL}
        cost = "; cost: " + "; ".join(f"{EVERY[d]} {cost_text(side['cost'].get(d)) or 'none recorded'}" for d in spec.DATASETS)
        for ref in spec.REFERENCE_KEYS:
            if oc[ref]["outcome"] not in spec.EVIDENCE_OUTCOMES:
                continue
            other = spec.REFERENCES[ref]
            cells = [f"{SHORT[d]}: {_cell(blobs, repro, qidx, family, d, spec.ARMS[arm], other)}" for d in spec.DATASETS]
            out.append({
                "claim": f"`{spec.ARMS[arm]}` minus `{other}` ({ref}), paired nDCG@10 on the three datasets of M52's declared bar",
                "value": oc[ref]["outcome"], "ci": "; ".join(cells),
                "n": " / ".join(str(blobs[family][d]["scopes"][spec.BAR_SCOPE[d]]["n"]) for d in spec.DATASETS),
                "command": ", ".join(COMMANDS[(family, d)] for d in spec.DATASETS),
                "source": "; ".join(f"{spec.RESULTS[family][d]} @ {blobs[family][d].get('git_sha')}" for d in spec.DATASETS),
                "not_shown": ("one of 27 bar intervals per cell, uncorrected (BH q within the 27 beside each); fallbacks: "
                              + "; ".join(f"{EVERY[d]} {side['fallback'].get(d)}" for d in spec.DATASETS)
                              + "".join(f"; {v}" for v in side["x2_label"].values()) + cost + "; " + " ".join(spec.DOES_NOT_SHOW[:4])),
            })
        if arm in spec.HEADLINE_ARMS:
            h = bar.headline(blobs, repro, arm)
            if h["answer"] in spec.EVIDENCE_ANSWERS:
                out.append({"claim": h["sentence"], "value": h["answer"],
                            "ci": "; ".join(f"vs {r}: {oc[r]['outcome']}" for r in spec.REFERENCE_KEYS),
                            "n": " / ".join(str(blobs[family][d]["scopes"][spec.BAR_SCOPE[d]]["n"]) for d in spec.DATASETS),
                            "command": "make llm-rerank-bar", "source": ", ".join(spec.RESULTS[family].values()),
                            "not_shown": ("one of 27 bar intervals per cell, uncorrected; fallbacks: "
                                          + "; ".join(f"{EVERY[d]} {side['fallback'].get(d)}" for d in spec.DATASETS)
                                          + "".join(f"; {v}" for v in side["x2_label"].values()) + cost + "; " + " ".join(spec.DOES_NOT_SHOW[:4]))})
    return out


PLAN_PREFIX = {"fixture": "fixture-held-out", "scifact": "scifact", "fiqa": "fiqa"}


def plan_verdicts(root: Path | None = None) -> list[dict]:
    """The bar cells PLAN states: "<prefix>:<arm row>" against each reference, with the stored word (main file; the g120
    file's only when it exists). A withheld dataset gives no word: PLAN says it in words."""
    root = Path(root) if root is not None else ROOT
    blobs = bar.load_blobs(root)
    repro = bar.load_reproduction(root)
    out = []
    for arm in ("L27", "G120", "P27"):
        family = bar.arm_family(arm)
        for d in spec.DATASETS:
            if d not in (blobs.get(family) or {}):
                continue
            for ref in spec.REFERENCE_KEYS:
                c = bar.bar_cell(blobs, repro, arm, ref, d)
                if c["word"] in spec.VERDICTS:
                    out.append({"config": f"{PLAN_PREFIX[d]}:{spec.ARMS[arm]}", "reference": spec.REFERENCES[ref], "word": c["word"]})
    return out
