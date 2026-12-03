"""M54, part (c): the answer scorers, the per-query metrics, the populations, both bootstraps, the verdict word, the
chance states, the outcome sentence and the re-score (byte-identical from D0 to D1, frozen after it; hier_spec.py says
why).

    python -m app.eval.hier_bar --rescore   # make hier-rescore: CPU, no model, no GPU, no corpus files

One definition of the verdict: from the RAW bounds of the interval, stored in each comparison block as `word`, and every
reader (the README block, the evidence rows, the PLAN test, --bar) uses the stored word.

The sidecar (`<results>.per_query.json`) holds two cell tables per dataset: "R" (every question x corpus: role R) and
"A" (the questions with answers: role A); per row and metric, one unrounded value per cell of its table (None where the
row has no value); per scope, its populations as cell indices. `scope_comparisons` builds every comparison block of a
scope from the sidecar alone: the scoring run writes them and --rescore recomputes them with the same function.

bench/hier (written by `make hier-merge`, read here by --rescore and by the scoring run):
  - rankings.jsonl.gz: one line per (dataset, corpus, row): {"dataset", "corpus", "row", "ids", "rankings"
    (node-table indices to depth 50, one list per question id), "ranking_sha256"};
  - trees.json.gz: {"corpora": {"<dataset>/<corpus>": {"table": {"files", "nodes"}, "trees": {...}, "h0_levels",
    "gate", "fill", "single_cluster"}}};
  - answers.jsonl.gz: one line per (dataset, corpus, row, question id): {"key", "prompt_sha256", "ranking_sha256",
    "reply", "status" (ok | failed | overflowed), ...}.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from app.eval import hier_spec as spec

SCHEMA = "hier-summaries-v1"
SIDECAR_SCHEMA = "hier-summaries-per-query-v1"
RESULTS = {"fixture": "bench/results/hier_summaries.json", "variants": "bench/results/hier_summaries_variants.json"}
R_METRICS = ("ndcg@10", "recall@10", "mrr@10", "recall@50", "path_order")
A_METRICS = ("em", "e0", "e1", "e2", "e2_fallback", "all_parts", "n_numbers")
N_BOOT = spec.INTERVAL["n_boot"]
SEED = spec.INTERVAL["seed"]


# ---------------------------------------------------------------- answer scorers


def abstained(reply: str | None) -> bool:
    from app.agent.generate import NOT_IN_SOURCES

    return NOT_IN_SOURCES in (reply or "")


_WORD_RE = re.compile(r"\b(" + "|".join(sorted(spec.NUMBER_WORDS.values(), key=len, reverse=True)) + r")\b", re.IGNORECASE)
_WORD_TO_DIGIT = {w: str(n) for n, w in spec.NUMBER_WORDS.items()}


def number_words_to_digits(text: str) -> str:
    """E1: the number words zero to twenty, any case, written as digits ("Five runs" -> "5 runs")."""
    return _WORD_RE.sub(lambda m: _WORD_TO_DIGIT[m.group(0).lower()], text or "")


def standalone_numbers(text: str) -> list[float]:
    """The standalone numbers of `text` in order (not part of a word or a longer number: judge._standalone)."""
    from app.eval.judge import _NUM_RE, _standalone

    out = []
    for m in _NUM_RE.finditer(text or ""):
        if _standalone(text, m.start(), m.end()):
            try:
                out.append(float(m.group(0)))
            except ValueError:
                continue
    return out


def numeric_gold(gold: str) -> float | None:
    """The gold's value when the gold is exactly one number (as judge.exact_match_label reads it), else None."""
    from app.eval.judge import _NUM_RE

    g = (gold or "").strip()
    found = _NUM_RE.findall(g)
    if len(found) == 1 and g == found[0]:
        try:
            return float(found[0])
        except ValueError:
            return None
    return None


def _close(x: float, y: float) -> bool:
    return abs(x - y) <= 1e-9 * max(1.0, abs(y))


def first_new_number_match(reply: str, gold: str, question: str) -> tuple[float, bool]:
    """E2, the over-inclusion guard: (score, fell back). For a numeric single-value gold, the first standalone number of
    the answer value that does not appear in the question equals the gold numerically; otherwise bounded match."""
    from app.rl.reward import answer_value, bounded_match

    g = numeric_gold(gold)
    if g is None:
        return bounded_match(reply, gold), True
    in_question = standalone_numbers(question)
    for x in standalone_numbers(answer_value(reply)):
        if any(_close(x, q) for q in in_question):
            continue
        return (1.0 if _close(x, g) else 0.0), False
    return 0.0, False


def all_parts_match(reply: str, gold: str) -> float:
    """The composite rule (descriptive): every ';'- or ','-separated part of the gold bounded-matches."""
    from app.rl.reward import bounded_match

    parts = [p.strip() for p in re.split(r"[;,]", gold or "") if p.strip()]
    return 1.0 if parts and all(bounded_match(reply, p) for p in parts) else 0.0


def distinct_numbers(reply: str) -> int:
    from app.rl.reward import answer_value

    return len({repr(x) for x in standalone_numbers(answer_value(reply))})


def answer_scores(reply: str | None, status: str, gold: str, question: str) -> dict[str, Any]:
    """Every answer label of one reply. An abstention ("NOT IN SOURCES"), an empty reply, a failed call or an overflowed
    call scores 0 under every label. `all_parts` is None for a single-value gold; `em` etc. are 0/1 integers."""
    from app.rl.reward import bounded_match, exact_match
    from app.rl.results import gold_form

    text = reply or ""
    dead = status != "ok" or not text.strip() or abstained(text)
    single = gold_form(gold) == "single_value"
    if dead:
        e2_fb = int(numeric_gold(gold) is None) if single else 0
        return {"em": 0, "e0": 0, "e1": 0, "e2": 0, "e2_fallback": e2_fb, "all_parts": None if single else 0,
                "n_numbers": distinct_numbers(text) if status == "ok" else 0}
    e2, fb = first_new_number_match(text, gold, question)
    return {"em": int(bounded_match(text, gold)), "e0": int(exact_match(text, gold)),
            "e1": int(bounded_match(number_words_to_digits(text), gold)), "e2": int(e2), "e2_fallback": int(fb and single),
            "all_parts": None if single else int(all_parts_match(text, gold)), "n_numbers": distinct_numbers(text)}


# ---------------------------------------------------------------- per-query retrieval metrics from a node ranking


def retrieval_scores(ranking: Sequence[int], table: dict[str, Any], relevant: Iterable[str]) -> dict[str, float]:
    """nDCG@10, Recall@10, MRR@10, Recall@50 of the node ranking after the node-to-file rule, and the files it placed by
    path order."""
    from app.eval.hier_arms import expand
    from app.eval.metrics import score_query

    files, by_path = expand(ranking, table)
    s = score_query(files, list(relevant))
    return {"ndcg@10": s["ndcg@10"], "recall@10": s["recall@10"], "mrr@10": s["mrr@10"], "recall@50": s["recall@50"],
            "path_order": by_path}


# ---------------------------------------------------------------- populations


def is_target(category: str) -> bool:
    return category in spec.TARGET_CATEGORIES


def role_a_member(form: str, template: str, dataset: str, *, with_constant: bool = False) -> bool:
    """Role A's population: single-value golds (gold_form of the question's own answer); on `variants`, without the
    builder-constant template (hier_spec.ROLE_A_EXCLUDED_ON_VARIANTS) unless `with_constant` (the q104 sensitivity)."""
    if form != "single_value":
        return False
    return with_constant or dataset != "variants" or template not in spec.ROLE_A_EXCLUDED_ON_VARIANTS


def all_parts_member(form: str, template: str, dataset: str) -> bool:
    return form == "composite" and not (dataset == "variants" and template in spec.ALL_PARTS_EXCLUDED_ON_VARIANTS)


def scope_populations(dataset: str, rcells: dict[str, list], acells: dict[str, list], held_out: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """{scope: {population: {"table": "R" | "A", "idx": [cell indices]}}} for one dataset. R cells: every question x
    corpus; A cells: the questions with answers. `held_out`: the fixture's held-out question ids (split_questions)."""
    def r_idx(pred):
        return [i for i in range(len(rcells["id"])) if pred(i)]

    def a_idx(pred):
        return [i for i in range(len(acells["id"])) if pred(i)]

    def a_pop(pred, **kw):
        return a_idx(lambda i: pred(i) and role_a_member(acells["form"][i], acells["unit"][i], dataset, **kw))

    out: dict[str, dict[str, Any]] = {}
    if dataset == "fixture":
        tr = lambda i: is_target(rcells["category"][i])  # noqa: E731
        ta = lambda i: is_target(acells["category"][i])  # noqa: E731
        out["fixture"] = {"R": {"table": "R", "idx": r_idx(tr)}, "A": {"table": "A", "idx": a_pop(ta)},
                          "all_parts": {"table": "A", "idx": a_idx(lambda i: ta(i) and all_parts_member(acells["form"][i], acells["unit"][i], dataset))}}
        out["fixture-other"] = {"R": {"table": "R", "idx": r_idx(lambda i: not tr(i))}}
        out["fixture-sf"] = {"A": {"table": "A", "idx": a_pop(lambda i: acells["category"][i] == spec.SIMPLE_FACTUAL)}}
        held = held_out or set()
        for name, inside in (("fixture-held-out", True), ("fixture-tune", False)):
            out[name] = {"R": {"table": "R", "idx": r_idx(lambda i, inside=inside: tr(i) and (rcells["id"][i] in held) == inside)},
                         "A": {"table": "A", "idx": a_pop(lambda i, inside=inside: ta(i) and (acells["id"][i] in held) == inside)}}
        return out
    tr = lambda i: is_target(rcells["category"][i])  # noqa: E731
    ta = lambda i: is_target(acells["category"][i])  # noqa: E731
    out["variants"] = {"R": {"table": "R", "idx": r_idx(tr)}, "A": {"table": "A", "idx": a_pop(ta)},
                       "A+q104": {"table": "A", "idx": a_pop(ta, with_constant=True)},
                       "all_parts": {"table": "A", "idx": a_idx(lambda i: ta(i) and all_parts_member(acells["form"][i], acells["unit"][i], dataset))},
                       "R:same_text": {"table": "R", "idx": r_idx(lambda i: tr(i) and rcells["same_text"][i])},
                       "R:new_text": {"table": "R", "idx": r_idx(lambda i: tr(i) and not rcells["same_text"][i])},
                       "A:same_text": {"table": "A", "idx": a_pop(lambda i: ta(i) and acells["same_text"][i])},
                       "A:new_text": {"table": "A", "idx": a_pop(lambda i: ta(i) and not acells["same_text"][i])}}
    out["variants-other"] = {"R": {"table": "R", "idx": r_idx(lambda i: not tr(i))}}
    return out


# ---------------------------------------------------------------- the verdict word and its display


def verdict_word(lo_raw: float, hi_raw: float) -> str:
    """'above zero' when lo_raw > 0, 'below zero' when hi_raw < 0, otherwise 'covers zero' (a bound of exactly 0.0 too)."""
    if lo_raw > 0:
        return "above zero"
    if hi_raw < 0:
        return "below zero"
    return "covers zero"


def fmt_bound(raw: float, rounded: float | None = None) -> str:
    """4 decimals, except a bound that rounds to +/-0.0000 prints as its raw value to two significant digits."""
    rounded = round(raw, 4) if rounded is None else rounded
    if rounded == 0 and raw != 0:
        return f"{raw:+.1e}"
    return f"{rounded:+.4f}"


def fmt_block(block: dict | None) -> str:
    """'+0.0123 [+0.0010, +0.0300]' from a stored comparison block."""
    if not block or block.get("delta") is None:
        return "-"
    return f"{block['delta']:+.4f} [{fmt_bound(block['lo_raw'], block['lo'])}, {fmt_bound(block['hi_raw'], block['hi'])}]"


def display_word(word: str | None, *, structural_tie: bool = False) -> str:
    """How a stored word is printed: a tie is never 'no effect'; a role R tie whose every corpus has a single-cluster tree
    reads 'structural tie (k = 1)' (the stored word is still the interval's)."""
    if word is None:
        return "missing"
    if word == "covers zero":
        return spec.STRUCTURAL_TIE if structural_tie else spec.TIE_DISPLAY
    return word


def _round(x: float | None) -> float | None:
    return None if x is None else round(float(x), 4) + 0.0


# ---------------------------------------------------------------- the two bootstraps


def fixture_interval(diff: Sequence[float]) -> dict[str, Any]:
    """The paired bootstrap over questions: stats.resample_indices(n) (2,000 resamples, seed 0), percentile 95%."""
    from app.eval.stats import resample_indices

    d = np.asarray(diff, dtype=np.float64)
    n = d.shape[0]
    idx = resample_indices(n, n_boot=N_BOOT, seed=SEED)
    means = d[idx].mean(axis=1)
    lo, hi = np.percentile(means, list(spec.INTERVAL["percentiles"]))
    blo, bhi = np.percentile(means, list(spec.INTERVAL["bonferroni4_percentiles"]))
    return {"method": "fixture: paired bootstrap over questions", "n_cells": n, "delta_raw": float(d.mean()), "lo_raw": float(lo),
            "hi_raw": float(hi), "lo_bonf_raw": float(blo), "hi_bonf_raw": float(bhi), "n_zero_weight_replicates": 0}


def _counts(draws: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros((draws.shape[0], size), dtype=np.float64)
    rows = np.repeat(np.arange(draws.shape[0]), draws.shape[1])
    np.add.at(out, (rows, draws.ravel()), 1.0)
    return out


def two_way_interval(diff: Sequence[float], unit: Sequence[int], corpus: Sequence[int], n_units: int, n_corpora: int) -> dict[str, Any]:
    """The variants' two-way (pigeonhole) bootstrap over template units and corpora. A fresh RandomState(0): first the
    whole randint(0, U, (2000, U)) matrix, then the whole randint(0, K, (2000, K)) matrix. A cell (question, corpus) weighs
    (draws of its unit) x (draws of its corpus); the statistic is the weighted mean of the paired delta over the cells
    present; a zero-weight replicate is dropped and counted. Point estimate: the unweighted mean over all present cells.
    M47's template-only interval (corpora fixed) and a corpus-only one (units fixed) are computed from the same draws."""
    d = np.asarray(diff, dtype=np.float64)
    u = np.asarray(unit, dtype=np.int64)
    c = np.asarray(corpus, dtype=np.int64)
    rng = np.random.RandomState(SEED)
    udraw = rng.randint(0, n_units, size=(N_BOOT, n_units))
    cdraw = rng.randint(0, n_corpora, size=(N_BOOT, n_corpora))
    wu, wc = _counts(udraw, n_units), _counts(cdraw, n_corpora)
    dsum = np.zeros((n_units, n_corpora), dtype=np.float64)
    ncnt = np.zeros((n_units, n_corpora), dtype=np.float64)
    np.add.at(dsum, (u, c), d)
    np.add.at(ncnt, (u, c), 1.0)

    def stats(wu_, wc_):
        num = ((wu_ @ dsum) * wc_).sum(axis=1)
        den = ((wu_ @ ncnt) * wc_).sum(axis=1)
        ok = den > 0
        return num[ok] / den[ok], int((~ok).sum())

    both, zero = stats(wu, wc)
    t_only, _ = stats(wu, np.ones_like(wc))
    c_only, _ = stats(np.ones_like(wu), wc)
    lo, hi = np.percentile(both, list(spec.INTERVAL["percentiles"]))
    blo, bhi = np.percentile(both, list(spec.INTERVAL["bonferroni4_percentiles"]))
    t_lo, t_hi = np.percentile(t_only, list(spec.INTERVAL["percentiles"]))
    c_lo, c_hi = np.percentile(c_only, list(spec.INTERVAL["percentiles"]))
    return {"method": "variants: two-way bootstrap over template units and corpora", "n_cells": int(d.shape[0]),
            "n_units": int(len(set(u.tolist()))), "n_corpora": int(len(set(c.tolist()))), "U": n_units, "K": n_corpora,
            "delta_raw": float(d.mean()), "lo_raw": float(lo), "hi_raw": float(hi), "lo_bonf_raw": float(blo), "hi_bonf_raw": float(bhi),
            "n_zero_weight_replicates": zero,
            "template_only": {"lo_raw": float(t_lo), "hi_raw": float(t_hi), "word": verdict_word(float(t_lo), float(t_hi))},
            "corpus_only": {"lo_raw": float(c_lo), "hi_raw": float(c_hi), "word": verdict_word(float(c_lo), float(c_hi))}}


def _finish(raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    out.update(delta=_round(raw["delta_raw"]), lo=_round(raw["lo_raw"]), hi=_round(raw["hi_raw"]),
               word=verdict_word(raw["lo_raw"], raw["hi_raw"]), word_bonferroni4=verdict_word(raw["lo_bonf_raw"], raw["hi_bonf_raw"]))
    return out


# ---------------------------------------------------------------- the declared comparisons of each scope


SECONDARY_PAIRS = (("H2", "H4"), ("H3", "H1"), ("H2", "H3"), ("G1", "P0"), ("G2", "P0"), ("G1", "H1"), ("G2", "H2"))
NAMES_PAIRS = (("H3", "K1"), ("H4", "K2"))  # content beyond names for the secondaries (role R only: K rows have no reader)
SEED_PAIRS = (("S1", "P0"), ("S1", "H2"), ("S2", "P0"), ("S2", "H2"))  # the clustering seed (fixture only)


def comparisons_for(scope: str, populations: dict[str, Any], rows_present: Sequence[str], h0_fires: bool) -> list[tuple[str, str, str, str, str]]:
    """Every comparison of a scope: (row, other, metric, population, kind), kind one of bar, no-harm, control, reference,
    secondary, sensitivity. Only rows present in the sidecar are compared (a missing row leaves its cells missing).
    H0 minus P0 is a secondary only when H0 fires on some question of the dataset (`h0_fires`)."""
    have = set(rows_present)
    out: list[tuple[str, str, str, str, str]] = []

    def add(a: str, b: str, metric: str, pop: str, kind: str) -> None:
        if a in have and b in have and pop in populations and (a, b, metric, pop, kind) not in out:
            out.append((a, b, metric, pop, kind))

    for role in spec.SCOPES[scope]["roles"]:
        metric = spec.METRIC[role]
        bars = [(arm, "P0" if ref == "P0" else spec.CONTROL[(arm, role)]) for arm in spec.BAR_ARMS
                for s, ref, _ in spec.BAR_CONDITIONS[role] if s == scope]
        for a, b in bars:
            add(a, b, metric, role, "bar")
        if scope in ("fixture-held-out", "fixture-tune"):
            for arm in spec.BAR_ARMS:
                add(arm, "P0", metric, role, "secondary")
            continue
        if scope == "fixture-other":
            for arm in spec.BAR_ARMS:
                add(arm, "P0", metric, role, "no-harm")
        if scope == "fixture":
            for arm in spec.BAR_ARMS:
                add(arm, spec.CONTROL[(arm, role)], metric, role, "control" if role == "A" else "secondary")
        if scope != "fixture-sf":
            for a, b in SECONDARY_PAIRS:
                if scope in ("fixture-other", "variants-other") and b in ("H1", "H2") and a.startswith("G"):
                    continue  # the gate equals P0 or its arm per question; against its arm only on the target scopes
                add(a, b, metric, role, "secondary")
            if role == "R":
                for a, b in NAMES_PAIRS:
                    add(a, b, metric, role, "secondary")
            if scope in ("fixture", "fixture-other"):
                for a, b in SEED_PAIRS:
                    add(a, b, metric, role, "secondary")
            if h0_fires:
                add("H0", "P0", metric, role, "secondary")
            if role == "A":
                add("W", "P0", metric, role, "reference")
        for a, b in bars:  # the sensitivities of the bar cells
            if role == "A":
                for label in ("e0", "e1", "e2"):
                    add(a, b, label, role, "sensitivity")
                if scope == "variants":
                    add(a, b, "em", "A+q104", "sensitivity")
            if scope == "variants":
                add(a, b, metric, f"{role}:same_text", "sensitivity")
                add(a, b, metric, f"{role}:new_text", "sensitivity")
    return out


def comparison_block(sidecar: dict[str, Any], scope: str, row: str, other: str, metric: str, population: str, kind: str) -> dict[str, Any]:
    """One comparison of one scope from the sidecar: the paired delta of `metric` (row minus other) over the population's
    cells where both rows have a value, with its interval (fixture: over questions; variants: two-way), the stored word,
    the Bonferroni-width word, and the number of cells whose value differs."""
    pop = sidecar["scopes"][scope][population]
    table = sidecar["tables"][pop["table"]]
    vals = sidecar["scores"][pop["table"]]
    a_all, b_all = vals[row][metric], vals[other][metric]
    idx = [i for i in pop["idx"] if a_all[i] is not None and b_all[i] is not None]
    base = {"row": row, "other": other, "scope": scope, "metric": metric, "population": population, "kind": kind}
    if not idx:
        return {**base, "n_cells": 0, "delta": None, "word": None, "missing": "no cell"}
    diff = [float(a_all[i]) - float(b_all[i]) for i in idx]
    if sidecar["dataset"] == "fixture":
        raw = fixture_interval(diff)
    else:
        units = sidecar["units"][pop["table"]]
        corpora = sidecar["corpora"]
        uidx = {u: k for k, u in enumerate(sorted({table["unit"][i] for i in idx}, key=units.index))}
        cidx = {c: k for k, c in enumerate(sorted({table["corpus"][i] for i in idx}, key=corpora.index))}
        raw = two_way_interval(diff, [uidx[table["unit"][i]] for i in idx], [cidx[table["corpus"][i]] for i in idx], len(uidx), len(cidx))
    out = {**base, **_finish(raw)}
    out["n_changed"] = int(sum(1 for i in idx if a_all[i] != b_all[i]))
    if sidecar["dataset"] != "fixture":
        out["template_only"] = {**raw["template_only"], "lo": _round(raw["template_only"]["lo_raw"]), "hi": _round(raw["template_only"]["hi_raw"])}
        out["corpus_only"] = {**raw["corpus_only"], "lo": _round(raw["corpus_only"]["lo_raw"]), "hi": _round(raw["corpus_only"]["hi_raw"])}
    return out


def scope_comparisons(sidecar: dict[str, Any], scope: str, h0_fires: bool) -> list[dict[str, Any]]:
    """Every comparison block of a scope (the scoring run and --rescore both come here)."""
    populations = sidecar["scopes"][scope]
    present = sorted(set(sidecar["scores"].get("R", {})) | set(sidecar["scores"].get("A", {})))
    rows_r = set(sidecar["scores"].get("R", {}))
    rows_a = set(sidecar["scores"].get("A", {}))
    out = []
    for a, b, metric, pop, kind in comparisons_for(scope, populations, present, h0_fires):
        table = populations[pop]["table"]
        have = rows_r if table == "R" else rows_a
        if a in have and b in have:
            out.append(comparison_block(sidecar, scope, a, b, metric, pop, kind))
    return out


def row_means(sidecar: dict[str, Any], scope: str) -> dict[str, dict[str, Any]]:
    """Per row, per population of the scope: the unrounded mean of each metric over the cells with a value (math.fsum)."""
    out: dict[str, dict[str, Any]] = {}
    for pop_name, pop in sidecar["scopes"][scope].items():
        vals = sidecar["scores"][pop["table"]]
        metrics = R_METRICS if pop["table"] == "R" else A_METRICS
        for row, by_metric in vals.items():
            for m in metrics:
                xs = [float(by_metric[m][i]) for i in pop["idx"] if by_metric.get(m) is not None and by_metric[m][i] is not None]
                if xs:
                    out.setdefault(row, {}).setdefault(pop_name, {})[m] = {"mean": round(math.fsum(xs) / len(xs), 4) + 0.0,
                                                                          "mean_raw": math.fsum(xs) / len(xs), "n": len(xs)}
    return out


# ---------------------------------------------------------------- the chances, the outcome


def holds(word: str | None, requirement: str) -> bool | None:
    """None: the cell is missing (or withheld)."""
    if word is None:
        return None
    if requirement == "above zero":
        return word == "above zero"
    if requirement == "not below zero":
        return word != "below zero"
    raise ValueError(requirement)


def chance_state(words: Sequence[str | None], requirements: Sequence[str]) -> str:
    """passes: all four present and holding; fails: a present cell does not hold (a missing one cannot rescue it); open:
    no present cell fails and at least one is missing."""
    results = [holds(w, r) for w, r in zip(words, requirements)]
    if any(r is False for r in results):
        return "fails"
    if all(r is True for r in results):
        return "passes"
    return "open"


def plan_name(scope: str, role: str, row_id: str) -> str:
    """The PLAN.md claim name of a row in a scope: the target scopes take `variants-target:` and `fixture-target:`; role A
    inserts `em:`."""
    prefix = {"variants": "variants-target", "fixture": "fixture-target"}.get(scope, scope)
    return f"{prefix}:{'em:' if role == 'A' else ''}{spec.row_name(row_id)}"


def find(blob: dict | None, scope: str, row: str, other: str, metric: str, population: str) -> dict | None:
    if not blob:
        return None
    for c in ((blob.get("scopes") or {}).get(scope) or {}).get("comparisons") or []:
        if (c["row"], c["other"], c["metric"], c["population"]) == (row, other, metric, population):
            return c
    return None


def blob_for(scope: str, blobs: dict[str, dict]) -> dict | None:
    return blobs.get("variants" if scope.startswith("variants") else "fixture")


def collect_bar(blobs: dict[str, dict]) -> dict[str, Any]:
    """Every bar cell and no-harm cell from the results files' stored words: per chance (arm, role), its four cells (scope,
    reference row, requirement, word or None with the reason it is missing, the block) and its state."""
    chances: dict[str, Any] = {}
    for arm in spec.BAR_ARMS:
        for role in ("R", "A"):
            cells = []
            for scope, ref, req in spec.BAR_CONDITIONS[role]:
                other = "P0" if ref == "P0" else spec.CONTROL[(arm, role)]
                blob = blob_for(scope, blobs)
                block = find(blob, scope, arm, other, spec.METRIC[role], role)
                reason = None
                if blob is None:
                    reason = "no results file"
                elif (blob.get("reproduction") or {}).get("withheld") and scope.startswith("fixture"):
                    reason, block = "withheld: P0 did not reproduce the committed row", None
                elif scope.startswith("variants") and int(blob.get("n_corpora") or 0) < spec.VARIANT_SCORING["min_corpora"]:
                    reason, block = f"fewer than {spec.NUMBER_WORDS[spec.VARIANT_SCORING['min_corpora']]} corpora at the cut", None
                elif block is None or block.get("word") is None:
                    reason, block = (blob.get("open_reason") or "not measured"), None
                cells.append({"scope": scope, "row": arm, "other": other, "requirement": req, "word": block["word"] if block else None,
                              "reason": reason, "block": block, "role": role, "plan_row": plan_name(scope, role, arm),
                              "plan_other": plan_name(scope, role, other)})
            words = [c["word"] for c in cells]
            chances[f"{arm}/{role}"] = {"arm": arm, "role": role, "cells": cells,
                                        "state": chance_state(words, [c["requirement"] for c in cells])}
    no_harm = []
    for arm in spec.BAR_ARMS:
        for scope, _, role in spec.NO_HARM:
            block = find(blob_for(scope, blobs), scope, arm, "P0", spec.METRIC[role], role)
            no_harm.append({"scope": scope, "row": arm, "other": "P0", "role": role, "word": block["word"] if block else None,
                            "block": block, "plan_row": plan_name(scope, role, arm), "plan_other": plan_name(scope, role, "P0")})
    return {"chances": chances, "no_harm": no_harm}


def _claim(cell: dict) -> str:
    return f"`{cell['plan_row']}` {cell['word']} vs `{cell['plan_other']}`"


def _count(n: int, words: bool) -> str:
    return spec.NUMBER_WORDS[n] if words else str(n)


def plan_outcome(blobs: dict[str, dict], *, attempts: dict[int, dict[str, dict]] | None = None, not_measured_reason: str = "") -> dict[str, Any]:
    """The outcome of the bar from the stored words of the results files (`blobs`: {"fixture": ..., "variants": ...} of
    the deciding attempt; `attempts`: {attempt: blobs} of every attempt, for the attempt clause). Returns the word, the
    PLAN form (counts and attempts in words; no digit outside inline code), the README/evidence form (digits), the
    claims and every generated clause (PLAN form) so a test can check that each is in PLAN.md's cell."""
    bar = collect_bar(blobs)
    chances = bar["chances"]
    states = {k: c["state"] for k, c in chances.items()}
    passing = [k for k, s in states.items() if s == "passes"]
    opened = [k for k, s in states.items() if s == "open"]
    any_cell = any(c["word"] is not None for ch in chances.values() for c in ch["cells"])
    claims = [_claim(c) for ch in chances.values() for c in ch["cells"] if c["word"] is not None]
    outside = [c for c in bar["no_harm"] if c["word"] is not None]

    def sentence(words: bool) -> tuple[str, str, list[str]]:
        n = lambda k: _count(k, words)  # noqa: E731
        four = n(spec.BAR_CHANCES)
        claims_text = "; ".join(claims)
        if passing:
            items = []
            for k in passing:
                ch = chances[k]
                items.append(spec.OUTCOME["pass_item"].format(arm=spec.row_name(ch["arm"]), what=spec.WHAT_MEASURED[ch["arm"]],
                                                              role=spec.ROLE_NAMES[ch["role"]],
                                                              qualifier=" " + spec.PROVENANCE_QUALIFIER if ch["role"] == "R" else ""))
            open_text = f", {n(len(opened))} open" if opened else ""
            word = "measured"
            text = spec.OUTCOME["pass"].format(passing="; ".join(items), claims=claims_text, k=n(len(passing)), open=open_text, four=four)
        elif not any_cell:
            word = "labelled a demo, not measured"
            text = spec.OUTCOME["not_measured"].format(reason=not_measured_reason or "no bar cell is complete")
        elif opened:
            word = "measured in part, bar open"
            text = spec.OUTCOME["open"].format(j=n(len(opened)), claims=claims_text, four=four)
        else:
            word = "measured, not adopted, labelled a demo"
            text = spec.OUTCOME["not_adopted"].format(claims=claims_text, none="none" if words else "0", four=four)
        clauses = _clauses(blobs, bar, attempts, words)
        return word, text, clauses

    word, plan_text, plan_clauses = sentence(True)
    _, readme_text, readme_clauses = sentence(False)
    return {"word": word, "states": states, "passing": passing, "open": opened, "k": len(passing), "j": len(opened),
            "claims": claims, "no_harm_claims": [_claim(c) for c in outside],
            "plan": "; ".join([plan_text] + plan_clauses), "readme": "; ".join([readme_text] + readme_clauses),
            "clauses": plan_clauses, "readme_clauses": readme_clauses, "bar": bar}


def _clauses(blobs: dict[str, dict], bar: dict[str, Any], attempts: dict[int, dict[str, dict]] | None, words: bool) -> list[str]:
    out: list[str] = []
    fired = [((b or {}).get("h0_fired") or {}) for b in blobs.values()]
    total = sum(int(v.get("fired", 0)) for f in fired for v in f.values()) if fired else 0
    if any(fired):
        out.append(spec.OUTCOME["router_none"] if total == 0 else spec.OUTCOME["router_some"])
    for ch in bar["chances"].values():
        for c in ch["cells"]:
            if c["word"] is None:
                clause = spec.OUTCOME["open_cell"].format(arm=spec.row_name(ch["arm"]), role=ch["role"], scope=c["scope"], reason=c["reason"])
                if clause not in out:
                    out.append(clause)
        last = ch["cells"][3]
        if last["word"] == "below zero":
            out.append(spec.OUTCOME["no_harm_leg"].format(arm=spec.row_name(ch["arm"]), role=ch["role"]))
    outside = [c for c in bar["no_harm"] if c["word"] is not None]
    if outside:
        text = "; ".join(_claim(c) for c in outside)
        key = "outside_loss" if any(c["word"] == "below zero" for c in outside) else "outside"
        out.append(spec.OUTCOME[key].format(claims=text))
    for ch in bar["chances"].values():
        for c in ch["cells"]:
            block = c["block"]
            if block is None:
                continue
            blob = blob_for(c["scope"], blobs)
            if ch["role"] == "A":
                labels = [("e0", "A"), ("e1", "A"), ("e2", "A")] + ([("em", "A+q104")] if c["scope"] == "variants" else [])
                for metric, pop in labels:
                    s = find(blob, c["scope"], c["row"], c["other"], metric, pop)
                    if s and s.get("word") and s["word"] != c["word"]:
                        label = spec.SENSITIVITY_LABELS["em_q104" if pop == "A+q104" else metric]
                        out.append(spec.OUTCOME["sensitivity"].format(label=label, row=c["plan_row"], reference=c["plan_other"],
                                                                      scope=c["scope"], word=s["word"]))
            if c["scope"].startswith("variants") and block.get("word_bonferroni4") and block["word_bonferroni4"] != c["word"]:
                out.append(spec.OUTCOME["bonferroni"].format(row=c["plan_row"], reference=c["plan_other"], scope=c["scope"],
                                                             word=block["word_bonferroni4"]))
    if attempts and len(attempts) > 1:
        latest = max(attempts)
        first_bar = collect_bar(attempts[min(attempts)])
        for key, ch in bar["chances"].items():
            for c, c1 in zip(ch["cells"], first_bar["chances"][key]["cells"]):
                if c["word"] is not None and c1["word"] is not None and c["word"] != c1["word"]:
                    out.append(spec.OUTCOME["attempt"].format(row=c["plan_row"], reference=c["plan_other"], scope=c["scope"], word=c["word"],
                                                              attempt=_count(latest, words), first=_count(min(attempts), words),
                                                              first_word=c1["word"]))
    var = blobs.get("variants") or {}
    if var.get("single_cluster_all"):
        out.append(spec.OUTCOME["structural_tie"].format(shape=spec.STRUCTURAL_SHAPE["plan" if words else "readme"]))
    return out


# ---------------------------------------------------------------- every value again, from bench/hier and the sidecars


def _differences(where: str, stored: Any, again: Any, out: list[str], tol: float = 0.0) -> None:
    if isinstance(stored, dict) and isinstance(again, dict):
        for k in sorted(set(stored) | set(again)):
            _differences(f"{where}.{k}", stored.get(k), again.get(k), out, tol)
    elif isinstance(stored, list) and isinstance(again, list) and len(stored) == len(again):
        for i, (s, a) in enumerate(zip(stored, again)):
            _differences(f"{where}[{i}]", s, a, out, tol)
    elif isinstance(stored, float) and isinstance(again, float) and tol:
        if abs(stored - again) > tol:
            out.append(f"{where}: results file {stored!r}, recomputed {again!r}")
    elif stored != again:
        out.append(f"{where}: results file {stored!r}, recomputed {again!r}")


def rescore_blob(blob: dict[str, Any], sidecar: dict[str, Any], *, tol: float = 0.0) -> list[str]:
    """Every comparison block, row mean, chance state and outcome of one results file that its sidecar does not reproduce."""
    out: list[str] = []
    for key in ("git_sha", "timestamp"):
        if sidecar.get(key) != blob.get(key):
            return [f"{key}: results file {blob.get(key)!r}, sidecar {sidecar.get(key)!r} (not the same run)"]
    h0 = bool(blob.get("h0_fires"))
    for scope, block in (blob.get("scopes") or {}).items():
        again = scope_comparisons(sidecar, scope, h0)
        _differences(f"{scope}.comparisons", block.get("comparisons"), again, out, tol)
        _differences(f"{scope}.means", block.get("means"), row_means(sidecar, scope), out, tol)
    _differences("n_intervals", blob.get("n_intervals"), count_intervals(blob), out)
    return out


def count_intervals(blob: dict[str, Any]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for scope in (blob.get("scopes") or {}).values():
        for c in scope.get("comparisons") or []:
            if c.get("word") is not None:
                counts[c["kind"]] = counts.get(c["kind"], 0) + 1
    counts = dict(sorted(counts.items()))
    counts["total"] = sum(counts.values())
    return counts


def load_blobs(root: Path) -> dict[str, dict]:
    return {d: json.loads((root / rel).read_text()) for d, rel in RESULTS.items() if (root / rel).exists()}


def sidecar_path(path: Path) -> Path:
    return path.with_name(path.name[: -len(".json")] + ".per_query.json")


def rescore(root: Path | None = None, *, tol: float = 0.0) -> tuple[int, list[str]]:
    """(files checked, differences): every per-cell value of each sidecar recomputed from bench/hier (rankings, trees,
    answers) and the gold (variant gold regenerated from the seed), then every interval, word, Bonferroni word, mean,
    chance state and the outcome from the sidecars. No model, no GPU, no corpus files. Not a scoring run."""
    root = root or Path(__file__).resolve().parents[2]
    checked, problems = 0, []
    blobs = load_blobs(root)
    for dataset, blob in blobs.items():
        rel = RESULTS[dataset]
        side = sidecar_path(root / rel)
        if not side.exists():
            problems.append(f"{rel}: no sidecar {side.name}")
            continue
        sidecar = json.loads(side.read_text())
        problems += [f"{rel}: {d}" for d in rescore_blob(blob, sidecar, tol=tol)]
        try:
            from app.eval.hier_score import sidecar_from_hier  # the cell values from bench/hier (part (e) reads the files)

            again = sidecar_from_hier(root, dataset, seeds=sidecar.get("seeds"))
            for table in ("R", "A"):
                _differences(f"{rel}: scores.{table}", sidecar["scores"].get(table), again["scores"].get(table), problems, tol)
                _differences(f"{rel}: tables.{table}", sidecar["tables"].get(table), again["tables"].get(table), problems)
        except FileNotFoundError as e:
            problems.append(f"{rel}: bench/hier: {e}")
        stored = blob.get("outcome") or {}
        if stored:
            fresh = plan_outcome(blobs)
            for key in ("word", "plan", "readme"):
                if stored.get(key) != fresh[key]:
                    problems.append(f"{rel}: outcome.{key}: results file {stored.get(key)!r}, recomputed {fresh[key]!r}")
        checked += 1
    return checked, problems


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rescore", action="store_true", help="recompute every value of the committed M54 files (no model, no corpus files)")
    p.add_argument("--tolerance", type=float, default=0.0, help="compare floats within this (1e-12 under another Python version)")
    args = p.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    if args.rescore:
        checked, problems = rescore(root, tol=args.tolerance)
        for line in problems[:80]:
            print(f"  - {line}")
        print(f"hier-rescore: {'OK' if not problems else f'{len(problems)} differences'}, {checked} results files recomputed from "
              "bench/hier, the gold and their per-query sidecars")
        return 1 if problems or not checked else 0
    p.error("pass --rescore")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
