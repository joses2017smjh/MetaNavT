"""M53's pre-registration text that is computed, not copied: the generated parts of bench/prereg/long_context.md,
rebuilt from the committed files they quote, so every number in the prereg re-derives from a clone.

    python -m app.eval.long_context_prereg --check     # exit 1 unless the committed prereg's generated parts rebuild byte for byte

At F1 the prereg was written from the finalized brief (outside the repository) and the design file; at F2 one section was
appended from the pilot and layouts files. The brief's sections are copied verbatim (no number is computed in them: the
bar section is pinned by BAR_SHA256). The computed parts are the header and findings (from long_context_design.json),
"Declared at F1" with the verdict-id table (the code's constants), and the F2 section "Pilot-decided values" (from
long_context_pilot.json, long_context_layouts.json and the generation tasks). This module holds the code that wrote them
(ported from the milestone's make_prereg.py and append_f2.py), and `prereg_problems` compares each rebuilt part with the
committed file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from app.eval import long_context as lc
from app.eval.harness import project_root

LIMITS = {"Q": "3:00", "G": "2:30", "X": "3:00"}  # each generation task's Slurm limit (job sizing)


def n(x) -> str:
    return f"{x:,}" if isinstance(x, int) else str(x)


def f1_parts(design: dict[str, Any]) -> tuple[str, str]:
    """(the header and findings, ending before "## The conditions (cells)"; "Declared at F1" and the verdict-id table,
    ending before "## Leakage risks"), from the design file's findings and the code's constants."""
    F = design["findings"]
    f1, f2g, f3, f5, f6, f7 = F["1_corpus"], F.get("2_context_limits"), F["3_prefill_decode_reuse"], F["5_gemma_reasoning_off"], F["6_headroom"], F["7_distractor_pool"]
    q3, g3 = f3["models"]["qwen3.5:27b"], f3["models"]["gemma4:26b"]
    sci, fiqa, dev = f7["scifact"], f7["fiqa"], f7["dev_scifact"]

    lines = [
        "# Pre-registration, M53: long context against RAG, and context rot with distractors",
        "",
        "Frozen at F1, before any M53 model call. `bench/prereg/long_context.freeze.json` records F1 and F2 in later commits.",
        "F2 appends one section, \"Pilot-decided values\", and changes nothing above it; after F2 this file never changes",
        "(a re-size after an input cut is an entry in `bench/prereg/long_context.decisions.json`, not an edit here).",
        "",
        f"The section \"The declared bar\" below is the brief's, byte for byte: its sha256 is `{lc.BAR_SHA256}`, recorded in the",
        "milestone's notes on 2026-11-26 before any M53 code, pre-registration or run existed. `tests/eval/test_long_context.py`",
        "extracts it between the two headings and compares the hash with `BAR_SHA256` in `app/eval/long_context.py`.",
        "",
        "Every number in the findings below is quoted from `bench/results/long_context_design.json` (`make bench-long-context-design`),",
        "which recomputes it from the named source. Where the brief's design-time reads differ from the file, the file wins.",
        "",
        "## Findings before design (read during design and review, so not blind)",
        "",
        f"1. **The corpus is tiny** (source: the fixture, `load_chunks`, `build_prompt`, the gold file). Fixture v1 is {f1['files']} files and "
        f"{n(f1['bytes'])} bytes; the largest file is {f1['largest_file_bytes']} bytes. The index cuts it into {f1['chunks']} chunks; files with "
        f"several chunks: {', '.join('`' + p + '`' for p in f1['multi_chunk_files'])}. M47's fixture chunk table equals `load_chunks` in ids and "
        f"texts: {str(f1['m47_table_equals_load_chunks']).lower()}. `build_prompt` over all {f1['chunks']} chunks with the longest gold question "
        f"({f1['longest_question_id']}, {f1['longest_question_chars']} characters) is {n(f1['full_prompt_chars_longest_question'])} characters, about "
        f"{n(f1['full_prompt_tokens_estimate'])} tokens at qwen3.5:27b's median of {f1['qwen_chars_per_token_m47']} characters per token over M47's "
        f"calls (finding 3). At that rate the 8k budget would be {n(f1['illustrative_8k']['budget_chars'])} characters, of which the fixture block is "
        f"{f1['illustrative_8k']['block_fraction']}: the 8k cells are nearly `full` (the pilot measures r per length; F2 fixes B_L).",
    ]
    if f2g:
        parts = []
        for m, e in f2g["models"].items():
            parts.append(f"{m} (blob `{e['model_blob_sha256'][:12]}…`): context_length {n(e['context_length'])}, {e['full_kv_layers']} of "
                         f"{e['block_count']} layers keep a full-length KV cache ({e['kv_heads_on_full_layers']} KV heads, key length "
                         f"{e['key_length']}), about {n(e['f16_kv_bytes_per_token_full_layers'])} bytes of f16 KV per token, "
                         f"{e['f16_kv_gib_at_context']} GiB at {n(lc.CONTEXT)} tokens, weights {n(e['model_blob_bytes'])} bytes")
        lines.append(f"2. **Context limits, from GGUF metadata** (source: `{lc.GGUF_FILE}`, a committed extract of the model store's metadata; "
                     "not re-derivable from a clone: the extract re-derives only with the model store). " + "; ".join(parts) +
                     ". The judge never sees the long context. These are estimates; the pilot measures memory.")
    lines += [
        f"3. **Prefill, decode and prefix reuse** (source: M47's committed `{lc.M47_TRAJECTORIES}`, {n(f3['episodes'])} episodes and "
        f"{n(f3['calls'])} calls; timing and cache fields only). Median prefill over answer calls with no cached tokens: "
        f"{q3['median_prefill_tokens_per_s_uncached_answers']} tokens/s for qwen3.5:27b (n = {n(q3['n_prefill'])}) and "
        f"{g3['median_prefill_tokens_per_s_uncached_answers']} for gemma4:26b (n = {n(g3['n_prefill'])}); median decode "
        f"{q3['median_decode_tokens_per_s_answers']} and {g3['median_decode_tokens_per_s_answers']} tokens/s. Every rate comes from prompts of at "
        f"most {n(max(q3['max_prompt_tokens'], g3['max_prompt_tokens']))} tokens; rates at 32k to 128k are extrapolations the pilot measures. "
        f"`prompt_eval_cached_count` > 0 on {n(f3['calls_with_cached_tokens'])} of {n(f3['calls'])} calls. qwen3.5's largest restores: "
        + ", ".join(f"{r['cached']} of {r['prompt_tokens']} tokens ({r['prompt_eval_seconds']} s)" for r in q3["largest_restores"]) +
        f"; gemma4's largest restore is {g3['max_cached_tokens']} tokens, so gemma's long-prefix reuse is unevidenced and gemma is planned on the "
        f"no-reuse column. `prompt_eval_count` includes cached tokens. Without reuse, 4 lengths x 3 positions x 136 questions is "
        f"{n(f3['no_reuse_prompt_tokens_one_model'])} prompt tokens for one model, about {f3['no_reuse_hours_at_qwen_short_prompt_rate']} hours at "
        "qwen3.5:27b's short-prompt rate, before any long-context slowdown.",
        "4. **Server behaviour** (source: M47's kept server logs, outside the repository; the pilot re-records every line it relies on into "
        f"`{lc.PILOT_FILE}`). The host-RAM prompt cache is on by default (hence `LLAMA_ARG_CACHE_RAM=0`); context checkpoints sit at n_tokens - 1,024 "
        "and n_tokens - 4 under `-b 1024 -ub 1024` (hence the absolute reuse rule); a fit step may offload layers to the CPU instead of "
        "failing (hence the full-offload gate); gemma4:26b's server runs speculative decoding from a draft model that also prefills and holds KV. "
        "Lines relied on: " + "; ".join(f"\"{x}\"" for x in F["4_server_behaviour"]["lines_relied_on"]) + ".",
        f"5. **gemma4:26b with reasoning off** (source: M47's committed `{lc.M47_PILOT}`): `thinking` was non-empty on "
        f"{f5['thinking_nonempty_calls']} of {f5['calls']} calls; {f5['answer_empty_or_uncited']['count']} of {f5['answer_empty_or_uncited']['n']} "
        "answers were empty or uncited (gemma mostly put several tags in one bracket, which `CITE_RE` does not parse).",
        f"6. **Headroom** (source: `{f6['judge_file']}`, the answers `{f6['answers']}`, jury_v3's pre-staleness contexts, NOT the `rag` cell): "
        f"qwen3.5:27b reasoning off, single-shot: {f6['simple_factual_judge_correct']} of {f6['simple_factual_n']} simple_factual judged correct "
        f"({f6['simple_factual_exact_match']} by bounded exact match) and {f6['multi_step_judge_correct']} of {f6['multi_step_n']} multi-step. "
        f"Aggregation golds need up to {f6['aggregation_gold_files_max']} files, but RAG shows {f6['rag_shows']} chunks; in the other direction RAG "
        "applies staleness Tier 1 while full context shows the archived configs without mtimes.",
        f"7. **Distractor pool** (source: the pinned BEIR zips; rules under Protocol). SciFact: {n(sci['documents_seen'])} documents, "
        f"{n(sci['drops']['length'])} dropped by length, {n(sci['drops']['not_one_chunk'])} by the one-chunk rule, {n(sci['drops']['filter'])} by the "
        f"filter, leaving {n(sci['eligible'])} eligible ({n(sci['eligible_chars'])} characters; {n(sci['eligible_non_ascii'])} non-ASCII, at most "
        f"{n(sci['eligible_non_ascii_max_bytes'])} bytes). FiQA under the same rules: {n(fiqa['eligible'])} eligible of {n(fiqa['documents_seen'])} "
        f"({n(fiqa['drops']['length'])} by length, {n(fiqa['drops']['not_one_chunk'])} by the one-chunk rule, {n(fiqa['drops']['filter'])} by the "
        f"filter). The dev pilot's SciFact pool (filtered with dev corpus {dev['corpus']}'s own paths and golds): {n(dev['eligible'])} eligible. "
        "Short golds the filter cannot remove, in SciFact's length-eligible documents before the filter: "
        + ", ".join(f"'{k}' in {v}" for k, v in sci["short_gold_documents_length_eligible_prefilter"].items() if v) +
        "; the others in none. Counts per layout are in the layouts file.",
        f"8. **M47 is merged at `{F['8_m47_pieces']['m47_sha_merged']}`** (the m47-agent-loops tip on day 1; rule 3 of the brief's dependency "
        "section). The pieces M53 reuses are present: " + ", ".join(f"`{p}`" for p, ok in F["8_m47_pieces"]["present"].items() if ok) + ".",
        "9. **The parent's twin outcomes were on disk.** " + F["9_twin_rows_disclosure"]["twin_rows"] + ". Read: " + F["9_twin_rows_disclosure"]["read"]
        + ". Labels computed: " + F["9_twin_rows_disclosure"]["labels_computed"] + ". The implementation session (2026-11-26) also re-read M47's "
        "NOTES (the version the reviewers read; no answer-set verdict in it) and opened no M47 judge verdict file and no M47 success column.",
        "",
    ]
    decl = [
        "### Declared at F1 (implementation choices written in the milestone's notes before F1; none changes the bar)",
        "",
        "- **M47's modules are used read-only (the brief's declared fallback, on the coordinator's rule).** No file of M47's is edited on this "
        "branch. The freeze check is M53's own (`long_context.freeze_problems` over `bench/prereg/long_context.md` and "
        "`long_context.freeze.json`). The answer cap is kept without editing M47: `long_context_run.Client`, a subclass of M47's `MeteredClient`, "
        "adds `num_predict: 1024` to an answer call's options in place before the request is sent, so the stored record shows the options as "
        "sent; the flush, the unload and the memory probe never carry it.",
        "- **Where the runner lands:** F1 holds the constants, the pool, filter, layout and draw code, `--design`, the GGUF extract and their tests. "
        "The runner (`app/eval/long_context_run.py`) and the Slurm scripts land in later commits that descend from F1 with this file unchanged, "
        "before any M53 model call; the pilot refuses unless `freeze_problems(..., \"F1\")` is empty.",
        "- **Filter specifics:** \"any fixture path\" is a case-insensitive substring match of each fixture file path; \"any gold answer of at "
        "least 4 characters that contains a digit, `_` or `/`\" covers the whole gold answer and each of its parts (split on `;` then `,`), "
        "stripped, case-insensitive. Short golds are the gold values (whole or part) that rule cannot remove, counted with word boundaries.",
        "- **Eligibility order:** length (rendered characters), then one chunk (`file_chunks(\"library/<source>-<docid>.md\", text)` is one chunk "
        "with bytes 0 to the file's length), then the filter; a dropped document is counted at its first failing step, and the filter's "
        "per-rule matches are counted over the documents it dropped.",
        f"- **Sizing question:** k_L uses the longest gold question by characters (fixture {f1['longest_question_id']}); dev layouts use the dev "
        "corpus's longest. A prompt's length does not depend on the block's position (Source numbers run 1 to n in every order), so one k_L "
        "serves the three positions. j_L counts each distractor's characters as its chunk text's length.",
        "- **The `rag` cell shows up to 8 units:** the top 8 of `search(question)` after `prefer_current`, which can drop superseded chunks, "
        "so some questions show fewer; `n = len(shown)` gives the same prompt as M47's `n = 8`.",
        "- **reissue_draw:** categories in the order aggregation, comparative, conditional, multi_hop, staleness, exact_path, semantic; "
        "`rng = RandomState(5310 + i)`; `rng.choice(7, 2, replace=False)` gives two categories in drawn order; then `rng.choice(n_c)` over each "
        "category's questions in gold order; then `rng.choice(80)` over the simple_factual questions in gold order.",
        "- **Pilot B's questions:** the first three questions of dev corpus 201 in gold order; the cold re-issue after the second flush is the "
        "third question (its first reply was warm), so its byte identity compares warm against cold. Pilot A's three `full` re-issues are the first "
        "three of pilot A's questions in its order, each after a flush.",
        "- **The `rag` units** are built on a CPU from M47's committed search cache through M47's `SearchProxy` and `shared_search` over "
        "`load_chunks(fixture)`, mapped by chunk id to M47's chunk table.",
        "",
        "### The verdict ids (49, in the bar's table order)",
        "",
        "| id | A minus B | model | population | role | sign-flip units |",
        "|---|---|---|---|---|---|",
    ]
    decl += [f"| {v['id']} | `{v['a']}` − `{v['b']}`{' (content-only)' if v['metric'] == 'content_only' else ''} | {v['model']} | {v['population']} | "
             f"{v['role']} | {v['units']} |" for v in lc.VERDICTS]
    decl.append("")
    return "\n".join(lines) + "\n", "\n".join(decl) + "\n"


def f2_section(pilot: dict[str, Any], layouts: dict[str, Any], notes: tuple[str, ...] = ()) -> str:
    """The section F2 appended ("Pilot-decided values"), from the pilot file's f2 block and per-model summaries, the
    layouts file and the generation tasks (job sizing)."""
    from app.eval.long_context_run import TASKS

    f2 = pilot["f2"]
    cells_sha = hashlib.sha256(json.dumps(layouts["cells"], sort_keys=True).encode()).hexdigest()
    models = sorted({e["model"] for e in pilot["models"].values()})
    out = ["", "## Pilot-decided values (F2; appended once, nothing above changed)", "",
           f"Read by code from `{lc.PILOT_FILE}` (dev corpus {lc.DEV_CORPUS} only; pilot commit(s) "
           + ", ".join(sorted({s['commit'][:12] for e in pilot['models'].values() for s in e['segments'] if s.get('commit')})) + "; lanes "
           + ", ".join(sorted({e["lane"] for e in pilot["models"].values()})) + ") and "
           f"`{lc.LAYOUTS_FILE}` (computed on a CPU from the seeds and these budgets before any fixture call).", "",
           "**Characters per token and the budgets.** r_Q,L is the median characters per token of qwen3.5:27b's padded dev prompts at L "
           "(server `prompt_eval_count`, pooled over its lanes); B_L = floor(0.98 x L x r_Q,L), then the fit check for every piloted model "
           "(t_M,L the largest tokens per character of M's padded dev prompts at L).", "",
           "| L | r_Q,L | initial B_L | re-sizes | B_L | " + " | ".join(f"tokens {m}" for m in models) + " |",
           "|---|---|---|---|---|" + "---|" * len(models)]
    for L in lc.LENGTHS:
        b = f2["budgets"][L]
        out.append(f"| {L} | {b['r']} | {b['initial']:,} | {b['resizes']} | {b['budget']:,} | "
                   + " | ".join(f"{b['fit'][m]['tokens']:,} (t {b['fit'][m]['t']})" if (b["fit"].get(m) or {}).get("tokens") else "n/a" for m in models) + " |")
    out += ["", f"**Layouts.** sha256 of the layouts file's `cells` (canonical JSON): `{cells_sha}`. k_L and j_L per cell:", ""]
    out += [f"- `{c}`: k {v['k']}, j {v['j']}, {v['prompt_chars_longest_question']:,} characters with the longest question" for c, v in layouts["cells"].items()]
    out += ["", "**Per (model, lane): eligibility and projection.**", ""]
    for k, e in f2["lanes"].items():
        el = e["eligibility"]
        out.append(f"- {k} ({e['gpu']}): full offload at C {el['full_offload_at_C']}; cold 128k prefill max {el['cold_128k_prefill_s_max']} s; fit check "
                   f"{el['fit_check']}; eligible {el['eligible']}; projected {e['projected_total_hours']} GPU-hours (within budget {e['within_budget']}).")
    out += ["", "**Per model: cold gate, prefix reuse, host-RAM cache line, the lane chosen by the brief's order, drops, terminal rule, job sizing.**", ""]
    for m, d in f2["models"].items():
        ch = d["lane_choice"]
        key = lc.MODEL_KEY[m]
        sizing = ", ".join(f"{t}: {', '.join(cells)}" for (k, t), cells in TASKS.items() if k == key)
        out.append(f"- **{m}**: cold gate {'passes' if d['cold_gate'] else 'FAILS (the unload remedy is mandatory)'}; host-RAM cache line "
                   f"{'present: the unload remedy is mandatory' if d['cache_ram_line'] else 'absent'}; reuse works at "
                   + (", ".join(L for L, ok in d["reuse"].items() if ok) or "no length")
                   + f"; lane choice {ch.get('status') or ch['lane'] + ' (rule step ' + ch['rule_step'] + ')'}"
                   + (f"; projected {ch['projected_hours']} of {ch['budget_hours']} GPU-hours; drops {ch['drops'] or 'none'}; terminal rule "
                      f"{ch['terminal_rule'] or 'not needed'}" if not ch.get("status") else "")
                   + f"; empty or uncited on pilot A {d['format_empty_or_uncited']}; tasks ({LIMITS[key]} each) {sizing}.")
    out.append(f"- qwen3.5:27b's empty-or-uncited rate above 0.20 (the stop rule): {f2['qwen_format_stop']}.")
    for note in notes:
        out.append(f"- {note}")
    out.append("")
    return "\n".join(out)


def prereg_problems(root: Path) -> list[str]:
    """Each computed part of the committed prereg against its rebuild from the committed files (byte for byte)."""
    text = (root / lc.PREREG).read_text(encoding="utf-8")
    design = json.loads((root / lc.DESIGN_FILE).read_text())
    head, decl = f1_parts(design)
    out = []
    cells_at = text.index("\n## The conditions (cells)\n") + 1
    if text[:cells_at] != head:
        out.append("the header and findings do not rebuild from the design file")
    d0 = text.find("### Declared at F1")
    d1 = text.find("## Leakage risks", d0)
    if d0 < 0 or text[d0:d1] != decl:
        out.append("'Declared at F1' and the verdict-id table do not rebuild from the code")
    f2_at = text.find("\n## Pilot-decided values")
    if f2_at < 0:
        out.append("the F2 section is missing")
    else:
        pilot = json.loads((root / lc.PILOT_FILE).read_text())
        layouts = json.loads((root / lc.LAYOUTS_FILE).read_text())
        if text[f2_at:] != f2_section(pilot, layouts):
            out.append("the F2 section does not rebuild from the pilot and layouts files")
    if lc.bar_sha256(text) != lc.BAR_SHA256:
        out.append("the bar section's sha256 is not BAR_SHA256")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    if args.check:
        probs = prereg_problems(project_root())
        print("prereg check:", "OK" if not probs else "; ".join(probs))
        return 1 if probs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
