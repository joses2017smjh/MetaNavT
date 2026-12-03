# Pre-registration, M53: long context against RAG, and context rot with distractors

Frozen at F1, before any M53 model call. `bench/prereg/long_context.freeze.json` records F1 and F2 in later commits.
F2 appends one section, "Pilot-decided values", and changes nothing above it; after F2 this file never changes
(a re-size after an input cut is an entry in `bench/prereg/long_context.decisions.json`, not an edit here).

The section "The declared bar" below is the brief's, byte for byte: its sha256 is `31bd0dff4e7d85f42e6783af8718a71ee26ad350016aaa3a9f41f377b54d5ae8`, recorded in the
milestone's notes on 2026-11-26 before any M53 code, pre-registration or run existed. `tests/eval/test_long_context.py`
extracts it between the two headings and compares the hash with `BAR_SHA256` in `app/eval/long_context.py`.

Every number in the findings below is quoted from `bench/results/long_context_design.json` (`make bench-long-context-design`),
which recomputes it from the named source. Where the brief's design-time reads differ from the file, the file wins.

## Findings before design (read during design and review, so not blind)

1. **The corpus is tiny** (source: the fixture, `load_chunks`, `build_prompt`, the gold file). Fixture v1 is 61 files and 12,764 bytes; the largest file is 430 bytes. The index cuts it into 71 chunks; files with several chunks: `results/ablation.csv`, `src/dinov2_encoder.py`, `src/fusion.py`. M47's fixture chunk table equals `load_chunks` in ids and texts: true. `build_prompt` over all 71 chunks with the longest gold question (q107, 111 characters) is 16,454 characters, about 6,481 tokens at qwen3.5:27b's median of 2.539 characters per token over M47's calls (finding 3). At that rate the 8k budget would be 20,383 characters, of which the fixture block is 0.807: the 8k cells are nearly `full` (the pilot measures r per length; F2 fixes B_L).
2. **Context limits, from GGUF metadata** (source: `bench/results/long_context_gguf.json`, a committed extract of the model store's metadata; not re-derivable from a clone: the extract re-derives only with the model store). qwen3.5:27b (blob `c7e0e920a094…`): context_length 262,144, 16 of 64 layers keep a full-length KV cache ([4] KV heads, key length 256), about 65,536 bytes of f16 KV per token, 10.0 GiB at 163,840 tokens, weights 16,547,399,008 bytes; gemma4:26b (blob `a8bdd07a49b8…`): context_length 262,144, 5 of 30 layers keep a full-length KV cache ([2] KV heads, key length 512), about 20,480 bytes of f16 KV per token, 3.12 GiB at 163,840 tokens, weights 17,074,419,072 bytes; qwen3.5:122b (blob `93c83617a405…`): context_length 262,144, 12 of 48 layers keep a full-length KV cache ([2] KV heads, key length 256), about 24,576 bytes of f16 KV per token, 3.75 GiB at 163,840 tokens, weights 81,370,024,480 bytes; gpt-oss:120b (blob `a5b03e4c678e…`): context_length 131,072, 36 of 36 layers keep a full-length KV cache ([8] KV heads, key length 64), about 73,728 bytes of f16 KV per token, 11.25 GiB at 163,840 tokens, weights 65,369,800,832 bytes. The judge never sees the long context. These are estimates; the pilot measures memory.
3. **Prefill, decode and prefix reuse** (source: M47's committed `bench/results/agent_loops.trajectories.jsonl.gz`, 5,576 episodes and 7,709 calls; timing and cache fields only). Median prefill over answer calls with no cached tokens: 701.6 tokens/s for qwen3.5:27b (n = 3,898) and 2436.9 for gemma4:26b (n = 194); median decode 23.0 and 131.8 tokens/s. Every rate comes from prompts of at most 5,745 tokens; rates at 32k to 128k are extrapolations the pilot measures. `prompt_eval_cached_count` > 0 on 1,716 of 7,709 calls. qwen3.5's largest restores: 1099 of 1103 tokens (0.138 s), 1099 of 1103 tokens (0.126 s), 997 of 1059 tokens (0.322 s); gemma4's largest restore is 173 tokens, so gemma's long-prefix reuse is unevidenced and gemma is planned on the no-reuse column. `prompt_eval_count` includes cached tokens. Without reuse, 4 lengths x 3 positions x 136 questions is 96,927,744 prompt tokens for one model, about 38.4 hours at qwen3.5:27b's short-prompt rate, before any long-context slowdown.
4. **Server behaviour** (source: M47's kept server logs, outside the repository; the pilot re-records every line it relies on into `bench/results/long_context_pilot.json`). The host-RAM prompt cache is on by default (hence `LLAMA_ARG_CACHE_RAM=0`); context checkpoints sit at n_tokens - 1,024 and n_tokens - 4 under `-b 1024 -ub 1024` (hence the absolute reuse rule); a fit step may offload layers to the CPU instead of failing (hence the full-offload gate); gemma4:26b's server runs speculative decoding from a draft model that also prefills and holds KV. Lines relied on: "prompt cache is enabled, size limit: 8192 MiB"; "idle slots will be saved to prompt cache upon starting a new task"; "created context checkpoint"; "common_fit_a: fitting params to device memory"; "offloaded N/N layers to GPU"; "--spec-type draft-mtp --spec-draft-n-max 3".
5. **gemma4:26b with reasoning off** (source: M47's committed `bench/results/agent_loops_pilot.json`): `thinking` was non-empty on 0 of 323 calls; 26 of 240 answers were empty or uncited (gemma mostly put several tags in one bracket, which `CITE_RE` does not parse).
6. **Headroom** (source: `bench/results/jury_v3_judge_gpt-oss-120b.json`, the answers `bench/results/jury_v3_answers_qwen3.5-27b_think-off.json`, jury_v3's pre-staleness contexts, NOT the `rag` cell): qwen3.5:27b reasoning off, single-shot: 80 of 80 simple_factual judged correct (80 by bounded exact match) and 20 of 34 multi-step. Aggregation golds need up to 16 files, but RAG shows 8 chunks; in the other direction RAG applies staleness Tier 1 while full context shows the archived configs without mtimes.
7. **Distractor pool** (source: the pinned BEIR zips; rules under Protocol). SciFact: 5,183 documents, 3,506 dropped by length, 0 by the one-chunk rule, 39 by the filter, leaving 1,638 eligible (1,580,744 characters; 305 non-ASCII, at most 1,213 bytes). FiQA under the same rules: 45,961 eligible of 57,638 (11,635 by length, 0 by the one-chunk rule, 42 by the filter). The dev pilot's SciFact pool (filtered with dev corpus v0201's own paths and golds): 1,639 eligible. Short golds the filter cannot remove, in SciFact's length-eligible documents before the filter: '1' in 264, '2' in 223, '3' in 193, '4' in 132, '5' in 137, '6' in 86, '8' in 59, '9' in 34, '43' in 6, '46' in 4, '47' in 7, '48' in 7, '52' in 4, '53' in 4, '54' in 4, 'yes' in 2, 'clip' in 2; the others in none. Counts per layout are in the layouts file.
8. **M47 is merged at `e163d3cfcd68de0b4fab33080f9573e09ebd0696`** (the m47-agent-loops tip on day 1; rule 3 of the brief's dependency section). The pieces M53 reuses are present: `app/eval/agent_loops.py`, `app/eval/agent_loops_run.py`, `bench/results/agent_loops.search_cache.json.gz`, `bench/results/agent_loops.chunks.json.gz`, `bench/results/agent_loops_answers/sanity_verbatim.jsonl`.
9. **The parent's twin outcomes were on disk.** qwen3.5:27b single-shot trial-0 rows for all 136 fixture questions (temperature 0, seed 0, reasoning off, the top 8 of the same search cache, n = 8): the twin of the `rag` cell, differing only in the server context and the answer cap. Read: timing and cache statistics only, by the design, review and finalization sessions; one row's citation checks printed (q001); M47's NOTES (failure-kind and export counts, judge gate figures); this command reads timing and cache fields only. Labels computed: none: no exact-match or judge label of the twin rows was computed before the bar's hash was recorded or by this command. The implementation session (2026-11-26) also re-read M47's NOTES (the version the reviewers read; no answer-set verdict in it) and opened no M47 judge verdict file and no M47 success column.

## The conditions (cells)
**One source unit everywhere.** Every prompt is `build_prompt(question, shown, n=len(shown))`. A unit of `shown` is one of these:
- a fixture chunk: one of the 71, with the text M47's chunk table holds, the text RAG shows;
- a distractor document: one `.md` file of the padded corpus, which is exactly one chunk.

**The fixture block** is all 71 fixture chunks in index order (path, then start byte), always contiguous and in that order.

**Gold position.** Position means where the whole fixture block sits among the distractors. Gold sources are never placed per question.
- So within one cell every question shares the same context prefix, and only the question line differs. That is what makes prefix reuse possible.
- Each question's gold depth is recorded as data: the character offset of its first and last `relevant_paths` source, over the prompt's length.

| Cell | `shown` |
|---|---|
| `rag` | the top 8 of `search(question)` over fixture v1, from M47's search cache: M47's `single-shot` context, with staleness Tier 1 applied. NOT the committed jury_v3 context, which was pre-staleness (M47 finding 4) |
| `full` | the fixture block alone |
| `full-cold` | `full`'s 136 prompts re-issued after the `full` cell, each after a flush, so each reply is cold (Protocol). Never replaces a `full` reply |
| `pad-L-start` | the fixture block, then distractors D[0:k_L] |
| `pad-L-mid` | D[0:j_L], the fixture block, then D[j_L:k_L]. j_L is the first index at which the characters before the block reach half of the distractor characters |
| `pad-L-end` | D[0:k_L], then the fixture block |
| `rag-L` (control) | the top 8 of `search(question)` over a padded corpus: fixture v1 plus D[0:k_L] as files `library/scifact-<docid>.md`. Same search function and staleness. Position does not apply |
| `pad-128k-mid-seedB` | `pad-128k-mid` with a second SciFact draw, disjoint from D[0:k_128k] (seed 5301) |
| `pad-128k-mid-fiqa` | `pad-128k-mid` with FiQA documents (seed 53), path `library/fiqa-<docid>.md` |

- L ∈ {8k, 32k, 64k, 128k} is the nominal prompt length in qwen3.5:27b's tokens.
- k_L is the largest prefix of the seeded order D whose prompt, with the longest gold question, fits the character budget B_L fixed at F2 (Protocol, "Sizing").
- The distractor sets are nested (D[0:k_8k] ⊂ … ⊂ D[0:k_128k]), so lengths differ only by added off-topic text, and positions differ only in where the block sits.
- `pad-L-avg` is not a run. It is each question's mean success over the three positions of L, used by the decay rows.
- At 8k the fixture block is about 80% of the prompt (finding 1), so the 8k cells are nearly `full` and position is barely defined there. 8k positions run (`pad-8k-avg` needs them), but no position verdict is read at 8k.
- `full-cold` runs for Q and G. Only Q's has a verdict row (S0).
- Tests:
  - each `rag` source's tag and text appear byte-identically in that question's `full` prompt. The `Source i` numbers differ, so whole lines are not compared;
  - `n == len(shown)` in every stored prompt;
  - in every padded prompt the fixture block's 71 tags appear contiguously and in index order, at the declared position.

## Pre-registration and freeze (M47's pattern)
- **Today (finalization, 2026-11-26), before any M53 code or run:**
  - `milestones2/m53/NOTES.md` records the sha256 of this brief's section "The declared bar". The section runs from the line `## The declared bar` up to, not including, the line `## Protocol`, as UTF-8 bytes with LF line ends.
  - The section includes the verdict table and the decision table.
  - NOTES gives the command that computes the hash.
- **F1, before any M53 model call:**
  - `bench/prereg/long_context.md` holds:
    - first, the findings (with the same numbering, because the bar cites findings 6 and 9, and quoting the design file's numbers) and the cells;
    - then the bar section, byte-identical to the brief's and followed directly by a line `## Protocol`. A test extracts the section by the same two headings and compares its sha256 with the constant `BAR_SHA256` in `long_context.py`, which equals the value in NOTES;
    - under `## Protocol`: the seeds, the eligibility and filter rules, the re-issue draw, the request settings, the failure rules and the re-size formula, the pilot's rules, the lanes, the drop ladder and the terminal rule.
  - `bench/results/long_context_design.json`: `--design`, CPU, outcome-free.
  - `bench/results/long_context_gguf.json`: the committed GGUF extract (finding 2).
  - **The not-blind rule up to F1.** Until F1, M53 sessions do not open M47's judge verdict files on answer sets, or the success columns of M47's results file. Any such read, and any M47 verdict file read for another reason, is listed in `not_blind` with what was read.
- **The pilot** runs on dev corpora at F1's code. Its summary, `bench/results/long_context_pilot.json`, is committed at F2.
- **F2** appends a "Pilot-decided values" section and changes nothing above it:
  - r_Q,L per length, then the budgets B_L (after the fit check) and the layouts' sha256;
  - prefix reuse and the cold gate per model, and so each model's lane, any declared drops and the terminal rule's outcome;
  - job sizing.

  It also commits `bench/results/long_context_layouts.json`, the fixture layouts computed on CPU from the seeds and B_L, before any fixture call.
- **After F2, the prereg file never changes.** A re-size after an input cut (Protocol, failure rules) is not an edit of the prereg. It is a mechanical entry in `bench/prereg/long_context.decisions.json`, the formula declared at F1 applied to F2's B_L, together with a recomputed and recommitted layouts file. `--check` verifies:
  - each entry equals the formula applied to F2's values;
  - each entry carries its trigger record;
  - the layouts equal the function of the seeds and the effective B_L.
- **Enforcement.**
  - Fixture, preflight and judge jobs refuse to run unless HEAD descends from F2 with the prereg file byte-identical (`freeze_problems(…, prereg=…, freeze_file=bench/prereg/long_context.freeze.json)`).
  - The header records F1, F2, the prereg sha256, `BAR_SHA256` and the `sacct` submit time of the first fixture job.
  - `--check` and a test verify all of these.

## The declared bar (written before any M53 output existed; sha256 recorded in m53/NOTES.md on 2026-11-26; copied byte for byte into the F1 prereg)
**Dataset and split.**
- Fixture v1, all 136 gold questions: 80 simple_factual, plus aggregation 10, comparative 8, conditional 8, multi_hop 8, staleness 8, exact_path 8 and semantic 6.
- Nothing is selected or tuned on fixture v1:
  - the prompt is the committed one;
  - the layouts and the re-issue draws come from seeds;
  - the only data-driven choices (F2) come from dev corpora.

  So the whole fixture is the test set, and there is no tune half.
- Dev corpora 201 and 202 serve the pilot only and appear in no verdict.
- SciFact and FiQA contribute documents only. No BEIR query or qrel is read.

**Success (per answer, single greedy decode).**
- `correct` under this label rule, on the raw reply:
  - **simple_factual:** bounded exact match, `exact_match_label(strip_citations(raw), gold, bounded=True) == "correct"`;
  - **the other 56 questions:** the gated judge's correctness verdict. This follows M47, because bounded exact match under-credits paraphrase on single-value multi-step golds (M47 finding 6).
- `partial` counts 0.
- **Both label rules credit over-inclusion.** Bounded exact match counts the gold wherever it stands alone in the answer, so an answer listing several candidate values that include the gold passes. The judge credited M47's over-inclusion set (M47 NOTES; that judge file is outside git). M53's gate 2 measures the judge's rate in M53's own file, and each cell reports its over-inclusion count.
- **Failures score 0 and stay in the denominator:**
  - an empty reply;
  - an uncited answer (no valid tag by `cited_answer` against `shown`);
  - NOT IN SOURCES alone (wrong by rule);
  - an answer call that ended at its cap (`done_reason` "length"), whose generation filled the context, or that only the server log flags (`log_only`).
- **Never a 0** (Protocol, failure rules):
  - an input cut by the server, which is a configuration defect;
  - a client timeout, which is re-run once at a longer timeout and is a configuration defect if it recurs. With the 1,024-token answer cap, decode is bounded, so a timeout can only be prefill time. Prefill time grows with L, so scoring a timeout 0 would manufacture decay.
- **Guard columns** (reported per cell, not in the bar):
  - bounded exact match on the non-simple single-value golds, and its agreement with the judge;
  - the judge's agreement with bounded exact match on simple_factual, on Q's judged simple_factual sets (`rag`, `full` and the three `pad-128k-*` cells). This shows any judge drift with prompt length.

**Primary verdicts (two, both qwen3.5:27b with reasoning off; declared before any run):**
- **V0, can full context replace RAG on this corpus:** `full` minus `rag`, success over the 136 questions.
- **V1, context rot:** `pad-128k-avg` minus `full`, success over the 136 questions.
- **V0 and V1 are separate claims,** each at 95%, not corrected for each other. No generated text states them as one joint conclusion.

**Interval and words.**
- **The interval.** A paired percentile bootstrap. There is one index matrix per population: `resample_indices(n)` (2000 resamples, seed 0, `RandomState`) for each population size n, shared by every comparison and every model within that population:
  - n = 136 for the 136-question rows;
  - n = 80 for the C and XC rows, and for every row under the level-3 judge fallback;
  - each category's own n for the per-category `mean_ci` intervals.
- **The word** comes from the raw bounds (M46's `verdict_word`), and every reader (README, evidence, PLAN test, `--check`) uses the stored word:
  - "above zero" when lo > 0 strictly;
  - "below zero" when hi < 0 strictly;
  - "covers zero" otherwise. A bound of exactly 0.0 covers zero.
- **The exact test on every row.** Each of the 49 rows stores M47's exact two-sided sign-flip p, `sign_flip_p(deltas, units)`, with the units given in the verdict table, and the counts of questions with a positive, negative and zero delta.
- **A difference is "established"** only when two conditions hold:
  - the word is "above zero" or "below zero";
  - `sign_flip_p` ≤ 0.05, with the observed mean delta in the word's direction.

  Otherwise a directional word reads "the interval excludes zero but the exact sign-flip test does not (p = …): not established". The stored word stays as computed. The results file stores `established` and the reading sentence beside it.
- **Why both tests.** The percentile bootstrap is anti-conservative when most per-question deltas are zero (M47's committed simulation). A handful of flipped answers, all in one direction, can move its interval off zero while the exact sign-flip p stays above 0.05. `--design` stores a worked example of this as `power_example`.

**Margins and readings.**
- **A margin is declared because "covers zero" is not "ties".** δ = 0.05 in mean success, about 7 of 136 questions. It is a stated judgement, not derived from data. Margin readings are not gated by the sign-flip p, which tests a zero null.
- **The V0 margin cross-check.** V0, S0, G0 and X0 compare two binary scores per question. Each also stores Newcombe's paired score interval (method 10), computed on CPU from the discordant counts.
- **The decision table.** Rows V0, S0, G0 and X0 use the V0 column; V1, G1 and X1 use the V1 column. A row's first reading comes from its word and p; the margin reading is added only where stated. Only V0 and V1 are the bar. The other rows carry their exploratory or sensitivity label in every sentence.

| Word | sign-flip p | V0 column (`full` − `rag`) | V1 column (`pad-128k-avg` − `full`) |
|---|---|---|---|
| above zero | ≤ 0.05 | "full context answers more questions than RAG: Δ [lo, hi], p = …" (a win). No margin reading | "padding raised success: Δ [lo, hi], p = …", reported as found. No margin reading |
| below zero | ≤ 0.05 | "full context answers fewer questions than RAG: Δ [lo, hi], p = …" (a loss). No margin reading. This takes precedence: an established loss is never also read as "can replace" | "context rot detected: Δ [lo, hi], p = …". No margin reading |
| above or below zero | > 0.05 | "the interval excludes zero but the exact sign-flip test does not (p = …): not established", then the margin reading | the same sentence, then the margin reading |
| covers zero | any | "no difference established: Δ [lo, hi], p = …" (a tie), then the margin reading | "no decay established: Δ [lo, hi], p = …", then the margin reading |

- **V0 margin reading:**
  - "full context can replace RAG here (no worse than −0.05 at 95%)" only if the bootstrap lo > −0.05 AND the Newcombe lower bound > −0.05;
  - otherwise "replacement not shown: a loss up to |m| is not excluded", where m is the lower of the two bounds.
- **V1 margin reading:**
  - "no decay beyond 0.05 at 128k (bootstrap bound)" only if lo > −0.05;
  - otherwise "a decay up to |lo| is not excluded".
  - No score interval applies to the mean of three positions, so this reading rests on the bootstrap alone, and says so.
- **Beside every margin reading,** both cells' over-inclusion counts are printed.
- **V0's sentence also carries:**
  - the +/−/0 counts for the aggregation questions (10) and the staleness questions (8), when the row's population includes them;
  - the fixture's size in prompt tokens, from the design file.

  Two known asymmetries point in opposite directions (finding 6), so a V0 tie can be two effects cancelling, and the reader sees both.
- **Rows without a reading column** (D, R, P, B, T, C, XD, XP and XR) store the word, the counts, the sign-flip p and `established`. Generated text may call any of their differences established only under the rule above, and gives them no margin sentence.
- **The words "a win", "a loss" and "tie"** are used only as the table assigns them.
- **A test bans these phrases** in any generated text, README block, evidence row or PLAN row outside the decision table's rules: "can replace", "context rot detected", "no decay beyond", "answers fewer", "answers more", "padding raised", "a win" and "a loss". It also bans, everywhere, "lost in the middle" and any sentence that names a position as better or worse. The P rows are uncorrected exploratory comparisons.

**Power, stated without a number.** With one binary decode per question and most per-question deltas zero, the interval is wide and the bootstrap is anti-conservative near the ceiling. Ties are likely, and a tie is not evidence of equivalence: only the margin readings say that, and they are weaker than their 95% suggests when few questions are discordant. The sign-flip rule above keeps a handful of flipped answers from reading as a finding.

**The declared verdict list.**
- N = 49, fixed now, and kept at 49 whatever is dropped. A row that does not run reads "not run" with its reason, and an unfinished cell reads "incomplete: not computed", never imputed.
- Q = qwen3.5:27b reasoning off, G = gemma4:26b reasoning off, X = qwen3.5:122b reasoning off.
- Units: 1 when both sides are single binary scores per question; 3 when either side is a mean of three positions.

| Ids | A minus B | Models | Population | Role | Count | Sign-flip units |
|---|---|---|---|---|---|---|
| V0 | `full` − `rag` | Q | 136 | **primary** | 1 | 1 |
| V1 | `pad-128k-avg` − `full` | Q | 136 | **primary** | 1 | 3 |
| S0 | `full-cold` − `rag` | Q | 136 | sensitivity (cache state: V0 with every `full` reply cold) | 1 | 1 |
| D | `pad-L-avg` − `full`, L = 8k, 32k, 64k | Q, G | 136 | exploratory (decay curve) | 6 | 3 |
| R | `pad-L-avg` − `rag-L`, all four L | Q, G | 136 | exploratory (long context against RAG over the same haystack) | 8 | 3 |
| P | `pad-L-start` − `pad-L-end` and `pad-L-mid` − `pad-L-end`, L = 32k, 64k, 128k | Q, G | 136 | exploratory (position) | 12 | 1 |
| B | `rag-128k` − `rag` | Q, G | 136 | exploratory (RAG under padding) | 2 | 1 |
| T | `pad-128k-mid-seedB` − `pad-128k-mid`; `pad-128k-mid-fiqa` − `pad-128k-mid` | Q | 136 | sensitivity (distractor draw; distractor corpus) | 2 | 1 |
| C | V0 and V1 recomputed content-only: bounded exact match on `strip_citations(raw)`, ignoring citation validity (truncations still fail) | Q, G | 80 simple_factual | sensitivity (citation format against rot) | 4 | 1 (V0), 3 (V1) |
| G0, G1 | as V0 and V1 | G | 136 | exploratory (second family) | 2 | 1, 3 |
| X0, X1 | as V0 and V1 | X | 136 | exploratory (scale point, stretch) | 2 | 1, 3 |
| XD | `pad-L-avg` − `full`, L = 8k, 32k, 64k | X | 136 | exploratory | 3 | 3 |
| XP | `pad-128k-start` − `pad-128k-end`, `pad-128k-mid` − `pad-128k-end` | X | 136 | exploratory | 2 | 1 |
| XC | V0 and V1 content-only | X | 80 | sensitivity | 2 | 1, 3 |
| XR | `pad-128k-avg` − `rag` | X | 136 | exploratory | 1 | 3 |

- **Labels.** Every row except V0 and V1 carries "exploratory (or sensitivity): one of 49 declared comparisons, not corrected for multiplicity" in the results file and the README. 49 is generated from the list's length. In PLAN.md the label is written in words, because the PLAN test rejects digits outside code spans.
- **Descriptive only (no verdict word):**
  - success with `mean_ci` per cell;
  - per-category tables (n = 6 to 80);
  - success against gold depth;
  - the 8k position rows;
  - the distractor-citation rate;
  - the count of replies citing the prompt's example tag `[configs/run_047.yaml:0-255]`, which is invalid in every cell because the real chunk is 0-256;
  - the lenient-citation column (Protocol);
  - content-only success over all 136 questions (Q and G), from the labelled export of uncited answers;
  - warm-against-cold flips on `full` (Q and G): bytes on all 136, and labels (Q on all 136, G on the 80 simple_factual), each a count with a Wilson 95% interval;
  - the determinism count per padded cell;
  - byte identity of Q's `rag` replies against M47's twin rows (finding 9), computed after F2 from bytes only.

**The generated answer to "do we still need RAG?"** One paragraph per model, from V0 (or G0, X0), V1 (or G1, X1), the R row at 128k and the cost ratios, by the rules above and nothing else:
- the input tokens per question of `pad-128k-*` over `rag`;
- cold time to first token of `pad-128k-*` over `rag`;
- warm time to first token of `pad-128k-*` over `rag`.

Each sentence names which inputs are primary and which exploratory. The paragraph states V0's and V1's readings as two separate sentences, never one joint conclusion.

**The judge's validity, in M53's own judge file** (`bench/results/long_context_judge_gpt-oss-120b.json`, `judge_stored`, `--no-pairs`):
1. Gate 1, re-run in the file: jury_v2's 160 calibration answers, kappa ≥ 0.6.
2. Gate 2: M47's four sanity sets judged in the same file, read by `gate2`. It requires binary kappa ≥ 0.6, and at most floor(n_truncated / 10) truncated golds labelled correct. The over-inclusion rate is computed in this file and reported, not gated.
3. Fallback order (`judge_plan`):
   - level 1: gpt-oss:120b;
   - level 2: gemma4:26b judges the qwen sets and qwen2.5:7b (old store, 0.34.3) judges the gemma sets, each gated in its own file. Only within-model verdicts are published;
   - level 3: no judge. The bar's population becomes the 80 simple_factual questions (bounded exact match). `bar_population` and `bar_label_rule` in the header say so, and the label "judge failed its gates; a smaller population" is printed.
4. `family()` is checked on every verdict read: no answer is labelled by a judge of its own family. Verdicts are never copied from M47's judge file.

## Protocol
**Models, exact pins** (Ollama 0.40.16, `mnt_work/ollama-2026/bin/ollama`, store `mnt_work/ollama/models-2026`; each run refuses a tag whose `/api/tags` digest differs):
- **qwen3.5:27b**, manifest `64ae5b1d651f…` (model blob `c7e0e920a094…`, params blob `9371364b27a5…`), Q4_K_M, `think: false`. The primary.
- **gemma4:26b**, `001e5dafc3c7…` (blob `a8bdd07a49b8…`; params `2365fbb6d97b…`, which carries `draft_num_predict` 3; draft model blob `491f38afe0eb…`), `think: false`.
  - Declared now: M47's pilot showed the flag honoured. Reasoning on is not run, because at 128k prompts its 15k-token reasoning tails (M42) would dominate both time and context.
  - Both generators therefore run in one mode, so the comparison is about reading, not reasoning.
  - Gemma runs with Ollama's default speculative decoding. The header records the draft settings (from the server command line) and the server log's draft acceptance counts per job.
  - Gemma's tag-format failures (finding 5) are measured, not fixed. Its C rows and a descriptive lenient-citation column show how much of any decay is tag copying. That column splits a bracket holding several comma-separated tags and validates each against `shown`.
- **qwen3.5:122b** (stretch), `8b9d11d807c5…` (blob `93c83617a405…`), `think: false`, H200 only.
- **Judge gpt-oss:120b**, `714d86958b6e…`: the committed judge request (temperature 0, seed 0, no `think` key), context 8192, `-c 16` with `LLAMA_ARG_THREADS=16` from its first segment.
- For documentation only, the HF repositories at the revisions M47 pinned: `Qwen/Qwen3.5-27B@81a287ca…`, `google/gemma-4-26B-A4B-it@4d7ae498…` and `Qwen/Qwen3.5-122B-A10B@dc4d3484…`. Nothing is downloaded.

**The request (every answer call of every cell):**
- POST `/api/generate`, `stream` false, `keep_alive` "60m", `think` false;
- options `{temperature: 0, seed: 0}` (M47's `TRIAL0_OPTIONS`, the committed request; the params blob fills the other keys, recorded), plus `num_predict: 1024` through `MeteredClient(answer_options=…)`.
- The cap is new. It changes no answer shorter than 1,024 tokens: reasoning-off answers in M42 and M47 were about 66 tokens. It bounds a runaway at 128k to well under the timeout, instead of the context's remaining 30k tokens.
- One greedy decode per (question, cell). Sampling variance is not measured. The T rows, `full-cold` and the determinism counts bound the noise floor.
- `MeteredClient(trial=0, think=False, timeout=1800, context_length=C)`. The timeout is raised from M47's 600 s because a cold 128k prefill can take minutes on Turing.

**Server, the same for every cell of every model:**
- `OLLAMA_CONTEXT_LENGTH` C = 163,840, declared now. That leaves about 32k tokens over a 131,072-token prompt in qwen3.5's tokens. A model whose tokenizer needs 20% more tokens (about 157k) still fits, with about 6k to spare beyond the 1,024-token answer cap. The F2 fit check (Sizing) verifies this per model.
- `OLLAMA_NUM_PARALLEL=1`: one slot, so prefix reuse is a property of consecutive calls.
- `LLAMA_ARG_THREADS` and `LLAMA_ARG_THREADS_BATCH` = the CPUs allocated.
- **`LLAMA_ARG_CACHE_RAM=0`:** llama-server's host-RAM prompt cache is disabled (finding 4). Prefix reuse inside the one slot (its KV and context checkpoints) is unaffected, and the pilot verifies that.
  - The pilot verifies that the server log lacks "prompt cache is enabled". If the line is present (the variable is not passed through), the pilot's unload remedy becomes mandatory for that model, declared at F2.
  - Every fixture job checks that its log matches F2's declaration, and stops otherwise.
- No KV-cache quantization (f16). The flash-attention setting is left at the server default and recorded.
- **The full-offload gate.** At every model load, of every job, the server log must show "offloaded N/N layers to GPU" with both numbers equal, for the model and, for gemma, its draft. Any partial offload means "does not fit": the job stops (exit 5), and the lane rule applies. `/api/ps` `size` and `size_vram` are recorded but not gated, because `/api/ps` misreports gemma's size (M42 notes). The fit lines are kept in the pilot file.
- Model and server settings are checked on every call (M47's configuration check: digest, version, context, threads, options; plus the cache-RAM and full-offload lines).

**Sizing (pilot-decided, committed at F2):**
- r_Q,L = the median characters per token of qwen3.5:27b on the pilot's padded dev prompts of length L (server `prompt_eval_count`). It is measured per L, because at 8k the YAML and code of the fixture block are most of the prompt.
- B_L = floor(0.98 × L × r_Q,L) characters, with L = 8,192, 32,768, 65,536 and 131,072.
- **The F2 fit check.** For every model M piloted by F2 and every L, F2 computes ceil(B_L × t_M,L) + 1,024 < C, where t_M,L is the largest tokens-per-character ratio of M's pilot padded prompts at L. If the check fails for any such model, F2 applies the re-size formula below to B_L until it holds for all of them. One B_L serves every model. This rules out an input cut before any fixture call.
- **A model piloted after F2** (X may be, under its date rule) is checked against the fixed B_L. If it fails at an L, it does not run at that L ("not run: does not fit B_L"), and it never re-sizes the shared B_L.
- **The re-size formula** (declared now, used at F2 and after an input cut): B_L ← floor(0.9 × B_L), applied to the one B_L that every model shares.
- One layout per (L, position) serves every model.
- Actual server token counts per model and cell are reported. Lengths are labelled nominal.

**Distractors:**
- **Pool:** SciFact `corpus.jsonl` from the pinned zip, rendered `# {title}\n\n{text}\n` (FiQA has no titles: `{text}\n`), 200 to 1,200 characters, and rendering to exactly one chunk covering the whole file under `markdown_heading_chunks`. That function starts a new chunk at every `#` heading line outside code fences, and FiQA posts can contain such lines.
- **Lexical filter:** a document is dropped if, case-insensitively, it contains:
  - any fixture path;
  - `\brun[_ ]?0?[4-9]\d\b`;
  - any of dinov2, resnet50, stereo, bark, sbatch, slurm, rmse, "learning rate", ablation, checkpoint;
  - any gold answer of at least 4 characters that contains a digit, `_` or `/`.

  Dev layouts are filtered with the dev corpus's own paths and gold answers. Drop counts are reported per rule.
- **Order:** the pool is sorted by document id (string order), then permuted by `numpy.random.RandomState(seed).permutation`. Seeds:
  - 53 (SciFact, primary);
  - 5301 (SciFact seedB, over the pool minus the 128k layout's documents);
  - 53 (FiQA);
  - 253 (SciFact, the dev pilot only).

  The design file stores each eligible pool's sorted docid list, so the permutation re-derives from ids alone.
- **Path names** are honest (`library/scifact-<docid>.md`). A model can see from the path that a source is off-topic. That is realistic, and it makes these distractors an easy case (does-not-show).

**Order and caching inside a job:**
- A job runs whole cells, and each cell's 136 questions consecutively in gold order.
- **Cold and warm are read from the server, not inferred from the order.**
  - A call is **cold** when its `prompt_eval_cached_count` ≤ 16 tokens: the chat-template tokens it can share with the flush prompt.
  - Otherwise it is **warm**.
  - Every call stores the count and its flag, and the tables use the flags.
- **The flush.** A cell starts with a flush prompt. It is never scored, and it replaces the slot's cache:
  - the literal text `Reply with the single word OK.`;
  - sent as a raw POST by `long_context_run.py` (not through `MeteredClient`), with `think` false and options `{temperature: 0, seed: 0, num_predict: 4}`;
  - its sha256 pinned in the prereg;
  - its reply and counts kept in the calls sidecar as role `flush`.
- With the host-RAM cache disabled, the call after a flush should be cold. Pilot B verifies this at every L. When reuse works, questions 2 to 136 are warm: only about 1,024 tokens (the last checkpoint's distance), the question line and the answer are new.
- **Padded-cell re-issues.** After each padded cell (seedB and FiQA included), 3 questions are re-issued, each after a flush:
  - drawn by `reissue_draw(cell)` = `RandomState(5310 + i)`, where i is the cell's 0-based index in the order pad-8k-start, pad-8k-mid, pad-8k-end, …, pad-128k-end, pad-128k-mid-seedB, pad-128k-mid-fiqa;
  - stratified: first two of the 7 non-simple categories are drawn without replacement, then one question from each, then one of the 80 simple_factual;
  - the same draw for every model, and stored in the design file.

  Together with question 1 they give the cold time-to-first-token sample (4 cold calls per cell) and the per-cell determinism count (byte-identical warm against cold reply). The re-issues never replace a scored reply.
- **`full-cold`.** After the `full` cell, all 136 `full` prompts are re-issued, each after a flush. These prompts are about 6.6k tokens, so this takes minutes of GPU time. It gives the warm-against-cold flips on `full` and Q's S0 row. It never replaces a `full` reply.
- `rag` and `rag-L` prompts differ per question and share only the instruction header, so they get no long-prefix reuse. Their flags record what happened.
- **M53's cache key.** It is a sha256 over the model digest, the options as sent, `think`, C and the prompt sha256. A prompt with the key of an earlier completed call is served from that call and marked `served_from_call`, for example `rag-L` equal to `rag` when the top 8 does not change. Its cost is copied and labelled.
- The scored replies are the run's natural ones, warm where reuse worked. S0 and the flips show what cache state changes.

**Failure rules (M47's taxonomy, three changes, declared now).**

*Detection.* Code detects every re-run trigger and writes it into the run's records: input cut, second client timeout, configuration mismatch, search-cache hash mismatch, unreadable sidecar, and a failed cache-RAM or full-offload line.

*Each failure kind:*
- **Input cut** (`call_truncation` gives `input_cut`, or the log has "truncating input prompt"): a configuration defect, never a 0, because a cut prompt would manufacture decay. The job stops, and then:
  - **While no label exists at that L** (no export or assemble has run on any model's fixture cell at L; the decisions file records the first such commit per L):
    - the re-size formula is applied to B_L for that L and recorded in `long_context.decisions.json`;
    - the layouts are recomputed and committed;
    - every model's cells at that L are re-run, including any already finished.
  - **Once any label exists at that L,** for any model, B_L never changes again. The cutting model's cells at L read "not run: input cut after labels existed at this L", with the trigger kept, and no other model's cell is re-run.
- **Client timeout** (M47's `classify()` gives `client_timeout`; the server is alive): never a 0.
  - The call is re-run once with the same request at `timeout=3600` (`attempt` + 1, the old line kept).
  - A second timeout is a configuration defect: the job stops, and the model's lane is re-decided by the lane rule below. Every one of its cells then re-runs on the new lane, because pairs never cross cards.
- **Generation filled, `done_reason` "length" (the cap), and `log_only` on an answer call:** model-side failure, score 0, counted per cell.
- **Infrastructure errors** (connection, 5xx, server gone, job killed): on resume the call is re-run with the same request (`attempt` + 1, old line kept). Five in a row stop the job.
- The resume unit is the cell: a resumed cell starts with a flush at its first missing question, and the warm and cold flags stay true to what happened.

*Order of decisions.*
- Every trigger's decision is committed to `bench/prereg/long_context.decisions.json` before any command computes any label (exact match or judge) for that model's fixture cells.
- `bench-long-context-export` and `bench-long-context` (assemble) refuse while any recorded trigger lacks a committed decision.
- **A trigger that arises after a label exists never re-runs a labelled cell.** This applies to an input cut, as above, and to a second timeout or any other trigger alike. The affected cells that are unfinished read "not run: <trigger> after labels existed", and the trigger is kept. A model's labels are normally first computed only after all of its cells have finished, so this is the rare case.
- `--check` verifies two things:
  - each re-run's original carries its trigger;
  - each decision's commit is an ancestor of the first commit holding any export or label for that model.

**Held-out discipline.**
- Fixture v1 is never used for development.
- The pilot runs on dev corpus 201 (and 202 if needed) padded with seed-253 distractors: format, fit, reuse, cold gate, timing, memory and determinism.
- The first fixture call is a full run, not a smoke.
- The retrieval preflight's fixture searches produce no outcome.

**The pilot (per model, outcome-free for the fixture; fixed sample).** The summary goes to `long_context_pilot.json`.
- **A.** `rag` and `full` on the first 20 simple_factual and the first 20 other questions of dev corpus 201 in gold order. It gives empty, uncited and abstention rates.
  - If qwen3.5:27b has more than 20% empty or uncited, the run stops and reports to the coordinator before F2.
  - Gemma's rate is reported (finding 5).
- **B.** All 12 padded cells at provisional budgets (r₀ = 3.6 characters per token, so that even 3.2 characters per token stays under C). Each cell runs as: flush, three dev questions, flush, one cold re-issue. It gives:
  - server tokens, so r_Q,L and the fit check's t_M,L;
  - `prompt_eval_cached_count` on every call;
  - cold and warm prefill seconds, and decode seconds;
  - the nvidia-smi peak, sampled every 1 s by a logger in the job;
  - byte-identity of the cold re-issue;
  - the server log lines it relies on: the cache-RAM lines, the checkpoint lines ("created context checkpoint"), the fit lines and every "offloaded N/N" line.
- **The cold gate.** Every post-flush call must be cold (cached ≤ 16 tokens): at every L in B, and on `full`. For `full`, pilot A also re-issues 3 dev `full` questions after it, each after a flush, because S0 rests on `full-cold`.
  - If not, the declared remedy is to unload the model (`keep_alive` 0) before each cold call; the pilot re-runs B for that model with the remedy and must then pass.
  - Under the remedy, `load_duration` is reported in its own column and is not part of time to first token.
- **C, the memory probe.** The model is loaded at `num_ctx` 8,192, 16,384, 40,960, 73,728 and 139,264 (the smallest context each cell needs), and at C = 163,840, each with a 1-token generation. It records:
  - nvidia-smi `memory.used` after the load, and `/api/ps` (unreliable for gemma, M42 notes);
  - the full-offload lines.

  This is "GPU memory per condition": the memory a server sized for that condition needs. In the fixture runs memory follows C, not the prompt, and is reported as such. A partial offload at C makes the lane ineligible.
- **The reuse rule (absolute).** Reuse "works" for a model at L if, on both warm calls, the uncached prompt tokens (`prompt_eval_count` − `prompt_eval_cached_count`) are at most n_ubatch + that call's question-line tokens + 2,048:
  - n_ubatch is read from the server log (1,024 under Ollama's command line);
  - the question-line tokens are estimated at the call's own characters per token.

  A relative threshold would misfire at 8k, where the n − 1,024 checkpoint alone leaves about 0.875 of the prompt cached (finding 4). Reuse is reported per (model, L). It is a classification: the projection uses the measured seconds either way.
- **The projection.** GPU-hours per model on the lane where its pilot ran: per cell, the measured cold seconds × 4 plus the measured mean warm seconds × 135 (or the cold seconds × 136 where reuse fails), plus `rag`, `rag-L`, `full` and `full-cold` from pilot A's rates. Every projection is measured on the lane it projects, and none is scaled by an assumed speed factor. It is written into the pilot file.

**Lanes, the drop ladder and the terminal rule (applied mechanically at F2, before any fixture call).** Budgets: Q 20, G 10 and X 8 GPU-hours.
1. **Eligibility.** A lane is eligible for a model if all three hold:
   - the memory probe shows a full offload at C;
   - the pilot's cold 128k prefill takes at most 900 s (half the timeout);
   - the fit check holds.
2. **Lane choice for Q and G.** One card type per model, so pairs never cross cards.
   - (a) `-p gpu --constraint=rtx8000`, if eligible and its projection of every planned cell fits the budget.
   - (b) Otherwise, pilot B and C run on `-p ampere --constraint=a40` (48 GB; at most 2 GPUs per user). If a40 is eligible and its projection fits the budget, the model goes to a40.
   - (c) Otherwise, the model goes to the eligible lane of rtx8000 and a40 with the lower projection, and drops are applied there (step 3).
   - (d) If neither is eligible, pilot B and C run on `-p dgxh --constraint=vram80g`, which becomes the lane if eligible, and drops are applied there.
   - dgxh is otherwise kept for the judge and X.
3. **Drops,** in this order, until the projection fits the budget:
   - `pad-128k-mid-fiqa`;
   - `pad-128k-mid-seedB`;
   - the three 64k cells;
   - the three 8k cells.
4. **Never dropped by step 3:** `rag`, `full`, `full-cold`, `rag-L`, the 32k cells and the 128k cells.
5. **Terminal rule,** when the never-dropped cells alone exceed the budget on the chosen lane:
   - Q runs them over budget, recorded as "over budget by N GPU-hours (F2 projection)".
   - G drops `rag-L` and its 32k cells and keeps `rag`, `full`, `full-cold` and the 128k cells, which G0 and G1 need. If that still exceeds G's budget, G does not run, and its rows read "not run: budget (F2 projection)".
6. **Dates.**
   - A model whose lane is dgxh and whose first fixture job has not started by 2026-12-08: its unstarted cells read "not run: dgxh queue (date rule)".
   - X is dropped, recorded, if its pilot has not run by 2026-12-06 or its fixture jobs have not started by 2026-12-10.
   - Any cell not complete at 2026-12-15 23:59 reads "incomplete: not computed (GPU deadline)".
7. **Queue order** puts Q's bar cells first (`rag`, `full`, `full-cold`, the three 128k cells), then Q's other cells, then G.

Dropped rows read "not run: budget (pilot projection, F2)".

**Retrieval preflight for `rag-L` (GPU, retrieval only, no LLM).** It refuses unless HEAD descends from F2, because its padded corpora depend on B_L.
- Write the padded corpora for the four L outside the repository, in `fixture_manifest`'s layout:
  - fixture files copied byte for byte, plus D[0:k_L] as `.md` files;
  - a MANIFEST.json beside a directory whose name equals the manifest's `root` field, listing every file with `path` and `mtime`: fixture files at their frozen mtimes, distractors at 1,600,000,000.
- Build `build_real_index` on each: bge-small, bge-reranker-v2-m3, router, version clusters.
- Store `search(question)` for the 136 questions into `bench/results/long_context.search_cache.json.gz` (`entry_from_result`), with its sha256.
- **Parity:** the same job's L = 0 search must equal M47's cached chunk ids on all 136, or the run stops.
- **Tests:**
  - fixture chunks and staleness clusters of a padded corpus equal fixture v1's;
  - every distractor `.md` is one chunk covering the whole file;
  - `mtime_provenance(…)["source"] == "manifest"` for each padded corpus.

### Declared at F1 (implementation choices written in the milestone's notes before F1; none changes the bar)

- **M47's modules are used read-only (the brief's declared fallback, on the coordinator's rule).** No file of M47's is edited on this branch. The freeze check is M53's own (`long_context.freeze_problems` over `bench/prereg/long_context.md` and `long_context.freeze.json`). The answer cap is kept without editing M47: `long_context_run.Client`, a subclass of M47's `MeteredClient`, adds `num_predict: 1024` to an answer call's options in place before the request is sent, so the stored record shows the options as sent; the flush, the unload and the memory probe never carry it.
- **Where the runner lands:** F1 holds the constants, the pool, filter, layout and draw code, `--design`, the GGUF extract and their tests. The runner (`app/eval/long_context_run.py`) and the Slurm scripts land in later commits that descend from F1 with this file unchanged, before any M53 model call; the pilot refuses unless `freeze_problems(..., "F1")` is empty.
- **Filter specifics:** "any fixture path" is a case-insensitive substring match of each fixture file path; "any gold answer of at least 4 characters that contains a digit, `_` or `/`" covers the whole gold answer and each of its parts (split on `;` then `,`), stripped, case-insensitive. Short golds are the gold values (whole or part) that rule cannot remove, counted with word boundaries.
- **Eligibility order:** length (rendered characters), then one chunk (`file_chunks("library/<source>-<docid>.md", text)` is one chunk with bytes 0 to the file's length), then the filter; a dropped document is counted at its first failing step, and the filter's per-rule matches are counted over the documents it dropped.
- **Sizing question:** k_L uses the longest gold question by characters (fixture q107); dev layouts use the dev corpus's longest. A prompt's length does not depend on the block's position (Source numbers run 1 to n in every order), so one k_L serves the three positions. j_L counts each distractor's characters as its chunk text's length.
- **The `rag` cell shows up to 8 units:** the top 8 of `search(question)` after `prefer_current`, which can drop superseded chunks, so some questions show fewer; `n = len(shown)` gives the same prompt as M47's `n = 8`.
- **reissue_draw:** categories in the order aggregation, comparative, conditional, multi_hop, staleness, exact_path, semantic; `rng = RandomState(5310 + i)`; `rng.choice(7, 2, replace=False)` gives two categories in drawn order; then `rng.choice(n_c)` over each category's questions in gold order; then `rng.choice(80)` over the simple_factual questions in gold order.
- **Pilot B's questions:** the first three questions of dev corpus 201 in gold order; the cold re-issue after the second flush is the third question (its first reply was warm), so its byte identity compares warm against cold. Pilot A's three `full` re-issues are the first three of pilot A's questions in its order, each after a flush.
- **The `rag` units** are built on a CPU from M47's committed search cache through M47's `SearchProxy` and `shared_search` over `load_chunks(fixture)`, mapped by chunk id to M47's chunk table.

### The verdict ids (49, in the bar's table order)

| id | A minus B | model | population | role | sign-flip units |
|---|---|---|---|---|---|
| V0 | `full` − `rag` | qwen3.5:27b | 136 | primary | 1 |
| V1 | `pad-128k-avg` − `full` | qwen3.5:27b | 136 | primary | 3 |
| S0 | `full-cold` − `rag` | qwen3.5:27b | 136 | sensitivity | 1 |
| D-Q-8k | `pad-8k-avg` − `full` | qwen3.5:27b | 136 | exploratory | 3 |
| D-Q-32k | `pad-32k-avg` − `full` | qwen3.5:27b | 136 | exploratory | 3 |
| D-Q-64k | `pad-64k-avg` − `full` | qwen3.5:27b | 136 | exploratory | 3 |
| D-G-8k | `pad-8k-avg` − `full` | gemma4:26b | 136 | exploratory | 3 |
| D-G-32k | `pad-32k-avg` − `full` | gemma4:26b | 136 | exploratory | 3 |
| D-G-64k | `pad-64k-avg` − `full` | gemma4:26b | 136 | exploratory | 3 |
| R-Q-8k | `pad-8k-avg` − `rag-8k` | qwen3.5:27b | 136 | exploratory | 3 |
| R-Q-32k | `pad-32k-avg` − `rag-32k` | qwen3.5:27b | 136 | exploratory | 3 |
| R-Q-64k | `pad-64k-avg` − `rag-64k` | qwen3.5:27b | 136 | exploratory | 3 |
| R-Q-128k | `pad-128k-avg` − `rag-128k` | qwen3.5:27b | 136 | exploratory | 3 |
| R-G-8k | `pad-8k-avg` − `rag-8k` | gemma4:26b | 136 | exploratory | 3 |
| R-G-32k | `pad-32k-avg` − `rag-32k` | gemma4:26b | 136 | exploratory | 3 |
| R-G-64k | `pad-64k-avg` − `rag-64k` | gemma4:26b | 136 | exploratory | 3 |
| R-G-128k | `pad-128k-avg` − `rag-128k` | gemma4:26b | 136 | exploratory | 3 |
| P-Q-32k-start | `pad-32k-start` − `pad-32k-end` | qwen3.5:27b | 136 | exploratory | 1 |
| P-Q-32k-mid | `pad-32k-mid` − `pad-32k-end` | qwen3.5:27b | 136 | exploratory | 1 |
| P-Q-64k-start | `pad-64k-start` − `pad-64k-end` | qwen3.5:27b | 136 | exploratory | 1 |
| P-Q-64k-mid | `pad-64k-mid` − `pad-64k-end` | qwen3.5:27b | 136 | exploratory | 1 |
| P-Q-128k-start | `pad-128k-start` − `pad-128k-end` | qwen3.5:27b | 136 | exploratory | 1 |
| P-Q-128k-mid | `pad-128k-mid` − `pad-128k-end` | qwen3.5:27b | 136 | exploratory | 1 |
| P-G-32k-start | `pad-32k-start` − `pad-32k-end` | gemma4:26b | 136 | exploratory | 1 |
| P-G-32k-mid | `pad-32k-mid` − `pad-32k-end` | gemma4:26b | 136 | exploratory | 1 |
| P-G-64k-start | `pad-64k-start` − `pad-64k-end` | gemma4:26b | 136 | exploratory | 1 |
| P-G-64k-mid | `pad-64k-mid` − `pad-64k-end` | gemma4:26b | 136 | exploratory | 1 |
| P-G-128k-start | `pad-128k-start` − `pad-128k-end` | gemma4:26b | 136 | exploratory | 1 |
| P-G-128k-mid | `pad-128k-mid` − `pad-128k-end` | gemma4:26b | 136 | exploratory | 1 |
| B-Q | `rag-128k` − `rag` | qwen3.5:27b | 136 | exploratory | 1 |
| B-G | `rag-128k` − `rag` | gemma4:26b | 136 | exploratory | 1 |
| T-seedB | `pad-128k-mid-seedB` − `pad-128k-mid` | qwen3.5:27b | 136 | sensitivity | 1 |
| T-fiqa | `pad-128k-mid-fiqa` − `pad-128k-mid` | qwen3.5:27b | 136 | sensitivity | 1 |
| C0-Q | `full` − `rag` (content-only) | qwen3.5:27b | 80 | sensitivity | 1 |
| C1-Q | `pad-128k-avg` − `full` (content-only) | qwen3.5:27b | 80 | sensitivity | 3 |
| C0-G | `full` − `rag` (content-only) | gemma4:26b | 80 | sensitivity | 1 |
| C1-G | `pad-128k-avg` − `full` (content-only) | gemma4:26b | 80 | sensitivity | 3 |
| G0 | `full` − `rag` | gemma4:26b | 136 | exploratory | 1 |
| G1 | `pad-128k-avg` − `full` | gemma4:26b | 136 | exploratory | 3 |
| X0 | `full` − `rag` | qwen3.5:122b | 136 | exploratory | 1 |
| X1 | `pad-128k-avg` − `full` | qwen3.5:122b | 136 | exploratory | 3 |
| XD-8k | `pad-8k-avg` − `full` | qwen3.5:122b | 136 | exploratory | 3 |
| XD-32k | `pad-32k-avg` − `full` | qwen3.5:122b | 136 | exploratory | 3 |
| XD-64k | `pad-64k-avg` − `full` | qwen3.5:122b | 136 | exploratory | 3 |
| XP-start | `pad-128k-start` − `pad-128k-end` | qwen3.5:122b | 136 | exploratory | 1 |
| XP-mid | `pad-128k-mid` − `pad-128k-end` | qwen3.5:122b | 136 | exploratory | 1 |
| XC0 | `full` − `rag` (content-only) | qwen3.5:122b | 80 | sensitivity | 1 |
| XC1 | `pad-128k-avg` − `full` (content-only) | qwen3.5:122b | 80 | sensitivity | 3 |
| XR | `pad-128k-avg` − `rag` | qwen3.5:122b | 136 | exploratory | 3 |

## Leakage risks and the check for each
1. **Gold reaching the model.**
   - The runner passes `q.question` only. Contexts come from the corpus, the distractor pool and the search cache.
   - Test (M47's sentinel pattern): the gold file's answers and paths are replaced by sentinels never present in the corpus or the pool. No stored prompt may contain one.
   - Layouts never read `relevant_paths`: gold depth is computed after the layout, from it.
2. **Distractors that answer or contradict a question.**
   - The lexical filter is declared now. Test: no document in any layout (fixture, seedB, FiQA, dev) matches a filter rule. Dev layouts use the dev corpus's own paths and golds.
   - Drop counts are in the design file.
   - Residual risk: short golds cannot be filtered. These are single digits such as "2", two-digit numbers such as "43" and "47", and words such as "clip" and "yes". The design file counts their occurrences per layout (finding 7 gives the reviewer's pre-filter count), and `does_not_show` states the risk.
3. **Choosing distractors, lengths or positions after seeing outcomes.**
   - Seeds, pool rules, cells, the re-issue draw and N are fixed now and in F1.
   - One draw per seed. seedB and FiQA are declared sensitivities, never replacements.
   - The only F2 values come from dev corpora, and the re-size formula is fixed.
4. **Prompt-cache effects on answers.**
   - Cold and warm are read from the server's cached count, with the host-RAM cache disabled and the cold gate verified in the pilot.
   - The determinism counts come from seeded, category-stratified re-issues in every padded cell (3 per cell, different questions per cell).
   - `full-cold` re-issues all 136 `full` questions cold. The warm-against-cold flips, with a Wilson interval, and the S0 row show whether cache state moved V0.
   - If any reply differs, the counts are in the file and `does_not_show` says what fraction of answers depends on cache state.
5. **Truncation masquerading as rot.** The F2 fit check rules out an input cut before any fixture call, and an input cut stops the run (Protocol). The header records C and per-call prompt tokens. `--check` asserts that no scored call has `prompt_eval_count` ≥ C − 1. Server counts include cached tokens (finding 3).
6. **Judge bias tied to length.**
   - The judge sees question, gold and answer only, never the context.
   - But long-context answers could list more values, and both label rules credit over-inclusion (bar). M53's gate 2 measures the judge's rate in M53's own judge file.
   - Answer length and the count of distinct values and paths against the gold's are reported per cell. Each margin reading prints both cells' over-inclusion counts.
   - The judge guard is computed per cell, not pooled.
7. **Self-preference.** gpt-oss is neither qwen nor gemma. `family()` is checked on every verdict, and the fallback order comes from M47.
8. **Staleness asymmetry.**
   - RAG hides archived configs (`prefer_current`); `full` shows them with no mtimes.
   - The 8 staleness questions get their own descriptive row and their +/−/0 counts in V0's sentence. `does_not_show` says a staleness loss belongs to this prompt (no dates shown), not to long context in general.
9. **Re-running for a better outcome.**
   - Resumes re-run infrastructure rows with the same request only.
   - A full cell re-run is allowed only for a trigger the code detected and recorded (Protocol, failure rules).
   - Each decision is committed before any label of that model's fixture cells is computed, by exact match or by judge. This matters because 80 of the 136 bar labels are bounded exact match and could be computed on CPU as soon as a cell lands. Export and assemble refuse while a decision is open, and `--check` verifies the commit order.
   - Both runs are kept and named, and the re-run is primary.
10. **Design-time reads.** Findings 1 to 9, including M47's twin rows, its notes and its headroom, go into `not_blind`. Any M47 verdict file read before F1 is added, with what was read.
11. **Memorisation.** SciFact and FiQA are public and probably in pre-training. That bears on the distractors only. The fixture is synthetic and repository-specific, and whether a model saw it cannot be checked.

## What the result will NOT show (written into `does_not_show`)
- **Retrieval at real scale.** The corpus is 61 files, one short prompt (its size in tokens is printed from the design file), so RAG's advantage when a corpus is millions of tokens, beyond any context window, is not measured. The padding is off-topic, not a bigger corpus of the same kind.
- **Long context as such, on aggregation.** A full-context gain on aggregation measures RAG's k = 8 in the one jury configuration, not long context as such. The jury retriever is one configuration.
- **Hard distractors.**
  - Distractors are abstracts or forum posts on other topics, labelled by their paths.
  - Near-duplicate, on-topic distractors (other projects' configs and logs) usually hurt more. Any rot measured here is a lower bound for that case. The fixture's own near-misses (other runs, archived configs) are present in every cell.
  - Short golds (single digits, two-digit numbers, short words) can occur in distractors. Their counts per layout are in the design file.
- **Per-question needle placement.** The whole block moves. A gold file's depth varies within the block by question, and is reported descriptively, not controlled.
- **Position at 8k,** where the block is about 80% of the prompt.
- **Reasoning modes, other prompts, other runtimes.**
  - Reasoning is off for all models.
  - There is one prompt: instructions first, question last, as committed, with its example tag `[configs/run_047.yaml:0-255]` (M47's disclosure; per-cell counts of replies citing it are reported).
  - Q4_K_M weights, f16 KV, Ollama 0.40.16, llama-server's host-RAM prompt cache off, and one request at a time. No vLLM, no API models.
  - Gemma's costs and determinism include Ollama's default speculative decoding (a draft model).
- **Sampling variance.** There is one greedy decode per (question, cell). seedB, `full-cold` and the determinism counts bound the noise; they do not measure a distribution.
- **What a V1 decline contains.** A V1 decline includes any sensitivity to prompt perturbation at the ceiling, not only distraction. Read it against the 8k D row and the seedB T row.
- **Production cost.** Costs are server token counts and seconds on one GPU type per model. Prefix reuse is llama-server's behaviour on these architectures, through Ollama. Dollars and served latency under load are not measured.
- **Memory for a given prompt.** The fixture runs allocate KV for C = 163,840 in every cell. Memory "per condition" comes from the load probe at condition-sized contexts.
- **Judge correctness beyond its gates.** The judge is not tested on paraphrased composite answers.
- **Over-inclusion.** Both label rules credit over-inclusion: bounded exact match counts the gold wherever it stands alone in the answer, and the judge credits a listed gold among other values (M53's gate 2 measures the rate). This is measured, not removed.
- **Grounding.** It is not checked: a correct answer that cites a distractor or a non-gold shown chunk counts as a success.
- **Citation-format robustness.** Gemma's combined-bracket tags count as uncited under the app's contract. The C rows (simple_factual only), the content-only success over 136 and the lenient column show the size of this.
- **Staleness under long context in general.** Full context shows archived files without dates. A staleness loss is a property of this prompt.
- **The strength of the intervals.** Percentile bootstrap intervals are anti-conservative when few questions are discordant. Directional findings therefore also need the exact sign-flip test. V0's margin reading also needs a paired score interval; V1's rests on the bootstrap alone and says so.
- **Multiplicity.** 49 comparisons are declared. Only V0 and V1 are the bar, and they are two separate claims, not one joint conclusion.


## Pilot-decided values (F2; appended once, nothing above changed)

Read by code from `bench/results/long_context_pilot.json` (dev corpus v0201 only; pilot commit(s) b3e36f145646; lanes rtx8000) and `bench/results/long_context_layouts.json` (computed on a CPU from the seeds and these budgets before any fixture call).

**Characters per token and the budgets.** r_Q,L is the median characters per token of qwen3.5:27b's padded dev prompts at L (server `prompt_eval_count`, pooled over its lanes); B_L = floor(0.98 x L x r_Q,L), then the fit check for every piloted model (t_M,L the largest tokens per character of M's padded dev prompts at L).

| L | r_Q,L | initial B_L | re-sizes | B_L | tokens gemma4:26b | tokens qwen3.5:27b |
|---|---|---|---|---|---|---|
| 8k | 3.0078 | 24,147 | 0 | 24,147 | 9,468 (t 0.349652) | 9,053 (t 0.332493) |
| 32k | 3.9852 | 127,975 | 0 | 127,975 | 32,662 (t 0.247219) | 33,137 (t 0.250927) |
| 64k | 4.1691 | 267,761 | 0 | 267,761 | 63,307 (t 0.232605) | 65,250 (t 0.23986) |
| 128k | 4.2867 | 550,629 | 0 | 550,629 | 124,580 (t 0.224389) | 129,474 (t 0.233278) |

**Layouts.** sha256 of the layouts file's `cells` (canonical JSON): `29db9ad74758e3aad89db3ff7dee95db894ef6b25001fb51a08e5899df099b0e`. k_L and j_L per cell:

- `pad-8k-start`: k 7, j None, 24,047 characters with the longest question
- `pad-8k-mid`: k 7, j 4, 24,047 characters with the longest question
- `pad-8k-end`: k 7, j None, 24,047 characters with the longest question
- `pad-32k-start`: k 108, j None, 127,561 characters with the longest question
- `pad-32k-mid`: k 108, j 55, 127,561 characters with the longest question
- `pad-32k-end`: k 108, j None, 127,561 characters with the longest question
- `pad-64k-start`: k 246, j None, 267,091 characters with the longest question
- `pad-64k-mid`: k 246, j 122, 267,091 characters with the longest question
- `pad-64k-end`: k 246, j None, 267,091 characters with the longest question
- `pad-128k-start`: k 522, j None, 549,774 characters with the longest question
- `pad-128k-mid`: k 522, j 263, 549,774 characters with the longest question
- `pad-128k-end`: k 522, j None, 549,774 characters with the longest question
- `pad-128k-mid-seedB`: k 529, j 267, 549,831 characters with the longest question
- `pad-128k-mid-fiqa`: k 941, j 466, 550,331 characters with the longest question

**Per (model, lane): eligibility and projection.**

- gemma4:26b|rtx8000 (Quadro RTX 8000): full offload at C True; cold 128k prefill max 74.85 s; fit check True; eligible True; projected 1.53 GPU-hours (within budget True).
- qwen3.5:27b|rtx8000 (Quadro RTX 8000): full offload at C True; cold 128k prefill max 269.83 s; fit check True; eligible True; projected 6.78 GPU-hours (within budget True).

**Per model: cold gate, prefix reuse, host-RAM cache line, the lane chosen by the brief's order, drops, terminal rule, job sizing.**

- **gemma4:26b**: cold gate passes; host-RAM cache line absent; reuse works at 8k, 32k, 64k, 128k; lane choice rtx8000 (rule step a); projected 1.53 of 10.0 GPU-hours; drops none; terminal rule not needed; empty or uncited on pilot A 0.175; tasks (2:30 each) T1: rag, full, full-cold, rag-8k, rag-32k, rag-64k, rag-128k, T2: pad-8k-start, pad-8k-mid, pad-8k-end, pad-32k-start, pad-32k-mid, pad-32k-end, pad-64k-start, pad-64k-mid, pad-64k-end, T3: pad-128k-start, pad-128k-mid, pad-128k-end.
- **qwen3.5:27b**: cold gate passes; host-RAM cache line absent; reuse works at 8k, 32k, 64k, 128k; lane choice rtx8000 (rule step a); projected 6.78 of 20.0 GPU-hours; drops none; terminal rule not needed; empty or uncited on pilot A 0.0; tasks (3:00 each) T1: rag, full, full-cold, rag-8k, rag-32k, rag-64k, rag-128k, T2: pad-8k-start, pad-8k-mid, pad-8k-end, pad-32k-start, pad-32k-mid, pad-32k-end, T3: pad-64k-start, pad-64k-mid, pad-64k-end, T4: pad-128k-start, pad-128k-mid, T5: pad-128k-end, pad-128k-mid-seedB, pad-128k-mid-fiqa.
- qwen3.5:27b's empty-or-uncited rate above 0.20 (the stop rule): False.
