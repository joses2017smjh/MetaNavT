# Declaration: the audit of gemma4:26b's AB/BA pair calls cut at the server's context (M42 follow-up)

Committed before any call of the re-judge. `bench/prereg/jury_v3_truncation_audit.calls.json` lists the calls it
asks again, with each prompt's sha256. `app/eval/judge_truncation_audit.py` holds the code; this file never changes
after the re-judge starts (`bench/prereg/jury_v3_truncation_audit.freeze.json` records the commit and the first job).

## What was found before this declaration (read from the server log; no model call)

`bench/results/jury_v3_judge_gemma4-26b.json` holds three judging runs (`segments`). The third, the AB/BA pairs
(job 22142775, commit ff4fd6c, Quadro RTX 8000, server context 8192), made 1084 calls: the AB and BA orders of 542
pairs (the generator's answer against the row's extractive answer). Its job log printed "prompt truncations reported
by the server: 65", and its server log has 65 lines `stop processing: n_tokens = 8191, truncated = 1`. Nothing in
the results file, the README or the reference says so.

`python -m app.eval.judge_truncation_audit identify` ties the log's tasks to the calls. The server (llama-server inside
Ollama 0.40.16, one slot) logs each task's prompt token count (`task.n_tokens`) and, at the end, the tokens in the
context and whether the task ran out of it. The run asks its calls in a fixed order (answer sets in command order,
rows in file order, AB before BA), after the job's smoke and the run's warm-up: 1092 tasks = 8 before the run + 1084
calls, and 1094 POST requests = 1092 + 2 load requests. Each pair's stored seconds fit the server's two request
durations (Ollama prints durations over a minute in 10 s steps; 542 of 542 pairs fit). The prompts are rebuilt by
`judge.pairwise_ab_ba` itself, and the stored replies replayed through it give every stored reading.

- **The cut was in the reply, not the prompt.** Every prompt of the run is 87 to 664 tokens against a context of
  8192, and no prompt was over it. The 65 cut tasks have prompts of 228 to 631 tokens and generated 7559 to 7962
  tokens (reasoning included) before the context was full. The server had disabled context shifting for this model
  ("KV cache shifting is not supported for this context"), so a reply whose reasoning did not end inside the
  context stopped there. The uncut calls generated at most 7737 tokens.
- **65 cut calls of 1084, in 51 pairs** (14 pairs cut in both orders, 37 with one cut order). By answer set (AB / BA):
  gemma4:26b's answers 5 / 6; qwen3.5:122b, reasoning off 7 / 12; qwen3.5:27b 6 / 7; qwen3.5:27b, reasoning off 9 / 13.
  Each cut call ran 170 to 190 s; the first ended 2026-11-23 18:37:37, the last 2026-11-24 07:16:48 (PST).
- **How they entered the published numbers.** 62 of the 65 replies are empty: these are all 62 empty pair replies
  the file counts (`replies.pairwise.empty`: 10, 18, 13, 21). `pairwise_ab_ba` reads an empty reply as a tie (0.5),
  so they entered P(LLM answer better), the mean position gap and the order flips as ties. The other 3 replies were
  cut mid-text and parsed anyway: gemma4:26b's answers q043 AB, qwen3.5:122b reasoning off q100 AB, qwen3.5:27b
  reasoning off q086 AB.
- **The tokenizer cross-check (job 22209606, before this commit).** Each stored prompt was tokenized by the model's
  own tokenizer: the llama-server shipped with Ollama 0.40.16 (sha256 `234b05b2…`), started on the CPU on the
  gemma4:26b model GGUF (blob `sha256:a8bdd07a…` of the pinned manifest), `/tokenize` with no template and no added
  special tokens. For all 1084 calls the server's count is the tokenizer's count plus 16 (Ollama's gemma4 template),
  one constant. The warm-up prompt gives 9 + 16 = 25, the count of both warm-up tasks in the log. Tokenized: 71 to
  648 tokens, so no prompt came near the context. This confirms the task-to-call alignment.

## The rule

1. **Which calls.** The 65 cut calls (`role: cut`) and, as a control, the other order of each of the 37 pairs with
   one cut order (`role: control`): 102 calls, listed with their prompt sha256 in the calls file. Nothing else is
   asked. A call whose rebuilt prompt does not hash to the declared sha256 stops the run.
2. **The same judge, request and prompts.** gemma4:26b pinned by its manifest digest
   `001e5dafc3c77684c2307ebc6ab8e336e10c9b18eca52acf547d72fc83c3ca8c`, Ollama 0.40.16 and the same model store. Every
   call goes through `judge.ollama_payload`, the function of the original calls: `/api/generate`, temperature 0,
   seed 0, stream false, no `think` key, no `num_ctx`. The prompts are rebuilt by `judge.pairwise_ab_ba`.
3. **One change: the context.** The server is started as `m42_judge.sbatch` started job 22142775: same binary and
   environment flags, 4 CPUs, no thread override, a Quadro RTX 8000. The only change is `OLLAMA_CONTEXT_LENGTH=32768`
   instead of 8192, four times the original (the cut replies had generated 7559 to 7962 tokens when the context was full). The audit file records
   whether the llama-server command lines differ only in `-c`. Before any call the run checks, as `judge_stored` does,
   that the model is wholly on the GPU and answers a warm-up prompt. It also checks that `/api/ps` reports the pinned
   digest and a context of 32768 and that the server is 0.40.16; otherwise it asks nothing. The client timeout is
   3600 s instead of 900 s: a reply that runs to 32768 tokens at about 40 tokens/s takes about 820 s. That is a
   setting of the client, not of the request.
4. **One context, no escalation.** A call that again ends at the context (its server task `truncated = 1`) is "cut
   again". It is counted and read by the same parse as every other call (an empty reply is a tie), not asked again.
   A call that fails (a timeout, an HTTP error) is not a reading. It is asked again when the job is run again, as
   `judge_stored --resume` does.
5. **Shards.** The 102 calls are split round-robin over 3 jobs, each with its own server in the same configuration,
   each asking its calls in the run's order. A job cut short is continued with `RESUME_FROM`.

## The readings (computed by `readings`; `make bench-jury-v3-trunc-audit-check` recomputes them on a CPU)

- **Primary, per cut call:** the original reading (P(LLM answer better) from that order, as stored: 0.5 for an empty
  reply, the parse of the partial text for the 3) against the re-judged reading (the same parse of the new reply).
  Reported: how many of the 65 agree (split 62 empty / 3 partial), the table of original-to-re-judged readings, and
  how many re-judged replies were cut again, empty, or failed.
- **Sensitivity, per answer set:** the published P(LLM answer better), mean position gap and order flips, beside the
  same three with the re-judged readings in place of the cut calls' readings (only the 65; the control calls are never
  substituted), and the difference. This is a sensitivity reading only. The published numbers stay as measured, and
  `bench/results/jury_v3_judge_gemma4-26b.json` is not changed.
- **Control, per uncut call of an affected pair:** how many of the 37 re-asked replies are byte-identical to the stored
  reply, how many give the same reading, and how many were cut. This shows whether the larger context alone changes
  an uncut call; it never enters the sensitivity reading.
- No interval: the published pairwise summaries have none, and these are counts and means over fixed sets.

## What is published (whatever the readings are)

A printed note beside gemma4:26b's position-bias rows in the README's generated jury-v3 block, generated by
`app/eval/report.py` from the audit file. A paragraph in the reference's M42 section. It states: 65 of 1084 calls were
cut at the context (the reply, not the prompt), how they were read, the agreement, the sensitivity per answer set, and
that the original results file is unchanged. Evidence rows that quote gemma4:26b's pairwise numbers would carry the
same note. There are none at this commit (`app/eval/evidence.py` `_jury_v3_claims` has no pairwise row).
