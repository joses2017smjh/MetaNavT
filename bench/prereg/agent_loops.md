# M47 pre-registration: agent loops against single-shot RAG

This file fixes M47's bar in git before any M47 run (the first freeze commit, F1). The sections under "Copied from the brief" are the finalized milestone brief's text, copied byte for byte by script; the sections under "Resolved at F1" hold the values the brief's procedures resolve before the pilot, as machine-readable blocks that tests/eval/test_agent_loops.py compares with app/eval/agent_loops.py and app/agent/llm_nodes.py. The second freeze commit (F2) appends one section, "Pilot-decided values", and changes nothing above it; `make bench-agent-loops-check` and the tests verify that F1's file is a byte prefix of F2's and that F2's file is the one at HEAD.

Paths such as `mnt_work/slurm/...` and `milestones2/...` in the copied text name the owner's working directories outside this repository (Slurm scripts, run notes); they are not part of the repository.

# Resolved at F1

## Prompt digests (sha256 over the template text: UTF-8, lines joined by "\n", no trailing newline)

- GRADER (`grader.v1`): `1c63c7be88850975f16864ce239755f71da212cbb8e64581083c13ca181cc118`
- REWRITE (`rewrite.v1`): `d602f828f03484dd9917089790fcc4491e8b2773f47dee171b831afb14a1cfa2`

GRADER (`grader.v1`):
```
You decide whether a search of a research project's files found what a question needs.

{sources}

Question: {question}
Which sources contain information the answer needs, and do these sources together contain everything needed to answer the question completely?
Reply JSON {"relevant": [source numbers], "enough": true | false}.
```
REWRITE (`rewrite.v1`):
```
You search a research project's files (run configs, logs, job scripts, result tables, source files, paper drafts) to answer a question.
Question: {question}
Searches so far:
{queries}
Files the last search returned:
{paths}
They do not contain everything the answer needs. Write one new search query of a few words that would find what is still missing.
Reply with the query only.
```

## Parse rules, made concrete (app/agent/llm_nodes.py)

- Grader, "the first JSON object": the first `{` from which a JSON decoder (`json.JSONDecoder.raw_decode`) reads a JSON object. A JSON boolean is not an integer for `relevant`; a float such as `2.0` and a string such as `"2"` are not integers either: each is dropped and counted as `grader_out_of_range`.
- Rewriter: the first non-empty line; leading list, heading and quote markers (`#`, `>`, `-`, `*`, `+`, and a `1.` or `1)` numbering) removed; backticks and `**`/`__` removed; surrounding quotes (straight and curly, single and double) stripped; then cut to 200 characters. Nothing left is an empty reply (`rewrite_empty`).
- Query authorship (`question`, `llm`, `llm-preamble`, `rule-id`, `rule-current`, `question-pad`): replayed from `expand_queries`'s own order (the question, the LLM's lines, the identifier rule, the "current" rule, padding with the question); an LLM line that equals a rule's query is credited to the LLM, because expand_queries adds it first.

## Sampling values (the brief's procedure, resolved from the cards at the pinned revisions)

Precedence key by key: (1) the card's non-thinking (instruct) recommendation, or its only recommendation; (2) else the params blob; (3) else the neutral value. Stated choice: the Qwen3.5 cards give two non-thinking sets, "for general tasks" and "for reasoning tasks" (the latter differs between the card's two sections); the "general tasks" set is used, identical in both sections of both Qwen cards. The Gemma 4 card gives one set "across all use cases". The card's `repetition_penalty` is sent as Ollama's `repeat_penalty`. Every key below is sent on every call of every sampled episode (trials 1 to 5) with `seed` = the trial; trial 0 sends the committed request (`trial0_options`) and inherits the params blob's other keys.

```json agent_loops:sampling
{
 "qwen3.5:27b": {
  "hf_repo": "Qwen/Qwen3.5-27B",
  "hf_revision": "81a287ca484a5e71148f5beb7f367bb5286d70f9",
  "card_readme_sha256": "124ef747361dc6c19e6fa6c804676ff7d7919133a5260fa5ee4f7826b5b02b63",
  "card_generation_config_sha256": "303aba891d66ab63908a7b3cc9163bcb835fdf8b9f6301c73216f3f1eb3992dd",
  "card_lines": [
   "> - Instruct (or non-thinking) mode for general tasks: `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`"
  ],
  "params_blob": "sha256:9371364b27a52acac9d87f88bd93c9db1174d8d6ec57f6888925cdc1788871ff",
  "params": {
   "presence_penalty": 1.5,
   "temperature": 1,
   "top_k": 20,
   "top_p": 0.95
  },
  "sources": {
   "temperature": "card",
   "top_k": "card",
   "top_p": "card",
   "min_p": "card",
   "presence_penalty": "card",
   "repeat_penalty": "card"
  },
  "options_trials_1_to_5": {
   "temperature": 0.7,
   "top_k": 20,
   "top_p": 0.8,
   "min_p": 0.0,
   "presence_penalty": 1.5,
   "repeat_penalty": 1.0
  }
 },
 "gemma4:26b": {
  "hf_repo": "google/gemma-4-26B-A4B-it",
  "hf_revision": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
  "card_readme_sha256": "4f463225c4fe49ec120115b0f9bb6713ff1556293a909903ffdae3df7bf974da",
  "card_generation_config_sha256": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
  "card_lines": [
   "Use the following standardized sampling configuration across all use cases:",
   "* `temperature=1.0`",
   "* `top_p=0.95`",
   "* `top_k=64`"
  ],
  "params_blob": "sha256:2365fbb6d97bf654fdda0353b7505baa2254c662122cff0f153e4b47e6220ded",
  "params": {
   "draft_num_predict": 3,
   "temperature": 1,
   "top_k": 64,
   "top_p": 0.95
  },
  "sources": {
   "temperature": "card",
   "top_k": "card",
   "top_p": "card",
   "min_p": "neutral",
   "presence_penalty": "neutral",
   "repeat_penalty": "neutral"
  },
  "options_trials_1_to_5": {
   "temperature": 1.0,
   "top_k": 64,
   "top_p": 0.95,
   "min_p": 0.0,
   "presence_penalty": 0.0,
   "repeat_penalty": 1.0
  }
 },
 "qwen3.5:122b": {
  "hf_repo": "Qwen/Qwen3.5-122B-A10B",
  "hf_revision": "dc4d348443bc740c68e2d77492492c11606384d5",
  "card_readme_sha256": "1775bb720398d6107cce3da0c3129abfd24ec639fd9853d5134df1e5c6118a4d",
  "card_generation_config_sha256": "303aba891d66ab63908a7b3cc9163bcb835fdf8b9f6301c73216f3f1eb3992dd",
  "card_lines": [
   "> - Instruct (or non-thinking) mode for general tasks: `temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, repetition_penalty=1.0`"
  ],
  "params_blob": "sha256:f6417cb1e26962991f8e875a93f3cb0f92bc9b4955e004881251ccbf934a19d2",
  "params": {
   "temperature": 1,
   "top_k": 20,
   "top_p": 0.95
  },
  "sources": {
   "temperature": "card",
   "top_k": "card",
   "top_p": "card",
   "min_p": "card",
   "presence_penalty": "card",
   "repeat_penalty": "card"
  },
  "options_trials_1_to_5": {
   "temperature": 0.7,
   "top_k": 20,
   "top_p": 0.8,
   "min_p": 0.0,
   "presence_penalty": 1.5,
   "repeat_penalty": 1.0
  }
 }
}
```

## Constants

```json agent_loops:constants
{
 "prompts": {
  "grader.v1": "1c63c7be88850975f16864ce239755f71da212cbb8e64581083c13ca181cc118",
  "rewrite.v1": "d602f828f03484dd9917089790fcc4491e8b2773f47dee171b831afb14a1cfa2"
 },
 "n_declared": 42,
 "margins": {
  "equivalence": 0.1,
  "harm": -0.05
 },
 "bar_population": "multi_step",
 "bar_label_rule": "bar",
 "fallback": {
  "population": "multi_step_single_value",
  "label_rule": "em_bounded",
  "label": "judge failed its gate; a smaller population whose label under-credits paraphrase"
 },
 "label_rules": {
  "bar": "correct under the bar's rule: bounded exact match (judge.exact_match_label, bounded=True) on simple_factual; the gated judge's correctness verdict (gpt-oss:120b, judge.correctness_prompt) on every other category; failures (model-side failures, uncited answers, loop refusals, NOT IN SOURCES alone) score 0 and stay in the denominator; partial counts 0",
  "em_bounded": "bounded exact match (judge.exact_match_label, bounded=True)",
  "judge_with_em_on_single_value": "the bar's rule with the judge's label replaced by bounded exact match on the 19 single-value multi-step golds (label sensitivity, E rows)",
  "bar_rule_neutralised": "the bar's rule, with every deep-research+llm episode that ran a rule-written query (rule-id, rule-current) given its control's success for that (question, trial) (N rows)"
 },
 "arms": [
  "single-shot",
  "single-shot-wide",
  "retrieval-loop",
  "retrieval-loop+llm",
  "deep-research",
  "deep-research+llm"
 ],
 "trial0_options": {
  "temperature": 0,
  "seed": 0
 },
 "node_num_predict": 256,
 "search_k": 50,
 "max_iters": 3,
 "scratchpad_tokens": 2048,
 "deep_n_queries": 3,
 "dev_seeds": [
  201,
  202
 ],
 "replication_seeds": [
  101,
  102,
  103,
  104
 ],
 "models": {
  "qwen3.5:27b": {
   "key": "Q",
   "stage": "P0",
   "think": false,
   "digest_prefix": "64ae5b1d651f"
  },
  "gemma4:26b": {
   "key": "G",
   "stage": "P0",
   "think": false,
   "digest_prefix": "001e5dafc3c7"
  },
  "qwen3.5:122b": {
   "key": "X",
   "stage": "P2",
   "think": false,
   "digest_prefix": "8b9d11d807c5"
  }
 },
 "judge": {
  "model": "gpt-oss:120b",
  "digest_prefix": "714d86958b6e",
  "threads": 16
 },
 "ollama_version": "0.40.16"
}
```

## The declared verdict list (N = 42), as app/eval/agent_loops.py VERDICTS holds it

`population` multi_step is the 34 multi-step questions of fixture v1, simple_factual the 80 simple-factual ones, p1_templates the non-constant multi-step templates of the replication corpora (seeds 101 to 104). `label_rule` ids are defined in the constants block. PLAN.md reads only the rows with statistic pass^1, the bar's population and label rule, stage P0 or P2, and status computed.

| id | stage | config | reference | population | statistic | label_rule | role |
|---|---|---|---|---|---|---|---|
| V0 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot-wide@qwen3.5:27b` | multi_step | pass^1 | bar | primary |
| S1.1 | P0 | `retrieval-loop+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^1 | bar | exploratory |
| S1.2 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^1 | bar | exploratory |
| S1.3 | P0 | `retrieval-loop+llm@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^1 | bar | exploratory |
| S1.4 | P0 | `deep-research+llm@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^1 | bar | exploratory |
| S2 | P0 | `deep-research+llm@gemma4:26b` | `single-shot-wide@gemma4:26b` | multi_step | pass^1 | bar | exploratory |
| S3.1 | P0 | `single-shot-wide@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^1 | bar | exploratory |
| S3.2 | P0 | `single-shot-wide@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^1 | bar | exploratory |
| S4.1 | P0 | `retrieval-loop+llm@qwen3.5:27b` | `retrieval-loop@qwen3.5:27b` | multi_step | pass^1 | bar | exploratory |
| S4.2 | P0 | `deep-research+llm@qwen3.5:27b` | `deep-research@qwen3.5:27b` | multi_step | pass^1 | bar | exploratory |
| S4.3 | P0 | `retrieval-loop+llm@gemma4:26b` | `retrieval-loop@gemma4:26b` | multi_step | pass^1 | bar | exploratory |
| S4.4 | P0 | `deep-research+llm@gemma4:26b` | `deep-research@gemma4:26b` | multi_step | pass^1 | bar | exploratory |
| S5.1 | P0 | `retrieval-loop@qwen3.5:27b` | `single-shot@qwen3.5:27b` | simple_factual | pass^1 | em_bounded | exploratory |
| S5.2 | P0 | `retrieval-loop+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | simple_factual | pass^1 | em_bounded | exploratory |
| S5.3 | P0 | `deep-research@qwen3.5:27b` | `single-shot@qwen3.5:27b` | simple_factual | pass^1 | em_bounded | exploratory |
| S5.4 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | simple_factual | pass^1 | em_bounded | exploratory |
| S5.5 | P0 | `retrieval-loop@gemma4:26b` | `single-shot@gemma4:26b` | simple_factual | pass^1 | em_bounded | exploratory |
| S5.6 | P0 | `retrieval-loop+llm@gemma4:26b` | `single-shot@gemma4:26b` | simple_factual | pass^1 | em_bounded | exploratory |
| S5.7 | P0 | `deep-research@gemma4:26b` | `single-shot@gemma4:26b` | simple_factual | pass^1 | em_bounded | exploratory |
| S5.8 | P0 | `deep-research+llm@gemma4:26b` | `single-shot@gemma4:26b` | simple_factual | pass^1 | em_bounded | exploratory |
| S6.1 | P0 | `retrieval-loop+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^5 | bar | exploratory |
| S6.2 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^5 | bar | exploratory |
| S6.3 | P0 | `retrieval-loop+llm@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^5 | bar | exploratory |
| S6.4 | P0 | `deep-research+llm@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^5 | bar | exploratory |
| E.1 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot-wide@qwen3.5:27b` | multi_step | pass^1 | judge_with_em_on_single_value | sensitivity |
| E.2 | P0 | `retrieval-loop+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^1 | judge_with_em_on_single_value | sensitivity |
| E.3 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^1 | judge_with_em_on_single_value | sensitivity |
| E.4 | P0 | `retrieval-loop+llm@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^1 | judge_with_em_on_single_value | sensitivity |
| E.5 | P0 | `deep-research+llm@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^1 | judge_with_em_on_single_value | sensitivity |
| N.1 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot-wide@qwen3.5:27b` | multi_step | pass^1 | bar_rule_neutralised | sensitivity |
| N.2 | P0 | `deep-research+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | multi_step | pass^1 | bar_rule_neutralised | sensitivity |
| N.3 | P0 | `deep-research+llm@gemma4:26b` | `single-shot@gemma4:26b` | multi_step | pass^1 | bar_rule_neutralised | sensitivity |
| R0 | P1 | `deep-research+llm@qwen3.5:27b` | `single-shot-wide@qwen3.5:27b` | p1_templates | pass^1 | bar | replication of the primary |
| R1.1 | P1 | `retrieval-loop+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | p1_templates | pass^1 | bar | exploratory |
| R1.2 | P1 | `deep-research+llm@qwen3.5:27b` | `single-shot@qwen3.5:27b` | p1_templates | pass^1 | bar | exploratory |
| X0 | P2 | `deep-research+llm@qwen3.5:122b` | `single-shot-wide@qwen3.5:122b` | multi_step | pass^1 | bar | exploratory |
| X1.1 | P2 | `retrieval-loop+llm@qwen3.5:122b` | `single-shot@qwen3.5:122b` | multi_step | pass^1 | bar | exploratory |
| X1.2 | P2 | `deep-research+llm@qwen3.5:122b` | `single-shot@qwen3.5:122b` | multi_step | pass^1 | bar | exploratory |
| X5.1 | P2 | `retrieval-loop@qwen3.5:122b` | `single-shot@qwen3.5:122b` | simple_factual | pass^1 | em_bounded | exploratory |
| X5.2 | P2 | `retrieval-loop+llm@qwen3.5:122b` | `single-shot@qwen3.5:122b` | simple_factual | pass^1 | em_bounded | exploratory |
| X5.3 | P2 | `deep-research@qwen3.5:122b` | `single-shot@qwen3.5:122b` | simple_factual | pass^1 | em_bounded | exploratory |
| X5.4 | P2 | `deep-research+llm@qwen3.5:122b` | `single-shot@qwen3.5:122b` | simple_factual | pass^1 | em_bounded | exploratory |

```json agent_loops:verdicts
[
 {
  "id": "V0",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot-wide@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "primary"
 },
 {
  "id": "S1.1",
  "stage": "P0",
  "config": "retrieval-loop+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S1.2",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S1.3",
  "stage": "P0",
  "config": "retrieval-loop+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S1.4",
  "stage": "P0",
  "config": "deep-research+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S2",
  "stage": "P0",
  "config": "deep-research+llm@gemma4:26b",
  "reference": "single-shot-wide@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S3.1",
  "stage": "P0",
  "config": "single-shot-wide@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S3.2",
  "stage": "P0",
  "config": "single-shot-wide@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S4.1",
  "stage": "P0",
  "config": "retrieval-loop+llm@qwen3.5:27b",
  "reference": "retrieval-loop@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S4.2",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "deep-research@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S4.3",
  "stage": "P0",
  "config": "retrieval-loop+llm@gemma4:26b",
  "reference": "retrieval-loop@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S4.4",
  "stage": "P0",
  "config": "deep-research+llm@gemma4:26b",
  "reference": "deep-research@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S5.1",
  "stage": "P0",
  "config": "retrieval-loop@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S5.2",
  "stage": "P0",
  "config": "retrieval-loop+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S5.3",
  "stage": "P0",
  "config": "deep-research@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S5.4",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S5.5",
  "stage": "P0",
  "config": "retrieval-loop@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S5.6",
  "stage": "P0",
  "config": "retrieval-loop+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S5.7",
  "stage": "P0",
  "config": "deep-research@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S5.8",
  "stage": "P0",
  "config": "deep-research+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "S6.1",
  "stage": "P0",
  "config": "retrieval-loop+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^5",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S6.2",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^5",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S6.3",
  "stage": "P0",
  "config": "retrieval-loop+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^5",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "S6.4",
  "stage": "P0",
  "config": "deep-research+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^5",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "E.1",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot-wide@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "judge_with_em_on_single_value",
  "role": "sensitivity"
 },
 {
  "id": "E.2",
  "stage": "P0",
  "config": "retrieval-loop+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "judge_with_em_on_single_value",
  "role": "sensitivity"
 },
 {
  "id": "E.3",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "judge_with_em_on_single_value",
  "role": "sensitivity"
 },
 {
  "id": "E.4",
  "stage": "P0",
  "config": "retrieval-loop+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "judge_with_em_on_single_value",
  "role": "sensitivity"
 },
 {
  "id": "E.5",
  "stage": "P0",
  "config": "deep-research+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "judge_with_em_on_single_value",
  "role": "sensitivity"
 },
 {
  "id": "N.1",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot-wide@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar_rule_neutralised",
  "role": "sensitivity"
 },
 {
  "id": "N.2",
  "stage": "P0",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar_rule_neutralised",
  "role": "sensitivity"
 },
 {
  "id": "N.3",
  "stage": "P0",
  "config": "deep-research+llm@gemma4:26b",
  "reference": "single-shot@gemma4:26b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar_rule_neutralised",
  "role": "sensitivity"
 },
 {
  "id": "R0",
  "stage": "P1",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot-wide@qwen3.5:27b",
  "population": "p1_templates",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "replication of the primary"
 },
 {
  "id": "R1.1",
  "stage": "P1",
  "config": "retrieval-loop+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "p1_templates",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "R1.2",
  "stage": "P1",
  "config": "deep-research+llm@qwen3.5:27b",
  "reference": "single-shot@qwen3.5:27b",
  "population": "p1_templates",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "X0",
  "stage": "P2",
  "config": "deep-research+llm@qwen3.5:122b",
  "reference": "single-shot-wide@qwen3.5:122b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "X1.1",
  "stage": "P2",
  "config": "retrieval-loop+llm@qwen3.5:122b",
  "reference": "single-shot@qwen3.5:122b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "X1.2",
  "stage": "P2",
  "config": "deep-research+llm@qwen3.5:122b",
  "reference": "single-shot@qwen3.5:122b",
  "population": "multi_step",
  "statistic": "pass^1",
  "label_rule": "bar",
  "role": "exploratory"
 },
 {
  "id": "X5.1",
  "stage": "P2",
  "config": "retrieval-loop@qwen3.5:122b",
  "reference": "single-shot@qwen3.5:122b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "X5.2",
  "stage": "P2",
  "config": "retrieval-loop+llm@qwen3.5:122b",
  "reference": "single-shot@qwen3.5:122b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "X5.3",
  "stage": "P2",
  "config": "deep-research@qwen3.5:122b",
  "reference": "single-shot@qwen3.5:122b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 },
 {
  "id": "X5.4",
  "stage": "P2",
  "config": "deep-research+llm@qwen3.5:122b",
  "reference": "single-shot@qwen3.5:122b",
  "population": "simple_factual",
  "statistic": "pass^1",
  "label_rule": "em_bounded",
  "role": "exploratory"
 }
]
```

## The bootstrap simulation's specification, with the draw order

```json agent_loops:bootstrap_sim
{
 "n": 34,
 "trials_per_arm": 5,
 "replicates": 2000,
 "simulation_rng": "numpy.random.RandomState(1)",
 "bootstrap": {
  "rng": "numpy.random.RandomState.randint",
  "seed": 0,
  "n_boot": 2000,
  "matrix": "resample_indices(34), shared"
 },
 "saturated": [
  14,
  20,
  26
 ],
 "alternative_deltas": [
  0.1,
  0.2,
  0.3
 ],
 "draw_order": "one RandomState(1) for the whole simulation; nulls for s = 14, 20, 26, then alternatives for delta = 0.1, 0.2, 0.3, each over s = 14, 20, 26; per replicate: p for the non-saturated questions (the last n - s positions; the first s have p = 1) as uniform(size=n - s), then the control's n x 5 uniforms, then the treatment's n x 5 uniforms; a trial succeeds when its uniform < p; the treatment's p is min(1, p + delta) on the non-saturated questions under an alternative",
 "interval_rule": "percentile bootstrap of the mean per-question delta; a false verdict is a word other than 'covers zero'",
 "sign_flip": "exact two-sided sign-flip p over the per-question deltas in units of 1/5; reject at p <= 0.05"
}
```

# Copied from the brief

## The declared bar (written before any M47 output existed; fixed in git by F1)
**Questions.** Fixture v1, the multi-step categories: aggregation (10), comparative (8), conditional (8), multi_hop (8). That is 34 questions, all of them.
- Nothing is selected or tuned on fixture v1. So the tune half has no job, and the bar reads all 34.
- The held-out half (17, `split_questions`) is reported as a descriptive sub-view. It is never placed beside M44's numbers (finding 7).

**A departure from the goal's wording, stated so it is not missed.** The goal asks for deterministic exact match wherever a gold value exists.
- This bar uses the gated judge on the 19 single-value multi-step golds as well. Bounded exact match is kept only for simple_factual.
- The reason is finding 6: on committed answers, exact match marked wrong 4 single-value multi-step answers that the judge correctly accepted ("four", "three", "Five", an implied "yes").
- Exact match stays as a guard column, and a declared sensitivity row (E, below) shows whether any verdict depends on this choice.

**Success (per answer).** The label is `correct` under this rule, fixed per question and applied to the scored text:
- **simple_factual** (80): bounded exact match, `exact_match_label(…, bounded=True)`. This is the gate's own reference, and every judge agreed with it on 80 of 80 in M42.
- **Every other category, the 34 multi-step questions included:** the correctness verdict of the gated judge (gpt-oss:120b, `correctness_prompt`).
- **Deterministic guard columns** (reported, not in the bar):
  - bounded exact match on the single-value golds, with its kappa against the judge and every disagreement by id;
  - for composite golds, whether every ";"- or ","-part appears in the answer under bounded matching, with its agreement with the judge.
- **Failures score 0 and stay in the denominator.** These are the model-side failures of the taxonomy (Protocol), plus:
  - an uncited answer: no valid citation by `cited_answer` on the shown context;
  - a loop refusal (`empty_retrieval`, `empty_scratchpad`);
  - NOT IN SOURCES alone (wrong by rule).

  This differs from judge_stored's mean, which leaves failures out. That mean is reported too, labelled, for comparison with M42.
- **Success means `correct`.** `partial` counts 0. The 1 / 0.5 / 0 score is a secondary column.

**Trials.** For each (model, arm, question):
- Trial 0 is greedy: temperature 0, seed 0, the committed request (Protocol, Sampling).
- Trials 1 to 5 are sampled. Every call of that episode uses seed = the trial number, at the sampling settings fixed in F1.
- A question's score is its mean success over trials 1 to 5, which is pass^1. Trial 0 is a secondary row and the comparison with M42.
- **Completeness.** A verdict is computed only when every (question, trial) episode of both arms exists, failure rows included, after resumes.
  - A missing cell is never imputed. If the cell cannot be produced, the verdict reads "incomplete: not computed" and lists the missing ids.
  - Sometimes a whole sampled trial of a model cannot run, for quota or deadline reasons recorded in NOTES before any judge verdict of that model exists. Then pass^1 is the mean over the trials that ran, the same ones for every arm and question. The row states how many, and pass^5 is not computed.

**The primary verdict (V0, one).** `deep-research+llm` minus `single-shot-wide`, policy qwen3.5:27b with reasoning off, on the 34 multi-step questions, pass^1, the bar's label rule.
- This is the context-matched comparison. Both arms run `DeepResearchAgent` with the same search function, staleness, `grade_chunk` filter, scratchpad budget (2,048), answer prompt and `n = len(shown)`. The difference is `n_queries=3, llm=policy` against `n_queries=1, llm=None`: the LLM-planned multi-query RRF union against one search with the question.
- It was chosen before any run because it is the one comparison that separates "the agent's searching helps" from "more context helps".
- **Interval:** a paired percentile bootstrap over the 34 questions. One index matrix (`resample_indices(34)`, 2000 resamples, seed 0, `RandomState`) is shared by every arm. Trials are averaged within a question, and questions are the resampled unit.
- **Words:** computed from the raw, unrounded bounds and stored with the verdict.
  - **Win** ("above zero") when `lo > 0` strictly.
  - **Loss** ("below zero") when `hi < 0` strictly.
  - **Tie** ("covers zero") otherwise. A bound of exactly 0.0 covers zero. For example, 3 questions at +0.2 and the rest at 0 give `lo = 0.0`, which is a tie.
  - Displays round to 3 decimals. Every reader (README, evidence, PLAN test) uses the stored word, and `--check` recomputes it from the raw bounds.

**The declared verdict list. N = 42, fixed now, and kept at 42 whatever is dropped.**
- A row that does not run stays in the list as "not run" or "incomplete", with the reason.
- Configs are named `<arm>@<model tag>`.
- Q = qwen3.5:27b reasoning off, G = gemma4:26b, X = qwen3.5:122b reasoning off.
- MS = the 34 multi-step questions, SF = the 80 simple_factual questions.
- "Bar" = the bar's label rule: judge on MS, bounded exact match on SF, or the declared judge fallback if a gate fails.

| Ids | A | B | Models | Population | Statistic | Label rule | Stage | Count | Role |
|---|---|---|---|---|---|---|---|---|---|
| V0 | `deep-research+llm` | `single-shot-wide` | Q | MS | pass^1 | bar | P0 | 1 | **primary** |
| S1 | `retrieval-loop+llm`, `deep-research+llm` | `single-shot` | Q, G | MS | pass^1 | bar | P0 | 4 | exploratory |
| S2 | `deep-research+llm` | `single-shot-wide` | G | MS | pass^1 | bar | P0 | 1 | exploratory |
| S3 | `single-shot-wide` | `single-shot` | Q, G | MS | pass^1 | bar | P0 | 2 | exploratory (context alone) |
| S4 | `retrieval-loop+llm` vs `retrieval-loop`; `deep-research+llm` vs `deep-research` | | Q, G | MS | pass^1 | bar | P0 | 4 | exploratory (the LLM inside the loop) |
| S5 | `retrieval-loop`, `retrieval-loop+llm`, `deep-research`, `deep-research+llm` | `single-shot` | Q, G | SF | pass^1 | bounded EM | P0 | 8 | exploratory (no-harm) |
| S6 | as S1 | `single-shot` | Q, G | MS | pass^5 | bar | P0 | 4 | exploratory |
| E | V0 and S1 | as there | Q (V0); Q, G (S1) | MS | pass^1 | judge, with bounded EM replacing it on the 19 single-value golds | P0 | 5 | sensitivity |
| N | V0; `deep-research+llm` vs `single-shot` | as there | Q (V0); Q, G | MS | pass^1 | bar, rule-neutralised | P0 | 3 | sensitivity |
| R0 | `deep-research+llm` | `single-shot-wide` | Q | P1 templates | pass^1 over 4 corpora × 5 trials | bar | P1 | 1 | **replication of the primary** |
| R1 | `retrieval-loop+llm`, `deep-research+llm` | `single-shot` | Q | P1 templates | as R0 | bar | P1 | 2 | exploratory |
| X0 | `deep-research+llm` | `single-shot-wide` | X | MS | pass^1 | bar | P2 | 1 | exploratory |
| X1 | `retrieval-loop+llm`, `deep-research+llm` | `single-shot` | X | MS | pass^1 | bar | P2 | 2 | exploratory |
| X5 | the four loop arms | `single-shot` | X | SF | pass^1 | bounded EM | P2 | 4 | exploratory (no-harm) |

- **Pairs that are not repeated.** `retrieval-loop+llm` vs `single-shot` on gemma4:26b appears once (S1). It is not repeated as an S2 row, because `single-shot` is that arm's parent, not a context-matched control.
- **Labels.** Every row except V0 and R0 is labelled "exploratory: one of 42 declared comparisons, not corrected for multiplicity" wherever it appears: the results file (field `role` plus that sentence), the README block, and the PLAN rows. The number 42 is generated from the list's length.
  - In PLAN.md the label is in words without the number, because `test_status_and_item_columns_type_no_number_and_state_the_served_defaults` rejects a digit outside code spans. The count is in the linked README block.
- **Descriptive only (no verdict word):** per-category rows (n = 8 to 10), the 136-question rows, trial 0, the held-out half, and the judge_stored-style mean without failures.

**Beside every verdict (bootstrap sensitivity, declared now, all computed on CPU):**
- the counts of questions with a positive, negative and zero per-question delta;
- the count of questions whose two answer prompts were byte-identical (same prompt sha256) in every trial 1 to 5. These are structural ties: on 10 of the 34 the as-built expansion is `[q, q, q]` (finding 8), and the same happens when the LLM pads;
- an exact paired sign-flip permutation p on the per-question deltas, two-sided, P(|S| ≥ |s_obs|) with S the sum of sign-flipped deltas. It is computed exactly by convolution over the deltas in units of 1/T, where T is the number of scores averaged per question (5 on the fixture, 20 in P1), so no Monte Carlo is involved;
- the truncation count, the `node_capped` count and the infrastructure re-run count of both arms;
- for N rows, the share of episodes neutralised.

The percentile interval stays the verdict, as in the rest of the repository. If the interval and the sign-flip p (at 0.05) disagree on V0 or R0, both are stated in the generated sentence.

**Small-n behaviour of the percentile bootstrap (declared; the numbers come from a committed CPU command).** At n = 34, with most deltas zero, the percentile bootstrap is anti-conservative.
- Review-time checks with the repository's matrix:
  - 4 questions at +1 and the rest at 0 read "win", while an exact sign test gives p = 0.125;
  - 4 questions at +0.2 each (one more correct sampled trial of 5) read "win" at delta +0.024;
  - simulated nulls gave false win or loss rates of about 4 to 8% against a nominal 5%; one ad hoc scenario gave 7.6%.
- `python -m app.eval.agent_loops --bootstrap-sim` (CPU, committed at F1, outcome-free) recomputes this under a fixed specification:
  - **Deterministic cases:** k questions at +1, and k at +0.2, for k = 1 to 6, the rest 0. It reports the verdict word and the sign-flip p.
  - **Nulls:** n = 34, the matrix `resample_indices(34)`, and 5 Bernoulli trials per arm with a per-question success probability shared by both arms.
    - Scenarios: s ∈ {14, 20, 26} questions saturated (p = 1), the rest with p ~ Uniform(0, 1), drawn per replicate.
    - 2,000 replicates per scenario, simulation RNG `numpy.random.RandomState(1)`.
    - Reported: the two-sided false-verdict rate of the interval rule with a Wilson 95% interval, and that of the sign-flip test at 0.05.
  - **Alternatives:** the same scenarios, with the treatment's p raised by δ ∈ {0.1, 0.2, 0.3} on the non-saturated questions (capped at 1). It reports the detection rate.
- Its output is in `agent_loops_design.json` and is copied into the results file. The `does_not_show` sentence on small-n error is generated from it.

**Power, stated now, without a number.** With 34 questions and most per-question deltas expected to be zero, only a large paired difference reads as a win or a loss. Ties are likely and are not evidence of no effect. The committed simulation gives the detection rates. Single-shot already gets the larger part of the multi-step questions right at temperature 0 (finding 5).

**Rule-neutralised sensitivity (N rows).** This handles the fixture-written expander rule in the treatment arm (finding 8).
- Every (question, trial) episode of `deep-research+llm` that ran a query authored `rule-id` or `rule-current` takes the control's success for that same (question, trial): `single-shot-wide` for V0, `single-shot` for S1. That sets its delta to zero.
- The row reports the share of episodes neutralised. If a verdict changes, both are stated.

**Label sensitivity (E rows).** V0 and S1 are recomputed with the judge's label on the 19 single-value multi-step golds replaced by bounded exact match. If a verdict changes, both are stated.

**How "worth its tokens" is read** (declared; the README sentences are generated from these rules and nothing else).
- **Margins, declared now:**
  - **Equivalence margin +0.10** in multi-step mean success (pass^1). That is a tenth of the scale, about 3.4 of 34 questions going from always wrong to always right. It is the smallest gain declared to justify the extra calls. It is a stated judgement, not derived from data.
  - **Harm margin −0.05** in simple_factual success. That is 4 of 80 questions. Single-shot is near-saturated there (80 and 79 of 80 committed), so a larger drop is a visible regression for a lookup.
- **Notation.** A is an LLM-policy arm, C its context-matched control (`single-shot-wide`, for `deep-research+llm` only), and P is `single-shot`.
  - "A−C" is V0 (qwen3.5:27b), S2 (gemma4:26b) or X0 (qwen3.5:122b).
  - "A−P" is S1 (or X1), "C−P" is S3, and "harm" is S5 (or X5).
  - Each sentence names which of its inputs are the primary and which are exploratory.
- **Rules, first match wins:**
  1. (deep-research+llm only) A−C `lo > 0` → "the loop's searching adds correctness that the same context budget from one search does not: Δ [lo, hi]", with its cost multipliers (tokens per question A/C, LLM calls, LLM wall time within job).
  2. (deep-research+llm only) A−C `hi < 0` → "the loop's searching costs correctness against one search with the same context budget: Δ [lo, hi]".
  3. (deep-research+llm only) A−P `lo > 0`, C−P `lo > 0`, and A−C `hi < +0.10` → "the gain over single-shot is a context gain: one wider retrieval gets it with one call; any extra gain from the loop's searching is below +0.10 at 95%".
  4. A−P `lo > 0` → for deep-research+llm: "beats single-shot: Δ [lo, hi]; this design cannot separate searching from context (vs single-shot-wide: Δ [lo, hi])". For retrieval-loop+llm: "beats single-shot while showing at most single-shot's eight chunks: Δ [lo, hi]", with cost multipliers.
  5. A−P `hi < 0` → "costs correctness against single-shot as well as tokens: Δ [lo, hi]".
  6. A−P `hi < +0.10` → "not worth its tokens on these questions: any gain over single-shot is below +0.10 at 95% (Δ [lo, hi]), at ×t the tokens".
  7. Otherwise → "no difference detected at n = 34: Δ [lo, hi] vs single-shot; a gain up to hi is not excluded".
- **Rules 1 and 2** also state A−P with its word.
- **Harm clause** appended to every sentence, from S5 for that arm and model:
  - "no harm to simple lookups beyond −0.05 at 95%" only if `lo ≥ −0.05`;
  - "harms simple lookups: Δ [lo, hi]" if `hi < 0`;
  - otherwise "harm to simple lookups not excluded: Δ [lo, hi]".
- **Where sentences appear.** Per-category rows carry intervals only, with no generated sentence at n = 8 to 10. "When" is answered only descriptively, by the per-category table. As-built arms get intervals and words, not sentences.
- **Banned words.** A test bans "not worth" outside rule 6, "no harm" outside the harm clause's first case, and "context gain" outside rule 3.

**The judge's validity, in the same judge file:**
1. **The calibration gate is re-run:** jury_v2.json's 160 stored items, kappa ≥ 0.6, as judge_stored computes it (`gate_summary`).
2. **A model-free sanity gate, binary to match the binary bar.** It is new, built only from the frozen gold file, and computed by `app/eval/agent_loops.py` from the judge file's verdicts. `--check` recomputes it, because judge_stored computes only gate 1. The sets, for each of the 56 non-simple questions:
   - the gold verbatim (constructed label: correct);
   - for a gold with at least two parts, the gold with its last ";"-part removed (or its last ","-part if there is no ";"): label not correct. It is skipped and counted where there is one part only. The design-time count by this rule is 14 truncated golds, and the implementation records its own;
   - the gold of the next question in the same category (gold order, wrapping) whose gold shares no part with this gold: label not correct.
     - Parts are split on ";" then ",", and compared after `app/rl/reward.py normalise`, so 3e-4 and 3e-04 are one part.
     - For example, q088 skips q081, because they share 3e-04.

   Cited paths are the question's `relevant_paths`, so none is "uncited". The sets go into three JSONL files with ids unique per set. Gate 2 passes when both of these hold:
   - Cohen's kappa of the judge's correct vs not-correct against the constructed labels is ≥ 0.6. The interval over questions is reported; the gate reads the point value, as gate 1 does.
   - At most floor(n_truncated / 10) truncated golds are labelled correct: at most 1 if n_truncated = 14.

   Also reported, not gated:
   - the 3-class kappa;
   - each set's label rates;
   - an over-inclusion set, "gold plus one donor part" (the gold, then "; " and one part of the donor gold), showing the rate labelled correct.
3. **If either gate fails, there is no judge label** and the declared fallback order (leakage risk 5) is read.
   - If no judge passes, the bar is reported on bounded exact match over the 19 single-value multi-step questions only. The header sets `bar_population` = `multi_step_single_value` and `bar_label_rule` = `em_bounded`, labelled "judge failed its gate; a smaller population whose label under-credits paraphrase".
   - The E rows are then "not computed", and composite verdicts stay in the judge file, unpublished.

**P1, the replication (declared now; submitted with P0; read after P0 is committed):**
- **Population:** the variant corpora of seeds 101 to 104, qwen3.5:27b reasoning off, the multi-step templates. Templates whose answer is a builder constant are left out (`app/rl/corpora.py` rule (b), q110's fusion sentence for example). That gives 33 if q110 is the only one, as the implementation will confirm and record. Constant templates are not run.
- **Label and trials:** the same label rule and the same judge file, gated once. Trials 1 to 5.
- **Score:** a template's score is its mean success over the 4 corpora × 5 trials.
- **Resampling unit:** the template. A percentile bootstrap over templates (2000, seed 0) is used, never over the 4 × 33 questions, because the same template repeats across corpora and resampling questions would overstate n.
- **Verdicts:** R0 (the primary's comparison) and R1, read with the same words.
- **Replication reading (R0 against V0; R1 against S1, exploratory):**
  - both `lo > 0` → "replicated: a win on fixture v1 and on the variant corpora";
  - both `hi < 0` → "replicated: a loss on both";
  - both cover zero → "consistent: no effect detected in either";
  - one excludes zero and the other covers it → "not replicated: fixture <word>, variants <word>";
  - they exclude zero on opposite sides → "contradicted: fixture <word>, variants <word>".
- P1 never replaces the primary.
- **Independence from P0's outcome:**
  - P1's generation jobs are tasks of the same Slurm array as P0, submitted at once after F2, with P0 at the lower task indices.
  - P1 can be dropped only for quota or deadline reasons recorded in NOTES before any P0 judge verdict exists. Its rows then read "not run".
  - P1's judge segments are queued after P0's.

**P2, the scale point (qwen3.5:122b reasoning off; declared now; submitted at F2 on its own partition):**
- The same fixture population, label rule, trials and intervals.
- Its verdicts are X0, X1 and X5, all exploratory. No new primary.
- Read with the same rules, and stated beside the 27B's within the same table.
- Its trial 0 differs from the 27B's: its params blob has no `presence_penalty` (Protocol). This is stated.

## Arms (one policy model at a time; everything else identical)
All arms share one search function, `search(q) = prefer_current(index.retrieve(q, k=50).hits, clusters, q)`:
- `index` is built as `llm_eval.DEFAULT_CONFIG` builds it: hybrid BM25 + bge-small, RRF, bge-reranker-v2-m3 over the fused top 50, the router, and the version clusters of staleness Tier 1.
- It is the step Deep Research runs for its queries, and `_retrieve`'s ranking with staleness actually applied to the chunks (finding 4).
- The retrieval-loop arms receive it through the new `retrieve` parameter.
- The Deep Research arms run their own code, unchanged: `rrf_union_paths` calls `index.retrieve(q, k=50)` per query, and `prefer_current` runs once, on the union.
- Searches are served through a caching proxy over the index (see "Retrieval parity and the search cache").

The answer step is `build_prompt` unchanged, with `n` always passed explicitly. A loop receives `q.question` and nothing else from the gold row.

| Arm | Searches | LLM calls | What the answer call sees (`build_prompt(q, shown, n=…)`) | Reference for the context question |
|---|---|---|---|---|
| `single-shot` (the parent: one retrieval, one answer) | 1 | 1 | `shown` = top 8 of `search(question)`; `n = 8` (`TOP_N`) | — |
| `single-shot-wide` | 1 | 1 | `DeepResearchAgent(n_queries=1, llm=None)`: Deep Research's code path with the one query `q`, including the same staleness, `grade_chunk` filter and `Scratchpad(token_budget=2048)`. `shown` = every scratchpad item; `n = len(shown)` | — |
| `retrieval-loop` (as built, shared search with staleness Tier 1) | 1 to 3 | 1 | `shown` = the hits `RetrievalAgent` hands its generator (graded hits of the last search, or that search's hits if none pass); `n = 8` | parent `single-shot` |
| `retrieval-loop+llm` | 1 to 3 | 2 to 6 | as above, graded by the LLM over the last search's top 8; `n = 8` | parent `single-shot`. This is not a context-matched control: the grader can show fewer chunks |
| `deep-research` (as built) | 3 (possibly identical queries) | 1 | every scratchpad item; `n = len(shown)` | context-matched control `single-shot-wide` |
| `deep-research+llm` | 3 | 2 | every scratchpad item; `n = len(shown)` | context-matched control `single-shot-wide` |

- In the wide arms each item is still cut at 1,200 characters by `sources_block`. The 2,048-token scratchpad budget counts the full chunk text (`tokenize()`).
- A test builds the wide arms' prompts on the fixture with the hash embedder and asserts that every scratchpad item's tag appears in the answer prompt. Without that, a reused 8-source generator would silently turn the primary comparison into a staleness-and-filter comparison.

Which steps become LLM calls, node by node. Everything else stays as built and is labelled so in the file.
- **`retrieval-loop+llm`:**
  - route: the rule router (served, row `1.6`);
  - plan: an event only;
  - search: the shared retrieval function;
  - grade: the LLM, one call per search over that search's top 8, returning the relevant sources and whether they are enough;
  - stop: when the LLM says enough, or after `max_iters` = 3 (as built);
  - rewrite: the LLM, one call;
  - verify: an event only (as built);
  - answer: the LLM.
  - Evidence is NOT carried across iterations: the answer is built from the last search, as the loop is built. It is the replace-style (CRAG-like) loop.
- **`deep-research+llm`:**
  - plan: `expand_queries(question, n=3, llm=policy)`, the prompt already in the code ("Write 2 short alternative search queries for: …"). Its rule-written additions (finding 8) stay, as built; they are recorded per query and neutralised in a declared sensitivity row.
  - search: `rrf_union_paths` over the three queries (each through `index.retrieve`), then `prefer_current` once on the union, as built;
  - grade: `grade_chunk`, as built (a filter, not an LLM);
  - scratchpad: 2048;
  - answer: the LLM.
  - It is the accumulate-style loop.
- **The as-built rows** use the heuristic nodes, with the LLM only in the answer slot. They answer "is it the loop structure or the LLM inside it?"

Code changes. New behaviour is opt-in and defaults stay byte-identical. New code goes in NEW modules, because M46 edits the same agent area.
- **`app/agent/retrieval_loop.py`:** `RetrievalAgent` gains three optional keyword arguments.
  - `retrieve(query) -> RetrievalResult`: default `index.retrieve`.
  - `grader(question, hits) -> (relevant_hits, enough: bool, record: dict)`: the default is today's `grade_chunk` rule, with `enough = len(relevant) >= min_relevant`.
  - `rewriter(question, queries, hits, iteration) -> (query, record)`: default `rewrite_query`.
  - Nothing else changes. A new test pins the default path: events, answers and fail reasons on the fixture, with the hash embedder and `extractive_answer`, must equal a snapshot taken before the change.
  - The existing agent tests (`tests/eval/test_agent_mcp_multimodal.py`, `tests/eval/test_v3_frontier.py`) and `demo_export` must still pass unchanged.
- **`app/agent/llm_nodes.py` (new):** the LLM grader and rewriter. It holds the two prompts below as constants with their sha256, the parse rules, and the declared rule for an unreadable reply.
- **`app/eval/agent_loops.py` (new):**
  - a metered Ollama client. Every call of every arm goes through it and stores the role, prompt template id and prompt sha256, the raw reply, `prompt_eval_count`, any cached-prompt count field the server returns, `eval_count`, durations, `done_reason`, the options sent, `think`, any error with its class (failure taxonomy), and truncation;
  - the six arms, the caching search proxy and the shard runner;
  - the exporter to judge_stored JSONL, the assembler, `--check`, `--design-findings` and `--bootstrap-sim`.
- **No edits** to `deep_research.py`, `generate.py`, `llm_eval.py`, `harness.py` or `judge_stored.py`. Deep Research is driven through its existing `llm` and `generator` parameters, and the generator wrapper calls `build_prompt(q, shown, n=len(shown))`.
- **Recorded per question**, so a tie can say whether the loop acted:
  - who wrote each query: `question`, `llm`, `llm-preamble` (an LLM line ending in ":"), `rule-id`, `rule-current` or `question-pad`;
  - how many distinct queries ran;
  - the iterations, stop reason, grader verdicts and rewrites.

**The scored text.** Exact match, the judge's input, the citation parse, the grounding checks and deduplication all use the raw generator reply of the answer call, as the metered client captured it.
- They never use `AgentAnswer.text`, which may carry the low-confidence prefix (finding 9).
- `AgentAnswer.confidence` is recorded separately, and the low-confidence rate is reported per arm.
- Citations are parsed with `cited_answer(raw_reply, shown)`, never from `AgentAnswer.citations`, which both loops fill from the context.

## The new prompts (frozen by digest; copied byte for byte into `bench/prereg/agent_loops.md` and `app/agent/llm_nodes.py`)
**Templates and filling:**
- Each template is the text of its code block below: UTF-8, lines joined by "\n", no trailing newline. Its sha256 is taken over that text, placeholders included.
- The digests, computed from this brief's code blocks by that rule, are:
  - GRADER `1c63c7be88850975f16864ce239755f71da212cbb8e64581083c13ca181cc118`
  - REWRITE `d602f828f03484dd9917089790fcc4491e8b2773f47dee171b831afb14a1cfa2`
  
  Two reviewers computed them independently. The implementer copies the computation into NOTES.md first thing.
- The test pins these literal digests and also checks the texts in `bench/prereg/agent_loops.md`. It never opens this brief, which is outside the repository.
- Placeholders are exactly `{sources}`, `{question}`, `{queries}` and `{paths}`. They are filled in one pass, by a regex substitution over those four names, so inserted text is never re-scanned.
- Not `str.format`: the JSON braces in the grader's last line stay literal.
- `{sources}` = `sources_block(hits[:8])`, the answer prompt's own format.
- `{queries}` = the searches so far, in order, joined by "\n".
- `{paths}` = the distinct paths of the last search's top 8, in rank order, joined by "\n".

GRADER:
```
You decide whether a search of a research project's files found what a question needs.

{sources}

Question: {question}
Which sources contain information the answer needs, and do these sources together contain everything needed to answer the question completely?
Reply JSON {"relevant": [source numbers], "enough": true | false}.
```
REWRITE:
```
You search a research project's files (run configs, logs, job scripts, result tables, source files, paper drafts) to answer a question.
Question: {question}
Searches so far:
{queries}
Files the last search returned:
{paths}
They do not contain everything the answer needs. Write one new search query of a few words that would find what is still missing.
Reply with the query only.
```
Parse rules:
- **Grader:** the first JSON object in the reply.
  - `enough` must be a JSON boolean, and `relevant` a JSON list.
  - Within `relevant`, entries that are not integers, or not in 1..number of sources shown, are dropped and counted as `grader_out_of_range`. Duplicates are dropped. The remaining list may be empty.
  - An unreadable reply (no JSON object, a missing key, or a wrong type) counts as `relevant` = all shown and `enough` = true: the loop stops and answers. Such replies are counted per arm as `grader_unparsed`. That is a labelled fallback, never silent.
- **Rewriter:** the first non-empty line, with quotes and markdown stripped, at most 200 characters. An empty reply stops the loop, counted as `rewrite_empty`.
- **Expander:** as built in `expand_queries`. Each query's author is recorded (kinds above).
- **Node calls capped at `num_predict`** (`done_reason` "length") are parsed as they are and counted as `node_capped`.

## Pre-registration and freeze (makes the bar enforceable from a clone)
This brief and NOTES.md are outside git (the study-guide directory is not a repository). The freeze therefore lives in the repository.

- **F1, the first freeze commit, made before the pilot.** It adds `bench/prereg/agent_loops.md`, which holds:
  - the bar text as written below;
  - the enumerated verdict list with N, the margins and the label rule;
  - the GRADER and REWRITE texts with their sha256, and the parse rules;
  - the failure taxonomy and the declared infrastructure defects;
  - the sampling procedure and its resolved values (HF repository id, revision, card values, params-blob digest, the options sent per model);
  - the bootstrap simulation's specification.

  F1 also commits `bench/results/agent_loops_design.json` (`--design-findings` and `--bootstrap-sim`, both outcome-free CPU commands) and the code constants. A test checks the constants against the file's texts and the literal digests above.
- **The pilot** runs on dev corpora at F1's code. Its summary, `bench/results/agent_loops_pilot.json` (through `provenance.py`), is committed.
- **F2, the second freeze commit.** It appends a section "Pilot-decided values" to the prereg file and changes nothing above it. That section holds:
  - the gemma4:26b think-mode outcome;
  - the context length;
  - the cache-probe result and therefore the token method;
  - the node-call `num_predict`;
  - the chars-per-token bound;
  - the job sizing;
  - and, if the pilot's format rule triggered it, the v2 prompt texts with their digests and the dev evidence that motivated them.
- **Enforcement.**
  - Fixture generation and judge jobs refuse to run unless HEAD descends from F2 (`git merge-base --is-ancestor`) and `bench/prereg/agent_loops.md` at HEAD is byte-identical to F2's.
  - The preflight job (retrieval only, no LLM) and the pilot refuse to run unless HEAD descends from F1 with F1's prereg text unchanged as a prefix.
  - The results header records the F1 and F2 SHAs, the prereg file's sha256, and the `sacct` submit time of the first fixture job (an external timestamp).
  - `make bench-agent-loops-check` and a test in `tests/eval` both verify:
    - F1 and F2 are ancestors of HEAD;
    - F1's prereg file is a byte prefix of F2's;
    - HEAD's prereg file equals F2's and hashes to the header's value.
  - CI's eval job checks out full history (`fetch-depth: 0` in ci.yml), so this runs in CI. It also needs the PR merged with a merge commit, the repository's practice (the log shows "Merge pull request #64"). A squash merge would drop F1 and F2; the report says so.
- **The pilot sample**, fixed now: per model, the first 10 multi-step questions in gold order of each dev corpus (seeds 201 and 202), so 20 questions. All six arms run at trials 0 and 1, which gives 40 episodes per arm and 240 answer calls per model.
- **Prompt versions.** The prompts above are v1. Development on dev corpora may produce one revision, v2, under these rules:
  - **Trigger.** v1 fails the pilot's format rule only on qwen3.5:27b's pilot calls (the primary's policy): `grader_unparsed` over 20% of its grader calls, or `rewrite_empty` over 20% of its rewriter calls. A node's rate counts only if it has at least 20 calls in the sample. gemma4:26b's format goes through its think-mode rule (Protocol), not through this trigger.
  - **Scope.** The change is limited to format instructions: no domain words, no fixture names.
  - **Check.** v2 is run on the same pilot sample before F2. There is no v3: whichever version has the lower failure rate on that node runs on the fixture for every model, labelled with its version. v1 never runs on the fixture if v2 replaced it.
  - **Record.** v2 and its dev evidence are committed in F2, and both versions' pilot rates are reported.
  - After F2, any prompt, parser or label-rule change is a new labelled version, and both versions' results are reported.

## Protocol
**Models:**
- **qwen3.5:27b**, digest 64ae5b1d651f…, Q4_K_M, with `think: false` on every call. This is M42's think-off configuration. It is fixed whatever the pilot shows. Format failures are counted under the declared rules, and a rate over 20% is reported to the coordinator before the fixture runs.
- **gemma4:26b**, digest 001e5dafc3c7…, Q4_K_M: the second family, and the pair M50 uses.
  - **Think-mode rule (mechanical, on gemma's pilot sample before any fixture call):** `think: false` is kept if all three hold. Otherwise the reasoning-on branch applies.
    - every call's `thinking` is empty;
    - fewer than 5% of its 240 answer replies are empty or uncited;
    - at least 80% of its grader replies parse, out of at least 40.
  - **The reasoning-on branch** (declared now, a reduced and labelled budget):
    - gemma runs `single-shot`, `single-shot-wide`, `retrieval-loop+llm` and `deep-research+llm` on the 34 multi-step questions only, trials 1 to 5, with no `num_predict` on any call;
    - configs are named `<arm>@gemma4:26b-think`, and every row is labelled "reasoning on";
    - S1, S2, S3 and S6 for gemma are computed; S4 and S5 for gemma are "not run";
    - if the pilot's per-call timings project this budget above 20 GPU-hours, gemma drops out of P0, and its rows read "not run: reasoning could not be turned off within budget".
  - Not gpt-oss:20b, which shares the judge's family.
- **qwen3.5:122b (P2)**, digest 8b9d11d807c5…, with `think: false`, as a scale point.
- **The judge is gpt-oss:120b**, digest 714d86958b6e…: not from any policy family.
  - Its settings are the committed judge request: temperature 0, seed 0, no `think` key, context 8192.
  - The first segment of `agent_loops_judge_gpt-oss-120b.json` runs with `-c 16` and `LLAMA_ARG_THREADS=16`, and every later segment keeps that. This is a new file, so M42's default-thread setting does not bind it.
- **The server is Ollama 0.40.16** with the 2026 store. Every digest is read from `/api/tags` and `/api/ps` and recorded, and a run refuses a tag without one. The old store and 0.34.3 are used only under judge fallback (2).

**Sampling.** The procedure is fixed now. Its values are resolved and committed in F1, before the pilot, so they are not chosen on any outcome.
- **Repositories, pinned at the revisions read on 2026-11-25:**
  - qwen3.5:27b → `Qwen/Qwen3.5-27B` @ `81a287ca484a5e71148f5beb7f367bb5286d70f9`. The GGUF's `general.license.link` names this repository.
  - gemma4:26b → `google/gemma-4-26B-A4B-it` @ `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`. The GGUF's `general.base_model.0.repo_url` names `google/gemma-4-26B-A4B`, the pretrained base. The `-it` card is the one whose `base_model` is that repository, and it is the chat model Ollama packages with a chat template.
  - qwen3.5:122b → `Qwen/Qwen3.5-122B-A10B` @ `dc4d348443bc740c68e2d77492492c11606384d5`.
- **Precedence for trials 1 to 5, key by key, over temperature, top_k, top_p, min_p, presence_penalty and repeat_penalty:**
  1. the value the pinned card recommends for non-thinking (instruct) use, or its only recommendation if it gives one set;
  2. else the params blob (pinned digest);
  3. else the neutral value: min_p 0, presence_penalty 0, repeat_penalty 1.
  
  The GGUF's `general.sampling.*` keys are never used. All six keys are sent explicitly on every call of every sampled episode: grader, rewriter, expander and answer. The prereg file records the card text each value came from, the blob, and the options as sent. The values are not typed into this brief.
- **Trial 0** is the committed request: `{temperature: 0, seed: 0}` plus `think`. It therefore inherits the params blob's other keys:
  - presence_penalty 1.5, top_k 20 and top_p 0.95 for qwen3.5:27b;
  - top_k 64, top_p 0.95 and draft_num_predict 3 for gemma4:26b;
  - top_k 20 and top_p 0.95, with no presence_penalty, for qwen3.5:122b.
  
  The blob and the request are recorded, and trial 0 is secondary.
- **Node calls** (grader, rewriter, expander) carry `num_predict` 256, except under gemma's reasoning-on branch. Answer calls carry no `num_predict`, as committed.

**Server:**
- **Context length:** the same for every arm. It is fixed in F2 from outcome-free lengths:
  - the pilot measures chars per token on dev prompts and takes its minimum, r;
  - the preflight job (below) computes the character length of every fixture wide prompt that needs no LLM (`single-shot-wide` and as-built `deep-research`), lengths only;
  - with L the largest of those and of the dev wide prompts, the context is 16384 if L / r × 1.25 + 2048 ≤ 16384, else 32768.
- `OLLAMA_NUM_PARALLEL=1`.
- `LLAMA_ARG_THREADS` = the CPUs allocated.
- Server-log prompt truncations are counted per job, and a truncated call is flagged in its row.

**Order and timing:**
- A P0 job runs one model, one trial and one question half: blocks of 17 questions in gold order, 4 blocks per job.
- Inside a block the six arms run one after another over the block's questions, in an order rotated by trial and block number. A time-limit cut therefore leaves at most one block incomplete, and never puts some arms of a question on another node.
- Cost per question: LLM calls, searches, prompt and output tokens, and LLM wall seconds (the sum of the episode's client-measured call durations). Wall time is compared only inside one job (same node, GPU and threads), as ratios to the control.
- Search time is reported as search count × the preflight's median search time on one GPU, labelled, because cached searches cost no time in the job.

**Failure taxonomy (declared now).** Every error is classified when it happens.
- **Infrastructure:**
  - connection refused or reset;
  - HTTP 5xx;
  - the server process gone, or no reply to `/api/version` within 10 s after an error;
  - CUDA out of memory (server log);
  - node failure;
  - job killed (time limit, preemption, cancellation).
- **Model-side:**
  - a client timeout (600 s) while the server answers `/api/version`;
  - an empty reply;
  - an answer reply with no valid citation, or otherwise unusable;
  - a prompt truncated by the server, or an answer call ending with `done_reason` "length". This is "a truncated call": a failure row, with truncation counts in every verdict row.
- **Node replies** follow the parse rules (`grader_unparsed`, `grader_out_of_range`, `rewrite_empty`, `node_capped`) and are counted. They are not failure rows by themselves.
- **Stop and resume:**
  - Five consecutive calls ending in errors of either class stop the job. The sweeper's resume array continues it (Checkpoint and resume).
  - On resume, rows whose failure is infrastructure are run again with the same seed and options. That is not a re-draw: a new line is appended with `attempt` + 1, the old line stays, and the assembler uses the last attempt.
  - Model-side failure rows are kept and score 0.
  - Re-run counts per arm are reported.
- **Declared infrastructure defects** that allow a full re-run of a job, shard or stage:
  1. a model digest, Ollama version, context length, thread count or option set that differs from the frozen values (header and `/api/ps` checks);
  2. the reranker not loaded (overlap fallback), or a search cache whose sha256 differs from the committed one;
  3. a stored prompt whose sha256 does not rebuild from the chunk table (a runner bug, found by `--check`);
  4. a job that ran from a commit not descending from F2, or with a changed prereg file;
  5. a trajectories file unreadable before its last line (a storage fault).
- **Re-run rules.**
  - The decision is recorded in NOTES (time, defect, evidence) before any judge verdict of that run exists.
  - Both runs are kept and named.
  - These five are detected mechanically, so the re-run is primary.
  - A defect outside this list, found by reading, allows a re-run only under the same recording rule. The first complete run then stays primary and both are reported.

**Tokens:**
- Counted from the server's `prompt_eval_count` and `eval_count` per call, plus any cached-prompt count field the server returns.
- The pilot checks that `prompt_eval_count` does not fall when the same prompt is sent twice (prompt-cache reuse).
- If it does fall:
  - tokens are recounted from the stored prompts with each model's own tokenizer files from the pinned repository revisions above. These are a few MB each, an allowed download; none is cached now;
  - if those cannot be had, tokens are reported as a server-count lower bound beside prompt characters, labelled.
- Judge calls are not system cost.
- For V0 the file reports the shown-context model tokens per arm (`prompt_eval_count` of the answer call) and the scratchpad tokens used, so "context-matched" is checked with numbers.

**Retrieval parity and the search cache** (hard checks; any mismatch stops the run):
- **The preflight job** runs after F1, on `-p gpu --constraint=rtx8000`, retrieval only with no LLM. It computes `search(q)` for every query string that needs no LLM, on fixture v1, on the replication corpora and on the dev corpora:
  - each question;
  - the as-built expansion's queries;
  - `rrf_union_paths` inputs.
  
  For each query it stores the whole `RetrievalResult`: the ranked top 50 as (chunk id, rank, score, bm25, dense, rrf, rerank), the route decision, and a hash of the list. It also stores the wide-prompt character lengths. All of this goes in `bench/results/agent_loops.search_cache.json.gz` (sha256 recorded).
  - The proxy rebuilds fresh `RetrievalHit` objects from the chunk table on every call. `prefer_current` reads only paths, text and order, but it rewrites `hit.rank` in place, so cached objects are never shared between calls.
  - It reads the field `retrieved_paths` of `bench/results/jury_v3_answers_qwen3.5-27b_think-off.json` and nothing else. For every question, the file-level paths of `search(question)` (distinct, in rank order, top 8) must equal that field. Those are `_retrieve`'s post-staleness paths in the same configuration, generated on an RTX 8000.
- **Generation jobs** serve those query strings from the cache, so identical queries get identical chunk ids on any card.
  - Queries written by an LLM are searched in the job on its GPU, with a cache inside the job keyed by query string.
  - Each job records its GPU type and the hash of every in-job search's ranked top 50.
- **CPU parity test** (hash embedder): it asserts the same paths against `_retrieve` on all 136 questions.
- **Assertions in the run:**
  - the first search of both retrieval-loop arms equals `single-shot`'s ranked chunk ids for that question;
  - `single-shot-wide`'s one search equals `search(question)`;
  - the reranker loads (`reranker_loaded`; no overlap fallback).

**Comparison with M42 (descriptive, not a reproduction):**
- Trial 0 of `single-shot` with qwen3.5:27b uses M42's prompt, request, digest and server. M42 generated that file on a Quadro RTX 8000 (its `device.device_name`). Each job's GPU type is recorded, and the comparison states whether the two cards match. It is not pinned, because a pinned task cannot share the array's single header.
- M42's generator was shown pre-staleness chunks (finding 4), so equal answers are expected only where the two top 8s coincide.
- The file reports, for those questions and for the rest separately, how many answers are byte-identical and how often the labels agree.

**Held-out discipline:**
- Fixture v1 is the test set and is never used for development.
- Development uses only variant corpora written by `app/rl/corpora.py write_variants` at run time, outside the repository: seeds 201 and 202. That covers parse rules, think mode, timing and context size, and at most the one v2 prompt revision defined under "Pre-registration and freeze".
- The dev corpora come from the fixture's builder and its 34 multi-step templates. So development is not template-blind, and `does_not_show` says so.
- The first fixture call is a full run, not a smoke run: smokes run on dev corpora. The preflight job's retrieval-only fixture searches use no LLM and produce no outcome.

## Leakage risks and the check for each
1. **Prompts or rules tuned to fixture answers.**
   - The prompt texts are in this brief and in the prereg file, and the answer prompt is the committed one.
   - Development happens on seeds 201 and 202 only. F1 and F2 SHAs, and the first fixture job's submit time, are in the header.
   - Test: each prompt constant's sha256 equals the literal digest pinned in the test, and the text in `bench/prereg/agent_loops.md`.
   - Test: no literal of the NEW prompts (grader, rewriter) contains a fixture question, gold answer, run id (40 to 55, `run_0NN`) or corpus path.
   - Disclosed, not changed: the committed answer prompt (`build_prompt`, frozen for comparability) contains the example tag `[configs/run_047.yaml:0-255]`.
     - That file is behind several multi-step golds (q091, q107, q109, q111).
     - The example is identical in every arm, so it cannot favour one, and it names no file of the replication corpora (run ids 60 and up).
     - It is written into the results file and `does_not_show`.
2. **Gold reaching the policy.**
   - The runner passes `q.question` only. The gold row never enters a loop, as in `harness._retrieve`'s contract.
   - The runner opens no file under `bench/results` except, in the preflight, the `retrieved_paths` field of the jury_v3 answers file.
   - Test: the gold file and `jury_v3_answers_qwen3.5-27b_think-off.json` are replaced by copies whose answers, extractive answers and paths are sentinel strings never present in the corpus. No stored prompt, query or reply may then contain a sentinel.
3. **Fixture-specific rules inside the loops.** These are `expand_queries`' regex and "current" rule, the router's keyword rules and the staleness rules.
   - Every query is recorded with its author, and the share per arm is reported.
   - The rule-written queries also reach `deep-research+llm` (finding 8). The N rows neutralise them.
   - The as-built rows carry PLAN row 8's label ("keyword rules written for this fixture").
4. **Design-time reads.** Findings 1 to 9 above, including the committed verdicts used to size headroom and the four disagreements between exact match and the judge.
   - They are written into the results file as `not_blind`, from `agent_loops_design.json`, as `rrf_sweep` does.
   - Nothing in the bar was set from M47 outputs: there were none when it was written.
5. **Judge self-preference.**
   - Test: for every answer set, the judge of that set is not from that set's policy family (qwen, gemma, gpt-oss).
   - Fallback order, declared:
     - (1) gpt-oss:120b;
     - (2) if it cannot load or misses either gate: gemma4:26b judges the qwen3.5 sets, and qwen2.5:7b (old store, 0.34.3; jury_v3 gate 0.9509) judges the gemma4:26b sets. Each judge is used only if it passes both gates in its own file. Every set is then judged by another family.
       - Under (2), only within-model verdicts are published.
       - No cross-model comparison and no pooled number is published, because the sets were judged by different judges.
       - P2's 122B rows are not placed beside the 27B's.
     - (3) otherwise the deterministic fallback population.
6. **The judge sees the gold.** That is by design (`correctness_prompt`), and it is shown no retrieved context. The sanity sets are built from the gold file only and judged under the same prompt.
7. **Replication corpora overlapping development or M44's training.**
   - The seed sets are disjoint: dev 201 and 202, replication 101 to 104, M44 training 1 to 32. A test asserts this.
   - Questions whose text equals a fixture question are listed. That is harmless for evaluation, since nothing is trained, but it is stated.
   - Constant-answer templates (`app/rl/corpora.py` rule (b)) are left out of the replication metric, because they repeat fixture golds.
   - judge_stored computes `cited_in_corpus` against fixture v1's MANIFEST, so that field is meaningless for P1 rows. It is labelled so in the judge file's reading and never published for P1.
8. **Re-running for a better outcome.**
   - A shard that dies is resumed, not re-drawn: infrastructure rows run again with the same seed, and model-side rows stay.
   - A full re-run happens only under the failure taxonomy's rules, and both runs are kept and named.
   - Seeds are fixed per trial.
9. **Memorisation of the fixture by the policy models.** The corpus is synthetic and specific to this repository. Whether a model saw it in training cannot be checked, and that is stated. The replication corpora are generated fresh from seeds no earlier run used, which bounds this.

## What the result will NOT show (written into `does_not_show`)
- **Agents in general.** These are the two loops as built, with an LLM at the nodes named above.
  - The retrieval loop replaces evidence instead of accumulating it.
  - Neither loop has an LLM verifier or critic.
  - No ReAct or Search-R1 tool loop runs (M44's episode is not re-run).
  - A loss here is a loss of these loops.
- **A treatment free of fixture rules.** `deep-research+llm` keeps the as-built expander's regex and "current" additions whenever the LLM yields too few lines. The N rows bound their effect; they do not remove it from the main rows.
- **Prompt sensitivity.** There is one frozen prompt per node (two if v2 is triggered), so how much the result depends on wording is untested.
- **Template-level generalisation.** The dev and replication corpora share the fixture's 34 templates. Development is not template-blind, and P1 replicates across corpora, not across templates.
- **Any corpus but a synthetic one.** Fixture v1 has 61 files and 34 multi-step questions, 8 to 10 per category, so the per-category intervals are wide.
- **Small-n error control.** At n = 34 with mostly-zero deltas the percentile bootstrap is anti-conservative. The committed simulation's false-verdict rate and its deterministic examples are quoted here, generated from `agent_loops_design.json`. 42 comparisons are declared, and the secondaries are not corrected for multiplicity.
- **Another retrieval stack.** There is one: the jury configuration with bge-small. A stronger retriever changes the headroom.
- **Other models or settings.** Two open models (three with P2) run at Q4_K_M through Ollama, reasoning off (gemma4 as decided by the pilot's rule), at one sampling setting each. Reasoning-on loops, larger contexts and other quantisations are not measured.
- **Judge correctness beyond what its gates test.**
  - The judge is gated on single values (calibration) and on constructed composite strings (sanity set). That is not a test on paraphrased real composite answers.
  - The judge prompt ignores style and length, and bounded matching credits containment, so both can credit an answer that lists the gold among extra values. The over-inclusion set and columns measure this; they do not remove it.
  - Agreement with exact match on single values is reported, nothing more.
- **Production cost.** Costs are server token counts and LLM wall time on one GPU per job, with one request at a time and searches charged at a preflight median. They are not production latency or dollar cost, and not the served Claude path.
- **Semantic support.** Grounding is literal (paths in the shown context, values in the cited bytes), not entailment.
- **Long-run reliability.** pass^k is from 5 trials per question.
- **A fully neutral answer prompt.** The committed answer prompt's example citation names a fixture file that several multi-step golds come from. It is the same in every arm, and the replication corpora do not contain that file.
- **The committed jury rows.** The single-shot rows here show post-staleness chunks. M42's committed answers were generated from pre-staleness chunks (finding 4), so the two are not the same measurement.
- **A comparison with M44.** M44 used a 1.5B model under strict exact match. Its numbers are not placed beside these.


# Pilot-decided values (F2)

Appended at the second freeze commit from the committed pilot summary (dev corpora 201 and 202 only; no LLM call touched fixture v1 before this commit) and the preflight's retrieval-only search cache. Nothing above this section changed. Each value below was decided by the rule the section above declares for it; where the section above left a choice open, the choice is listed under `choices`.

```json agent_loops:pilot_decided
{
 "pilot_file": "bench/results/agent_loops_pilot.json",
 "pilot_file_sha256": "915dd40ca820acb262c49e86547eba153a851c21812c7d572bd7bb57b5b673dc",
 "search_cache": "bench/results/agent_loops.search_cache.json.gz",
 "search_cache_sha256": "3b39f69fed7f4c4c6d3d17a7179d0c9e6de7d59ea8a743f696948cc743381017",
 "gemma4_26b_think_rule": {
  "thinking_nonempty_calls": 0,
  "answers_empty_or_uncited": {
   "count": 26,
   "n": 240,
   "rate": 0.1083
  },
  "grader": {
   "calls": 42,
   "unparsed": 1
  },
  "think_false_kept": false,
  "outcome": "the reasoning-on branch (reduced, labelled budget)"
 },
 "gemma4_26b_fixture_configuration": "the reasoning-on branch: configs <arm>@gemma4:26b-think, every row labelled 'reasoning on'; the arms single-shot, single-shot-wide, retrieval-loop+llm and deep-research+llm on the 34 multi-step questions, sampled trials 1 to 5 (no trial 0), no num_predict on any call, `think: true` sent on every call, the sampling options above (the card's one set, for all uses); S1, S2, S3 and S6 for gemma computed, S4 and S5 for gemma 'not run'",
 "reasoning_on_budget": {
  "rule": "gemma drops out of P0 if the projected budget exceeds 20 GPU-hours",
  "projected_gpu_hours": 4.96,
  "basis": "the dev-only branch probe (its own WORK; the pilot sample's 20 questions, the four branch arms, trial 1, context 16384): mean wall seconds per episode summed over the four arms, x 34 questions x 5 trials",
  "seconds_per_question_trial": 104.98,
  "m42_basis_projected_gpu_hours": 12.48,
  "drops": false
 },
 "context_length": 16384,
 "context_rule_inputs": {
  "L": 12035,
  "r_chars_per_token_min": 2.2421,
  "bound_tokens": 8757.7,
  "rule": "16384 if L / r x 1.25 + 2048 <= 16384, else 32768"
 },
 "chars_per_token_bound_r": 2.2421,
 "token_method": "server counts: prompt_eval_count did not fall when the same prompt was sent twice",
 "cache_probe_falls": {
  "gemma4:26b": false,
  "qwen3.5:27b": false
 },
 "node_num_predict": {
  "qwen3.5:27b": 256,
  "qwen3.5:122b": 256,
  "gemma4:26b": "none (reasoning-on branch)"
 },
 "format_rule": {
  "qwen3.5:27b": {
   "grader": {
    "calls": 42,
    "unparsed": 0,
    "unparsed_rate": 0.0,
    "out_of_range": 0
   },
   "rewriter": {
    "calls": 2,
    "empty": 0,
    "empty_rate": 0.0
   }
  },
  "triggered_nodes": [],
  "outcome": "not triggered: v1 runs on the fixture"
 },
 "prompt_versions_on_the_fixture": {
  "grader": "grader.v1",
  "rewriter": "rewrite.v1"
 },
 "job_sizing": {
  "pilot": {
   "limit_hours_per_half_job": 2.5,
   "by_model": {
    "gemma4:26b": {
     "projected_hours_per_block_job": 0.5,
     "shard": "block",
     "basis": "the branch probe's mean wall seconds per episode, summed over the four branch arms, x 17 questions"
    },
    "qwen3.5:27b": {
     "projected_hours_per_half_job": 0.78,
     "shard": "half"
    }
   },
   "basis": "the pilot's mean wall seconds per episode on multi-step dev questions, summed over the six arms, x 68 questions"
  },
  "P0 qwen3.5:27b": "question halves h0, h1 (68 questions each), one task per (trial, half), trials 1 to 5 then 0",
  "P0 gemma4:26b": "one task per (sampled trial, block of 17 multi-step questions): shards b0, b1",
  "P1": "one task per variant corpus (seeds 101 to 104), trials 1 to 5",
  "array": "one generation array, P0 at the lower task indices (qwen3.5:27b, then gemma4:26b), then P1; %2",
  "P2": "qwen3.5:122b on dgxh h200, one job per trial group 0,1/2,3/4,5, context as above"
 },
 "truncation": {
  "rule": "truncating input prompt|truncated = [1-9]",
  "pilot_recount": {
   "22150784": {
    "server_log_truncations": 0,
    "context_filled_calls": 0,
    "flagged_in_rows": 324,
    "calls": 324
   },
   "22150785": {
    "server_log_truncations": 0,
    "context_filled_calls": 0,
    "flagged_in_rows": 323,
    "calls": 323
   }
  },
  "detector_fix": "53cb7ff",
  "note": "the pilot ran at ef7a587, whose detector matched llama-server's `truncated = 0` release line and so flagged every call; it was corrected before this commit (the rule above, plus each call's prompt and output tokens against the context); the recount from the kept server logs finds no truncated pilot call"
 },
 "choices": {
  "reasoning-on request": "F1 does not say whether the branch sends `think: true` or omits the key; it sends `think: true`",
  "E and N rows for gemma": "F1 names S4 and S5 as not run under the branch and is silent on E.4, E.5 and N.3; they are S1 (and deep-research+llm vs single-shot) recomputed with another label rule from the arms that ran, so they are computed",
  "branch timings": "the drop rule names 'the pilot's per-call timings', and the pilot ran gemma with think false only; a dev-only branch probe supplied reasoning-on timings (the pilot file's gemma_think_rule.branch_projection); its success and citation rates decide nothing",
  "export names": "a reasoning-on model's judge files carry its label: P0_gemma4-26b-think_<arm>_t<trial>_ms.jsonl",
  "branch commit": "ce1cf8e"
 }
}
```
