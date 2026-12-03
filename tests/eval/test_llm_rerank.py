"""M52: prompted open LLMs as rerankers against fine-tuned rerankers at the same depth (app/eval/llm_rerank*.py).

Pins every declared value, the readers, the pointwise score, the outcome and answer tables, the leakage guards, and runs
the whole pipeline (worklist, generation with a fake server, merge, reproduce, scoring of all three families, rescore,
--bar) on a fake root with the real fixture and two small fake BEIR sets; no model and no network.
"""

from __future__ import annotations

import gzip
import itertools
import json
import shutil
import tempfile
from pathlib import Path

import pytest

from app.eval import llm_rerank as core
from app.eval import llm_rerank_bar as bar
from app.eval import llm_rerank_gen as gen
from app.eval import llm_rerank_parse as parse
from app.eval import llm_rerank_spec as spec
from app.retrieval import rankgpt

ROOT = Path(__file__).resolve().parents[2]
CHAIN20 = " > ".join(f"[{i}]" for i in range(1, 21))

# ---------------------------------------------------------------- pins


def test_pinned_values_at_d0():
    assert spec.ATTEMPT == 1
    assert spec.MUTABLE == ("NUM_PREDICT", "GPT_OSS_THINK", "POINTWISE_MODE", "NUM_CTX_SENT")
    assert spec.NUM_PREDICT == {"qwen3.5-27b": {"listwise": 200, "pointwise": 16}, "gpt-oss-120b": {"listwise": 4096},
                                "qwen3.5-122b": {"listwise": 200}, "qwen2.5-7b": {"listwise": 200}}
    assert spec.GPT_OSS_THINK == "low" and spec.POINTWISE_MODE == "logprob" and spec.NUM_CTX_SENT == {}
    assert parse.NORMALISE_STEPS == ()
    assert spec.NUM_PREDICT_RAISE == {200: 400, 4096: 6144} and spec.TRUNCATION_LIMIT == 0.05 and spec.LOGPROB_COVERAGE == 0.95
    assert {t: m["digest"] for t, m in spec.MODELS.items()} == {
        "qwen3.5-27b": "64ae5b1d651fb2709d5928ccb8dcfb4bb2cc9c2c8001ac34497e36a6cf905b59",
        "gpt-oss-120b": "714d86958b6e870a9320e78126ac1ce3477727a1cd9bf7194b8ace0d84c62fd8",
        "qwen3.5-122b": "8b9d11d807c57feb1e2ecb0d6cbf40334c37dcc3523bed5540af4f927f112a37",
        "qwen2.5-7b": "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"}
    assert {t: m["server"] for t, m in spec.MODELS.items()} == {"qwen3.5-27b": "0.40.16", "gpt-oss-120b": "0.40.16", "qwen3.5-122b": "0.40.16",
                                                                "qwen2.5-7b": "0.34.3"}
    assert spec.THINK == {"qwen3.5-27b": False, "gpt-oss-120b": "low", "qwen3.5-122b": False, "qwen2.5-7b": None}
    assert spec.CONTEXT_LENGTH == 16384 and spec.OPTIONS_BASE == {"temperature": 0, "seed": 0}
    assert spec.LOGPROB_FIELDS == {"logprobs": True, "top_logprobs": 10} and spec.KEEP_ALIVE == "60m"
    assert spec.RERANKER_REVISIONS == {"bge-reranker-v2-m3": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
                                       "mxbai-rerank-large-v2": "ca7e1ee484c37c0ddd8d178a9a5c33cec575c5e6",
                                       "bge-small-en-v1.5": "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"}
    from app.eval import llm_query_spec as m46

    assert m46.RETRIEVAL_MODELS["reranker"]["revision"] == spec.RERANKER_REVISIONS["bge-reranker-v2-m3"]  # X1's loader checks this one
    assert m46.RETRIEVAL_MODELS["embedder"]["revision"] == spec.RERANKER_REVISIONS["bge-small-en-v1.5"]
    assert spec.DEPTH == 20 and spec.K == {"fixture": 50, "beir": 100} and spec.REPRO_ABS_TOL == 1e-12
    assert spec.RERANK_SHAPE == {"top": 20, "max_length": 512, "precision": "fp32"}
    assert (spec.P0, spec.X1, spec.X2) == ("hybrid@bge-small", "hybrid+bge-rerank@bge-small/fp32-512/top20",
                                           "hybrid+mxbai-rerank-large-v2@bge-small/fp32-512/top20")
    assert spec.ARMS == {"L27": "hybrid+listwise[qwen3.5-27b]@bge-small/top20", "G120": "hybrid+listwise[gpt-oss-120b]@bge-small/top20",
                         "P27": "hybrid+pointwise[qwen3.5-27b]@bge-small/top20"}
    assert spec.family_counts()["bar"] == 27 and len(spec.bar_cells()) == 27
    assert spec.DETERMINISM_N == 20 and spec.PROBE_B_DEADLINE_HOURS == 48


def test_the_mutable_values_appear_only_in_their_assignments():
    src = (ROOT / "app/eval/llm_rerank_spec.py").read_text()
    blank = gen.blank_assignments(src, spec.MUTABLE)
    assert "value='low'" not in blank and "value='logprob'" not in blank  # only in GPT_OSS_THINK and POINTWISE_MODE
    assert "value='low'" in gen.blank_assignments(src, ()) and "value='logprob'" in gen.blank_assignments(src, ())
    assert "4096" not in json.dumps(spec.BAR) and '"low"' not in json.dumps(spec.REQUEST) + json.dumps(spec.BAR)


def test_the_x2_loader_checks_the_pinned_revision_first():
    calls = []
    with pytest.raises(RuntimeError, match="pinned"):
        gen._load_mxbai_reranker(revision_of=lambda m: "0" * 40, loader=lambda *a, **k: calls.append(a))
    assert calls == []  # nothing loaded

    class Fake:
        device = "cpu"

    score, rev, info = gen._load_mxbai_reranker(revision_of=lambda m: spec.RERANKER_REVISIONS["mxbai-rerank-large-v2"],
                                                loader=lambda *a, **k: Fake(), check=lambda m, n: {"passed": True})
    assert rev == spec.RERANKER_REVISIONS["mxbai-rerank-large-v2"] and info["load_and_score"] == {"passed": True}
    assert info["shape"] == spec.RERANK_SHAPE and callable(score)


# ---------------------------------------------------------------- the readers


@pytest.mark.parametrize("reply,status", [
    (CHAIN20, "permutation"), ("", "no_completion"), (None, "no_completion"), ("The ranking is [1] > [2]", "not_a_chain"),
    ("[21] > " + CHAIN20, "out_of_range"), ("[1] > " + CHAIN20, "repeated_id"), ("[3] > [1] > [2]", "partial"),
])
def test_the_strict_reader_keeps_m16s_statuses(reply, status):
    assert parse.strict(reply).status == status
    assert rankgpt.read_permutation(reply, 20).status == status  # unchanged at D0: normalise only strips


def test_the_repaired_reading_completes_a_chain():
    r = parse.repaired("[3] > [1] > [3] > [25]")
    assert r.status == "repaired" and r.order[:2] == [2, 0] and sorted(r.order) == list(range(20)) and r.order[2:] == [i for i in range(20) if i not in (0, 2)]
    assert parse.repaired(CHAIN20).status == "permutation"
    assert parse.repaired("I think [2] first").status == "not_a_chain" and parse.repaired("").status == "no_completion"


@pytest.mark.parametrize("fault,reply", [
    ("code_fence", "```\n" + CHAIN20 + "\n```"), ("code_fence", "```text\n" + CHAIN20 + "\n```"), ("trailing_period", CHAIN20 + "."),
    ("ranking_label", "Ranking: " + CHAIN20), ("ranking_label", "RANKING:" + CHAIN20), ("surrounding_quotes", '"' + CHAIN20 + '"'),
    ("surrounding_quotes", "`" + CHAIN20 + "`"),
])
def test_each_format_fault_has_one_step_and_is_off_at_d0(fault, reply):
    assert parse.faults_in(reply) == [fault]
    assert parse.strict(reply).status != "permutation"  # off at D0
    assert parse.normalise(reply, [fault]) == CHAIN20
    assert rankgpt.read_permutation(parse.normalise(reply, [fault]), 20).status == "permutation"
    with pytest.raises(ValueError):
        parse.normalise(reply, ["lowercase"])  # nothing outside the closed list
    assert parse.faults_in(CHAIN20) == []


def test_listwise_reading_of_cache_entries():
    ok = {"reply": "[2] > [1] > " + " > ".join(f"[{i}]" for i in range(3, 21)), "prompt_eval_count": 100}
    assert parse.listwise_reading(ok, "strict", spec.MAIN) == ([1, 0] + list(range(2, 20)), "permutation")
    assert parse.listwise_reading({"error": "HTTP 500"}, "strict", spec.MAIN)[1] == "failed"
    assert parse.listwise_reading({"reply": CHAIN20, "prompt_eval_count": 16300}, "strict", spec.MAIN)[1] == "overflowed"
    assert parse.listwise_reading({"reply": "[2] > [1]", "done_reason": "length"}, "repaired", spec.MAIN)[1] == "repaired"


def _pos(token, logprob, top):
    return {"token": token, "logprob": logprob, "top": [{"token": t, "logprob": lp} for t, lp in top]}


def test_the_pointwise_scored_position_and_score():
    import math

    positions = [_pos(" ", -0.1, []), _pos("<think>", -0.1, []), _pos("Yes", math.log(0.6),
                 [("Yes", math.log(0.6)), (" yes", math.log(0.1)), ("No", math.log(0.2)), ("Maybe", math.log(0.1))])]
    rec = parse.logprob_record(positions)
    assert rec["index"] == 2 and rec["pre"] == [" ", "<think>"] and rec["n_top"] == 4
    assert [t["token"] for t in rec["yes_no"]] == ["Yes", " yes", "No"]  # only yes/no entries kept, summed by strip().lower()
    s, st = parse.pointwise_score({"reply": "Yes", "logprob_record": rec}, spec.MAIN, mode="logprob")
    assert st == "logprob" and abs(s - 0.7 / 0.9) < 1e-12
    assert parse.pointwise_score({"reply": "Yes", "logprob_record": rec}, spec.MAIN, mode="binary") == (1.0, "binary")
    none = parse.logprob_record([_pos("", 0, []), _pos(" ", 0, []), _pos("\n", 0, []), _pos(" ", 0, []), _pos("Yes", 0, [("Yes", 0)])])
    assert none["index"] is None  # looked for within the first 4 positions only
    assert parse.pointwise_score({"reply": "no.", "logprob_record": none}, spec.MAIN, mode="logprob") == (0.0, "binary_fallback")
    assert parse.pointwise_score({"reply": "Perhaps", "logprob_record": None}, spec.MAIN, mode="logprob") == (0.5, "unparseable")
    assert parse.pointwise_score({"error": "x"}, spec.MAIN) == (0.5, "failed")
    assert parse.pointwise_score({"reply": "Yes", "prompt_eval_count": 16380}, spec.MAIN) == (0.5, "overflowed")
    assert parse.pointwise_order([0.5, 0.9, 0.5, 1.0]) == [3, 1, 0, 2]  # ties in fused order
    assert parse.logprob_record(None) is None and gen.positions_from_response({"response": "Yes"}) is None
    resp = {"logprobs": [{"token": "Yes", "logprob": -0.1, "bytes": [89], "top_logprobs": [{"token": "Yes", "logprob": -0.1}, {"token": "No", "logprob": -2.4}]}]}
    assert gen.positions_from_response(resp) == [_pos("Yes", -0.1, [("Yes", -0.1), ("No", -2.4)])]


# ---------------------------------------------------------------- the outcome and answer tables

OUTCOME_TABLE = {  # F S Q
    "AAA": "better", "CAA": "better", "BAA": spec.RULE5, "BBB": "worse", "CBB": "worse", "ABB": spec.RULE6,
    "AAB": "split on BEIR", "CAB": "split on BEIR", "BAB": "split on BEIR", "ABA": "split on BEIR", "CBA": "split on BEIR", "BBA": "split on BEIR",
    "BAC": "mixed", "BCA": "mixed", "ABC": "mixed", "ACB": "mixed",
    "AAC": "not separated", "CAC": "not separated", "ACA": "not separated", "CCA": "not separated", "CBC": "not separated",
    "BBC": "not separated", "CCB": "not separated", "BCB": "not separated", "ACC": "not separated", "CCC": "not separated", "BCC": "not separated",
}
WORD = {"A": "above zero", "C": "covers zero", "B": "below zero"}


def test_the_outcome_table_over_all_27_triples():
    assert len(OUTCOME_TABLE) == 27
    for code, expected in OUTCOME_TABLE.items():
        assert bar.outcome(dict(zip(spec.DATASETS, (WORD[c] for c in code)))) == expected, code
    from collections import Counter

    assert Counter(OUTCOME_TABLE.values()) == spec.OUTCOME_COUNTS
    assert bar.outcome({"fixture": "above zero", "scifact": None, "fiqa": "above zero"}) == "open"
    assert bar.outcome({"fixture": "above zero", "scifact": "withheld", "fiqa": None}) == "withheld"


# codes: Y YES, Y' YES+suffix, C ONLY..., C' ..., N NO, N' NO+suffix, E NOT AGAINST THE STRONGEST, E' +suffix, E2 BEIR, E3 DATASETS, F
CODES = {"W": "withheld", "O": "open", "Y": spec.ANSWERS[2], "Y'": spec.ANSWERS[3], "C": spec.ANSWERS[4], "C'": spec.ANSWERS[5], "N": spec.ANSWERS[6],
         "N'": spec.ANSWERS[7], "E": spec.ANSWERS[8], "E'": spec.ANSWERS[9], "E2": spec.ANSWERS[10], "E3": spec.ANSWERS[11], "F": spec.ANSWERS[12]}
# rows o2, columns o1, both in spec.OUTCOMES order: withheld, open, better, worse, split, rule5, rule6, mixed, not separated
ANSWER_TABLE = {
    "withheld":      "W  W  W  W  W  W  W  W  W",
    "open":          "W  O  O  O  O  O  O  O  O",
    "better":        "W  O  Y  N  Y  Y  N' Y  Y",
    "worse":         "W  O  C  N  E  C' N' E  E",
    "split on BEIR": "W  O  C  N  E2 C' N' E2 E2",
    spec.RULE5:      "W  O  Y' N  Y' Y' N' Y' Y'",
    spec.RULE6:      "W  O  C  N  E' C' N' E' E'",
    "mixed":         "W  O  C  N  E2 C' N' E3 E3",
    "not separated": "W  O  C  N  E2 C' N' E3 F",
}


def test_the_answer_table_over_all_81_pairs():
    assert list(ANSWER_TABLE) == list(spec.OUTCOMES)
    n = 0
    for o2, row in ANSWER_TABLE.items():
        for o1, code in zip(spec.OUTCOMES, row.split()):
            assert bar.answer(o2, o1) == CODES[code], (o2, o1)
            n += 1
    assert n == 81


def test_the_named_toy_cases():
    words = lambda f, s, q: {"fixture": WORD[f], "scifact": WORD[s], "fiqa": WORD[q]}  # noqa: E731
    o2 = bar.outcome(words("A", "B", "B"))  # below zero vs X2 on SciFact and FiQA, above on the fixture
    assert o2 == spec.RULE6
    assert bar.answer(o2, "not separated") == "NO, NOT AGAINST THE STRONGEST, ON SCIFACT AND FIQA; THE FIXTURE DISAGREES"
    assert bar.answer(o2, spec.RULE6) == "NO ON SCIFACT AND FIQA; THE FIXTURE DISAGREES"
    assert bar.answer(bar.outcome(words("C", "B", "A")), "not separated") == "THE BEIR SETS DISAGREE"  # M46's grader pattern
    assert bar.answer("better", "worse") == "NO"


def test_no_generated_sentence_uses_a_banned_word():
    for o2, o1, o0 in itertools.product(spec.OUTCOMES, repeat=3):
        text = spec.SENTENCE.format(model="qwen3.5:27b", o2=o2, o1=o1, o0=o0, answer=bar.answer(o2, o1))
        assert bar.banned(text) == []
    for text in (*spec.OUTCOME, *spec.ANSWER, *spec.DOES_NOT_SHOW, json.dumps(spec.BAR)):
        assert bar.banned(text) == [], text
    assert bar.banned("This should be used") == ["should"]


def test_the_verdict_display():
    block = {"ndcg@10": {"delta": 0.0, "lo": 0.0, "hi": 0.0001, "delta_raw": 4e-5, "lo_raw": 2e-6, "hi_raw": 1e-4}, "verdict": "above zero"}
    assert bar.fmt_cell({"word": "above zero", "block": block}, 0.0123) == "+0.0000 [+2.0e-06, +0.0001] above zero (q 0.012)"
    assert bar.fmt_cell({"word": None, "missing": "no results file"}, None) == "open (no results file)"
    assert bar.fmt_cell({"word": "withheld"}, None) == "withheld"


def test_read_time_bh_puts_a_cut_cell_at_p_1():
    from app.eval.llm_query_bar import bh_qvalues

    assert bh_qvalues([0.01, 1.0, 0.04]) == pytest.approx([0.03, 1.0, 0.06])
    fam = bar.family_cells({}, None)  # nothing scored: every declared cell is missing
    assert len(fam["bar"]) == 27 and all(c["p"] == 1.0 and c["q"] == 1.0 for c in fam["bar"])
    assert len(fam["secondary"]) == spec.family_counts()["secondary"]


# ---------------------------------------------------------------- keys, prompts, leakage, names


def test_cache_keys_differ_by_model_and_by_method():
    p = "prompt"
    keys = {spec.cache_key(m, meth, p) for m in spec.MODELS for meth in spec.MODEL_METHODS[m]}
    assert len(keys) == 5
    assert spec.request_fields(spec.CONTINUITY, "listwise").get("think", "absent") == "absent"
    assert spec.request_fields(spec.SECOND, "listwise")["think"] == "low" and spec.request_fields(spec.MAIN, "listwise")["think"] is False
    assert spec.request_fields(spec.MAIN, "pointwise")["logprobs"] is True and "logprobs" not in spec.request_fields(spec.MAIN, "listwise")
    payload, err = gen.request_payload(spec.SECOND, "pointwise", p)
    assert payload is None and "NUM_PREDICT" in err


def test_no_gold_field_or_path_reaches_a_bar_prompt():
    from app.eval.gold import GoldQuestion

    sentinel = "SENTINEL_9f2c"
    q = GoldQuestion(id="q999", question="what learning rate did run 40 use", category=f"cat_{sentinel}", answer=f"answer {sentinel}",
                     relevant_paths=[f"logs/{sentinel}.out"], notes=sentinel)
    texts = {"u1": "chunk text one", "u2": "chunk text two"}
    paths = {"u1": f"logs/{sentinel}.out", "u2": "configs/x.yaml"}
    head = ["u1", "u2"] * 10
    for method in ("listwise", "pointwise"):
        for prompt in core.query_prompts(method, "fixture", "bar", q.question, head, texts.get, paths.get):
            assert sentinel not in prompt and "File: " not in prompt and "configs/x.yaml" not in prompt
        path_prompts = core.query_prompts(method, "fixture", "path", q.question, head, texts.get, paths.get)
        assert all("File: " in p for p in path_prompts)  # the labelled path variant only
    assert spec.passage("fixture", "bar", "a/b.py", "text") == "text"
    with pytest.raises(ValueError):
        spec.passage("scifact", "path", None, "text")
    assert spec.passage("scifact", "bar", None, "x" * 2500) == "x" * 2000


def test_beir_query_loading_reads_the_text_only(tmp_path):
    from app.eval.llm_query_gen import load_queries

    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "1", "text": "claim one", "metadata": {"SENTINEL": [{"label": "SUPPORT"}]}}) + "\n")
    texts = load_queries(tmp_path, ["1"])
    prompt = core.query_prompts("listwise", "scifact", "bar", texts["1"], ["d"] * 20, lambda u: "doc", lambda u: None)[0]
    assert "SENTINEL" not in prompt and "claim one" in prompt


def test_no_m52_row_name_equals_an_existing_row_name():
    mine = {r["row"] for r in spec.LLM_ROWS} | {spec.M16_ANCHOR}
    existing = set()
    for rel in ("bench/results/rerank_arms.json", "bench/results/llm_query_arms.json", "bench/results/beir_scifact_llm_query_arms.json",
                "bench/results/beir_fiqa_llm_query_arms.json", "bench/results/small_rerankers.json"):
        blob = json.loads((ROOT / rel).read_text())
        for key in ("results", "rows"):
            existing |= {r.get("config") for r in blob.get(key) or []}
        for scope in ("all_questions", "held_out", "test_split"):
            existing |= {r.get("config") for r in (blob.get(scope) or {}).get("results") or []}
        existing.add((blob.get("listwise") or {}).get("config"))
    assert existing and not (mine & existing)
    assert {spec.P0, spec.X1, spec.X2} <= existing  # the references are the committed rows by design


def test_the_d0_to_d1_check_allows_only_the_named_assignments():
    a0 = (ROOT / "app/eval/llm_rerank_spec.py").read_text()
    b0 = (ROOT / "app/eval/llm_rerank_parse.py").read_text()
    c0 = (ROOT / "app/eval/llm_rerank_bar.py").read_text()
    a1 = a0.replace('GPT_OSS_THINK: str | None = "low"', "GPT_OSS_THINK: str | None = None").replace(
        '"gpt-oss-120b": {"listwise": 4096}', '"gpt-oss-120b": {"listwise": 6144}')
    b1 = b0.replace("NORMALISE_STEPS: tuple[str, ...] = ()", 'NORMALISE_STEPS: tuple[str, ...] = ("trailing_period",)')
    assert a1 != a0 and b1 != b0
    assert gen.d0_d1_problems(a0, a1, b0, b1, c0, c0) == []
    assert gen.assigned(a1, "GPT_OSS_THINK") is None and gen.assigned(b1, "NORMALISE_STEPS") == ("trailing_period",)
    bad = gen.d0_d1_problems(a0, a0.replace("DEPTH = 20", "DEPTH = 10"), b0, b0.replace("SCORED_WITHIN = 4", "SCORED_WITHIN = 5"), c0, c0 + "\n")
    assert len(bad) == 3


def test_the_probe_rules_are_mechanical():
    def item(model, method, **kw):
        base = {"model": model, "method": method, "variant": "bar", "dataset": "scifact", "completed": 100, "truncated": 0, "thinking_nonempty": 0,
                "format_faults": {}, "logprob_yes_no": None, "errors": [], "server": []}
        return {**base, **kw}

    rules = gen.probe_rules({"a": item(spec.MAIN, "listwise", truncated=6, format_faults={"trailing_period": 1}),
                             "b": item(spec.MAIN, "pointwise", logprob_yes_no=94),
                             "c": item(spec.SECOND, "listwise", completed=0, errors=["HTTP 400: invalid think value"]),
                             "d": item(spec.CONTINUITY, "listwise", server=[{"context_length": 8192}]),
                             "e": item(spec.STRETCH, "listwise", thinking_nonempty=2)})
    assert rules["ii_num_predict"] == {"qwen3.5-27b|listwise": {"from": 200, "to": 400, "truncated": 6, "calls": 100}}
    assert rules["iv_pointwise_mode"] == "binary" and rules["iii_gpt_oss_think"] is None
    assert rules["v_normalise_steps"] == ["trailing_period"] and rules["vi_num_ctx_sent"] == {"qwen2.5-7b": 16384}
    assert rules["i_stop"]
    calm = gen.probe_rules({"a": item(spec.MAIN, "listwise", truncated=5), "b": item(spec.MAIN, "pointwise", logprob_yes_no=95)})
    assert calm["ii_num_predict"] == {} and calm["iv_pointwise_mode"] == "logprob" and calm["iii_gpt_oss_think"] == "low"


# ---------------------------------------------------------------- the whole pipeline on a fake root


def _fake_beir(base: Path, name: str, n_queries: int, n_docs: int = 60):
    d = base / name
    (d / "qrels").mkdir(parents=True)
    docs = [f"{name[0]}{i:03d}" for i in range(n_docs)]
    with (d / "corpus.jsonl").open("w") as fh:
        for i, doc in enumerate(docs):
            j = 5 if i == 6 else i  # documents 5 and 6 are identical: their pointwise prompts are one call (same_prompt_as)
            fh.write(json.dumps({"_id": doc, "title": f"title {j}", "text": f"document {j} about topic {j % 7}"}) + "\n")
    qids = [f"{name[0]}{i:03d}" for i in range(n_queries)]  # query ids equal to document ids exercise BEIR's identical-id filter
    with (d / "queries.jsonl").open("w") as fh:
        for i, q in enumerate(qids):
            fh.write(json.dumps({"_id": q, "text": f"query {i} topic {i % 7}", "metadata": {"SENTINEL": []}}) + "\n")
    with (d / "qrels" / "test.tsv").open("w") as fh:
        fh.write("query-id\tcorpus-id\tscore\n")
        for i, q in enumerate(qids):
            for j in (3, 8, 25):
                fh.write(f"{q}\t{docs[(i + j) % n_docs]}\t{1 + (j % 2)}\n")
    p0 = {q: [docs[(i * 7 + j) % n_docs] for j in range(30)] for i, q in enumerate(qids)}
    texts = {q: f"query {i} topic {i % 7}" for i, q in enumerate(qids)}
    return qids, p0, texts


class FakeServer:
    """Listwise: a chain from the fused order, varied by query (full reversed, partial, repeated, prose); pointwise:
    yes or no with logprobs; `fail` makes every call an HTTP error."""

    def __init__(self, fail: bool = False):
        self.fail = fail
        self.calls = 0

    def __call__(self, base_url, payload):
        self.calls += 1
        if self.fail:
            return None, "HTTP 400: model rejected the request"
        h = sum(payload["prompt"].encode()) % 10
        base = {"done_reason": "stop", "eval_count": 30, "prompt_eval_count": 900, "total_duration": 1, "thinking": ""}
        if "logprobs" in payload:
            word = "Yes" if h % 2 else "No"
            lp = [{"token": word, "logprob": -0.05 * (h + 1), "top_logprobs": [{"token": "Yes", "logprob": -0.05 * (h + 1)}, {"token": "No", "logprob": -0.1 * (10 - h)}]}]
            return {**base, "response": word, "logprobs": lp}, None
        ids = list(range(20, 0, -1))
        reply = {0: "[1] > [2]", 1: "[1] > [1] > [2]", 2: "Here: [3] > [1]"}.get(h, " > ".join(f"[{i}]" for i in ids))
        return {**base, "response": reply}, None


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    from app.eval import per_question
    from app.eval.gold import load_gold

    import os

    os.environ["M52_GPU_NAME"] = "Fake GPU"  # the parents step's timing entry and the generation's calls on one GPU type
    root = tmp_path_factory.mktemp("m52root")
    data = tmp_path_factory.mktemp("m52data")
    work = tmp_path_factory.mktemp("m52work")
    (root / "bench" / "results").mkdir(parents=True)
    (root / "bench" / "llm_query").mkdir(parents=True)
    for rel in ("bench/corpus", "bench/gold"):
        (root / rel).symlink_to(ROOT / rel)
    for rel in ("bench/results/rerank_arms.json", spec.M43_FILES["fixture"], str(per_question.sidecar_path(Path(spec.M43_FILES["fixture"])))):
        shutil.copy(ROOT / rel, root / rel)
    fx = core.FixtureData(root)
    gold = fx.gold
    chunk_ids = sorted(fx.by_id)
    p0s, texts, ids = {}, {}, {}
    p0s["fixture"] = {q.id: [chunk_ids[(i * 5 + j) % len(chunk_ids)] for j in range(50)] for i, q in enumerate(gold)}
    texts["fixture"] = {q.id: q.question for q in gold}
    ids["fixture"] = {"test": [q.id for q in gold], "dev": [gold[0].id]}
    for name, n in (("scifact", 12), ("fiqa", 14)):
        qids, p0, tx = _fake_beir(data, name, n)
        p0s[name], texts[name], ids[name] = p0, tx, {"test": qids, "dev": [qids[0]]}
    (root / spec.DEV_IDS).write_text(json.dumps(ids))
    x1_of, x2_of = (lambda head: list(reversed(head))), sorted

    def expected_lists(name):
        out = {spec.P0: [], spec.X1: [], spec.X2: []}
        for q in ids[name]["test"]:
            raw = p0s[name][q]
            for row, head in ((spec.P0, raw[:20]), (spec.X1, x1_of(raw[:20])), (spec.X2, x2_of(raw[:20]))):
                out[row].append(core.finish(name, q, core.with_head(raw, head)))
        return out

    m46 = {}
    for name in spec.DATASETS:
        lists = expected_lists(name)
        m46[name] = {"queries": [{"id": q, "p0_sha256": core.list_sha256(lists[spec.P0][i]), "p1_sha256": core.list_sha256(lists[spec.X1][i])}
                                 for i, q in enumerate(ids[name]["test"])]}
    with gzip.open(root / spec.M46_PARENTS, "wt") as fh:
        json.dump(m46, fh)
    # fake M43 BEIR files from the expected lists: SciFact reproduces; FiQA's X2 mean is moved (X2 alone withheld)
    from app.eval import beir

    for name in ("scifact", "fiqa"):
        qids = ids[name]["test"]
        lists = expected_lists(name)
        _, _, qrels = beir.load_beir(data / name, "test")
        sc = core.beir_scores(qids, qrels, {"lists": lists, "inputs": [p0s[name][q][:20] for q in qids]})
        metrics = ["ndcg@10", "recall@10", "recall@100", "mrr@10"]
        results = []
        for row in (spec.P0, spec.X1, spec.X2):
            means = {m: round(sum(sc[row][m]) / len(qids), 4) for m in metrics}
            if name == "fiqa" and row == spec.X2:
                means["ndcg@10"] = round(means["ndcg@10"] + 0.0001, 4)
            results.append({"config": row, "retrieval": {**means, "n_queries": len(qids)}, "ranking_sha256": core.trec_sha256(row, qids, lists[row])})
        (root / spec.M43_FILES[name]).write_text(json.dumps({"results": results, "device": {"device_name": "Fake 2080"}}))
        per_question.sidecar_path(root / spec.M43_FILES[name]).write_text(json.dumps(
            {"ids": qids, "metrics": metrics, "scores": {r: {m: sc[r][m] for m in metrics} for r in (spec.P0, spec.X1, spec.X2)}}))

    class FakeBackend:  # the first stage by query text; a reranker by a fixed rule (X1: reversed head, X2: sorted head)
        def __init__(self, p0_by_text, rule):
            self.p0_by_text, self.rule = p0_by_text, rule

        def first_stage(self, text, vec=None):
            return list(self.p0_by_text[text])

        def rerank(self, query, units):
            return [(u, 1.0 / (i + 1)) for i, u in enumerate(self.rule(list(units)))]

    def backends(name):
        by_text = {texts[name][q]: p0s[name][q] for q in ids[name]["test"] + ids[name]["dev"]}
        return FakeBackend(by_text, x1_of), FakeBackend(by_text, x2_of), {"X1": {"fake": True}, "X2": {"fake": True}}

    meta = gen.parents_command(root, data, work / "parents", list(spec.DATASETS), backends=backends, expected=None)
    assert all(c["m46_parents_queries_differ"] == {"p0": 0, "x1": 0} for c in meta["checks"].values())
    assert all(v["equal"] for name in ("scifact", "fiqa") for v in meta["checks"][name]["m43_ranking_sha256"].values())
    (root / "bench" / "llm_rerank").mkdir(parents=True)
    shutil.copy(work / "parents" / "parents.json.gz", root / core.PARENTS)
    shutil.copy(work / "parents" / "ce_timing.parents.json", work / "ce_timing.parents.json")
    parents = core.load_parents(root)
    repro = core.reproduce_command(root, data)
    (root / core.REPRODUCTION).write_text(json.dumps(repro, indent=1, sort_keys=True))
    # worklists, generation (a fake server), merge
    gen.worklist_command(root, data, work, list(spec.DATASETS), "test")
    plan = []
    for d in spec.DATASETS:
        for model in spec.MODELS:
            for method in spec.MODEL_METHODS[model]:
                for variant in ("bar", "path"):
                    if variant == "path" and (d != "fixture" or model not in (spec.MAIN, spec.SECOND)):
                        continue
                    if d == "fiqa" and model == spec.SECOND:
                        continue  # cut (2026-12-07 rule)
                    plan.append((d, method, variant, model))
    for d, method, variant, model in plan:
        fail = d == "fiqa" and model == spec.STRETCH
        for job in (("j1", "j2") if fail else ("j1",)):
            gen.generate(root, data, work, d, method, variant, model, "1/1", base_url="http://fake", job=job, gpu="Fake GPU",
                         post=FakeServer(fail), determinism_n=3)
    manifest = gen.merge_command(root, data, work, plan)
    cuts = {spec.G120: "not run: cut on 2026-12-07", spec.G120_REPAIRED: "not run: cut on 2026-12-07"}
    import urllib.request

    real = urllib.request.urlopen
    urllib.request.urlopen = lambda *a, **k: (_ for _ in ()).throw(AssertionError("no network in scoring"))
    try:
        for family in spec.FAMILIES:
            for d in spec.DATASETS:
                out = root / spec.RESULTS[family][d]
                core.score_command(root, family, d, data, out, cuts if (family == "g120" and d == "fiqa") else {})
    finally:
        urllib.request.urlopen = real
    del load_gold
    return {"root": root, "data": data, "work": work, "manifest": manifest, "repro": repro, "parents": parents}


def test_the_fake_pipeline_reads_the_reproduction_gates(pipeline):
    r = pipeline["repro"]["datasets"]
    assert r["scifact"]["p0_x1"]["reading"] == "reproduces" and r["scifact"]["x2"]["reading"] == "reproduces"
    assert r["fiqa"]["p0_x1"]["reading"] == "reproduces" and r["fiqa"]["x2"]["reading"] == "withheld"
    assert r["fixture"]["p0_x1"]["reading"] == "withheld"  # fake P0 against M43's real sidecar


def test_the_fake_pipeline_scores_every_family_and_rescores_exactly(pipeline):
    root = pipeline["root"]
    blobs = bar.load_blobs(root)
    assert {f: sorted(b) for f, b in blobs.items()} == {f: sorted(spec.DATASETS) for f in spec.FAMILIES}
    checked, problems = bar.rescore(root)
    assert checked == 9 and problems == []
    main = blobs["main"]["scifact"]
    names = [r["config"] for r in main["rows"]]
    assert names == [spec.P0, spec.X1, spec.X2, spec.L27, spec.P27, spec.L27_REPAIRED]
    kinds = main["n_intervals"]
    assert kinds["bar"] == 6 and sum(kinds.values()) == len(spec.family_pairs("main", "scifact"))
    l27 = next(r for r in main["rows"] if r["config"] == spec.L27)
    assert l27["llm"]["fallback_label"].startswith("fused order kept on ") and l27["cost"]["gpu"] == ["Fake GPU"]
    timing = json.loads((root / core.CE_TIMING).read_text())
    want = next(e for e in timing if e["dataset"] == "scifact" and e["gpu"] == "Fake GPU")
    assert l27["cost"]["vs_rerankers"]["Fake GPU"]["x2_ms_p50"] == want["x2"]["p50"]
    p27 = next(r for r in main["rows"] if r["config"] == spec.P27)
    assert p27["llm"]["label"] == spec.P27_LABEL and p27["llm"]["pointwise_mode"] == "logprob"
    for blob in (b for fam in blobs.values() for b in fam.values()):
        assert "outcome" not in json.dumps(blob["scopes"]) and blob["does_not_show"] == list(spec.DOES_NOT_SHOW)


def test_the_fake_pipeline_records_a_rejected_row_and_a_cut(pipeline):
    blobs = bar.load_blobs(pipeline["root"])
    extra = blobs["extra"]["fiqa"]
    assert extra["not_run"][spec.S122].startswith("not run (request rejected: HTTP 400")
    assert spec.S122 not in [r["config"] for r in extra["rows"]]
    g = blobs["g120"]["fiqa"]
    assert g["not_run"][spec.G120] == "not run: cut on 2026-12-07"
    fam = bar.family_cells(blobs, pipeline["repro"])
    cut = [c for c in fam["bar"] if c["row"] == spec.G120 and c["dataset"] == "fiqa"]
    assert len(cut) == 3 and all(c["p"] == 1.0 for c in cut)
    assert bar.arm_outcomes(blobs, pipeline["repro"], "G120")["X1"]["outcome"] == "withheld"  # the fixture is withheld before the cut is open


def test_the_fake_pipeline_withholds_by_the_gates(pipeline):
    blobs, repro = bar.load_blobs(pipeline["root"]), pipeline["repro"]
    oc = bar.arm_outcomes(blobs, repro, "L27")
    assert oc["X2"]["cells"]["fiqa"]["word"] == "withheld" and oc["X1"]["cells"]["fiqa"]["word"] in spec.VERDICTS
    assert oc["X1"]["cells"]["fixture"]["word"] == "withheld" and all(o["outcome"] == "withheld" for o in oc.values())
    h = bar.headline(blobs, repro, "L27")
    assert h["answer"] == "withheld" and h["sentence"].startswith("qwen3.5:27b, prompted zero-shot, listwise vs mxbai-rerank-large-v2: withheld")
    assert bar.print_bar(pipeline["root"]) == 0


def test_the_l27_copies_equal_the_main_files(pipeline):
    from app.eval import per_question

    root = pipeline["root"]
    for d in spec.DATASETS:
        main = json.loads((root / spec.RESULTS["main"][d]).read_text())
        main_side = json.loads(per_question.sidecar_path(root / spec.RESULTS["main"][d]).read_text())
        sha = next(r for r in main["rows"] if r["config"] == spec.L27)["ranking_sha256"]
        for fam in ("g120", "extra"):
            blob = json.loads((root / spec.RESULTS[fam][d]).read_text())
            side = json.loads(per_question.sidecar_path(root / spec.RESULTS[fam][d]).read_text())
            assert next(r for r in blob["rows"] if r["config"] == spec.L27)["ranking_sha256"] == sha
            assert side["scores"][spec.L27] == main_side["scores"][spec.L27]
            assert not any(c["row"] == spec.L27 and c["other"] in spec.REFS for s in blob["scopes"].values() for c in s["comparisons"])


def test_m52_sidecars_go_to_their_own_rescore(pipeline):
    from app.eval import per_question

    root = pipeline["root"]
    path = root / spec.RESULTS["main"]["scifact"]
    blob, side = json.loads(path.read_text()), json.loads(per_question.sidecar_path(path).read_text())
    assert per_question.differences(blob, side) == []
    tampered = json.loads(json.dumps(blob))
    tampered["scopes"]["test"]["comparisons"][0]["ndcg@10"]["delta"] += 0.01
    assert per_question.differences(tampered, side)


def test_a_fake_llm_returning_x1s_order_reproduces_x1(pipeline):
    from app.eval import beir

    test = pipeline["parents"]["datasets"]["scifact"]["test"]
    llm = {spec.L27: {}}
    for q in test:
        order = [q["p0"][:20].index(u) + 1 for u in q["x1"]]
        llm[spec.L27][q["id"]] = [{"key": "k", "reply": " > ".join(f"[{i}]" for i in order), "prompt_eval_count": 10}]
    ranked = core.rank_rows("scifact", test, [spec.X1, spec.L27], llm)
    _, _, qrels = beir.load_beir(pipeline["data"] / "scifact", "test")
    sc = core.beir_scores([q["id"] for q in test], qrels, ranked)
    assert sc[spec.L27] == sc[spec.X1] and ranked["lists"][spec.L27] == ranked["lists"][spec.X1]


def test_a_cache_miss_stops_and_another_models_entry_cannot_answer(pipeline):
    root = pipeline["root"]
    test = pipeline["parents"]["datasets"]["scifact"]["test"]
    text, path, _ = core.unit_accessors(root, pipeline["data"], "scifact")
    l27_cache = core.by_key(core.load_cache(root / core.cache_file("scifact", "listwise", spec.MAIN)))
    g120 = spec.LLM_ROW[spec.G120]
    with pytest.raises(core.MissingKeys):
        core.llm_entries(g120, "scifact", test, l27_cache, text, path)
    with pytest.raises(core.MissingKeys):
        core.llm_entries(spec.LLM_ROW[spec.L27], "scifact", test, {}, text, path)


def test_determinism_and_cost_records(pipeline):
    root = pipeline["root"]
    det = json.loads((root / core.DETERMINISM).read_text())
    assert det and all(e["n_reissued"] == 3 and e["n_byte_identical"] == 3 for e in det)
    assert gen.determinism_problems(root) == []
    timing = json.loads((root / core.CE_TIMING).read_text())
    assert {e["dataset"] for e in timing} == set(spec.DATASETS)
    assert pipeline["manifest"]["total_bytes"] < gen.CACHE_BYTES_STOP
    rows = core.load_cache(root / core.cache_file("fiqa", "pointwise", spec.MAIN))
    dups = [r for r in rows if r.get("same_prompt_as")]
    assert dups and pipeline["manifest"]["files"]["fiqa.pointwise.qwen3.5-27b"]["n_calls"] == len(rows) - len(dups)


def _copy_root(pipeline, tmp_path) -> Path:
    """A copy of the fake root, so a test that writes caches or files never changes what the other tests read."""
    root = tmp_path / "root"
    shutil.copytree(pipeline["root"], root, symlinks=True)
    return root


def test_the_worklist_generation_and_merge_never_open_qrels(pipeline, tmp_path, monkeypatch):
    """Leakage risk 2: the worklist, the generation and the merge run on a BEIR directory holding only corpus.jsonl and
    queries.jsonl (what copy_data copies without --qrels), and give the same prompts as with the qrels present."""
    from app.eval import beir

    root = _copy_root(pipeline, tmp_path)
    data = tmp_path / "data-without-qrels"
    for name in ("scifact", "fiqa"):
        (data / name).mkdir(parents=True)
        for f in ("corpus.jsonl", "queries.jsonl"):
            shutil.copy(pipeline["data"] / name / f, data / name / f)
    assert not list(data.rglob("*qrels*")) and list(pipeline["data"].rglob("qrels"))
    no_qrels = lambda *a, **k: (_ for _ in ()).throw(AssertionError("a qrels reader was called"))  # noqa: E731
    monkeypatch.setattr(beir, "load_beir", no_qrels)
    monkeypatch.setattr(beir, "load_scifact", no_qrels)
    work = tmp_path / "work"
    out = gen.worklist_command(root, data, work, list(spec.DATASETS), "test")
    assert out == json.loads((pipeline["work"] / "worklist" / "meta.test.json").read_text())["worklists"]  # the same prompts
    for d, method in (("scifact", "listwise"), ("fiqa", "pointwise")):
        s = gen.generate(root, data, work, d, method, "bar", spec.MAIN, "1/1", base_url="http://fake", job="nq", gpu="Fake GPU", post=FakeServer(),
                         determinism_n=0)
        assert s["complete"] and s["final_failures"] == 0
        merged = gen.merge_one(root, data, work, d, method, "bar", spec.MAIN)
        assert merged["n_rows"] == out[gen.worklist_name(d, method, "bar", "test")]["n_prompts"]


def test_a_cut_names_its_dataset_or_every_dataset():
    c = gen.parse_cuts(f"fiqa:{spec.G120}=not run: cut on 2026-12-07; {spec.S122}=not run: not started by 2026-12-04")
    assert c["fiqa"] == {spec.G120: "not run: cut on 2026-12-07", spec.S122: "not run: not started by 2026-12-04"}
    assert c["scifact"] == c["fixture"] == {spec.S122: "not run: not started by 2026-12-04"}
    assert gen.parse_cuts("") == gen.parse_cuts(None) == {d: {} for d in spec.DATASETS}
    with pytest.raises(ValueError):
        gen.parse_cuts("hybrid+listwise[nobody]@bge-small/top20=x")  # not an LLM row
    with pytest.raises(ValueError):
        gen.parse_cuts(spec.G120)  # no reason


def test_scoring_waits_for_every_dataset_of_its_family_and_never_rewrites_a_file(pipeline, tmp_path):
    from app.eval import per_question

    root = _copy_root(pipeline, tmp_path)
    out = root / spec.RESULTS["main"]["scifact"]
    before = out.read_bytes(), per_question.sidecar_path(out).read_bytes()
    assert any("scored once" in p for p in gen.score_preflight(root, "main", "scifact", gen.parse_cuts(""), out))
    assert gen.score(root, "main", "scifact", pipeline["data"], out, "") == 1
    assert (out.read_bytes(), per_question.sidecar_path(out).read_bytes()) == before
    elsewhere = tmp_path / "rederived" / "beir_scifact_llm_rerank.json"
    assert gen.score_preflight(root, "main", "scifact", gen.parse_cuts(""), elsewhere) == []
    # the wrapper hands score_command its own dataset's cuts only: g120 on FiQA, where G120 was never generated
    g = root / spec.RESULTS["g120"]["fiqa"]
    assert gen.score(root, "g120", "fiqa", pipeline["data"], g, "") == 1
    again = tmp_path / "rederived" / "beir_fiqa_llm_rerank_g120.json"
    assert gen.score(root, "g120", "fiqa", pipeline["data"], again, f"fiqa:{spec.G120}=not run: cut on 2026-12-07;"
                     f"fiqa:{spec.G120_REPAIRED}=not run: cut on 2026-12-07") == 0
    mine, theirs = json.loads(again.read_text()), json.loads(g.read_text())
    assert mine["not_run"] == theirs["not_run"] and mine["scopes"] == theirs["scopes"]
    # a merged row is scored, never cut
    assert any("is merged" in p for p in gen.score_preflight(root, "main", "scifact", gen.parse_cuts(f"{spec.P27}=cut"), elsewhere))
    # one dataset of the family not merged: no dataset of the family is scored until it is merged or cut on that dataset
    (root / core.cache_file("fiqa", "listwise", spec.MAIN)).unlink()
    problems = gen.score_preflight(root, "main", "scifact", gen.parse_cuts(""), elsewhere)
    assert {p.split(":")[0] for p in problems} == {"fiqa"} and len(problems) == 2  # L27 and its repaired reading
    assert gen.score_preflight(root, "main", "scifact", gen.parse_cuts(f"fiqa:{spec.L27}=cut;fiqa:{spec.L27_REPAIRED}=cut"), elsewhere) == []


def _fake_declared_root(pipeline, tmp_path) -> tuple[Path, Path]:
    """A root with the declaration, the parents, the reproduction readings, the code (a link) and one scoring run whose
    git_head is a fake D1 descendant; `_show` and `_is_ancestor` are patched by the caller."""
    import hashlib

    root = tmp_path / "declared"
    (root / "bench" / "llm_rerank").mkdir(parents=True)
    (root / "bench" / "results").mkdir(parents=True)
    (root / "app").symlink_to(ROOT / "app")
    for rel in (core.PARENTS, core.REPRODUCTION):
        shutil.copy(pipeline["root"] / rel, root / rel)
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()  # noqa: E731
    decl = {"D0": "a" * 40, "D1": "b" * 40, "parents_sha256": sha(root / core.PARENTS), "reproduction_sha256": sha(root / core.REPRODUCTION),
            "pinned_modules_sha256": {rel: {"D0": sha(ROOT / rel), "D1": sha(ROOT / rel)} for rel in gen.PINNED_ELSEWHERE},
            "reproduction_run": {"code_sha": "a" * 40, "job": "1", "problems": []}}
    (root / core.DECLARATION).write_text(json.dumps(decl))
    blob = json.loads((pipeline["root"] / spec.RESULTS["main"]["scifact"]).read_text())
    blob["git_head"] = "c" * 40
    result = root / spec.RESULTS["main"]["scifact"]
    result.write_text(json.dumps(blob))
    return root, result


def test_the_check_reads_the_code_each_scoring_run_imported(pipeline, tmp_path, monkeypatch):
    """llm-rerank-check: a scoring run's source_sha256 (what it imported) must equal parts (a)-(d) at D1 and the pinned
    modules at D0, so a score made with uncommitted edits fails even though its git_head descends from D1."""
    root, result = _fake_declared_root(pipeline, tmp_path)
    monkeypatch.setattr(gen, "_show", lambda r, sha, rel: (ROOT / rel).read_text() if (ROOT / rel).exists() else None)
    monkeypatch.setattr(gen, "_is_ancestor", lambda r, older, newer: True)
    assert gen.check(root) == []
    blob = json.loads(result.read_text())
    assert {gen.PARTS["a"], gen.PARTS["b"], gen.PARTS["d"]} <= set(blob["source_sha256"])
    for rel in (gen.PARTS["d"], "app/eval/llm_query_bar.py"):
        tampered = json.loads(json.dumps(blob))
        tampered["source_sha256"][rel] = "0" * 64
        result.write_text(json.dumps(tampered))
        assert [p for p in gen.check(root) if rel in p], rel
    del blob["source_sha256"]
    result.write_text(json.dumps(blob))
    assert any("source_sha256" in p for p in gen.check(root))
    decl = json.loads((root / core.DECLARATION).read_text())
    del decl["reproduction_run"]
    (root / core.DECLARATION).write_text(json.dumps(decl))
    assert any("reproduce run" in p for p in gen.check(root))


def test_the_declaration_records_the_reproduce_run(monkeypatch):
    """reproduction.json holds no commit; the declaration records the commit and job that wrote it, which must descend to
    D1 with the same part (d) and, but for the named assignments, the same part (a)."""
    monkeypatch.setattr(gen, "_is_ancestor", lambda r, older, newer: True)
    real = lambda r, sha, rel: (ROOT / rel).read_text()  # noqa: E731
    monkeypatch.setattr(gen, "_show", real)
    assert gen.reproduction_run_problems(ROOT, "r" * 40, "d" * 40) == []
    monkeypatch.setattr(gen, "_show", lambda r, sha, rel: real(r, sha, rel) + ("\nX = 1\n" if sha == "r" * 40 and rel == gen.PARTS["d"] else ""))
    assert [p for p in gen.reproduction_run_problems(ROOT, "r" * 40, "d" * 40) if "part (d)" in p]
    monkeypatch.setattr(gen, "_show", real)
    monkeypatch.setattr(gen, "_is_ancestor", lambda r, older, newer: False)
    assert [p for p in gen.reproduction_run_problems(ROOT, "r" * 40, "d" * 40) if "descend" in p]
    with pytest.raises(SystemExit):  # the commit and the job of the reproduce run are required
        gen.main(["declare", "--d0", "a", "--d1", "b", "--probe-b", "finished"])


@pytest.mark.skipif(not (ROOT / core.PARENTS).exists(), reason="bench/llm_rerank/parents.json.gz is written by the parents job after D0")
def test_the_m16_anchor_rederives_from_m52s_p0():
    test = core.load_parents(ROOT)["datasets"]["fixture"]["test"]
    fx = core.FixtureData(ROOT)
    orders, record = core.m16_check(ROOT, fx.gold, test, fx.path, fx.text, fx.n_files)
    assert record["means_rederive"] and record["example_passages_equal"] and orders is not None
    assert record["m16_means"] == {"hybrid@bge-small": 0.6956, "hybrid+listwise(qwen2.5:7b)@bge-small": 0.7571}


# ---------------------------------------------------------------- the docs readers (README block, evidence, PLAN)


def test_every_row_of_every_m52_file_appears_in_the_readme_block(pipeline):
    from app.eval import llm_rerank_report as rep

    root = pipeline["root"]
    text = rep.table(root)
    for blob in (b for fam in bar.load_blobs(root).values() for b in fam.values()):
        for row in blob["rows"]:
            assert f"`{row['config']}`" in text
        for name in blob.get("not_run") or {}:
            assert f"`{name}`" in text
    assert bar.banned(text) == [] and "bar intervals, uncorrected" in text
    assert "qwen3.5:27b, prompted zero-shot, listwise vs mxbai-rerank-large-v2: withheld" in text
    assert rep.table(pipeline["work"]).startswith("_No M52 results file yet")


def test_no_evidence_row_for_a_withheld_or_open_outcome(pipeline):
    from app.eval import llm_rerank_report as rep

    rows = rep.claims(pipeline["root"])
    assert rows == []  # the fake fixture is withheld, so every outcome and answer is "withheld"
    assert rep.plan_verdicts(pipeline["root"])  # the BEIR cells that are not withheld still have their stored words
    assert all(not v["config"].startswith("fixture-held-out:") for v in rep.plan_verdicts(pipeline["root"]))


def test_evidence_rows_for_outcomes_an_interval_supports(pipeline, monkeypatch):
    from app.eval import llm_rerank_report as rep

    def word(arm, ref, d):
        return "above zero" if (arm, ref) == ("L27", "X1") else "covers zero"

    monkeypatch.setattr(bar, "bar_cell", lambda blobs, repro, arm, ref, d: {"word": word(arm, ref, d), "block": None})
    monkeypatch.setattr(bar, "load_reproduction", lambda root: None)
    rows = rep.claims(pipeline["root"])
    assert [r["value"] for r in rows] == ["better", "ONLY AGAINST THE SERVED CROSS-ENCODER"]
    assert all("one of 27 bar intervals" in r["not_shown"] for r in rows) and not any(bar.banned(json.dumps(r)) for r in rows)


def test_g120_and_the_stretch_are_labelled_when_d1_was_cut_past_probe_bs_deadline(pipeline, monkeypatch):
    from app.eval import llm_rerank_report as rep

    assert rep.probe_label({"probe_b": "finished"}, "gpt-oss:120b") is None
    assert rep.probe_label({"probe_b": "past its deadline"}, "qwen3.5:27b") is None
    real = rep._load
    monkeypatch.setattr(rep, "_load", lambda root, rel: {"probe_b": "past its deadline", "D0": "a" * 40, "D1": "b" * 40}
                        if rel == rep.DECLARATION else real(root, rel))
    text = rep.table(pipeline["root"])
    assert "- probe rules not applied: probe B had not finished" in text
    g120_rows = [line for line in text.splitlines() if line.startswith("| `hybrid+listwise[gpt-oss-120b")]
    assert g120_rows and all("probe rules not applied" in line for line in g120_rows)
    assert not any("probe rules not applied" in line for line in text.splitlines() if line.startswith("| `hybrid+listwise[qwen3.5-27b]"))


def _p27_better_vs_x1(monkeypatch):
    """Every bar cell covers zero except L27 and P27 vs X1 (above zero), so both have an evidence row."""
    monkeypatch.setattr(bar, "bar_cell", lambda blobs, repro, arm, ref, d: {"word": "above zero" if ref == "X1" and arm in ("L27", "P27") else "covers zero",
                                                                             "block": None})
    monkeypatch.setattr(bar, "load_reproduction", lambda root: None)


def test_p27_carries_its_label_wherever_it_appears(pipeline, monkeypatch):
    """'Every P27 row and the L27-minus-P27 secondary carry the label': the outcome table, the per-dataset rows, every
    secondary that names P27 or its path variant, and P27's evidence rows."""
    from app.eval import llm_rerank_report as rep

    p27_rows = (spec.P27, spec.P27_PATH)
    text = rep.table(pipeline["root"])
    rows = [line for line in text.splitlines() if any(line.startswith(f"| `{r}`") for r in p27_rows)]
    assert rows and all(spec.P27_LABEL in line for line in rows)
    assert any(line.startswith(f"| `{spec.P27}` ({spec.P27_LABEL}) | ") for line in rows)  # the outcome table
    items = [i for line in text.splitlines() if line.startswith("Secondary, verdict words only: ") for i in line.split(": ", 1)[1].split("; `")]
    named = [i for i in items if any(f"{r}`" in i for r in p27_rows)]
    assert any(f"{spec.L27}` minus `{spec.P27}`" in i for i in named) and all(spec.P27_LABEL in i for i in named)
    _p27_better_vs_x1(monkeypatch)
    claims = rep.claims(pipeline["root"])
    p27 = [c for c in claims if f"`{spec.P27}`" in c["claim"]]
    assert p27 and all(spec.P27_LABEL in c["not_shown"] for c in p27)
    assert not any(spec.P27_LABEL in c["not_shown"] for c in claims if c not in p27)


def test_the_cost_is_in_the_readme_block_and_in_every_evidence_row(pipeline, monkeypatch):
    """A cost table over every LLM row (calls, prompt and generated tokens, s and GPU-s per query, by GPU, and the ratios
    to X1 and X2 within that GPU type) with X1 and X2 from ce_timing.json; the cost per dataset in each evidence row."""
    from app.eval import llm_rerank_report as rep

    root = pipeline["root"]
    text = rep.table(root)
    head = "| row | dataset | GPU | calls | prompt tokens | generated tokens | s per query (p50, p95) | GPU-s per query (p50) | LLM over X1 | LLM over X2 |"
    assert head in text
    table = text.split(head, 1)[1].split("\n\n", 1)[0].splitlines()
    for family, by_d in bar.load_blobs(root).items():
        for d, blob in by_d.items():
            for row in blob["rows"]:
                if row.get("cost"):
                    line = next(x for x in table if x.startswith(f"| `{row['config']}`") and f" | {rep.EVERY[d]} | Fake GPU | " in x)
                    r = row["cost"]["vs_rerankers"]["Fake GPU"]
                    show = lambda v: "—" if v is None else f"{v}x"  # noqa: E731
                    assert line.endswith(f" | {show(r['llm_over_x1'])} | {show(r['llm_over_x2'])} |")  # within the same GPU type
    timing = json.loads((root / core.CE_TIMING).read_text())
    used = {(d, g, (r.get("ce_timing") or {}).get("job"), (r.get("ce_timing") or {}).get("step"))
            for by_d in bar.load_blobs(root).values() for d, blob in by_d.items() for row in blob["rows"]
            for g, r in ((row.get("cost") or {}).get("vs_rerankers") or {}).items()}
    assert used
    for e in timing:
        for ref in ("X1", "X2"):
            line = next(x for x in table if x.startswith(f"| {ref} | {rep.timing_label(e, used)} | {e['gpu']} | "))
            assert (rep.RATIO_MARK in line) == ((e["dataset"], e["gpu"], e.get("job"), e["step"]) in used)
    assert bar.banned(text) == []
    _p27_better_vs_x1(monkeypatch)
    claims = rep.claims(root)
    assert claims and all("cost: " in c["not_shown"] and "on Fake GPU" in c["not_shown"] for c in claims)
    assert all(all(f"{rep.EVERY[d]} on Fake GPU: " in c["not_shown"].split("cost: ", 1)[1] for d in spec.DATASETS) for c in claims)


def test_the_reranker_timing_rows_say_which_lists_and_job_and_mark_the_entry_the_ratios_use():
    """The parents job times X1 and X2 on every test list; a probe or generation job on this dataset's twenty development
    lists, which are not the test queries (the fixture's are synthetic). Each row names its job, and the entry a cost
    block's ratio was computed from is marked, so a reader can tell the rows apart."""
    from app.eval import llm_rerank_report as rep

    parents = {"gpu": "G", "step": "parents", "dataset": "scifact", "n_lists": 300, "warmup": 1, "job": "11"}
    dev = {"gpu": "G", "step": "generate", "dataset": "fixture", "n_lists": 20, "warmup": 1, "job": "12"}
    assert rep.timing_label(parents, set()) == "SciFact, test lists (parents, 300 lists, job 11)"
    label = rep.timing_label(dev, {("fixture", "G", "12", "generate")})
    assert label.startswith("fixture v1, synthetic development queries (generate, 20 lists, job 12")
    assert rep.RATIO_MARK in label and rep.EVERY["fixture"] not in label
    assert rep.RATIO_MARK not in rep.timing_label(dev, {("fixture", "G", "13", "generate")})
    assert "job not recorded" in rep.timing_label({**dev, "job": None}, set())


def test_answer_evidence_rows_give_the_cells_vs_x2_and_x1_and_each_file_with_its_commit(pipeline, monkeypatch):
    """An answer reads the outcome vs X2 first and vs X1 second, so its row gives those cells per dataset (delta, word
    and BH q), not only the outcome words, and its source names each results file with the commit that scored it."""
    from app.eval import llm_rerank_report as rep

    _p27_better_vs_x1(monkeypatch)
    root = pipeline["root"]
    blobs = bar.load_blobs(root)
    rows = [r for r in rep.claims(root) if r["value"] in spec.EVIDENCE_ANSWERS]
    assert rows
    for r in rows:
        assert "|" not in r["ci"]
        for ref in ("X2", "X1"):
            part = r["ci"].split(f"vs {ref} (", 1)[1].split("vs X1 (")[0] if ref == "X2" else r["ci"].split("vs X1 (", 1)[1]
            assert all(f"{rep.SHORT[d]}: " in part for d in spec.DATASETS), (ref, r["ci"])
        assert r["source"] == "; ".join(f"{spec.RESULTS['main'][d]} @ {blobs['main'][d].get('git_sha')}" for d in spec.DATASETS)


def test_the_fixture_counts_over_all_questions_are_labelled_so_beside_the_held_out_cells(pipeline):
    """The LLM block counts every generated fixture question, not the held-out half the bar cells read: wherever its
    counts sit beside a held-out cell (the answer bullets, the held-out table's notes), they say so."""
    from app.eval import llm_rerank_report as rep

    text = rep.table(pipeline["root"])
    bullets = [x for x in text.splitlines() if x.startswith(f"- {rep.SHORT['fixture']}: ") and "fused order kept on" in x]
    assert bullets and all(f"{rep.EVERY['fixture']}): fused order kept on" in x for x in bullets)
    held = text.split(f"**{rep.NAMES['fixture']}**", 1)[1].split("\n**", 1)[0]
    notes = [x for x in held.splitlines() if x.startswith("| `") and "fused order kept on" in x]
    assert notes and all(f"over {rep.EVERY['fixture']}: fused order kept on" in x for x in notes)
    assert "{'" not in text  # no raw dict printed


def test_the_block_reports_the_repeat_calls_from_determinism_json(pipeline, monkeypatch):
    """The byte-identical counts of the calls re-issued at the end of each generation job are in the block; a model whose
    replies differed is named, with every worklist's count, and its rows are called one sample each."""
    from app.eval import llm_rerank_report as rep

    root = pipeline["root"]
    text = rep.table(root)
    line = next(x for x in text.splitlines() if x.startswith("- Repeat calls"))
    assert "one sample" not in line and bar.banned(line) == []
    det = json.loads((root / core.DETERMINISM).read_text())
    changed = [{**e, "n_reissued": 20, "n_byte_identical": 14 if i == 0 else 20} for i, e in enumerate(det)]
    real = rep._load
    monkeypatch.setattr(rep, "_load", lambda r, rel: changed if rel == core.DETERMINISM else real(r, rel))
    line = next(x for x in rep.table(root).splitlines() if x.startswith("- Repeat calls"))
    name = spec.MODELS[changed[0]["model"]]["name"]
    assert f"`{changed[0]['worklist']}` 14 of 20" in line and f"replies differed for {name}" in line and "one sample" in line


def test_the_block_points_from_the_check_to_why_it_reports_a_merged_module():
    """`make llm-rerank-check` reports the pinned M46 module a later merge changed; the block says so where it names the
    command and links the reference paragraph that explains it."""
    from app.eval import llm_rerank_report as rep

    if not bar.load_blobs(ROOT):
        pytest.skip("no M52 results file yet")
    text = rep.table(ROOT)
    after = text.split("`make llm-rerank-check`", 1)[1].split(". ", 1)[0]
    assert "(doc/engineering-reference.md#prompted-open-llms-as-rerankers)" in after and "`app/eval/llm_query_gen.py`" in after
    assert "## Prompted open LLMs as rerankers" in (ROOT / "doc" / "engineering-reference.md").read_text()


def test_the_chart_draws_each_llm_row_against_x2_by_gpu_time_and_names_what_it_cannot_draw(pipeline, tmp_path):
    from app.eval import figures

    assert figures.write_llm_rerank_figure(pipeline["work"], tmp_path / "none") == []  # no results file: nothing drawn
    root = _copy_root(pipeline, tmp_path)
    assert "P3 no GPU time recorded" in figures.write_llm_rerank_figure(root, tmp_path / "zero")[0].read_text()  # the fake server's 0 s
    for rel in spec.RESULTS["main"].values():  # a copy whose rows took time, as real calls do (x is on a log scale)
        blob = json.loads((root / rel).read_text())
        for i, row in enumerate(r for r in blob["rows"] if r.get("cost")):
            row["cost"]["gpu_s_per_query"]["p50"] = 1.5 + i
        (root / rel).write_text(json.dumps(blob))
    for fam in ("g120", "extra"):
        for rel in spec.RESULTS[fam].values():
            blob = json.loads((root / rel).read_text())
            for i, row in enumerate(r for r in blob["rows"] if r.get("cost")):
                row["cost"]["gpu_s_per_query"]["p50"] = 4.5 + 3 * i
            (root / rel).write_text(json.dumps(blob))
    written = figures.write_llm_rerank_figure(root, tmp_path / "out")
    assert [p.name for p in written] == [figures.LLM_RERANK_FIGURE]
    svg = written[0].read_text()
    scifact, fiqa = svg.split("BEIR FiQA test")
    for short in ("L27", "P27", "G120", "S122", "P3"):  # every LLM row with a cell vs X2 on SciFact is drawn, losers included
        assert f">{short} " in scifact, short
    assert "X1 · Fake GPU" in scifact and "X2 · Fake GPU" in scifact  # the rerankers timed on the GPU type the rows ran on
    # the fake FiQA moves X2's mean, so every cell vs X2 there is withheld; G120 is cut and the stretch was rejected there
    assert "not drawn:" in fiqa and "withheld" in fiqa and "cut on 2026-12-07" in fiqa and "request rejected" in fiqa
    assert not any(f">{short} " in fiqa for short in ("L27", "P27", "G120", "S122", "P3"))
    assert "Cost compares only within one GPU type" in svg and bar.banned(svg) == []


def test_the_committed_chart_is_what_make_figures_draws():
    from app.eval import figures

    if not bar.load_blobs(ROOT):
        pytest.skip("no M52 results file yet")
    with tempfile.TemporaryDirectory() as out:
        written = figures.write_llm_rerank_figure(ROOT, Path(out))
        assert written and written[0].read_text() == (ROOT / "doc" / "figures" / figures.LLM_RERANK_FIGURE).read_text(), "run `make figures`"
    assert f"](doc/figures/{figures.LLM_RERANK_FIGURE})" in (ROOT / "README.md").read_text()


def test_the_evidence_command_rederives_each_file_beside_the_committed_one():
    """Each results file is scored once, so the pre-flight refuses `make bench-llm-rerank` over a committed file; the
    command an evidence row prints writes the re-derivation to an ignored path instead, so it runs on a clone."""
    from app.eval import llm_rerank_report as rep

    for (family, dataset), command in rep.COMMANDS.items():
        out = command.split("LLM_RERANK_OUT=")[1]
        assert out != spec.RESULTS[family][dataset] and out.startswith("bench/external/") and out.endswith(Path(spec.RESULTS[family][dataset]).name)
        assert command.startswith(f"make bench-llm-rerank FAMILY={family} DATASET={dataset} ")
