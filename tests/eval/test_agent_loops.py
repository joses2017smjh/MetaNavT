"""M47: agent loops against single-shot RAG. The loop's opt-in parameters, the frozen LLM-node prompts and parse
rules, the declared verdict list and the statistics, all on a CPU with no model."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

from app.agent import llm_nodes
from app.agent.deep_research import expand_queries
from app.agent.retrieval_loop import RetrievalAgent
from app.eval import agent_loops as al
from app.eval.gold import load_gold
from app.eval.index_loader import build_index
from app.retrieval.hybrid import RetrievalResult
from app.retrieval.router import RouteDecision, RouteType
from app.retrieval.types import Chunk, RetrievalHit

ROOT = Path(__file__).resolve().parents[2]
FILES = ROOT / "bench" / "corpus" / "files"
GOLD = load_gold(ROOT / "bench" / "gold" / "questions.jsonl")
SNAPSHOT = ROOT / "tests" / "eval" / "fixtures" / "retrieval_agent_default_snapshot.json"


@pytest.fixture(scope="module")
def hash_index():
    return build_index(FILES, embedder_name="hash")


def _hit(i: int, path: str = "configs/run_040.yaml", text: str = "learning_rate: 1e-4") -> RetrievalHit:
    return RetrievalHit(chunk=Chunk(chunk_id=f"c{i}", path=path, text=text, start_byte=0, end_byte=10 + i), score=1.0 / i, rank=i)


# ---- RetrievalAgent: the default path is the loop as built ---------------------------------------------------------
def test_default_path_equals_the_snapshot_taken_before_the_change(hash_index):
    snap = json.loads(SNAPSHOT.read_text())
    agent = RetrievalAgent(hash_index)
    got = {}
    for q in GOLD:
        ans = agent.run(q.question)
        blob = {"events": [[e.step, e.payload] for e in ans.events], "answer": ans.as_dict()}
        got[q.id] = hashlib.sha256(json.dumps(blob, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    assert got == snap["per_question"]


def test_opt_in_retrieve_grader_rewriter_are_used_and_an_empty_rewrite_stops(hash_index):
    hits = [_hit(i) for i in range(1, 11)]
    searched, rewrites = [], []

    def retrieve(q):
        searched.append(q)
        return RetrievalResult(query=q, hits=list(hits), route=RouteDecision(RouteType.SEMANTIC, "t"), stages_ms={})

    def grader(question, hs):
        return [hs[0]], False, {"node": "grader"}

    def rewriter(question, queries, hs, iteration):
        rewrites.append(list(queries))
        return ("second query" if iteration == 1 else None), {"node": "rewriter"}

    shown = []
    agent = RetrievalAgent(hash_index, retrieve=retrieve, grader=grader, rewriter=rewriter,
                           generator=lambda q, hs: shown.append(list(hs)) or "text")
    ans = agent.run("the question")
    assert searched == ["the question", "second query"]
    assert rewrites == [["the question"], ["the question", "second query"]]
    assert ans.iterations == 2 and ans.confidence == "high"
    assert [e.payload.get("stop") for e in ans.events if e.step == "rewrite"] == [None, "rewrite_empty"]
    assert all("record" in e.payload for e in ans.events if e.step == "grade_relevance")
    assert [h.chunk.chunk_id for h in shown[0]] == ["c1"]


def test_grader_enough_stops_after_one_search(hash_index):
    calls = []
    agent = RetrievalAgent(hash_index, grader=lambda q, hs: ([], True, {}), rewriter=lambda *a: calls.append(a) or ("x", {}))
    ans = agent.run("what learning rate did run 40 use")
    assert ans.iterations == 1 and not calls and ans.confidence == "low"


# ---- the frozen prompts -----------------------------------------------------------------------------------------
def test_prompt_digests_are_the_pinned_literals():
    assert hashlib.sha256(llm_nodes.GRADER_V1.encode()).hexdigest() == "1c63c7be88850975f16864ce239755f71da212cbb8e64581083c13ca181cc118"
    assert hashlib.sha256(llm_nodes.REWRITE_V1.encode()).hexdigest() == "d602f828f03484dd9917089790fcc4491e8b2773f47dee171b831afb14a1cfa2"
    assert llm_nodes.GRADER_V1_SHA256 == "1c63c7be88850975f16864ce239755f71da212cbb8e64581083c13ca181cc118"
    assert llm_nodes.REWRITE_V1_SHA256 == "d602f828f03484dd9917089790fcc4491e8b2773f47dee171b831afb14a1cfa2"
    assert not llm_nodes.GRADER_V1.endswith("\n") and not llm_nodes.REWRITE_V1.endswith("\n")


def test_fill_is_one_pass_and_keeps_json_braces():
    hits = [_hit(1, text="contains {question} and {paths} literally")]
    prompt = llm_nodes.grader_prompt("Q?", hits)
    assert "contains {question} and {paths} literally" in prompt
    assert prompt.endswith('Reply JSON {"relevant": [source numbers], "enough": true | false}.')
    assert "Question: Q?\n" in prompt and "Source 1 [configs/run_040.yaml:0-11]" in prompt
    with pytest.raises(KeyError):
        llm_nodes.fill(llm_nodes.GRADER_V1, question="q")
    rp = llm_nodes.rewrite_prompt("Q?", ["a", "b"], [_hit(i, path=f"p{i % 3}") for i in range(1, 12)])
    assert "Searches so far:\na\nb\nFiles the last search returned:\np1\np2\np0\nThey do not" in rp


def test_grader_parse_rules():
    p = llm_nodes.parse_grader('ok {"relevant": [1, 3, 3, 9, true, "2", 2.0], "enough": false} trailing', 8)
    assert p == {"relevant": [1, 3], "enough": False, "unparsed": False, "out_of_range": 4, "duplicates": 1}
    for bad in ("no json", '{"relevant": [1]}', '{"relevant": 1, "enough": true}', '{"relevant": [1], "enough": "yes"}', '[1, 2]'):
        assert llm_nodes.parse_grader(bad, 3) == {"relevant": [1, 2, 3], "enough": True, "unparsed": True, "out_of_range": 0, "duplicates": 0}
    assert llm_nodes.parse_grader('{bad {"relevant": [], "enough": true}', 8)["relevant"] == []


def test_rewrite_parse_rules():
    assert llm_nodes.parse_rewrite('\n\n  1. **"learning rate run 47"**\nsecond') == "learning rate run 47"
    assert llm_nodes.parse_rewrite("- `encoder sweep results`") == "encoder sweep results"
    assert llm_nodes.parse_rewrite("   \n  ") is None
    assert llm_nodes.parse_rewrite('""') is None
    assert len(llm_nodes.parse_rewrite("x" * 500)) == 200


def test_llm_nodes_call_the_model_once_and_record():
    seen = []
    grader = llm_nodes.LlmGrader(lambda p: seen.append(p) or '{"relevant": [2], "enough": true}')
    hits = [_hit(i) for i in range(1, 12)]
    relevant, enough, rec = grader("q", hits)
    assert [h.chunk.chunk_id for h in relevant] == ["c2"] and enough and len(seen) == 1
    assert rec["shown"] == [f"c{i}" for i in range(1, 9)] and rec["prompt_sha256"] == llm_nodes.sha256_text(seen[0])
    query, rec = llm_nodes.LlmRewriter(lambda p: "")("q", ["q"], hits, 1)
    assert query is None and rec["empty"]


def test_query_authors_replays_expand_queries():
    q = "What learning rate did run_047 use in the current config?"
    reply = "Here are 2 alternative queries:\nrun_047 learning rate"
    qs = expand_queries(q, 3, llm=lambda p: reply)
    assert llm_nodes.query_authors(q, qs, reply) == ["question", "llm-preamble", "llm"]
    assert llm_nodes.query_authors(q, expand_queries(q, 3), None) == ["question", "rule-id", "question-pad"]
    q2 = "which draft config is newest"
    assert llm_nodes.query_authors(q2, expand_queries(q2, 3), None) == ["question", "rule-current", "question-pad"]
    for g in GOLD:  # the replay attributes every as-built expansion of the fixture's questions
        assert llm_nodes.query_authors(g.question, expand_queries(g.question, 3), None)[0] == "question"


def test_new_prompts_carry_no_fixture_text():
    texts = [llm_nodes.GRADER_V1, llm_nodes.REWRITE_V1]
    lowered = [t.lower() for t in texts]
    manifest = json.loads((ROOT / "bench" / "corpus" / "MANIFEST.json").read_text())
    for g in GOLD:
        assert all(g.question.lower() not in t for t in lowered)
        if len(g.answer.strip()) > 3:
            assert all(g.answer.strip().lower() not in t for t in lowered), g.id
    for entry in manifest["files"]:
        assert all(entry["path"].lower() not in t for t in lowered)
        assert all(Path(entry["path"]).name.lower() not in t for t in lowered)
    for t in texts:
        assert not re.search(r"run[_\s-]?0?\d+|\b(4\d|5[0-5])\b", t, re.I)


# ---- the declared verdict list --------------------------------------------------------------------------------------
def test_verdict_list_has_42_rows_and_the_plan_filter_15_keys():
    assert al.N_DECLARED == 42 and len({r["id"] for r in al.VERDICTS}) == 42
    counts = {}
    for r in al.VERDICTS:
        counts[r["id"].split(".")[0]] = counts.get(r["id"].split(".")[0], 0) + 1
    assert counts == {"V0": 1, "S1": 4, "S2": 1, "S3": 2, "S4": 4, "S5": 8, "S6": 4, "E": 5, "N": 3, "R0": 1, "R1": 2,
                      "X0": 1, "X1": 2, "X5": 4}
    keys = [(r["config"], r["reference"]) for r in al.plan_filter(al.VERDICTS)]
    assert len(keys) == 15 and len(set(keys)) == 15
    assert {r["id"].split(".")[0] for r in al.plan_filter(al.VERDICTS)} == {"V0", "S1", "S2", "S3", "S4", "X0", "X1"}
    v0 = next(r for r in al.VERDICTS if r["id"] == "V0")
    assert (v0["config"], v0["reference"], v0["role"]) == ("deep-research+llm@qwen3.5:27b", "single-shot-wide@qwen3.5:27b", "primary")
    for r in al.VERDICTS:
        if r["id"] not in ("V0", "R0"):
            assert r["label"] == "exploratory: one of 42 declared comparisons, not corrected for multiplicity"
        assert r["label_rule"] in al.LABEL_RULES


def test_plan_filter_under_the_judge_fallback_stays_single_valued():
    rows = [dict(r, population=al.FALLBACK_POPULATION if r["population"] == al.BAR_POPULATION else r["population"],
                 label_rule=al.FALLBACK_LABEL_RULE if r["label_rule"] == "bar" else r["label_rule"]) for r in al.VERDICTS]
    keys = [(r["config"], r["reference"]) for r in al.plan_filter(rows, al.FALLBACK_POPULATION, al.FALLBACK_LABEL_RULE)]
    assert len(keys) == len(set(keys)) == 15


def test_request_options():
    assert al.request_options("qwen3.5:27b", 0, node=False) == {"temperature": 0, "seed": 0}
    assert al.request_options("qwen3.5:27b", 0, node=True) == {"temperature": 0, "seed": 0, "num_predict": 256}
    o = al.request_options("gemma4:26b", 3, node=True)
    assert o == {"temperature": 1.0, "top_k": 64, "top_p": 0.95, "min_p": 0.0, "presence_penalty": 0.0, "repeat_penalty": 1.0,
                 "seed": 3, "num_predict": 256}
    assert "num_predict" not in al.request_options("gemma4:26b", 3, node=True, reasoning_on_branch=True)
    for m in al.MODELS:
        assert set(al.SAMPLED_OPTIONS[m]) == set(al.SAMPLING_KEYS) == set(al.SAMPLED_SOURCES[m])


def test_seed_sets_are_disjoint():
    sets = [set(al.DEV_SEEDS), set(al.REPLICATION_SEEDS), set(al.M44_TRAINING_SEEDS)]
    for a, b in itertools.combinations(sets, 2):
        assert not a & b


# ---- statistics -------------------------------------------------------------------------------------------------
def test_interval_word_is_strict():
    assert al.interval_word(0.0, 0.1) == "covers zero"
    assert al.interval_word(1e-12, 0.1) == "above zero"
    assert al.interval_word(-0.1, 0.0) == "covers zero"
    assert al.interval_word(-0.1, -1e-12) == "below zero"


@pytest.mark.parametrize("seed", range(6))
def test_sign_flip_p_is_exact(seed):
    rng = np.random.RandomState(seed)
    d = rng.randint(-5, 6, size=9) / 5.0
    s_obs = abs(round(d.sum() * 5))
    hits = sum(1 for signs in itertools.product((-1, 1), repeat=9) if abs(round(sum(s * x for s, x in zip(signs, d)) * 5)) >= s_obs)
    assert al.sign_flip_p(d, 5) == pytest.approx(hits / 2 ** 9, abs=1e-12)


def test_sign_flip_examples_and_wilson():
    d = np.zeros(34)
    d[:4] = 1.0
    assert al.sign_flip_p(d, 5) == 0.125
    assert al.sign_flip_p(np.zeros(34), 5) == 1.0
    with pytest.raises(ValueError):
        al.sign_flip_p([0.1], 5)
    w = al.wilson(10, 100)
    assert w["lo"] < 0.1 < w["hi"] and w["rate"] == 0.1


def _int64_sign_flip_p(deltas, units):
    """sign_flip_p as it was before the overflow fix, verbatim: int64 counts. Every committed p that M47's function
    computed came from it (all at most 62 non-zero deltas; M53's rows past 62 used its own exact count), so the fix
    must return the same float wherever these counts could not overflow (at most 62 non-zero deltas)."""
    d = np.asarray(deltas, dtype=float) * units
    ints = np.rint(d).astype(np.int64)
    if not np.allclose(d, ints, atol=1e-6):
        raise ValueError(f"deltas are not multiples of 1/{units}")
    nz = [abs(int(x)) for x in ints if x != 0]
    s_obs = abs(int(ints.sum()))
    if not nz:
        return 1.0
    total = sum(nz)
    counts = np.zeros(2 * total + 1, dtype=np.int64)
    counts[total] = 1
    for a in nz:
        shifted = np.zeros_like(counts)
        shifted[: len(counts) - a] += counts[a:]   # -a
        shifted[a:] += counts[: len(counts) - a]   # +a
        counts = shifted
    values = np.arange(-total, total + 1)
    return float(counts[np.abs(values) >= s_obs].sum()) / float(2 ** len(nz))


def _exact_sign_flip_p(deltas, units):
    """An independent exact count, in Python integers: signed sum (in units) -> how many sign patterns give it."""
    ints = [round(float(x) * units) for x in deltas]
    nonzero = [abs(k) for k in ints if k]
    sums = {0: 1}
    for a in nonzero:
        step = {}
        for s, c in sums.items():
            step[s + a] = step.get(s + a, 0) + c
            step[s - a] = step.get(s - a, 0) + c
        sums = step
    s_obs = abs(sum(ints))
    return sum(c for s, c in sums.items() if abs(s) >= s_obs) / 2 ** len(nonzero)


def _binomial_p(plus: int, minus: int) -> float:
    """The closed form for deltas of +-1: S = 2k - m with k ~ Bin(m, 1/2), so P(|S| >= |plus - minus|)."""
    m, s_obs = plus + minus, abs(plus - minus)
    return sum(math.comb(m, k) for k in range(m + 1) if abs(2 * k - m) >= s_obs) / 2 ** m


def _mixed(m: int, units: int) -> np.ndarray:
    rng = np.random.RandomState(m + units)
    return np.concatenate([rng.choice([-1, 1], size=m) * rng.randint(1, units + 1, size=m) / units, np.zeros(10)])


@pytest.mark.parametrize("plus,minus,zeros", [(32, 31, 10), (31, 33, 0), (48, 52, 36)])
def test_sign_flip_p_stays_exact_past_int64_on_plus_minus_one(plus, minus, zeros):
    """63, 64 and 100 non-zero deltas: the sign patterns number 2^m >= 2^63, past int64. The int64 counts read -1.0,
    -0.0993 and -7.0e-12 on these three (true p 1.0, 0.9007 and 0.7644)."""
    d = np.array([1.0] * plus + [-1.0] * minus + [0.0] * zeros)
    want = _binomial_p(plus, minus)
    assert 0 < want <= 1 and al.sign_flip_p(d, 1) == want == _exact_sign_flip_p(d, 1)


@pytest.mark.parametrize("m,units", [(63, 3), (64, 3), (100, 3), (100, 5)])
def test_sign_flip_p_stays_exact_past_int64_on_mixed_magnitudes(m, units):
    d = np.array([1 / 3] * 21 + [2 / 3] * 21 + [-1.0] * 21) if m == 63 else _mixed(m, units)  # m = 63: S = 0, so p = 1
    assert int((np.rint(d * units) != 0).sum()) == m
    want = _exact_sign_flip_p(d, units)
    assert 0 < want <= 1 and al.sign_flip_p(d, units) == want


def test_sign_flip_p_on_m53s_overflowed_row():
    """M53's D-G-64k (bench/results/long_context.json): 66 non-zero per-question deltas in units of 1/3, read from its
    committed sidecars. The int64 counts gave -0.114304; the exact p, which M53 stores, is 0.885696."""
    counts = {-3: 6, -2: 5, -1: 24, 0: 70, 1: 17, 2: 10, 3: 4}  # delta * 3 -> questions
    d = np.array([k / 3 for k, n in counts.items() for _ in range(n)])
    assert float(f"{_int64_sign_flip_p(d, 3):.6g}") == -0.114304
    p = al.sign_flip_p(d, 3)
    assert p == _exact_sign_flip_p(d, 3) and float(f"{p:.6g}") == 0.885696


def test_sign_flip_p_is_bit_identical_to_the_int64_counts_up_to_62_nonzero():
    """The same float, bit for bit, as the int64 counts behind every committed p M47's function computed, wherever they
    could not overflow: at 62 non-zero deltas with S = 0 the counts sum to 2^62, the largest total reachable at m <= 62
    (int64 holds up to 2^63 - 1)."""
    rng = np.random.RandomState(47)
    rows = [(np.array([1.0] * 31 + [-1.0] * 31), 1), (np.ones(62), 1), (np.array([0.2] * 31 + [-0.2] * 31), 5)]
    for units in (1, 3, 5):
        for m in list(range(0, 63, 3)) + [61, 62, 62, 62]:
            signed = rng.choice([-1, 1], size=m) * rng.randint(1, units + 1, size=m)
            rows.append((np.concatenate([signed, np.zeros(rng.randint(0, 40))]) / units, units))
    for d, units in rows:
        assert al.sign_flip_p(d, units).hex() == _int64_sign_flip_p(d, units).hex()


def test_sanity_sets_follow_the_rules():
    s = al.sanity_sets(GOLD)
    assert s["n_questions"] == 56 and s["counts"]["verbatim"] == 56
    assert s["n_truncated"] == len(s["sets"]["truncated"]) and s["truncated_correct_allowed"] == s["n_truncated"] // 10
    donors = {r["id"]: r["donor"] for r in s["sets"]["donor"]}
    gold = {g.id: g for g in GOLD}
    for qid, donor in donors.items():
        assert gold[qid].category == gold[donor].category and qid != donor
        assert not set(al.gold_parts(gold[qid].answer)) & set(al.gold_parts(gold[donor].answer))
    assert donors["q088"] == "q082"  # q088 wraps to q081, which shares 3e-04 with it, and skips to q082
    for r in s["sets"]["truncated"]:
        assert len(al.gold_parts(gold[r["id"]].answer)) >= 2 and gold[r["id"]].answer.startswith(r["answer"])


# ---- the pre-registration (F1) and the design file ---------------------------------------------------------------
PREREG = ROOT / al.PREREG


def _blocks(text: str) -> dict[str, object]:
    return {m.group(1): json.loads(m.group(2)) for m in re.finditer(r"```json agent_loops:(\w+)\n(.*?)\n```", text, re.S)}


def test_prereg_holds_the_prompt_texts_and_digests():
    text = PREREG.read_text(encoding="utf-8")
    assert f"GRADER (`grader.v1`):\n```\n{llm_nodes.GRADER_V1}\n```" in text
    assert f"REWRITE (`rewrite.v1`):\n```\n{llm_nodes.REWRITE_V1}\n```" in text
    for digest in ("1c63c7be88850975f16864ce239755f71da212cbb8e64581083c13ca181cc118",
                   "d602f828f03484dd9917089790fcc4491e8b2773f47dee171b831afb14a1cfa2"):
        assert text.count(digest) >= 2  # the resolved list and the copied brief text
    copied = text.split("\n# Copied from the brief\n\n", 1)[1]
    assert f"GRADER:\n```\n{llm_nodes.GRADER_V1}\n```" in copied and f"REWRITE:\n```\n{llm_nodes.REWRITE_V1}\n```" in copied


def test_prereg_blocks_equal_the_code_constants():
    blocks = _blocks(PREREG.read_text(encoding="utf-8"))
    f1 = {"sampling", "constants", "verdicts", "bootstrap_sim"}
    assert set(blocks) in (f1, f1 | {"pilot_decided"})  # F2 appends one block, the pilot-decided values
    for m, row in blocks["sampling"].items():
        assert row["options_trials_1_to_5"] == al.SAMPLED_OPTIONS[m] and row["sources"] == al.SAMPLED_SOURCES[m]
        assert row["params"] == al.MODELS[m]["params"] and row["params_blob"] == al.MODELS[m]["params_blob"]
        assert (row["hf_repo"], row["hf_revision"]) == (al.MODELS[m]["hf_repo"], al.MODELS[m]["hf_revision"])
        assert row["card_lines"] and all(re.fullmatch(r"[0-9a-f]{64}", row[k]) for k in ("card_readme_sha256", "card_generation_config_sha256"))
    c = blocks["constants"]
    assert c["prompts"] == {"grader.v1": llm_nodes.GRADER_V1_SHA256, "rewrite.v1": llm_nodes.REWRITE_V1_SHA256}
    assert (c["n_declared"], c["margins"], c["bar_population"], c["bar_label_rule"]) == (al.N_DECLARED, al.MARGINS, al.BAR_POPULATION, al.BAR_LABEL_RULE)
    assert c["label_rules"] == al.LABEL_RULES and c["arms"] == list(al.ARMS) and c["trial0_options"] == al.TRIAL0_OPTIONS
    assert (c["node_num_predict"], c["search_k"], c["max_iters"], c["scratchpad_tokens"], c["deep_n_queries"]) == (
        al.NODE_NUM_PREDICT, al.SEARCH_K, al.MAX_ITERS, al.SCRATCHPAD_TOKENS, al.DEEP_N_QUERIES)
    assert c["dev_seeds"] == list(al.DEV_SEEDS) and c["replication_seeds"] == list(al.REPLICATION_SEEDS)
    assert c["judge"] == {"model": al.JUDGE_MODEL, "digest_prefix": al.JUDGE_DIGEST_PREFIX, "threads": al.JUDGE_THREADS}
    for m, row in c["models"].items():
        assert row == {k: al.MODELS[m][k] for k in ("key", "stage", "think", "digest_prefix")}
    cols = ("id", "stage", "config", "reference", "population", "statistic", "label_rule", "role")
    assert blocks["verdicts"] == [{k: r[k] for k in cols} for r in al.VERDICTS]
    assert blocks["bootstrap_sim"] == json.loads(json.dumps(al.SIM_SPEC))


def test_the_committed_design_file_recomputes(tmp_path):
    committed = json.loads((ROOT / al.DESIGN_FILE).read_text())
    fresh = al.write_design(ROOT, tmp_path / "design.json", findings=True, sim=True)
    assert committed["findings"] == json.loads(json.dumps(fresh["findings"]))
    assert committed["bootstrap_sim"] == json.loads(json.dumps(fresh["bootstrap_sim"]))
    assert committed["prereg"] == al.PREREG and committed["does_not_show"]


def test_the_pilot_decided_values_match_the_pilot_file_the_cache_and_the_code():
    """F2's appended block names the committed pilot summary and search cache by sha256, and its decisions are the
    pilot file's (context, think rule, format rule) and the code's (v1 prompts)."""
    blocks = _blocks(PREREG.read_text(encoding="utf-8"))
    if "pilot_decided" not in blocks:
        pytest.skip("F2 is not committed yet")
    d = blocks["pilot_decided"]
    pilot_path, cache_path = ROOT / al.PILOT_FILE, ROOT / al.SEARCH_CACHE
    assert d["pilot_file_sha256"] == hashlib.sha256(pilot_path.read_bytes()).hexdigest()
    assert d["search_cache_sha256"] == hashlib.sha256(cache_path.read_bytes()).hexdigest()
    pilot = json.loads(pilot_path.read_text())
    assert d["context_length"] == pilot["context"]["context_length"] and d["context_length"] in al.CONTEXTS
    assert d["gemma4_26b_think_rule"]["think_false_kept"] == pilot["gemma_think_rule"]["think_false_kept"]
    assert d["format_rule"]["triggered_nodes"] == pilot["format_rule"]["triggered_nodes"] == []
    assert d["prompt_versions_on_the_fixture"] == {"grader": "grader.v1", "rewriter": "rewrite.v1"}
    if not pilot["gemma_think_rule"]["think_false_kept"]:
        assert d["reasoning_on_budget"]["drops"] == pilot["gemma_think_rule"]["branch_projection"]["drops"]


def test_the_pilot_file_recomputes_from_its_committed_inputs():
    """F2's values come from bench/results/agent_loops_pilot.json. Its inputs are committed (the pilot's and the dev-only
    branch probe's trajectories, job segments, cache-count probes and the server-log lines the truncation recount
    reads), and the file recomputes from them on a CPU; the segments carry what the file does not (digests, Ollama
    version, context, threads)."""
    import gzip

    assert al.pilot_check(ROOT) == []
    inputs = json.loads(gzip.decompress((ROOT / al.PILOT_INPUTS).read_bytes()))
    segs = [s for run in inputs.values() for s in run["segments"].values()]
    assert {s["ollama"]["version"] for s in segs} == {al.OLLAMA_VERSION}
    assert all(s["ollama"]["digest"].startswith(al.MODELS[s["model"]]["digest_prefix"]) for s in segs)
    assert {s["threads"] for s in segs} == {"8"}
