"""M42: the judge-only entry point (app/eval/judge_stored.py): one judge, gated on the committed calibration answers,
over stored answers; offline, with fake judges and the committed bench/results/jury_v2.json."""

import http.server
import json
import re
import threading
from pathlib import Path

import pytest

from app.agent.generate import strip_citations
from app.eval import judge_stored
from app.eval.judge import correctness_prompt, exact_match_label

ROOT = Path(__file__).resolve().parents[2]
JURY_V2 = ROOT / "bench" / "results" / "jury_v2.json"
FIXTURE = ROOT / "tests" / "eval" / "fixtures" / "stored_answers.jsonl"
BLOCK = {"role": "judge", "model": "fake-judge", "backend": "callable", "revision": "0" * 64}


def exact_judge(prompt: str) -> str:
    """A judge that applies the bounded exact-match rule to the correctness prompt (kappa 1 on the calibration set)
    and prefers the first answer of a pair."""
    if "Which is better" in prompt:
        return "A"
    gold = re.search(r"Gold answer: (.*)\n", prompt).group(1)
    answer = re.search(r"\nAnswer: (.*?)\nDoes the answer", prompt, re.S).group(1)
    return json.dumps({"label": exact_match_label(answer, gold, bounded=True)})


def yes_judge(prompt: str) -> str:
    return "TIE" if "Which is better" in prompt else '{"label": "correct"}'


def _run(tmp_path, complete, answers=(FIXTURE,), name="out.json", judge="fake-judge", **kwargs):
    kwargs.setdefault("judge_block", {**BLOCK, "model": judge})
    return judge_stored.run(judge_model=judge, answers=list(answers), out=tmp_path / name, complete=complete, **kwargs)


def test_the_calibration_items_are_the_committed_ones():
    """The gate's reference is read from the committed jury_v2.json, never regenerated: 160 answers, both classes,
    every reference label equal to the stored one, and one digest for the items a judge is shown."""
    cal = judge_stored.load_calibration(ROOT)
    blob = json.loads(JURY_V2.read_text())
    assert cal["file"] == "bench/results/jury_v2.json" and cal["n"] == 160 == blob["summary"]["reference"]["n"]
    assert cal["generator"]["model"] == "qwen2.5:1.5b" and cal["generator"]["revision"] and cal["rows_git_sha"] == blob["rescore"]["rows_git_sha"]
    labels = [item["reference"] for item in cal["items"]]
    assert {lab: labels.count(lab) for lab in ("correct", "partial", "wrong")} == blob["summary"]["reference"]["label_counts"]
    assert not any(item["abstention_only"] for item in cal["items"]) and all("[" not in item["answer"] or "]" in item["answer"] for item in cal["items"])
    # the digest of the items as a judge sees them; it changes only if jury_v2.json's calibration answers do
    assert cal["items_sha256"] == "4ecf9a02bbc988f0ef5ef879b73dc97c2e0a469424811312aff7dc58277609e6"


def _replay(judge: str):
    """A judge that returns what `judge` replied in the committed run, prompt by prompt."""
    blob = json.loads(JURY_V2.read_text())
    replies: dict[str, str] = {}
    for row in blob["calibration"]["rows"] + blob["rows"]:
        verdict = (row.get("correctness") or {}).get(judge) or {}
        if verdict.get("by") == "judge":
            prompt = correctness_prompt(row["question"], strip_citations(row["answer"]), row["gold"])
            assert replies.setdefault(prompt, verdict["raw"]) == verdict["raw"]
    return blob, lambda prompt: replies[prompt]


@pytest.mark.parametrize("judge", ["qwen2.5:7b", "llama3.1:8b"])
def test_replaying_a_committed_judge_gives_the_committed_gate_and_score(tmp_path, judge):
    """The judge-only path is the committed protocol: fed the replies a judge of jury_v2.json gave, it computes that
    file's kappa, interval, confusion and mean correctness, from the calibration answers and the answers stored there."""
    blob, complete = _replay(judge)
    out = _run(tmp_path, complete, answers=[JURY_V2], judge=judge)
    committed = blob["summary"]["kappa"][judge]
    gate = out["gate"]
    assert (gate["kappa"], gate["interval"], gate["n"]) == (committed["kappa_vs_exact_match_simple_factual"], committed["interval"], committed["n"])
    assert gate["label_counts"] == committed["label_counts"] and gate["confusion_reference_by_judge"] == committed["confusion_reference_by_judge"]
    assert gate["complete"] and gate["passes"] == committed["readme_ok"] == (judge == "qwen2.5:7b")
    assert gate["reference"]["by_condition"] == blob["summary"]["reference"]["by_condition"]
    s = out["answer_sets"][0]["summary"]
    assert (s["mean_correctness"]["mean"], s["mean_correctness"]["n"]) == (committed["mean_correctness_all"], committed["n_all"])
    assert s["n"] == 136 and s["failed"] == {"uncited_answer": 2, "no_answer": 0} and s["abstention_only"]["ids"] == blob["summary"]["abstention_rule"]["ids"]
    own = committed["simple_factual_answers"]
    assert (s["simple_factual_answers"]["agree"], s["simple_factual_answers"]["n"]) == (own["agree"], own["n"])
    assert s["exact_match_simple_factual"] == blob["summary"]["checks"]["exact_match_simple_factual"]
    assert s["replies"]["correctness"] == {"n": 127, "empty": 0, "errors": 0, "unparsed": 0}
    assert s["self_judged"] == (judge == "qwen2.5:7b") and out["answer_sets"][0]["generator"]["model"] == "qwen2.5:7b"  # its own answers
    assert s["publishable"] == gate["passes"] and s["pairs_not_collected"] and s["pairwise_llm_vs_extractive"] is None  # jury_v2 stores no extractive answer
    assert s["cited_in_retrieved"] == blob["summary"]["checks"]["cited_in_retrieved"]  # the file's own check, not recomputed from paths
    agreement = s["agreement_with_stored_judges"]  # this judge against the verdicts the file stores: itself, and the other judge
    other = next(name for name in ("qwen2.5:7b", "llama3.1:8b") if name != judge)
    assert agreement[judge] == {"kappa": 1.0, "agree": 127, "n": 127, "confusion_stored_by_this_judge": agreement[judge]["confusion_stored_by_this_judge"]}
    assert (agreement[other]["kappa"], agreement[other]["n"]) == (blob["summary"]["judge_agreement"]["kappa"], blob["summary"]["judge_agreement"]["n"])
    assert out["status"] == "complete" and judge_stored.check(tmp_path / "out.json") == []


def test_a_validated_judge_scores_the_stored_answers_and_a_failed_one_is_not_published(tmp_path):
    """The addendum's command on the fixture file: the gate and the labels in one run. A judge that passes has its
    scores marked publishable; one that calls everything correct fails the gate and nothing of it is."""
    out = _run(tmp_path, exact_judge)
    assert out["status"] == "complete" and out["gate"]["kappa"] == 1.0 and out["gate"]["passes"] and out["gate"]["n"] == 160
    answers = out["answer_sets"][0]
    assert answers["file"] == "tests/eval/fixtures/stored_answers.jsonl" and answers["n"] == 8 and len(answers["sha256"]) == 64
    rows = {r["id"]: r for r in answers["rows"]}
    assert {qid: r["correctness"]["label"] for qid, r in rows.items() if "correctness" in r} == {
        "q001": "correct", "q002": "wrong", "q003": "correct", "q004": "wrong", "q005": "wrong", "q081": "partial"}
    assert rows["q005"]["correctness"] == {"label": "wrong", "by": "rule"}  # NOT IN SOURCES and nothing else: no call
    assert rows["q006"]["failed"] == "uncited_answer" and rows["q090"]["failed"] == "no_answer" and "correctness" not in rows["q006"]
    assert rows["q001"]["correctness"]["by"] == "judge" and rows["q001"]["correctness"]["raw"] == '{"label": "correct"}'
    s = answers["summary"]
    assert s["n_judged"] == 6 and s["failed"] == {"uncited_answer": 1, "no_answer": 1} and s["abstention_only"]["count"] == 1
    assert s["mean_correctness"]["mean"] == round(2.5 / 6, 4) and s["mean_correctness"]["n"] == 6
    assert s["mean_correctness"]["interval"]["lo"] < s["mean_correctness"]["mean"] < s["mean_correctness"]["interval"]["hi"]
    assert s["label_counts"] == {"correct": 2, "partial": 1, "wrong": 3} and s["exact_match_simple_factual"] == {"rate": 0.4, "n": 5}
    assert s["cited_in_corpus"] == {"rate": 0.8, "n": 5} and s["cited_in_retrieved"] == {"rate": 0.5, "n": 2}
    assert s["simple_factual_answers"]["agree"] == 4 == s["simple_factual_answers"]["n"]  # the rule-labelled abstention is not the judge's
    assert s["pairwise_llm_vs_extractive"] == {"p_llm_better_mean": 0.5, "position_gap_mean": 1.0, "position_flips": 2, "n": 2, "complete": True}
    assert rows["q001"]["pairwise"]["raw"] == ["A", "A"] and "pairwise" not in rows["q003"]
    assert s["publishable"] and not s["self_judged"] and "may be published" in out["verdict"]
    assert out["protocol"]["not_collected"]["composite"] and out["calibration"]["items_sha256"] == judge_stored.load_calibration(ROOT)["items_sha256"]
    assert out["does_not_show"] == list(judge_stored.DOES_NOT_SHOW) and "does_not_show" not in out["protocol"]
    assert list(out).index("does_not_show") == list(out).index("what") + 1
    assert "| fake-judge | 1.0 | [1.0, 1.0] | 160 |" in judge_stored.markdown_table(out)

    failed = _run(tmp_path, yes_judge, name="yes.json")
    assert failed["gate"]["kappa"] == 0.0 and failed["gate"]["complete"] and not failed["gate"]["passes"]
    assert failed["gate"]["label_counts"] == {"correct": 160, "partial": 0, "wrong": 0}
    s = failed["answer_sets"][0]["summary"]
    assert not s["publishable"] and s["mean_correctness"]["mean"] == round(5 / 6, 4)  # in the file, not for the README
    assert "did not reach kappa >= 0.6" in failed["verdict"] and "off the README" in failed["verdict"]


def test_a_judge_that_stops_answering_interrupts_the_run_and_resume_finishes_it(tmp_path):
    """Failed calls are not verdicts: five in a row stop the run with what it has, the gate is then not complete and
    nothing is publishable; --resume asks the failed and the missing items and keeps the rest."""
    calls = []

    def dies_after_40(prompt: str) -> str:
        calls.append(prompt)
        if len(calls) > 40:
            raise TimeoutError("timed out")
        return exact_judge(prompt)

    out = _run(tmp_path, dies_after_40)
    assert out["status"] == "interrupted" and "5 judge calls failed in a row" in out["interrupted"] and len(calls) == 45
    gate = out["gate"]
    assert not gate["complete"] and not gate["passes"] and gate["n"] == 44 and gate["replies"]["errors"] == 4  # the fifth failure stops the run
    assert "not fully judged" in out["verdict"] and not out["answer_sets"][0]["summary"]["publishable"]
    assert json.loads((tmp_path / "out.json").read_text())["status"] == "interrupted"

    asked = []

    def working(prompt: str) -> str:
        asked.append(prompt)
        return exact_judge(prompt)

    done = _run(tmp_path, working, resume=True)
    assert done["status"] == "complete" and "interrupted" not in done and done["gate"]["passes"] and done["gate"]["replies"]["errors"] == 0
    assert len(asked) == (160 - 40) + 5 + 2 * 2  # the calibration items without a verdict, the fixture's five judged answers, two pairs
    assert not set(asked) & set(calls[:40])  # nothing that had a verdict was asked again
    assert [s["resumed"] for s in done["segments"]] == [False, True] and done["segments"][1]["calls"] == len(asked)
    assert judge_stored.check(tmp_path / "out.json") == []


def test_a_later_segment_adds_an_answer_set_to_a_complete_file_without_asking_the_gate_again(tmp_path):
    """M42's stage 2 in segments: a judge file that is complete (gate and one answer set) is resumed with a second
    answer set; the gate's verdicts are kept and not asked again, the earlier set is untouched, the new set is judged,
    and a file written before `does_not_show` existed gains it (outside the protocol, so the resume is allowed)."""
    out = _run(tmp_path, exact_judge, answers=[FIXTURE])
    blob = json.loads((tmp_path / "out.json").read_text())
    blob.pop("does_not_show")  # as the files judged before the field existed
    (tmp_path / "out.json").write_text(json.dumps(blob))
    asked = []

    def counting(prompt: str) -> str:
        asked.append(prompt)
        return exact_judge(prompt)

    done = _run(tmp_path, counting, answers=[FIXTURE, JURY_V2], resume=True)
    assert done["status"] == "complete" and done["does_not_show"] == list(judge_stored.DOES_NOT_SHOW)
    v2 = done["answer_sets"][1]["summary"]
    assert done["gate"] == out["gate"] and len(asked) == v2["n_judged"] - v2["abstention_only"]["count"]  # the new set only: no gate call, no pair
    assert [s["file"] for s in done["answer_sets"]] == ["tests/eval/fixtures/stored_answers.jsonl", "bench/results/jury_v2.json"]
    assert done["answer_sets"][0]["rows"] == out["answer_sets"][0]["rows"] and v2["complete"] and v2["pairs_not_collected"]
    assert [s["resumed"] for s in done["segments"]] == [False, True] and judge_stored.check(tmp_path / "out.json") == []


def test_resume_refuses_another_judge_and_changed_answers(tmp_path):
    answers = tmp_path / "answers.jsonl"
    answers.write_text(FIXTURE.read_text())
    _run(tmp_path, exact_judge, answers=[answers], limit=3)
    with pytest.raises(SystemExit, match="--limit 3"):
        _run(tmp_path, exact_judge, answers=[answers], resume=True)
    with pytest.raises(SystemExit, match="another judge"):  # other weights under the same tag
        _run(tmp_path, exact_judge, answers=[answers], resume=True, limit=3, judge_block={**BLOCK, "revision": "1" * 64})
    answers.write_text(answers.read_text().replace("0.0001", "0.0002"))
    with pytest.raises(SystemExit, match="changed since"):
        _run(tmp_path, exact_judge, answers=[answers], resume=True, limit=3)


def test_a_limited_run_is_never_publishable(tmp_path):
    out = _run(tmp_path, exact_judge, limit=3)
    assert out["status"] == "partial (limit)" and out["gate"]["n"] == 3 and not out["gate"]["complete"] and not out["gate"]["passes"]
    assert len(out["calibration"]["rows"]) == 160 and sum(1 for r in out["calibration"]["rows"] if "verdict" in r) == 3
    assert not out["answer_sets"][0]["summary"]["publishable"]


def test_check_finds_an_edited_verdict_and_an_edited_answers_file(tmp_path):
    out_path = tmp_path / "out.json"
    _run(tmp_path, exact_judge)
    assert judge_stored.check(out_path) == [] and judge_stored.main(["--check", str(out_path)]) == 0
    blob = json.loads(out_path.read_text())
    wrong = next(r for r in blob["calibration"]["rows"] if r["verdict"]["label"] == "wrong")
    wrong["verdict"]["label"] = "correct"
    out_path.write_text(json.dumps(blob))
    assert any(p.startswith("gate:") for p in judge_stored.check(out_path)) and judge_stored.main(["--check", str(out_path)]) == 1
    blob = _run(tmp_path, exact_judge)
    blob["answer_sets"][0]["rows"][0]["answer"] = "Run 40 used a learning rate of 0.0002."
    blob["answer_sets"][0]["sha256"] = "0" * 64
    out_path.write_text(json.dumps(blob))
    problems = judge_stored.check(out_path)
    assert any("sha256" in p for p in problems) and any("rows the judge was shown differ" in p for p in problems)


def test_rescore_rereads_the_inputs_and_keeps_every_verdict(tmp_path):
    """A file judged by an earlier version of the module is brought up to date without a model: the inputs are read
    again and must hash as recorded, the verdicts are kept, the header describes the rescore."""
    out_path = tmp_path / "out.json"
    blob = _run(tmp_path, exact_judge, answers=[JURY_V2, FIXTURE])
    older = json.loads(out_path.read_text())
    for row in older["answer_sets"][0]["rows"]:
        row.pop("stored_verdicts", None)  # as a version without the field wrote it
    del older["answer_sets"][0]["summary"]["agreement_with_stored_judges"]
    del older["does_not_show"]
    out_path.write_text(json.dumps(older))
    assert judge_stored.check(out_path)  # differs from what today's code gives
    assert judge_stored.main(["--rescore", str(out_path)]) == 0
    again = json.loads(out_path.read_text())
    assert judge_stored.check(out_path) == [] and again["gate"] == blob["gate"] and again["segments"] == blob["segments"]
    assert [s["summary"] for s in again["answer_sets"]] == [s["summary"] for s in blob["answer_sets"]]
    assert [r.get("correctness") for s in again["answer_sets"] for r in s["rows"]] == [r.get("correctness") for s in blob["answer_sets"] for r in s["rows"]]
    assert again["rescore"]["rows_git_sha"] == blob["git_sha"] and again["rescore"]["rows_timestamp"] == blob["timestamp"] and "no model" not in again["rescore"]["what"]
    assert again["does_not_show"] == list(judge_stored.DOES_NOT_SHOW) and list(again).index("does_not_show") == list(again).index("what") + 1
    again["answer_sets"][1]["sha256"] = "0" * 64
    out_path.write_text(json.dumps(again))
    with pytest.raises(SystemExit, match="changed since it was judged"):
        judge_stored.rescore(out_path)
    partial = _run(tmp_path, exact_judge, name="partial.json", limit=2)
    assert partial["status"] == "partial (limit)"
    with pytest.raises(SystemExit, match="finish it with --resume"):
        judge_stored.rescore(tmp_path / "partial.json")


def test_stored_answers_must_be_whole_and_carry_the_gold_sets_question(tmp_path):
    from app.eval.gold import load_gold

    gold = {q.id: q for q in load_gold(ROOT / "bench" / "gold" / "questions.jsonl")}
    lines = FIXTURE.read_text().splitlines()
    path = tmp_path / "answers.jsonl"
    first = json.loads(lines[0])
    path.write_text(json.dumps({k: v for k, v in first.items() if k != "cited_paths"}) + "\n")
    with pytest.raises(SystemExit, match="needs id, question, gold, answer and cited_paths"):
        judge_stored.load_answers(path, ROOT, gold)
    path.write_text(json.dumps({**first, "gold": "2e-04"}) + "\n")
    with pytest.raises(SystemExit, match="does not carry the question and gold answer"):
        judge_stored.load_answers(path, ROOT, gold)
    path.write_text(lines[0] + "\n" + lines[0] + "\n")
    with pytest.raises(SystemExit, match="more than once"):
        judge_stored.load_answers(path, ROOT, gold)
    other = {"id": "x1", "question": "a question outside the gold set", "gold": "7", "answer": "It is 7.", "cited_paths": ["notes.md"], "category": "simple_factual"}
    path.write_text(json.dumps(other) + "\n")
    row = judge_stored.load_answers(path, ROOT, gold)["rows"][0]
    assert row["category"] == "simple_factual" and row["exact_match_label"] == "correct" and row["cited_in_corpus"] is False


def test_a_generate_only_run_is_judged_with_its_pairs(tmp_path):
    """The M42 flow: llm_eval writes answers with no judge, judge_stored labels them later; the stored extractive
    answer is the pair's other side, and an uncited answer stays out, as in the one-process run."""
    from app.eval import llm_eval
    from app.eval.harness import BenchConfig

    def generator(prompt: str) -> str:
        tag = re.search(r"Source 1 (\[[^\]]+\])\n(.*?)(?:\n\n|$)", prompt, re.S)
        if "run 41" in prompt.split("Question:")[-1]:
            return "The value is in the config."  # no citation: fails loud
        return f"{tag.group(2)} {tag.group(1)}"

    cfg = BenchConfig(name="hybrid+router@hash", mode="hybrid", embedder="hash", enable_rerank=False, enable_router=True, staleness_tier1=True, log_triples=False, e2e=False)
    blob = llm_eval.run(config=cfg, generator_model="fake-gen", judge_models=[], limit=7, complete_fn=generator)
    answers = tmp_path / "jury_v3_answers_fake-gen.json"
    answers.write_text(json.dumps(blob))
    out = _run(tmp_path, exact_judge, answers=[answers])
    judged = out["answer_sets"][0]
    assert judged["generator"]["model"] == "fake-gen" and judged["rows_git_sha"] == blob["git_sha"] and judged["format"].startswith("answer-evaluation file")
    s = judged["summary"]
    uncited = [r["id"] for r in blob["rows"] if r.get("failed")]
    assert uncited == ["q006", "q007"] and s["failed"]["uncited_answer"] == 2 and s["n_judged"] == 5 == s["mean_correctness"]["n"]
    assert s["pairwise_llm_vs_extractive"]["n"] == 5 and s["pairwise_llm_vs_extractive"]["complete"] and s["pairs_not_collected"] is None
    assert all(r["extractive"] == b["extractive"] for r, b in zip(judged["rows"], blob["rows"]))
    assert [r["correctness"]["label"] == r["exact_match_label"] for r in judged["rows"] if "correctness" in r] == [True] * 5
    assert s["exact_match_simple_factual"]["rate"] == blob["summary"]["checks"]["exact_match_simple_factual"]["rate"]


# ---- the Ollama side: a model that cannot load is its own result ------------------------------------------------

@pytest.fixture
def fake_server(monkeypatch):
    """An HTTP server that answers as Ollama does (/api/tags, /api/version, /api/ps, /api/generate); `state` sets what
    it lists, what it reports as loaded, and how it replies."""
    state = {"tags": [], "ps": [], "reply": lambda body: {"response": '{"label": "correct"}', "eval_count": 7, "thinking": "it matches"}, "posts": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def _send(self, body, status=200):
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            body = {"/api/tags": {"models": state["tags"]}, "/api/version": {"version": "0.0.0-test"}, "/api/ps": {"models": state["ps"]}}.get(self.path)
            self._send(body if body is not None else {}, 200 if body is not None else 404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
            state["posts"].append(body)
            if "prompt" not in body:  # a load request
                self._send({"model": body["model"], "done": True, "done_reason": "load"})
                return
            reply = state["reply"](body)
            self._send(reply if reply is not None else {"error": "model runner has unexpectedly stopped"}, 200 if reply is not None else 500)

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}")
    yield state
    server.shutdown()
    server.server_close()


DIGEST = "714d86958b6e" + "a" * 52


def _tag(name, digest=DIGEST):
    return {"name": name, "model": name, "digest": digest, "size": 65_000, "details": {"family": "gpt-oss", "quantization_level": "MXFP4", "parameter_size": "116.8B"}}


def _loaded(name, vram=70_000):
    return {"name": name, "model": name, "digest": DIGEST, "size": 70_000, "size_vram": vram, "context_length": 8192}


def test_a_model_the_server_cannot_serve_is_recorded_as_could_not_load(tmp_path, fake_server):
    """Not listed, not wholly on the GPU, or silent on the warm-up prompt: the file says could not load, no item is
    judged, there is no gate block, and the command exits 3. A failed judge has a kappa; this has none."""
    out = tmp_path / "judge.json"
    args = ["--judge", "big:120b", "--answers", str(FIXTURE), "--out", str(out)]
    assert judge_stored.main(args) == 3
    blob = json.loads(out.read_text())
    assert blob["status"] == "could not load" and "does not list big:120b" in blob["could_not_load"] and blob["gate"] is None
    assert blob["calibration"]["rows"] == [] and blob["answer_sets"] == [] and "not a gate result" in blob["verdict"]
    assert judge_stored.check(out) == []

    fake_server["tags"] = [_tag("big:120b")]
    fake_server["ps"] = [_loaded("big:120b", vram=40_000)]  # part of it on the CPU
    assert judge_stored.main(args) == 3
    blob = json.loads(out.read_text())
    assert "not wholly on the GPU" in blob["could_not_load"] and fake_server["posts"] == [{"model": "big:120b", "stream": False, "keep_alive": "30m"}]

    fake_server["ps"] = [_loaded("big:120b")]
    fake_server["reply"] = lambda body: None  # loaded, but every generation fails
    assert judge_stored.main(args) == 3
    assert "warm-up call failed" in json.loads(out.read_text())["could_not_load"]

    fake_server["tags"] = [_tag("big:120b", digest=None)]
    with pytest.raises(SystemExit, match="no digest"):
        judge_stored.main(args)


def test_the_command_gates_and_labels_through_ollama_with_the_committed_request(tmp_path, fake_server, capsys):
    fake_server["tags"] = [_tag("big:120b")]
    fake_server["ps"] = [_loaded("big:120b")]
    fake_server["reply"] = lambda body: {"response": exact_judge(body["prompt"]) if "Gold answer" in body["prompt"] or "Which is better" in body["prompt"] else '{"label": "correct"}',
                                         "eval_count": 40, "thinking": "compare the two"}
    out = tmp_path / "judge.json"
    assert judge_stored.main(["--judge", "big:120b", "--answers", str(FIXTURE), "--out", str(out)]) == 0
    blob = json.loads(out.read_text())
    judge = blob["judge"]
    assert (judge["model"], judge["revision"], judge["server_version"], judge["backend"]) == ("big:120b", DIGEST, "0.0.0-test", "ollama")
    assert judge["loaded"]["context_length"] == 8192 and judge["loaded"]["size_vram_bytes"] == judge["loaded"]["size_bytes"] == 70_000
    assert judge["warmup"]["reply"] == '{"label": "correct"}' and judge["warmup"]["prompt"] == judge_stored.WARMUP_PROMPT
    assert judge["request"]["think"].startswith("not sent") and blob["gate"]["passes"] and blob["status"] == "complete"
    generate = [b for b in fake_server["posts"] if "prompt" in b]
    assert all(b == {"model": "big:120b", "prompt": b["prompt"], "stream": False, "keep_alive": "30m", "options": {"temperature": 0.0, "seed": 0}} for b in generate)
    assert len(generate) == 1 + 160 + 5 + 4  # the warm-up, the calibration items, the fixture's judged answers, two pairs
    verdict = blob["calibration"]["rows"][0]["verdict"]
    assert verdict["eval_count"] == 40 and verdict["thinking_chars"] == len("compare the two") and verdict["seconds"] >= 0
    assert blob["segments"] == [{k: blob["segments"][0][k] for k in ("git_head", "working_tree_dirty", "timestamp", "command", "device_name", "resumed", "calls", "wall_s")}]
    assert "Verdict: kappa >= 0.6 for big:120b" in capsys.readouterr().out


def test_the_make_target_judges_a_stored_answers_file_in_one_command(tmp_path, fake_server):
    """The addendum's one command, run as the owner will run it on the recorded Claude answers: `make
    bench-judge-stored ANSWERS=<JSONL>` against an Ollama server (a fake one here) gates the judge on the stored
    calibration answers and labels the file, in one results file that says whether its scores may be published."""
    import os
    import shutil
    import subprocess
    import sys

    if not shutil.which("make"):
        pytest.skip("make is not installed")
    fake_server["tags"] = [_tag("big:120b")]
    fake_server["ps"] = [_loaded("big:120b")]
    fake_server["reply"] = lambda body: {"response": exact_judge(body["prompt"]) if "Gold answer" in body["prompt"] or "Which is better" in body["prompt"] else '{"label": "correct"}',
                                         "eval_count": 40}
    out = tmp_path / "stored_answers_judged_by_big-120b.json"
    proc = subprocess.run(["make", "-s", "bench-judge-stored", f"PYTHON={sys.executable}", "JUDGE=big:120b",
                           "ANSWERS=tests/eval/fixtures/stored_answers.jsonl", f"JUDGED={out}"],
                          cwd=ROOT, env=dict(os.environ), capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    blob = json.loads(out.read_text())
    assert blob["status"] == "complete" and blob["judge"]["model"] == "big:120b" and blob["gate"]["passes"] and blob["gate"]["n"] == 160
    answers = blob["answer_sets"][0]
    assert answers["file"] == "tests/eval/fixtures/stored_answers.jsonl" and answers["summary"]["publishable"] and answers["summary"]["complete"]
    assert blob["does_not_show"] == list(judge_stored.DOES_NOT_SHOW) and "Verdict: kappa >= 0.6 for big:120b" in proc.stdout
    assert judge_stored.check(out) == []


def test_a_generator_run_without_reasoning_says_so_everywhere(tmp_path, fake_server, monkeypatch):
    """`--think off` (M42: a generator whose reasoning fills the context returns empty answers): the request carries
    `think: false`, the file's generator block and request say so, and the file, the README row and the evidence rows
    are named for the configuration; a limited run of a failing configuration is labelled as limited and never judged."""
    from app.agent.generate import OllamaGenerator
    from app.eval import evidence, llm_eval, report
    from app.eval.harness import BenchConfig

    OllamaGenerator(model="gen:122b", think=False).complete("p")
    OllamaGenerator(model="gen:122b").complete("p")
    assert [b.get("think", "absent") for b in fake_server["posts"]] == [False, "absent"]  # the committed request has no think key
    cfg = BenchConfig(name="hybrid+router@hash", mode="hybrid", embedder="hash", enable_rerank=False, enable_router=True, staleness_tier1=True, log_triples=False, e2e=False)
    off = llm_eval.run(config=cfg, generator_model="gen:122b", judge_models=[], limit=7, complete_fn=_generator, think=False)
    assert off["models"]["generator"]["think"] == "off" and off["ollama"]["request"]["think"] == "false: sent with every generation call"
    on = llm_eval.run(config=cfg, generator_model="gen:122b", judge_models=[], limit=3, complete_fn=lambda prompt: "")  # reasoned until the context was full
    assert "think" not in on["models"]["generator"] and on["ollama"]["request"]["think"].startswith("not sent") and on["summary"]["checks"]["uncited_answers"] == {"count": 3, "n": 3}
    assert report.jury_v3_answers_file("gen:122b", "off") == "bench/results/jury_v3_answers_gen-122b_think-off.json"
    assert report.jury_v3_answers_file("gen:122b", "default", 3) == "bench/results/jury_v3_answers_gen-122b_first3.json"
    configs = (("gen:122b", "default", 3), ("gen:122b", "off", None))
    monkeypatch.setattr(report, "JURY_V3_ANSWERS", configs)
    monkeypatch.setattr(report, "JURY_V3_JUDGES", ("judge:120b",))
    (tmp_path / "bench" / "results").mkdir(parents=True)
    for config, blob in zip(configs, (on, off)):
        (tmp_path / report.jury_v3_answers_file(*config)).write_text(json.dumps(blob))
    judged = judge_stored.run(judge_model="judge:120b", answers=[tmp_path / report.jury_v3_answers_file(*configs[1])], out=tmp_path / report.jury_v3_judge_file("judge:120b"),
                              complete=exact_judge, judge_block={**BLOCK, "model": "judge:120b"})
    assert judged["answer_sets"][0]["generator"]["think"] == "off"
    text = report.jury_v3_table(None, dict(zip(configs, (on, off))), {"judge:120b": judged})
    assert "| gen:122b (first 3 questions only) | [bench/results/jury_v3_answers_gen-122b_first3.json]" in text and "| 3 of 3 |" in text
    assert "| gen:122b, reasoning off (first 7 questions only) | [bench/results/jury_v3_answers_gen-122b_think-off.json]" in text  # the test's own limit
    assert "Answers that came back empty (the model reasoned until the context was full and never replied; an empty answer is uncited): gen:122b (first 3 questions only): 3." in text
    assert "| gen:122b, reasoning off ([" in text.split("Judge scores of the stored answers")[1]
    rows = evidence._jury_v3_claims(tmp_path)
    limited = [r for r in rows if r["claim"].startswith("Generated answers (gen:122b (first 3 questions only)")]
    assert limited[0]["command"] == "make bench-jury-v3-answers GENERATOR=gen:122b ANSWERS_LIMIT=3" and "3 answers came back empty" in limited[0]["not_shown"]
    without = [r for r in rows if r["claim"].startswith("Generated answers (gen:122b, reasoning off")]
    assert without[0]["command"] == "make bench-jury-v3-answers GENERATOR=gen:122b THINK=off" and "reasoning turned off" in without[0]["not_shown"]
    assert [r["claim"] for r in rows if "mean correctness" in r["claim"]][0].startswith("Judge judge:120b (passed the gate): mean correctness of the answers of gen:122b with reasoning off in")


def test_the_make_targets_name_the_module():
    makefile = (ROOT / "Makefile").read_text()
    for target in ("bench-judge-stored:", "bench-jury-v3-answers:", "bench-jury-v3-judge:", "bench-jury-v3-check:"):
        assert f"\n{target}" in makefile, target
    assert "-m app.eval.judge_stored --judge $(JUDGE)" in makefile and "--judges none" in makefile and "--think off" in makefile


# ---- the README block and the evidence rows (app/eval/report.py jury_v3_table, app/eval/evidence.py _jury_v3_claims)

def _generator(prompt: str) -> str:
    """A fake generator: the first source's text with its tag; no citation for the questions about run 41."""
    tag = re.search(r"Source 1 (\[[^\]]+\])\n(.*?)(?:\n\n|$)", prompt, re.S)
    return "The value is in the config." if "run 41" in prompt.split("Question:")[-1] else f"{tag.group(2)} {tag.group(1)}"


def _answers_blob(model: str = "gen:27b"):
    from app.eval import llm_eval
    from app.eval.harness import BenchConfig

    cfg = BenchConfig(name="hybrid+router@hash", mode="hybrid", embedder="hash", enable_rerank=False, enable_router=True, staleness_tier1=True, log_triples=False, e2e=False)
    return llm_eval.run(config=cfg, generator_model=model, judge_models=[], limit=7, complete_fn=_generator)


@pytest.fixture
def jury_v3_files(tmp_path, monkeypatch):
    """A results directory with one generator's answers and three judge files: a judge that passed, the generator
    judging itself and failing, and a model that could not load; a second generator and a fourth judge have no file."""
    from app.eval import report

    monkeypatch.setattr(report, "JURY_V3_ANSWERS", (("gen:27b", "default", None), ("gen:122b", "off", None)))
    monkeypatch.setattr(report, "JURY_V3_JUDGES", ("judge:120b", "gen:27b", "big:1t", "other:9b"))
    results = tmp_path / "bench" / "results"
    results.mkdir(parents=True)
    answers_path = tmp_path / report.jury_v3_answers_file("gen:27b")
    answers_path.write_text(json.dumps(_answers_blob()))
    judges = {}
    for judge, complete in (("judge:120b", exact_judge), ("gen:27b", yes_judge)):
        out = tmp_path / report.jury_v3_judge_file(judge)
        judges[judge] = judge_stored.run(judge_model=judge, answers=[JURY_V2, answers_path], out=out, complete=complete, judge_block={**BLOCK, "model": judge})

    def refuses(model):
        raise judge_stored.CouldNotLoad(f"the Ollama server does not list {model}; it has []")

    monkeypatch.setattr(judge_stored, "ollama_judge_block", refuses)
    judges["big:1t"] = judge_stored.run(judge_model="big:1t", answers=[JURY_V2], out=tmp_path / report.jury_v3_judge_file("big:1t"))
    return tmp_path, json.loads(answers_path.read_text()), judges


def test_the_readme_block_prints_every_model_and_only_the_scores_the_gate_allows(jury_v3_files):
    from app.eval import report

    root, answers, judges = jury_v3_files
    committed = json.loads(JURY_V2.read_text())
    text = report.render(json.loads((ROOT / "bench" / "results" / "main.json").read_text()), root)["bench-jury-v3"]
    configs = {("gen:27b", "default", None): answers, ("gen:122b", "off", None): None}
    assert text == report.jury_v3_table(None, configs, {**judges, "other:9b": None})  # no jury_v2.json under this root
    text = report.jury_v3_table(committed, configs, {**judges, "other:9b": None})
    # generators: the committed run as the parent, the new one with intervals, the one without a file named
    tag = report.staleness_tag("bench/results/jury_v2.json")  # harnessfix: its answers saw the chunks before staleness Tier 1
    assert tag == " (staleness Tier 1 on the paths only, not the chunks; not re-run)" and not report.staleness_tag("bench/results/jury_v3_answers_gen-27b.json")
    assert f"| qwen2.5:7b (7.6B, Q4_K_M) (committed run){tag} | [bench/results/jury_v2.json](bench/results/jury_v2.json) @ 3601901 (answers generated at 01b70f7) |" in text  # a rescored file names both commits
    assert "| gen:27b (first 7 questions only) | [bench/results/jury_v3_answers_gen-27b.json](bench/results/jury_v3_answers_gen-27b.json) @ " in text and "| 2 of 7 | 0 / 0 |" in text
    assert "| 1.0 [1.0, 1.0] (5) |" in text and "| gen:122b, reasoning off | no results file | not run |" in text
    assert "Answers that came back empty" not in text and "Generation calls that failed" not in text
    assert "Generation times depend on the GPU named in each row" in text and "they do not compare the models" in text
    # the gate: committed judges, the judge that passed, the one that failed, the one that could not load, the one with no file
    cal_tag = report.staleness_tag("bench/results/jury_v2.json", "calibration answers: ")  # the gate reads the calibration answers stored there
    assert f"| qwen2.5:7b (7.6B, Q4_K_M) (committed run){cal_tag} | [bench/results/jury_v2.json](bench/results/jury_v2.json) @ 3601901 | Tesla V100-SXM3-32GB | 0.9509 | [0.9036, 0.9876] | 160 | yes |" in text
    assert "| 1.0 | [1.0, 1.0] | 160 | yes | 79 / 0 / 81 | 0 / 0 / 0 of 160 |" in text and "| 0.0 | [0.0, 0.0] | 160 | no | 160 / 0 / 0 |" in text
    assert "| — | — | — | could not load | — | — |" in text and "big:1t could not load (the Ollama server does not list big:1t" in text
    assert "| other:9b | no results file | not run |" in text and "gen:27b labelled all 160 calibration answers correct" in text
    # scores: the committed judge's row and the passed judge's two answer sets; nothing of the failed judge
    scores = text.split("Judge scores of the stored answers")[1].split("Position bias")[0]
    assert scores.count("| judge:120b |") == 2 and "| gen:27b | " not in scores.split("did not pass")[0].replace("| gen:27b (", "(")
    assert f"| qwen2.5:7b ([bench/results/jury_v2.json](bench/results/jury_v2.json)){tag} | qwen2.5:7b (committed run) | 0.8881 | — | 134 | 7 |" in scores
    assert "another model than the generator |" in scores and "gen:27b did not pass the gate: its scores of the answers are in its results file and are not printed here." in scores
    assert "judge:120b and qwen2.5:7b (stored in that file) gave the same verdict on" in scores and "not agreement with the truth" in scores
    assert f"| {judges['gen:27b']['answer_sets'][1]['summary']['mean_correctness']['mean']} | [" not in scores  # the failed judge's mean stays in its file
    # position bias is printed for every judge that compared pairs, passed or not
    pairs = text.split("Position bias")[1]
    assert "| judge:120b | gen:27b (" in pairs and "| gen:27b | gen:27b (" in pairs and "| 0.5 | 1.0 | 5 / 5 | 5 |" in pairs
    assert "make bench-jury-v3-check" in text and "None" not in text
    assert "the table does not test a difference between two generators or between two judges (no paired interval)" in text
    assert "The AB/BA pairs are not in these files" not in text  # every set that stores an extractive answer has its pairs
    no_pairs = json.loads(json.dumps(judges))
    for s in no_pairs["judge:120b"]["answer_sets"]:
        if not s["summary"]["pairs_not_collected"]:
            s["summary"]["pairwise_llm_vs_extractive"] = None  # as a segment run with --no-pairs leaves it
    text = report.jury_v3_table(committed, configs, {**no_pairs, "other:9b": None})
    assert "The AB/BA pairs are not in these files for judge:120b on 1 answer set that store an extractive answer: position bias is not measured there." in text
    assert report.jury_v3_table(None, {("gen:27b", "default", None): None}, {"judge:120b": None}).startswith("_No jury_v3 file yet")


def test_a_later_judge_of_another_model_is_named_under_the_committed_score(jury_v3_files):
    """M38's question, answered in the committed run's own block: what a judge that is not the generator says about
    the answers the generator scored itself."""
    from app.eval import report

    _, _, judges = jury_v3_files
    committed = json.loads(JURY_V2.read_text())
    passed = judges["judge:120b"]["answer_sets"][0]["summary"]
    text = report.jury_table(committed, judges)
    m, a = passed["mean_correctness"], passed["agreement_with_stored_judges"]["qwen2.5:7b"]
    conf = a["confusion_stored_by_this_judge"]  # rows: qwen2.5:7b's stored label; columns: the later judge's
    lower = conf["correct"]["partial"] + conf["correct"]["wrong"] + conf["partial"]["wrong"]
    higher = conf["partial"]["correct"] + conf["wrong"]["correct"] + conf["wrong"]["partial"]
    assert lower + higher == a["n"] - a["agree"] > 0
    assert (f"A judge of another model added later, judge:120b, passed the same gate on these calibration answers (kappa 1.0) and scores the same 134 answers "
            f"{m['mean']} [{m['interval']['lo']}, {m['interval']['hi']}]; it and qwen2.5:7b gave the same verdict on {a['agree']} of the {a['n']} answers both were asked about "
            f"(kappa {a['kappa']}); where they differ, judge:120b gave the lower label {lower} times and qwen2.5:7b {higher} time{'' if higher == 1 else 's'}.") in text
    assert "A judge of another model added later, gen:27b, did not pass the same gate on these calibration answers (kappa 0.0), so it is no check" in text
    assert "big:1t" not in text and report.jury_table(committed) == report.jury_table(committed, {"x": None})  # no file, no sentence
    # what the judges of other models show about the self-judged score, computed from the files
    score = committed["summary"]["kappa"]["qwen2.5:7b"]["mean_correctness_all"]
    lo, hi = m["interval"]["lo"], m["interval"]["hi"]
    where = "above" if score > hi else "at the upper bound of" if score == hi else "below" if score < lo else "at the lower bound of" if score == lo else "inside"
    note = next(x for x in text.split("\n\n") if x.startswith("What the judges of other models show:"))
    assert note.startswith(f"What the judges of other models show: qwen2.5:7b scored its own answers {score}; judge:120b scores them {m['mean']} [{lo}, {hi}], "
                           f"so {score} is {where} that interval.")
    assert "gen:27b" not in note and "big:1t" not in note  # only a judge that passed its gate and is not the generator
    assert "gives the exact-match label on every simple-factual answer" in note
    assert lower > higher and "Where it differs from qwen2.5:7b, it gave the lower label more often than qwen2.5:7b did (the counts are above): qwen2.5:7b is the more lenient judge" in note
    assert "qwen2.5:7b has not judged the other generators' answers here, which would tell the two apart." in note
    later_own = {**judges, "qwen2.5:7b": {"status": "complete"}}  # a later file of the generator's own model: the open question goes
    assert "has not judged" not in report.jury_table(committed, later_own) and "What the judges of other models show:" in report.jury_table(committed, later_own)
    assert "What the judges of other models show:" not in report.jury_table(committed, {"gen:27b": judges["gen:27b"]})  # a failed judge shows nothing
    # a judge file on disk that JURY_V3_JUDGES does not name is read too, by the model it records: a file of the
    # generator's own model removes the "has not judged" sentence from the rendered block
    root, _, _ = jury_v3_files
    own = json.loads((root / report.jury_v3_judge_file("judge:120b")).read_text())
    own["judge"]["model"] = "qwen2.5:7b"
    (root / "bench" / "results" / "jury_v3_judge_qwen2.5-7b.json").write_text(json.dumps(own))
    (root / "bench" / "results" / "jury_v2.json").write_text(JURY_V2.read_text())
    assert set(report._jury_v3_judges(root)) == {"judge:120b", "gen:27b", "big:1t", "other:9b", "qwen2.5:7b"} and report._jury_v3_judges(root)["other:9b"] is None
    rendered = report.render(json.loads((ROOT / "bench" / "results" / "main.json").read_text()), root)["bench-jury"]
    assert "What the judges of other models show:" in rendered and "has not judged" not in rendered


def test_the_evidence_rows_follow_the_gate(jury_v3_files):
    from app.eval import evidence

    root, answers, judges = jury_v3_files
    rows = evidence._jury_v3_claims(root)
    assert all(r["not_shown"] and r["source"].startswith("bench/results/jury_v3_") for r in rows)
    gen = [r for r in rows if r["claim"].startswith("Generated answers (gen:27b")]
    assert len(gen) == 4 and all(r["command"] == "make bench-jury-v3-answers GENERATOR=gen:27b" for r in gen)
    exact, cited = answers["check_intervals"]["exact_match_simple_factual"], answers["check_intervals"]["cited_in_retrieved"]
    assert gen[0]["value"] == "2 of 7" and (gen[1]["value"], gen[1]["ci"], gen[1]["n"]) == ("1.0", "[1.0, 1.0]", 5) == (str(cited["rate"]), f"[{cited['lo']}, {cited['hi']}]", cited["n"])
    assert (gen[3]["value"], gen[3]["ci"], gen[3]["n"]) == (str(exact["rate"]), f"[{exact['lo']}, {exact['hi']}]", 5) and exact["lo"] < exact["hi"]
    kappas = {r["claim"].split(":")[0] + ":" + r["claim"].split(":")[1]: r for r in rows if "Cohen's kappa" in r["claim"]}
    assert set(kappas) == {"Judge judge:120b", "Judge gen:27b"} and kappas["Judge judge:120b"]["value"] == "1.0" and kappas["Judge judge:120b"]["ci"] == "[1.0, 1.0]"
    assert "passes the 0.6 gate" in kappas["Judge judge:120b"]["not_shown"] and "below the 0.6 gate" in kappas["Judge gen:27b"]["not_shown"]
    assert "the calibration answers stored in jury_v2.json" in kappas["Judge judge:120b"]["claim"] and "qwen2.5:1.5b's stored answers" in kappas["Judge judge:120b"]["not_shown"]
    not_loaded = [r for r in rows if "could not load" in r["claim"]]
    assert [r["value"] for r in not_loaded] == ["not judged"] and "not a gate result" in not_loaded[0]["not_shown"]
    scores = [r for r in rows if "mean correctness" in r["claim"]]
    assert [r["claim"].split(" (")[0] for r in scores] == ["Judge judge:120b", "Judge judge:120b"]  # one per answer set; none for the judge that failed
    assert "the answers of qwen2.5:7b in jury_v2.json" in scores[0]["claim"] and "same verdict as qwen2.5:7b" in scores[0]["not_shown"]
    assert all("not a paired test against another generator or judge" in r["not_shown"] for r in scores)
    assert scores[1]["n"] == 5 and scores[1]["ci"].startswith("[") and "another model than the generator" in scores[1]["not_shown"]


# ---- self-preference or leniency: the generator's own model judging the other generators' answers too ----------

def _sp_file(judge: str, sets: dict[str, tuple[str, dict[str, str]]], passes: bool = True) -> dict:
    """A minimal judge file: `sets` maps answers file -> (generator, {question id: label}); every label by the judge."""
    return {"judge": {"model": judge}, "status": "complete", "gate": {"passes": passes, "kappa": 0.9 if passes else 0.1, "interval": {"lo": 0.8, "hi": 1.0}},
            "answer_sets": [{"file": f, "generator": {"model": gen},
                             "rows": [{"id": q, "correctness": {"label": lab, "by": "judge"}} for q, lab in labels.items()],
                             "summary": {"self_judged": gen == judge}} for f, (gen, labels) in sets.items()]}


def test_self_preference_reads_the_gap_on_its_own_answers_against_the_gap_on_others():
    qs = [f"q{i:03d}" for i in range(1, 41)]
    strict = {q: "wrong" for q in qs}
    lenient = {q: "correct" for q in qs}
    ref = _sp_file("ref:120b", {"own.json": ("me:7b", strict), "a.json": ("a:27b", strict), "b.json": ("b:122b", strict)})
    # lenient on its own answers only: self-preference
    sp = judge_stored.self_preference(_sp_file("me:7b", {"own.json": ("me:7b", lenient), "a.json": ("a:27b", strict), "b.json": ("b:122b", strict)}), [ref])
    r = sp["by_independent_judge"]["ref:120b"]
    assert sp["own_files"] == ["own.json"] and sp["other_files"] == ["a.json", "b.json"] and sp["gate_passes"]
    assert (r["own_gap"]["mean"], r["others_gap"]["mean"], r["difference"]["mean"], r["difference"]["n"]) == (1.0, 0.0, 1.0, 40)
    assert r["reading"] == "self-preference" and not r["also_lenient_with_others"]
    # lenient with everyone's answers alike: leniency
    r = judge_stored.self_preference(_sp_file("me:7b", {"own.json": ("me:7b", lenient), "a.json": ("a:27b", lenient), "b.json": ("b:122b", lenient)}), [ref])["by_independent_judge"]["ref:120b"]
    assert (r["own_gap"]["mean"], r["others_gap"]["mean"], r["difference"]["mean"], r["reading"]) == (1.0, 1.0, 0.0, "leniency")
    # no difference anywhere: the intervals cannot tell
    r = judge_stored.self_preference(_sp_file("me:7b", {"own.json": ("me:7b", strict), "a.json": ("a:27b", strict)}), [ref])["by_independent_judge"]["ref:120b"]
    assert r["reading"] == "cannot tell" and r["difference"]["interval"] == {"lo": 0.0, "hi": 0.0}
    # stricter on its own answers than the reference is: no self-preference
    r = judge_stored.self_preference(_sp_file("me:7b", {"own.json": ("me:7b", strict), "a.json": ("a:27b", lenient)}), [ref])["by_independent_judge"]["ref:120b"]
    assert r["reading"] == "no self-preference" and r["difference"]["mean"] == -1.0
    # half the questions lenient on its own answers, lenient on every other answer: also lenient with others
    half = {q: ("correct" if i % 2 else "wrong") for i, q in enumerate(qs)}
    r = judge_stored.self_preference(_sp_file("me:7b", {"own.json": ("me:7b", lenient), "a.json": ("a:27b", half)}), [ref])["by_independent_judge"]["ref:120b"]
    assert r["reading"] == "self-preference" and r["also_lenient_with_others"]
    # a lead above zero on its own answers, none measurable on the others', and a difference that covers zero
    own_some = {q: ("correct" if i < 4 else "wrong") for i, q in enumerate(qs)}
    mixed_me = {q: ("correct" if 4 <= i < 8 else "wrong") for i, q in enumerate(qs)}
    mixed_ref = {q: ("correct" if 8 <= i < 12 else "wrong") for i, q in enumerate(qs)}
    me = _sp_file("me:7b", {"own.json": ("me:7b", own_some), "a.json": ("a:27b", mixed_me)})
    ref_mixed = _sp_file("ref:120b", {"own.json": ("me:7b", strict), "a.json": ("a:27b", mixed_ref)})
    r = judge_stored.self_preference(me, [ref_mixed])["by_independent_judge"]["ref:120b"]
    assert r["own_gap"]["interval"]["lo"] > 0 and r["others_gap"]["interval"]["lo"] < 0 < r["others_gap"]["interval"]["hi"]
    assert r["difference"]["interval"]["lo"] < 0 < r["difference"]["interval"]["hi"] and r["reading"] == "cannot tell"
    # a reference judge that failed its gate, or one with the same model, is no yardstick; without other sets, no result
    failed_ref = _sp_file("bad:8b", {"own.json": ("me:7b", strict), "a.json": ("a:27b", strict)}, passes=False)
    assert judge_stored.self_preference(_sp_file("me:7b", {"own.json": ("me:7b", lenient), "a.json": ("a:27b", strict)}), [failed_ref]) is None
    assert judge_stored.self_preference(_sp_file("me:7b", {"own.json": ("me:7b", lenient)}), [ref]) is None
    # rule-labelled rows are not the judge's verdicts and stay out
    me = _sp_file("me:7b", {"own.json": ("me:7b", lenient), "a.json": ("a:27b", strict)})
    me["answer_sets"][0]["rows"][0]["correctness"]["by"] = "rule"
    assert judge_stored.self_preference(me, [ref])["by_independent_judge"]["ref:120b"]["own_gap"]["n"] == 39


def test_the_committed_judge_on_other_generators_answers_is_read_under_the_committed_score(jury_v3_files):
    """With a later file of the generator's own model that judged the other generators' answers too, the README states
    what it shows, whichever way it comes out, and the evidence page has the difference with its interval."""
    from app.eval import evidence, report

    root, _, judges = jury_v3_files
    committed = json.loads(JURY_V2.read_text())
    assert "Self-preference or leniency?" not in report.jury_table(committed, judges)  # no file of qwen2.5:7b yet
    same = json.loads(json.dumps(judges["judge:120b"]))  # qwen2.5:7b giving judge:120b's verdicts: no gap anywhere
    same["judge"]["model"] = "qwen2.5:7b"
    for s in same["answer_sets"]:
        s["summary"]["self_judged"] = (s.get("generator") or {}).get("model") == "qwen2.5:7b"
    text = report.jury_table(committed, {**judges, "qwen2.5:7b": same})
    note = next(x for x in text.split("\n\n") if x.startswith("Self-preference or leniency?"))
    sp = judge_stored.self_preference(same, [judges["judge:120b"]])
    r = sp["by_independent_judge"]["judge:120b"]
    assert r["reading"] == "cannot tell" and r["difference"]["mean"] == 0.0
    assert "Against judge:120b: 0.0 [0.0, 0.0] on its own answers, 0.0 [0.0, 0.0] on the other generators' answers" in note
    assert "the intervals cannot tell self-preference from leniency." in note and "has not judged" not in text
    assert "on its own answers it repeated its stored verdict on" in note and "gen:27b" not in note  # a judge that failed its gate is no yardstick
    lenient_own, strict_ref = json.loads(json.dumps(same)), json.loads(json.dumps(judges["judge:120b"]))
    for blob, label in ((lenient_own, "correct"), (strict_ref, "wrong")):  # the two judges part on its own answers only
        for row in blob["answer_sets"][0]["rows"]:
            if (row.get("correctness") or {}).get("by") == "judge":
                row["correctness"]["label"] = label
    note = next(x for x in report.jury_table(committed, {**judges, "judge:120b": strict_ref, "qwen2.5:7b": lenient_own}).split("\n\n")
                if x.startswith("Self-preference or leniency?"))
    assert "its lead is larger on its own answers: self-preference." in note
    failed = {**same, "gate": {**same["gate"], "passes": False, "kappa": 0.1}}
    assert "did not pass the gate in that run (kappa 0.1), so that run does not tell self-preference from leniency." in report.jury_table(committed, {**judges, "qwen2.5:7b": failed})
    # the evidence row: written once the file is on disk under its name
    (root / "bench" / "results" / "jury_v2.json").write_text(JURY_V2.read_text())
    assert evidence._self_preference_claims(root) == []  # no file of qwen2.5:7b on disk
    (root / report.jury_v3_judge_file("qwen2.5:7b")).write_text(json.dumps(lenient_own))
    (root / report.jury_v3_judge_file("judge:120b")).write_text(json.dumps(strict_ref))
    rows = evidence._self_preference_claims(root)
    assert [r_["claim"].split(":")[0] for r_ in rows] == ["Judge qwen2.5"] and "reading: self-preference" in rows[0]["not_shown"]
    assert rows[0]["command"] == "make bench-jury-v3-judge JUDGE=qwen2.5:7b" and rows[0]["ci"].startswith("[")


def test_the_note_says_when_the_lead_is_above_zero_on_its_own_answers_only():
    from app.eval import report

    committed = json.loads(JURY_V2.read_text())
    qs = [f"q{i:03d}" for i in range(1, 41)]
    own_some = {q: ("correct" if i < 4 else "wrong") for i, q in enumerate(qs)}
    mixed_me = {q: ("correct" if 4 <= i < 8 else "wrong") for i, q in enumerate(qs)}
    mixed_ref = {q: ("correct" if 8 <= i < 12 else "wrong") for i, q in enumerate(qs)}
    me = _sp_file("qwen2.5:7b", {report.JURY_FILE: ("qwen2.5:7b", own_some), "a.json": ("a:27b", mixed_me)})
    ref = _sp_file("ref:120b", {report.JURY_FILE: ("qwen2.5:7b", {q: "wrong" for q in qs}), "a.json": ("a:27b", mixed_ref)})
    note = report._self_preference_note(committed, {"ref:120b": ref, "qwen2.5:7b": me})
    assert note.startswith("Self-preference or leniency? qwen2.5:7b was then run as a judge of the other generators' answers as well")
    assert ("its lead is above zero on its own answers and not measurable on the other generators', but the difference between the two is not "
            "measurable either, so the intervals still cannot tell self-preference from leniency.") in note
    assert report._self_preference_note(committed, {"ref:120b": ref}) is None  # no file of the generator's own model
