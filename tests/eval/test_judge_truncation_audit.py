"""The audit of gemma4:26b's AB/BA pair calls cut at the server's context (app/eval/judge_truncation_audit.py): the
server-log parse, the identification, the log scan, the re-judge and the readings; offline, with synthetic logs, a
fake judge and the committed judge file."""

import json
import os
from pathlib import Path

import pytest

from app.eval import judge_truncation_audit as audit
from app.eval.judge import pairwise_ab_ba

ROOT = Path(__file__).resolve().parents[2]


def _row(qid, answer, extractive, ab_reply, ba_reply, question="what learning rate did run 40 use"):
    prompts: list[str] = []
    replies = [ab_reply, ba_reply]

    def complete(prompt):
        prompts.append(prompt)
        return replies[len(prompts) - 1]

    pw = pairwise_ab_ba(complete, question, answer, extractive)
    return {"id": qid, "question": question, "answer": answer, "extractive": extractive,
            "pairwise": pw | {"raw": replies, "seconds": 0.0}}


def _blob(pairs, seconds=None):
    """A judge file with one answer set of pairs [(qid, ab_reply, ba_reply)] and the pairs segment as the third."""
    rows = [_row(q, f"answer {q}", f"[a.txt] extractive {q}", ab, ba) for q, ab, ba in pairs]
    for r, s in zip(rows, seconds or []):
        r["pairwise"]["seconds"] = s
    s_ = {"p_llm_better_mean": round(sum(r["pairwise"]["p_a"] for r in rows) / len(rows), 4),
          "position_gap_mean": round(sum(r["pairwise"]["position_gap"] for r in rows) / len(rows), 4),
          "position_flips": sum(1 for r in rows if r["pairwise"]["p_a_ab"] != r["pairwise"]["p_a_ba"]), "n": len(rows), "complete": True}
    return {"segments": [{}, {}, {"calls": 2 * len(rows)}],
            "answer_sets": [{"file": "bench/results/none.json", "rows": [{"id": "q000", "question": "x", "answer": "y", "extractive": None}],
                             "summary": {"pairwise_llm_vs_extractive": None}},
                            {"file": "bench/results/set.json", "rows": rows, "summary": {"pairwise_llm_vs_extractive": s_}}]}


def _log(tasks, loads=(0,), n_ctx=8192):
    """A server log: a load request, then one task per (prompt_tokens, generated, truncated, gin_latency)."""
    lines = ['time=x level=INFO msg="starting llama-server" cmd="/opt/llama-server --model /m/blob --port 41000 -c %d -np 1 --keep 4"' % n_ctx,
             "cmn  common_init_: KV cache shifting is not supported for this context, disabling KV cache shifting"]
    task = 0
    for i, (prompt, gen, cut, latency) in enumerate(tasks):
        if i in loads:
            lines.append('[GIN] 2026/11/23 - 17:48:42 | 200 |   15.37s |       127.0.0.1 | POST     "/api/generate"')
        lines += [f"slot   operator(): id  0 | task {task} | new prompt, n_ctx_slot = {n_ctx}, n_keep = 4, task.n_tokens = {prompt}",
                  f'[GIN] 2026/11/23 - 18:00:{i % 60:02d} | 200 | {latency} |       127.0.0.1 | POST     "/api/generate"',
                  f"slot print_timing: id  0 | task {task} | prompt eval time =     346.77 ms /   {prompt} tokens",
                  f"slot print_timing: id  0 | task {task} |        eval time =  186155.39 ms /  {gen} tokens",
                  f"slot      release: id  0 | task {task} | stop processing: n_tokens = {n_ctx - 1 if cut else prompt + gen}, truncated = {int(cut)}"]
        task += 7
    return "\n".join(lines) + "\n"


def test_durations_as_gin_prints_them():
    assert audit.duration_seconds("2.88s") == (2.88, False)
    assert audit.duration_seconds("567.767µs")[0] == pytest.approx(0.000567767)
    assert audit.duration_seconds("3m10s") == (190.0, True)
    assert audit.duration_seconds("1m0s") == (60.0, True)
    with pytest.raises(ValueError):
        audit.duration_seconds("soon")


def test_the_log_parse_ties_each_request_to_its_task_and_counts_load_requests():
    text = _log([(25, 76, False, "2.88s"), (300, 7891, True, "3m0s"), (310, 500, False, "12.5s")], loads=(0, 1))
    log = audit.parse_server_log(text)
    assert len(log["loads"]) == 2 and log["context_shift_disabled"] and log["ollama_prompt_cuts"] == 0
    assert [(t["prompt_tokens"], t["truncated"], t["end_tokens"], t["generated"]) for t in log["tasks"]] == [(25, 0, 101, 76), (300, 1, 8191, 7891), (310, 0, 810, 500)]
    assert log["tasks"][1]["gin"] == {"time": "2026/11/23 - 18:00:01", "status": 200, "seconds": 180.0, "coarse": True}
    assert audit.server_flags(text) == ["--model blob -c 8192 -np 1 --keep 4"]


def test_identify_flags_the_cut_calls_from_the_log_and_checks_tokens_and_timing():
    blob = _blob([("q001", "A", "B"), ("q002", "", "B is better"), ("q003", "", "")], seconds=[5.0, 186.0, 375.0])
    # 2 tasks before the run (smoke warm-up and run warm-up), then 6 calls; q002 AB and both q003 calls are cut
    text = _log([(25, 70, False, "1.0s"), (25, 70, False, "1.0s"), (100, 50, False, "2.5s"), (120, 60, False, "2.5s"),
                 (230, 7961, True, "3m0s"), (240, 100, False, "5.2s"), (250, 7941, True, "3m0s"), (260, 7931, True, "3m0s")], loads=(0, 1))
    calls = audit.pair_calls(blob)
    tokens = {c["prompt_sha256"]: t - 9 for c, t in zip(calls, (100, 120, 230, 240, 250, 260))}
    ident = audit.identify(blob, audit.parse_server_log(text), tokens)
    assert ident["problems"] == [] and ident["tasks_before_the_run"] == 2 and ident["tokenizer_offset"] == 9
    assert ident["cut_calls"] == 3 and ident["cut_reply_empty"] == 3 and ident["empty_replies"] == 3 and ident["cut_reply_partial"] == []
    assert ident["pairs_with_a_cut_call"] == 2 and ident["pairs_cut_in_both_orders"] == 1 and ident["prompts_over_the_context"] == 0
    assert ident["cut_by_set"] == {"bench/results/set.json": {"AB": 2, "BA": 1}}
    declared = audit.declared_calls(ident)
    assert [(d["key"].split("#", 1)[1], d["role"]) for d in declared] == [("q002#AB", "cut"), ("q002#BA", "control"), ("q003#AB", "cut"), ("q003#BA", "cut")]
    # a tokenizer that disagrees, a pair whose stored seconds do not fit, and an empty reply the server did not cut
    bad = dict(tokens) | {calls[0]["prompt_sha256"]: 1}
    assert any("tokenizer" in p for p in audit.identify(blob, audit.parse_server_log(text), bad)["problems"])
    slow = _blob([("q001", "A", "B"), ("q002", "", "B is better"), ("q003", "", "")], seconds=[60.0, 186.0, 375.0])
    assert any("seconds" in p for p in audit.identify(slow, audit.parse_server_log(text))["problems"])
    uncut = text.replace("n_tokens = 8191, truncated = 1", "n_tokens = 8000, truncated = 0", 1)
    assert "an empty stored reply is not a cut task" in audit.identify(blob, audit.parse_server_log(uncut))["problems"]


def test_pair_calls_refuses_a_stored_reading_the_replies_do_not_give():
    blob = _blob([("q001", "A", "B")])
    blob["answer_sets"][1]["rows"][0]["pairwise"]["p_a_ab"] = 0.5
    with pytest.raises(ValueError):
        audit.pair_calls(blob)


def test_the_scan_splits_cuts_by_prompt_and_by_reply_and_ignores_uncut_lines():
    text = _log([(25, 70, False, "1.0s"), (9000, 0, True, "1.0s"), (300, 7891, True, "3m0s")]) + "level=WARN msg=\"truncating input prompt\" limit=8192\n"
    got = audit.scan_log(text)
    assert (got["tasks"], got["cut_tasks"], got["cut_by_prompt"], got["cut_in_reply"], got["ollama_prompt_cuts"]) == (3, 2, 1, 1, 1)
    assert got["truncated_lines"] == 2 and got["truncated_zero_lines"] == 1 and got["n_ctx_slot"] == [8192]


def test_a_job_whose_log_is_gone_keeps_its_printed_line(tmp_path):
    log = tmp_path / "ollama.log"
    log.write_text(_log([(25, 70, False, "1.0s")]))
    rows = audit.scan([{"milestone": "M42", "job": "1", "role": "judge", "model": "m", "ctx": "8192", "log": str(log), "printed": "5"},
                       {"milestone": "M29", "job": "2", "role": "judge", "model": "m", "ctx": "4096", "log": "-", "printed": "0"}])
    assert rows[0]["source"] == "server log" and rows[0]["cut_tasks"] == 0 and rows[0]["printed"] == "5"
    assert rows[1]["source"].startswith("the job's printed line only") and "cut_tasks" not in rows[1]
    assert not any(str(tmp_path) in json.dumps(r) for r in rows)


def _declared(blob):
    ident = audit.identify(blob, audit.parse_server_log(_log([(25, 70, False, "1.0s")] + [(100, 7900, True, "3m0s"), (100, 10, False, "1.0s")] * 2)))
    return ident, audit.declared_calls(ident)


def test_rejudge_asks_each_declared_call_once_and_a_failed_call_again(tmp_path):
    blob = _blob([("q001", "", "B"), ("q002", "", "A")], seconds=[181.0, 181.0])
    ident, declared = _declared(blob)
    assert [d["role"] for d in declared] == ["cut", "control", "cut", "control"]
    asked = []

    def fake(prompt):
        asked.append(prompt)
        if len(asked) == 2:
            return {}, "TimeoutError: timed out"
        return {"response": "A", "thinking": "t" * 10, "eval_count": 12, "prompt_eval_count": 100, "done_reason": "stop"}, None

    out = tmp_path / "calls.jsonl"
    first = audit.rejudge(declared, blob, out, complete=fake, judge_block={"model": "fake"})
    assert first == {"declared": 4, "asked": 4, "errors": 1, "kept": 0}
    again = audit.rejudge(declared, blob, out, complete=fake, judge_block={"model": "fake"})
    assert again == {"declared": 4, "asked": 1, "errors": 0, "kept": 3} and len(asked) == 5
    lines = audit.read_jsonl(out)
    assert [ln["kind"] for ln in lines] == ["header", "call", "call", "call", "call", "header", "call"]
    assert lines[1]["thinking_chars"] == 10 and lines[1]["reply"] == "A" and lines[2]["error"]
    gone = audit.rejudge(declared, blob, tmp_path / "g.jsonl", complete=lambda p: ({}, "URLError: refused"), judge_block={"model": "fake"})
    assert gone == {"declared": 4, "asked": 4, "errors": 4, "kept": 0}  # fewer than MAX_ERRORS_IN_A_ROW: each is tried
    shard = audit.rejudge(declared, blob, tmp_path / "s.jsonl", shard=(1, 2), complete=fake, judge_block={"model": "fake"})
    assert shard["declared"] == 2
    wrong = [dict(declared[0], prompt_sha256="0" * 64)]
    with pytest.raises(SystemExit):
        audit.rejudge(wrong, blob, tmp_path / "w.jsonl", complete=fake, judge_block={"model": "fake"})


def _sidecar(blob, ident, rejudged):
    """Sidecar rows as assemble builds them, with re-judged replies {key: (reply, cut_again)}."""
    roles = {d["key"]: d["role"] for d in audit.declared_calls(ident)}
    rows = []
    for r in ident["rows"]:
        row = dict(r) | {"role": roles.get(audit.call_key(r))}
        if audit.call_key(r) in rejudged:
            reply, again = rejudged[audit.call_key(r)]
            row["rejudge"] = {"reply": reply, "reply_sha256": audit._sha(reply), "cut_again": again}
        rows.append(row)
    return rows


def test_the_readings_substitute_only_the_cut_calls_and_keep_the_published_numbers():
    blob = _blob([("q001", "", "Answer A is better"), ("q002", "", "B")], seconds=[181.0, 181.0])
    ident, declared = _declared(blob)
    keys = [d["key"] for d in declared]
    rows = _sidecar(blob, ident, {keys[0]: ("A", False), keys[1]: ("Answer A is better", False), keys[2]: ("", True), keys[3]: ("A", False)})
    got = audit.readings(blob, rows)
    assert got["cut_calls"]["same_reading"] == 1 and got["cut_calls"]["n"] == 2 and got["cut_calls"]["rejudged_cut_again"] == 1
    assert got["cut_calls"]["transitions_original_to_rejudged"] == {"0.5 -> 0.5": 1, "0.5 -> 1.0": 1}
    assert got["cut_calls"]["of_which_finished_at_the_larger_context"] == {"same_reading": 0, "n": 1}
    assert got["control_calls"] == {"same_reading": 1, "n": 2, "reply_byte_identical": 1, "rejudged_cut_again": 0}
    s = got["answer_sets"]["bench/results/set.json"]
    assert s["recomputed_equals_published"] and s["published"]["p_llm_better_mean"] == 0.5
    # q001: AB 0.5 -> 1.0 with BA (control, kept) 0.0 -> pair 0.5; q002: AB cut again 0.5, BA 1.0 kept -> 0.75
    assert s["with_rejudged"] == {"p_llm_better_mean": 0.625, "position_gap_mean": 0.75, "position_flips": 2, "n": 2}
    assert s["difference"] == {"p_llm_better_mean": 0.125, "position_gap_mean": 0.25, "position_flips": 0}
    assert got["pairs_still_holding_a_cut_call"] == 1
    assert "none.json" not in str(got["answer_sets"])


def test_assemble_writes_a_file_that_check_recomputes_and_catches_an_edit(tmp_path, monkeypatch):
    blob = _blob([("q001", "", "Answer A is better"), ("q002", "", "B")], seconds=[181.0, 181.0])
    ident, declared = _declared(blob)
    for rel, text in ((audit.JUDGE_FILE, json.dumps(blob)), (audit.DECLARATION, "rule\n"),
                      (audit.DECLARED_CALLS, json.dumps({"calls": declared}))):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(text)
    lines = [{"kind": "header", "slurm_job": "9", "device": {"device_name": "Quadro RTX 8000"}, "judge": {"loaded": {"context_length": 32768}}}]
    lines += [{"kind": "call", "key": d["key"], "k": d["k"], "role": d["role"], "reply": "A", "thinking_chars": 3, "thinking_sha256": "x",
               "eval_count": 40, "prompt_eval_count": 100, "done_reason": "stop", "seconds": 1.0, "error": None} for d in declared]
    log = audit.parse_server_log(_log([(25, 70, False, "1.0s")] + [(100, 40, False, "1.0s")] * 4, n_ctx=32768))
    flags = {"original": ["--model m -c 8192 -np 1"], "rejudge": ["--model m -c 32768 -np 1"], "original_log_sha256": "f" * 64,
             "differ_only_in_context": True}
    out, rows = audit.assemble(root=tmp_path, ident=ident, declared=declared, lines=lines, logs=[log],
                               flags=flags, scan_rows=[], tokenizer=None)
    assert out["rejudge"]["answered"] == 4 and out["rejudge"]["missing"] == [] and out["rejudge"]["segments"][0]["slurm_job"] == "9"
    assert all(r["rejudge"]["job"] == "9" and r["rejudge"]["n_ctx_slot"] == 32768 for r in rows if r.get("rejudge"))
    assert out["identification"]["tokenizer_offset"] is None  # no tokenizer counts in this run
    audit.write_audit(tmp_path, out, rows)
    assert audit.check(tmp_path / audit.AUDIT_FILE, tmp_path) == []
    for where, field, value in (("readings", "cut_calls", None), ("identification", "pairs_with_a_cut_call", 3), ("rejudge", "server_context", 65536)):
        edited = json.loads((tmp_path / audit.AUDIT_FILE).read_text())
        if value is None:
            edited[where][field]["same_reading"] += 1
        else:
            edited[where][field] = value
        (tmp_path / audit.AUDIT_FILE).write_text(json.dumps(edited))
        assert any(p.startswith(where) for p in audit.check(tmp_path / audit.AUDIT_FILE, tmp_path)), (where, field)
    # a reply whose prompt count differs from the server's task is not tied to that task
    bad = [dict(ln, prompt_eval_count=99) if ln["kind"] == "call" else ln for ln in lines]
    with pytest.raises(SystemExit):
        audit._rejudge_rows(bad, [log])
    # a job stopped at its time limit during a call: the unfinished last task has no line and is left out
    killed = _log([(25, 70, False, "1.0s")] + [(100, 40, False, "1.0s")] * 4, n_ctx=32768)
    killed += "slot   operator(): id  0 | task 99 | new prompt, n_ctx_slot = 32768, n_keep = 4, task.n_tokens = 100\n"
    assert len(audit._rejudge_rows(lines, [audit.parse_server_log(killed)])[0]) == 4
    with pytest.raises(SystemExit):  # a task more or less than the warm-up and the calls
        audit._rejudge_rows(lines, [audit.parse_server_log(_log([(25, 70, False, "1.0s")] * 2 + [(100, 40, False, "1.0s")] * 4))])


def test_the_declared_calls_are_the_committed_files_cut_calls_and_their_partners():
    """The calls file names 65 cut calls and 37 controls of the committed judge file, by prompt sha256; every empty pair
    reply of the file is a declared cut call, and each control's pair has exactly one cut order."""
    blob = json.loads((ROOT / audit.JUDGE_FILE).read_text())
    declared = json.loads((ROOT / audit.DECLARED_CALLS).read_text())
    calls = {audit.call_key(c): c for c in audit.pair_calls(blob)}
    assert len(calls) == 1084 == blob["segments"][audit.PAIRS_SEGMENT]["calls"]
    assert declared["judge_file_sha256"] == audit.sha256_file(ROOT / audit.JUDGE_FILE)
    roles = {d["key"]: d["role"] for d in declared["calls"]}
    assert sum(r == "cut" for r in roles.values()) == 65 and sum(r == "control" for r in roles.values()) == 37
    assert all(calls[d["key"]]["prompt_sha256"] == d["prompt_sha256"] and calls[d["key"]]["k"] == d["k"] for d in declared["calls"])
    empty = {k for k, c in calls.items() if not c["reply"].strip()}
    assert len(empty) == 62 and empty <= {k for k, r in roles.items() if r == "cut"}
    for key, role in roles.items():
        other = key[:-2] + ("BA" if key.endswith("AB") else "AB")
        assert roles.get(other) in (("cut", "control") if role == "cut" else ("cut",))


def test_the_declaration_is_committed_with_the_module():
    text = (ROOT / audit.DECLARATION).read_text()
    assert f"OLLAMA_CONTEXT_LENGTH={audit.AUDIT_CTX}" in text and audit.JUDGE_DIGEST in text and "65 cut calls" in text


def _audit_blob(files):
    """A minimal audit file for the README note: one answer set per file of `files`."""
    sets = {f: {"published": {"p_llm_better_mean": 0.5259, "position_gap_mean": 0.8815, "position_flips": 121, "n": 135},
                "recomputed_equals_published": True, "with_rejudged": {"p_llm_better_mean": 0.52, "position_gap_mean": 0.9, "position_flips": 122, "n": 135},
                "cut_calls": 11, "difference": {}} for f in files}
    return {"declaration": {"file": audit.DECLARATION},
            "identification": {"cut_calls": 65, "calls": 1084, "job": "22142775", "n_ctx": 8192, "pairs_with_a_cut_call": 51, "prompt_tokens_min": 87,
                               "prompt_tokens_max": 664, "cut_reply_empty": 62, "cut_reply_partial": ["a", "b", "c"]},
            "rejudge": {"model": "gemma4:26b", "server_context": 32768, "missing": []},
            "readings": {"pairs_still_holding_a_cut_call": 3,
                         "cut_calls": {"same_reading": 20, "n": 65, "rejudged_cut_again": 4, "rejudged_empty": 4,
                                       "of_which_finished_at_the_larger_context": {"same_reading": 16, "n": 61}},
                         "control_calls": {"same_reading": 36, "n": 37, "reply_byte_identical": 30}, "answer_sets": sets}}


def test_the_readme_note_marks_only_the_audited_judges_rows_and_states_the_counts():
    from app.eval import report

    root = ROOT
    judges = {m: json.loads((root / report.jury_v3_judge_file(m)).read_text()) for m in report.JURY_V3_JUDGES}
    answers = {c: json.loads((root / report.jury_v3_answers_file(*c)).read_text()) for c in report.JURY_V3_ANSWERS}
    files = [s["file"] for s in judges["gemma4:26b"]["answer_sets"] if (s.get("summary") or {}).get("pairwise_llm_vs_extractive")]
    plain = report.jury_v3_table(None, answers, judges)
    text = report.jury_v3_table(None, answers, judges, trunc_audit=_audit_blob(files))
    marked = [ln for ln in text.splitlines() if "calls cut at the context: note below" in ln]
    assert len(marked) == len(files) == 4 and all(ln.startswith("| gemma4:26b (11 of its 270 calls cut") or ln.startswith("| gemma4:26b (11 of its 272 calls cut")
                                                    for ln in marked)
    assert not any(ln.startswith("| gpt-oss:120b") and "calls cut" in ln for ln in text.splitlines())
    note = report.jury_v3_trunc_note(_audit_blob(files))[1]
    assert note in text and note not in plain and "65 of the 1084 calls" in note and "no prompt was cut" in note
    assert "62 of those replies are empty and count as ties (0.5)" in note and "4 of the 65 ran out of that context too" in note
    assert "32768: 20 of the 65 gave the reading the row used, and 4 of the 65" in note and "36 times" in note
    assert ("A breakdown the declaration does not name, added after the run with the results visible (described, not a declared reading): "
            "of the 61 that finished, 16 gave the reading the row used.") in note
    assert "0.5259 → 0.52" in note and "the rows above and the judge file stay as measured" in note
    assert report.jury_v3_trunc_note(None) == []


def test_the_declaration_and_its_calls_are_unchanged_since_the_declaration_commit():
    """The freeze names the commit that declared the rule before the first re-judge job was submitted; the declaration
    and the declared calls at that commit are byte for byte the files here. A shallow clone may lack the commit: that,
    and only that, is a skip (CI's eval job fetches the full history). In a full clone a missing commit is a failure, as
    a squash or rebase landing would leave it; so is an audit file whose git_head is not an ancestor of HEAD."""
    import shutil
    import subprocess

    def git(*args):
        return subprocess.run(["git", "-c", "pack.threads=1", *args], cwd=ROOT, capture_output=True, text=True)

    if shutil.which("git") is None or git("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        pytest.skip("not a git checkout: the declaration commit cannot be read")
    freeze = json.loads((ROOT / "bench" / "prereg" / "jury_v3_truncation_audit.freeze.json").read_text())
    commit = freeze["declaration"]
    head = json.loads((ROOT / audit.AUDIT_FILE).read_text())["git_head"]
    for named in (commit, head):
        if git("cat-file", "-e", f"{named}^{{commit}}").returncode:
            if git("rev-parse", "--is-shallow-repository").stdout.strip() == "true":
                pytest.skip(f"shallow clone without commit {named[:7]}: fetch the full history (git fetch --unshallow)")
            pytest.fail(f"commit {named} (the declaration, or the audit file's git_head) is not in this repository's history")
        assert git("merge-base", "--is-ancestor", named, "HEAD").returncode == 0, f"{named[:7]} is not an ancestor of HEAD"
    for rel in (audit.DECLARATION, audit.DECLARED_CALLS):
        then = subprocess.run(["git", "-c", "pack.threads=1", "show", f"{commit}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout
        assert then == (ROOT / rel).read_bytes(), rel
    committed = subprocess.run(["git", "show", "-s", "--format=%cd", "--date=format-local:%Y-%m-%dT%H:%M:%S", commit], cwd=ROOT,
                               capture_output=True, text=True, check=True, env={**os.environ, "TZ": "America/Los_Angeles"}).stdout.strip()
    assert len(freeze["rejudge_jobs"]) == 3 and all(committed <= j["submit"] for j in freeze["rejudge_jobs"]), committed


def test_the_committed_audit_file_recomputes_from_the_judge_file_and_its_sidecar():
    """`make bench-jury-v3-trunc-audit-check` on the committed files: every declared call was answered, and the
    identification's per-call counts, the re-judge's configuration and counts, and the readings follow from the
    committed judge file, the declared calls and the per-call sidecar."""
    path = ROOT / audit.AUDIT_FILE
    blob = json.loads(path.read_text())
    assert audit.check(path, ROOT) == []
    assert blob["rejudge"]["missing"] == [] and blob["rejudge"]["answered"] == blob["declaration"]["cut"] + blob["declaration"]["control"]
    assert blob["identification"]["problems"] == [] and blob["identification"]["prompts_over_the_context"] == 0
    assert blob["rejudge"]["server_flags"]["differ_only_in_context"] and not blob["working_tree_dirty"]
    assert all(s["recomputed_equals_published"] for s in blob["readings"]["answer_sets"].values())


@pytest.mark.parametrize("pointer, value", [
    ("identification/pairs_with_a_cut_call", 50), ("identification/pairs_cut_in_both_orders", 13), ("identification/cut_reply_empty", 60),
    ("identification/cut_reply_partial", []), ("identification/prompt_tokens_min", 80), ("identification/prompt_tokens_max", 9000),
    ("identification/prompts_over_the_context", 5), ("identification/cut_generated_tokens", [7000, 7962]), ("identification/uncut_generated_max", 8000),
    ("identification/cut_by_set", {}), ("identification/empty_replies", 61), ("identification/calls", 1083), ("identification/cut_calls", 64),
    ("identification/tokenizer_offset", 17), ("identification/n_ctx", 4096), ("identification/job", "1"),
    ("tokenizer/template_offset", 15), ("tokenizer/tokens_max", 700),
    ("rejudge/server_context", 65536), ("rejudge/model", "gemma4:31b"), ("rejudge/digest", "0" * 64), ("rejudge/answered", 101),
    ("rejudge/missing", ["x"]), ("rejudge/server_flags/differ_only_in_context", False),
    ("declaration/cut", 64), ("readings/pairs_still_holding_a_cut_call", 31),
])
def test_check_catches_an_edit_of_each_field_it_recomputes(tmp_path, pointer, value):
    """Each field of the committed audit file that the README note or the reference cites, edited in a copy, is a problem
    for `check` (the committed judge file, declared calls and sidecar stay where they are)."""
    blob = json.loads((ROOT / audit.AUDIT_FILE).read_text())
    *parents, last = pointer.split("/")
    node = blob
    for key in parents:
        node = node[key]
    assert node[last] != value
    node[last] = value
    edited = tmp_path / "audit.json"
    edited.write_text(json.dumps(blob))
    assert audit.check(edited, ROOT) != []
