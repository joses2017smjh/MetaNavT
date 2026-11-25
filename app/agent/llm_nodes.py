"""LLM nodes for the retrieval loop (M47): a grader and a query rewriter driven by an open LLM.

RetrievalAgent (app/agent/retrieval_loop.py) grades its hits with a token-overlap rule and rewrites its query by
appending path tokens. M47 measures the loop with an LLM at those two nodes. The prompts are frozen by digest: their
texts are in bench/prereg/agent_loops.md (the pre-registration, committed before any M47 run) and here, and
tests/eval/test_agent_loops.py checks both against the literal digests.

A template is filled in ONE pass by a regex over its four placeholder names, so text inserted for one placeholder is
never re-scanned (a chunk that contains "{question}" stays as it is) and the JSON braces of the grader's last line
stay literal (no str.format).

    grader = LlmGrader(complete)                 # complete(prompt) -> reply text
    relevant, enough, record = grader(question, hits)
    rewriter = LlmRewriter(complete)
    query, record = rewriter(question, queries, hits, iteration)   # query None: the loop stops (rewrite_empty)

Parse rules (bench/prereg/agent_loops.md):
- grader: the first JSON object in the reply (the first "{" from which a JSON decoder reads a dict). `enough` must be
  a JSON boolean and `relevant` a JSON list. Entries of `relevant` that are not JSON integers (a boolean is not one),
  or not in 1..number of sources shown, are dropped and counted (`out_of_range`); duplicates are dropped; the list
  may end empty. An unreadable reply (no JSON object, a missing key, a wrong type) reads as every shown source
  relevant and `enough` true, so the loop stops and answers; it is counted (`unparsed`), never silent.
- rewriter: the first non-empty line, with leading list, heading and quote markers, backticks, bold markers and
  surrounding quotes removed, cut to 200 characters. An empty result stops the loop (`rewrite_empty`).
- a node call that stopped at its `num_predict` cap is parsed as it is; the caller counts it (`node_capped`).
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Callable, Sequence

from app.agent.generate import sources_block
from app.retrieval.types import RetrievalHit

# ---- the frozen templates (v1). Written from the brief's code blocks by script, never retyped. ----------------
GRADER_V1 = (
    "You decide whether a search of a research project's files found what a question needs.\n"
    "\n"
    "{sources}\n"
    "\n"
    "Question: {question}\n"
    "Which sources contain information the answer needs, and do these sources together contain everything needed to answer the question completely?\n"
    "Reply JSON {\"relevant\": [source numbers], \"enough\": true | false}."
)
REWRITE_V1 = (
    "You search a research project's files (run configs, logs, job scripts, result tables, source files, paper drafts) to answer a question.\n"
    "Question: {question}\n"
    "Searches so far:\n"
    "{queries}\n"
    "Files the last search returned:\n"
    "{paths}\n"
    "They do not contain everything the answer needs. Write one new search query of a few words that would find what is still missing.\n"
    "Reply with the query only."
)
GRADER_V1_SHA256 = "1c63c7be88850975f16864ce239755f71da212cbb8e64581083c13ca181cc118"
REWRITE_V1_SHA256 = "d602f828f03484dd9917089790fcc4491e8b2773f47dee171b831afb14a1cfa2"
# Template id -> text. A v2 (format-only, decided by the pilot under the prereg's rule) is added here at F2, never
# in place of v1.
TEMPLATES = {"grader.v1": GRADER_V1, "rewrite.v1": REWRITE_V1}
PLACEHOLDERS = ("sources", "question", "queries", "paths")
_PLACEHOLDER_RE = re.compile(r"\{(" + "|".join(PLACEHOLDERS) + r")\}")
GRADER_SOURCES = 8  # the grader sees the last search's top 8, in the answer prompt's own format
REWRITE_MAX_CHARS = 200


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fill(template: str, **values: str) -> str:
    """Fill the four placeholders in one pass. A placeholder the caller does not give is an error."""
    missing = sorted({m.group(1) for m in _PLACEHOLDER_RE.finditer(template)} - set(values))
    if missing:
        raise KeyError(f"no value for placeholder(s) {missing}")
    return _PLACEHOLDER_RE.sub(lambda m: values[m.group(1)], template)


def distinct_paths(hits: Sequence[RetrievalHit]) -> list[str]:
    out: list[str] = []
    for h in hits:
        if h.chunk.path not in out:
            out.append(h.chunk.path)
    return out


def grader_prompt(question: str, hits: Sequence[RetrievalHit], template: str = GRADER_V1) -> str:
    return fill(template, sources=sources_block(list(hits)[:GRADER_SOURCES]), question=question)


def rewrite_prompt(question: str, queries: Sequence[str], hits: Sequence[RetrievalHit], template: str = REWRITE_V1) -> str:
    return fill(template, question=question, queries="\n".join(queries),
                paths="\n".join(distinct_paths(list(hits)[:GRADER_SOURCES])))


def first_json_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\{", text or ""):
        try:
            obj, _ = decoder.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


def parse_grader(reply: str, n_shown: int) -> dict:
    """The grader's reply under the parse rules: relevant source numbers (1-based), enough, and the counts."""
    obj = first_json_object(reply)
    ok = isinstance(obj, dict) and isinstance(obj.get("enough"), bool) and isinstance(obj.get("relevant"), list)
    if not ok:
        return {"relevant": list(range(1, n_shown + 1)), "enough": True, "unparsed": True, "out_of_range": 0, "duplicates": 0}
    relevant: list[int] = []
    out_of_range = duplicates = 0
    for item in obj["relevant"]:
        if isinstance(item, bool) or not isinstance(item, int) or not 1 <= item <= n_shown:
            out_of_range += 1
        elif item in relevant:
            duplicates += 1
        else:
            relevant.append(item)
    return {"relevant": relevant, "enough": obj["enough"], "unparsed": False, "out_of_range": out_of_range, "duplicates": duplicates}


_LEAD_MARKERS = re.compile(r"^(?:\s*(?:[#>*+\-]+|\d+[.)])\s*)+")
_QUOTES = "\"'“”‘’"


def parse_rewrite(reply: str) -> str | None:
    """The rewriter's query under the parse rules, or None for an empty reply."""
    for line in (reply or "").splitlines():
        if line.strip():
            text = _LEAD_MARKERS.sub("", line.strip())
            text = text.replace("`", "").replace("**", "").replace("__", "").strip()
            while len(text) >= 1 and (text[0] in _QUOTES or text[-1] in _QUOTES):
                text = text.strip(_QUOTES).strip()
            text = text[:REWRITE_MAX_CHARS].strip()
            return text or None
    return None


class LlmGrader:
    """grader(question, hits) -> (relevant_hits, enough, record), over the hits' top GRADER_SOURCES."""

    def __init__(self, complete: Callable[[str], str], template_id: str = "grader.v1"):
        self.complete = complete
        self.template_id = template_id
        self.template = TEMPLATES[template_id]

    def __call__(self, question: str, hits: Sequence[RetrievalHit]) -> tuple[list[RetrievalHit], bool, dict]:
        shown = list(hits)[:GRADER_SOURCES]
        prompt = grader_prompt(question, shown, self.template)
        reply = self.complete(prompt)
        parsed = parse_grader(reply, len(shown))
        relevant = [shown[i - 1] for i in parsed["relevant"]]
        record = {"node": "grader", "template": self.template_id, "prompt_sha256": sha256_text(prompt),
                  "shown": [h.chunk.chunk_id for h in shown], **parsed}
        return relevant, bool(parsed["enough"]), record


class LlmRewriter:
    """rewriter(question, queries, hits, iteration) -> (query | None, record)."""

    def __init__(self, complete: Callable[[str], str], template_id: str = "rewrite.v1"):
        self.complete = complete
        self.template_id = template_id
        self.template = TEMPLATES[template_id]

    def __call__(self, question: str, queries: Sequence[str], hits: Sequence[RetrievalHit], iteration: int) -> tuple[str | None, dict]:
        prompt = rewrite_prompt(question, queries, hits, self.template)
        reply = self.complete(prompt)
        query = parse_rewrite(reply)
        return query, {"node": "rewriter", "template": self.template_id, "prompt_sha256": sha256_text(prompt),
                       "iteration": iteration, "query": query, "empty": query is None}


# ---- who wrote each Deep Research query (app/agent/deep_research.py expand_queries, as built) ------------------
AUTHORS = ("question", "llm", "llm-preamble", "rule-id", "rule-current", "question-pad")
_ID_RE = re.compile(r"\b(?:run[_\s-]?\d+|dinov2|fusion|rmse|learning[_\s]?rate)\b", re.I)


def query_authors(question: str, queries: Sequence[str], llm_reply: str | None, n: int = 3) -> list[str]:
    """The author of each query expand_queries returned, by replaying its rules in their order: the question first,
    then the LLM's lines (a line ending in ":" is `llm-preamble`), then the identifier rule, then the "current" rule,
    then padding with the question."""
    q = (question or "").strip()
    llm_lines: list[str] = []
    if llm_reply is not None and q:
        seen = {q.lower()}
        for line in llm_reply.splitlines():
            line = re.sub(r"^[\d.)\-\s]+", "", line).strip()
            if line and line.lower() not in seen:
                seen.add(line.lower())
                llm_lines.append(line)
            if 1 + len(llm_lines) >= n:
                break
    llm_keys = {x.lower(): x for x in llm_lines}
    ids = _ID_RE.findall(q)
    id_key = " ".join(ids).lower() if ids else None
    current_key = ("current " + q).lower()
    out: list[str] = []
    for i, query in enumerate(queries):
        key = query.lower()
        if i == 0 and key == q.lower():
            out.append("question")
        elif key in llm_keys:
            out.append("llm-preamble" if llm_keys[key].rstrip().endswith(":") else "llm")
        elif id_key is not None and key == id_key:
            out.append("rule-id")
        elif key == current_key:
            out.append("rule-current")
        elif key == q.lower():
            out.append("question-pad")
        else:
            raise ValueError(f"cannot attribute query {query!r} of {question!r}")
    return out
