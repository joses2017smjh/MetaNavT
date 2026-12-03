"""M52, part (b): how a cached reply is read.

Listwise. The primary reading is the strict reader, rankgpt.read_permutation(normalise(reply), 20): only a full chain of
ids reorders; anything else keeps the fused order, its status counted. `normalise` is one function shared by every
model: at D0 it strips surrounding whitespace, and it holds a closed list of format faults (FORMAT_FAULTS), each with
one step, all off; NORMALISE_STEPS lists the steps the probe switched on (probe rule v: a fault seen in at least one dev
listwise reply of any model). Nothing outside FORMAT_FAULTS can be added, and the strict reader never changes. The
secondary, repaired reading is RankGPT's own completion of a chain of bracketed ids (out-of-range ids dropped, a repeated
id keeps its first place, missing ids appended in fused order); a reply that is not a chain keeps the fused order.

Pointwise. The scored position is the first generated token whose strip() is non-empty and which is not a think tag,
within the first SCORED_WITHIN positions. In "logprob" mode the score is p(yes) / (p(yes) + p(no)) summed over that
position's top entries whose strip().lower() is "yes" or "no"; in "binary" mode it is the reply's first word (yes 1,
no 0). Fallbacks are per unit: no usable logprob takes the binary reply ("binary fallback"); a failed or overflowed call,
or a reply with no yes or no, takes 0.5. Units are sorted by score, descending, ties in fused order.

This module reads normalised positions [{"token", "logprob", "top": [{"token", "logprob"}]}]; the adapter from the
server's response shape is plumbing (llm_rerank_gen.positions_from_response), so the wire format cannot change a rule.
"""

from __future__ import annotations

import math
import re
import string
from typing import Any, Sequence

from app.eval import llm_rerank_spec as spec
from app.retrieval.rankgpt import _CHAIN, _ID, ParsedPermutation, read_permutation

# ---------------------------------------------------------------- listwise

FORMAT_FAULTS = ("code_fence", "trailing_period", "ranking_label", "surrounding_quotes")  # closed list, applied in this order
FORMAT_FAULT_STEPS = {
    "code_fence": "a code fence around the reply: the fence lines are removed",
    "trailing_period": "a trailing period: one is removed",
    "ranking_label": "a leading 'Ranking:' label, case-insensitive: removed",
    "surrounding_quotes": "surrounding quotes, \", ' or a backtick: one pair is removed",
}
NORMALISE_STEPS: tuple[str, ...] = ()  # the steps switched on (probe rule v); the one assignment of this part that may change before D1

_LABEL = re.compile(r"^ranking\s*:\s*", re.I)
_QUOTES = "\"'`"


_FENCE = re.compile(r"^```[\w+-]*$")


def _code_fence(text: str) -> str:
    lines = text.split("\n")
    if len(lines) > 1 and _FENCE.match(lines[0].strip()):
        lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
    return "\n".join(lines)


def _trailing_period(text: str) -> str:
    return text[:-1] if text.endswith(".") else text


def _ranking_label(text: str) -> str:
    return _LABEL.sub("", text, count=1)


def _surrounding_quotes(text: str) -> str:
    if len(text) >= 2 and text[0] == text[-1] and text[0] in _QUOTES:
        return text[1:-1]
    return text


_STEPS = {"code_fence": _code_fence, "trailing_period": _trailing_period, "ranking_label": _ranking_label,
          "surrounding_quotes": _surrounding_quotes}


def normalise(reply: str | None, steps: Sequence[str] | None = None) -> str:
    """The reply stripped of surrounding whitespace, then each switched-on step of FORMAT_FAULTS in order (each
    followed by a strip)."""
    on = NORMALISE_STEPS if steps is None else tuple(steps)
    unknown = [s for s in on if s not in FORMAT_FAULTS]
    if unknown:
        raise ValueError(f"not in FORMAT_FAULTS: {unknown}")
    text = (reply or "").strip()
    for fault in FORMAT_FAULTS:
        if fault in on:
            text = _STEPS[fault](text).strip()
    return text


def faults_in(reply: str | None) -> list[str]:
    """The faults of FORMAT_FAULTS present in one reply (probe rule v): with every step applied in order, those whose
    step changes the text."""
    text = (reply or "").strip()
    found = []
    for fault in FORMAT_FAULTS:
        after = _STEPS[fault](text).strip()
        if after != text:
            found.append(fault)
        text = after
    return found


def strict(reply: str | None, n: int = spec.DEPTH) -> ParsedPermutation:
    """The primary reading: the strict reader over the normalised reply."""
    return read_permutation(normalise(reply), n)


def repaired(reply: str | None, n: int = spec.DEPTH) -> ParsedPermutation:
    """The secondary reading: RankGPT's completion of a chain of bracketed ids. Status "permutation" when the strict
    reader already accepts it, "repaired" when a chain was completed, else the strict reader's no_completion or
    not_a_chain (the fused order)."""
    first = strict(reply, n)
    if first.status == "permutation":
        return first
    text = normalise(reply)
    fused = list(range(n))
    if not text:
        return ParsedPermutation(fused, "no_completion")
    if not _CHAIN.fullmatch(text):
        return ParsedPermutation(fused, "not_a_chain")
    order: list[int] = []
    for i in (int(x) - 1 for x in _ID.findall(text)):
        if 0 <= i < n and i not in order:
            order.append(i)
    order += [i for i in fused if i not in order]
    return ParsedPermutation(order, "repaired")


STATUS_WORDS = {"no_completion": "empty reply", "not_a_chain": "not a chain", "out_of_range": "out of range", "repeated_id": "repeated id",
                "partial": "partial chain", "failed": "call failed", "overflowed": "prompt overflowed", "unusable": "every unit unusable"}


def listwise_reading(entry: dict[str, Any], reading: str, model: str, method: str = "listwise", n: int = spec.DEPTH) -> tuple[list[int], str]:
    """(order of P0's 20, status) of one cached listwise call under the strict or the repaired reading. A failed or
    prompt-overflowed call keeps the fused order; an empty or truncated reply is read as it is."""
    fused = list(range(n))
    if entry.get("error"):
        return fused, "failed"
    if entry.get("overflowed") or entry.get("server_truncated") or spec.overflowed(entry.get("prompt_eval_count"), model, method):
        return fused, "overflowed"
    parsed = strict(entry.get("reply"), n) if reading == "strict" else repaired(entry.get("reply"), n)
    return parsed.order, parsed.status


# ---------------------------------------------------------------- pointwise

SCORED_WITHIN = 4  # the scored position is looked for within the first 4 generated positions
THINK_TAGS = ("<think>", "</think>")
YES_NO = ("yes", "no")


def scored_position(positions: Sequence[dict[str, Any]] | None) -> int | None:
    """The index of the first generated token whose strip() is non-empty and which is not a think tag, within the first
    SCORED_WITHIN positions; None if there is none."""
    for i, pos in enumerate((positions or [])[:SCORED_WITHIN]):
        tok = str(pos.get("token") or "")
        if tok.strip() and tok.strip() not in THINK_TAGS:
            return i
    return None


def logprob_record(positions: Sequence[dict[str, Any]] | None) -> dict[str, Any] | None:
    """What the score uses, stored per call: the tokens before the scored position, its index, token and logprob, only
    its top entries whose strip().lower() is yes or no, and the count of entries returned. None when the server
    returned no logprobs."""
    if positions is None:
        return None
    i = scored_position(positions)
    if i is None:
        return {"pre": [str(p.get("token") or "") for p in positions[:SCORED_WITHIN]], "index": None}
    pos = positions[i]
    top = pos.get("top") or []
    return {"pre": [str(p.get("token") or "") for p in positions[:i]], "index": i, "token": pos.get("token"), "logprob": pos.get("logprob"),
            "yes_no": [{"token": t.get("token"), "logprob": t.get("logprob")} for t in top if str(t.get("token") or "").strip().lower() in YES_NO],
            "n_top": len(top)}


def has_yes_no(record: dict[str, Any] | None) -> bool:
    """Probe rule (iv): the scored position's top entries hold a yes or a no token."""
    return bool(record and record.get("index") is not None and record.get("yes_no"))


def logprob_score(record: dict[str, Any] | None) -> float | None:
    """p(yes) / (p(yes) + p(no)) over the scored position's top entries; None when unusable (no position, or both 0)."""
    if not has_yes_no(record):
        return None
    p = {"yes": 0.0, "no": 0.0}
    for t in record["yes_no"]:
        lp = t.get("logprob")
        if lp is None or not math.isfinite(float(lp)):
            continue
        p[str(t["token"]).strip().lower()] += math.exp(float(lp))
    total = p["yes"] + p["no"]
    return p["yes"] / total if total > 0 else None


def binary_reply(reply: str | None) -> int | None:
    """The reply's first word, lowercased and stripped of punctuation: yes 1, no 0, anything else None."""
    words = (reply or "").strip().split()
    if not words:
        return None
    word = words[0].lower().strip(string.punctuation)
    return {"yes": 1, "no": 0}.get(word)


UNUSABLE_SCORE = 0.5


def pointwise_score(entry: dict[str, Any], model: str, mode: str | None = None, method: str = "pointwise") -> tuple[float, str]:
    """(score, status) of one cached pointwise call. status: logprob | binary | binary_fallback | failed | overflowed |
    unparseable; the last three take UNUSABLE_SCORE."""
    mode = spec.POINTWISE_MODE if mode is None else mode
    if entry.get("error"):
        return UNUSABLE_SCORE, "failed"
    if entry.get("overflowed") or entry.get("server_truncated") or spec.overflowed(entry.get("prompt_eval_count"), model, method):
        return UNUSABLE_SCORE, "overflowed"
    if mode == "logprob":
        s = logprob_score(entry.get("logprob_record"))
        if s is not None:
            return s, "logprob"
    b = binary_reply(entry.get("reply"))
    if b is None:
        return UNUSABLE_SCORE, "unparseable"
    return float(b), ("binary" if mode == "binary" else "binary_fallback")


def pointwise_order(scores: Sequence[float]) -> list[int]:
    """Units sorted by score, descending, ties in fused order."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


POINTWISE_UNUSABLE = ("failed", "overflowed", "unparseable")
