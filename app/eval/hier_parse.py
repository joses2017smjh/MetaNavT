"""M54, part (b): summary cleaning (hier_spec.py says what may change when).

A summary reply is stripped, and one leading line that ends in ":" and holds no digit is dropped (a preamble such as
"Here is a summary:"). Nothing else is changed. An empty result omits the node (the summary fallback rule). Reader replies
are scored as returned (hier_bar.py).
"""

from __future__ import annotations

PARSE_RULES = {
    "summary": "strip; drop one leading line that ends in ':' and holds no digit; nothing else; empty after cleaning: the node is omitted",
    "answer": "scored as returned (citations removed by app.rl.reward.answer_value inside the scorers)",
}


def clean_summary(reply: str | None) -> str:
    """The body of a summary node from the model's reply ('' when nothing is left)."""
    text = (reply or "").strip()
    if not text:
        return ""
    first, sep, rest = text.partition("\n")
    head = first.strip()
    if head.endswith(":") and not any(c.isdigit() for c in head):
        text = rest.strip() if sep else ""
    return text
