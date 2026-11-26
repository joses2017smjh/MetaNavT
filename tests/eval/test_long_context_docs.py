"""M53's generated text (the README block, its evidence rows, PLAN.md's row) uses the bar's decision-table phrases
only inside the stored reading sentences, never says "lost in the middle", and never names a position as better or
worse (the position rows are uncorrected exploratory comparisons). Holds while the results file is missing too."""

from __future__ import annotations

import json
import re
from pathlib import Path

from app.eval import evidence
from app.eval import long_context as lc
from app.eval.report import FILES

ROOT = Path(__file__).resolve().parents[2]
POSITION_JUDGEMENT = re.compile(r"\b(start|middle|mid|end)\b[^.;]*\b(better|worse|best|worst|hurts?|helps?)\b", re.I)


def m53_texts(root: Path = ROOT) -> list[str]:
    readme = (root / "README.md").read_text()
    block = readme[readme.index("<!-- bench-long-context:start"):readme.index("<!-- bench-long-context:end")]
    rows = [json.dumps(r) for r in evidence._long_context_claims(root)]
    plan = [line for line in (root / "PLAN.md").read_text().splitlines() if "long context" in line.lower() or "long_context" in line]
    return [block, *rows, *plan]


def stored_readings(root: Path = ROOT) -> list[str]:
    path = root / lc.RESULTS_FILE
    if not path.exists():
        return []
    blob = json.loads(path.read_text())
    return [s for v in blob["verdicts"] for s in (v.get("reading_sentences") or [])]


def test_banned_phrases_appear_only_inside_stored_readings():
    assert "bench-long-context" in FILES["README.md"]
    allowed = sorted(stored_readings(), key=len, reverse=True)
    for text in m53_texts():
        rest = text
        for s in allowed:
            rest = rest.replace(s, " ")
        low = rest.lower()
        for phrase in lc.BANNED_PHRASES:
            assert phrase not in low, (phrase, text[:200])
        for phrase in lc.BANNED_EVERYWHERE:
            assert phrase not in text.lower(), phrase
        assert not POSITION_JUDGEMENT.search(rest), POSITION_JUDGEMENT.search(rest).group(0)


def test_the_banned_list_is_the_bars():
    assert set(lc.BANNED_PHRASES) == {"can replace", "context rot detected", "no decay beyond", "answers fewer", "answers more",
                                      "padding raised", "a win", "a loss"}
    assert lc.BANNED_EVERYWHERE == ("lost in the middle",)
