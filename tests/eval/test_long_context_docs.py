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
    rows = [json.dumps(r, ensure_ascii=False) for r in evidence._long_context_claims(root)]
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


def test_the_chart_is_drawn_only_from_the_results_file(tmp_path):
    from app.eval import figures

    (tmp_path / "bench" / "results").mkdir(parents=True)
    assert figures.write_long_context_figure(tmp_path, tmp_path / "out") == []
    cell = lambda m, t: {"success": {"mean": m, "lo": m - 0.05, "hi": min(m + 0.05, 1.0)}, "cost": {"prompt_tokens_median": t}}  # noqa: E731
    cells = {"rag@qwen3.5:27b": cell(0.8, 900), "full@qwen3.5:27b": cell(0.85, 6500)}
    for i, L in enumerate(("8k", "32k", "64k", "128k")):
        for p in ("start", "mid", "end"):
            cells[f"pad-{L}-{p}@qwen3.5:27b"] = cell(0.8, 8000 * 4 ** i)
        cells[f"rag-{L}@qwen3.5:27b"] = cell(0.8, 950)
    (tmp_path / "bench" / "results" / "long_context.json").write_text(json.dumps({"cells": cells}))
    [out] = figures.write_long_context_figure(tmp_path, tmp_path / "out")
    svg = out.read_text()
    assert "block at the start" in svg and "block at the end" in svg and "qwen3.5:27b, reasoning off" in svg
    assert "lost in the middle" not in svg.lower()


def test_the_charts_labels_do_not_overlap_on_the_real_file(tmp_path):
    """Every text label of the committed results' chart sits at least a font height from any other in its column (the
    line-end labels once overlapped where the lines end close together); the legend names every position."""
    from app.eval import figures

    if not (ROOT / lc.RESULTS_FILE).exists():
        return
    [out] = figures.write_long_context_figure(ROOT, tmp_path)
    svg = out.read_text()
    labels = [(float(x), float(y), t) for x, y, t in re.findall(r'<text x="([0-9.]+)" y="([0-9.]+)"[^>]*font-size="11">([^<]+)</text>', svg)]
    assert {t for _, _, t in labels} >= {"block at the start", "block at the mid", "block at the end"}
    for i, (x1, y1, t1) in enumerate(labels):
        for x2, y2, t2 in labels[i + 1:]:
            assert abs(x1 - x2) > 60 or abs(y1 - y2) >= 11, (t1, t2, x1, y1, x2, y2)


def test_make_figures_runs_as_a_script(tmp_path):
    """`make figures` runs app/eval/figures.py as __main__, so every function main() reaches must be defined above the
    main guard (M53's section once sat below it: NameError). Run in a subprocess against an empty root, so no tracked
    figure is rewritten."""
    import subprocess
    import sys

    fake = tmp_path / "app" / "eval" / "figures.py"
    fake.parent.mkdir(parents=True)
    fake.write_text((ROOT / "app" / "eval" / "figures.py").read_text())
    code = f"import runpy, sys; sys.path.insert(0, {str(ROOT)!r}); runpy.run_path({str(fake)!r}, run_name='__main__')"
    out = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-3000:]
    assert "wrote" in out.stdout
