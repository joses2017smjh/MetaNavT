"""Record the public demo from the live site: GIFs for the README, MP4s with JPG posters for the portfolio.

Every frame is a screenshot of the live page in headless Chrome (Playwright): nothing is drawn, injected or edited, so
the files show what the site showed on the day of the run. Each take starts from a fresh page load:

  search     types "What learning rate did run 47 use?", clicks Search and scrolls to the ranked excerpts, then
             does the same with the page's example "What encoder did run 40 use?". Writes demo-search.gif (960 px
             wide, the whole 1280x800 viewport), search-live-DATE.mp4 (the top 1280x720 of the same frames) and
             search-live-DATE.jpg (the first results frame).
  pipeline   steps through the Pipeline section's stages (Route, Lexical, Dense, Fuse, Rerank, Cited answer), each
             with the settings the server's /health reported. Writes demo-pipeline.gif (960x540),
             pipeline-live-DATE.mp4 (1280x720, one fixed 16:9 clip of the page) and pipeline-live-DATE.jpg (Dense).
  staleness  the engineering reference's question "what's the current learning rate for the DINOv2 run 47".
             Writes demo-staleness-question.gif.

DATE is the day of the run. Ask is never clicked: without an Anthropic API key the public demo answers it with a reason,
not an answer. meta.json records what each take showed (the /health answer, the result heading, the retrieval line,
every hit's file, the stage facts) and, per file, its size, duration and frame count, plus codec, pixel format and
faststart for an MP4.

Each held frame is checked before it is kept, and a failed check stops the run: in the search takes no text may sit
under or beside the fixed navigation bar, and in the pipeline take no line of text may be cut by the clip's edges.

Needs playwright, pillow and imageio-ffmpeg, which are not repository dependencies. Install them in a separate venv:

    python -m venv ~/venvs/media && ~/venvs/media/bin/pip install playwright pillow imageio-ffmpeg
    ~/venvs/media/bin/python -m playwright install chromium        # or pass --chrome /path/to/google-chrome

    ~/venvs/media/bin/python scripts/record_demo_media.py OUT_DIR [--url URL] [--chrome PATH]
        [--takes search,pipeline,staleness] [--sheets DIR]

--sheets writes one contact sheet per file, from frames read back out of the encoded file, for review.
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import time
from pathlib import Path

URL = "https://d26sc4g7hhx8h3.cloudfront.net/"
VIEWPORT = {"width": 1280, "height": 800}
SCALE = 2  # device pixels per CSS pixel: screenshots are taken at twice the size and downscaled with LANCZOS
GIF_WIDTH = 960
GIF_COLORS = 128
MP4_SIZE = (1280, 720)
FPS = 25
CRF = "20"
GAP = 88  # CSS px between the viewport top and a held frame's focal element (the fixed nav ends near 66)
PIPELINE_CLIP = {"x": 0, "y": 72, "width": 1280, "height": 720}  # below the nav, 16:9
SEARCH_QUESTION = "What learning rate did run 47 use?"
FOLLOWUP_QUESTION = "What encoder did run 40 use?"  # one of the page's own example buttons
STALENESS_QUESTION = "what's the current learning rate for the DINOv2 run 47"
TAKES = ("search", "pipeline", "staleness")
FAILED = Path(".")  # where a held frame that fails its check is saved (main sets it to the output directory)

# Visible text (outside the fixed header) whose line boxes overlap the band [top, bottom) of the viewport.
TEXT_IN_BAND = """([top, bottom]) => {
  const out = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    if (!n.textContent.trim() || n.parentElement.closest('header')) continue;
    const range = document.createRange(); range.selectNodeContents(n);
    for (const r of range.getClientRects())
      if (r.width > 1 && r.height > 1 && r.bottom > top && r.top < bottom)
        out.push([n.textContent.trim().slice(0, 50), Math.round(r.top), Math.round(r.bottom)]);
  }
  return out;
}"""
# Visible text (outside the fixed header) whose line boxes are cut by the horizontal line y.
TEXT_ACROSS = """(y) => {
  const out = [], walk = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  for (let n = walk.nextNode(); n; n = walk.nextNode()) {
    if (!n.textContent.trim() || n.parentElement.closest('header')) continue;
    const range = document.createRange(); range.selectNodeContents(n);
    for (const r of range.getClientRects())
      if (r.width > 1 && r.top < y - 1 && r.bottom > y + 1)
        out.push([n.textContent.trim().slice(0, 50), Math.round(r.top), Math.round(r.bottom)]);
  }
  return out;
}"""
TOP_OF = "s => document.querySelector(s).getBoundingClientRect().top"
SEARCH_FACTS = """() => {
  const h = document.querySelector('#search h2');
  return {heading: h.innerText, retrieval_line: h.nextElementSibling.innerText,
    hits: [...document.querySelectorAll('#search ol > li')].map(li => {
      const ps = li.querySelectorAll(':scope > p');
      return {head: ps[0].innerText, scores: ps[1] ? ps[1].innerText : null,
              excerpt: ps[2] ? ps[2].innerText.slice(0, 400) : null};
    })};
}"""


class Take:
    """One recording: every screenshot is downscaled for the GIF and for the MP4 and held for `ms` milliseconds."""

    def __init__(self, page, clip=None, guard=None):
        self.page, self.clip, self.guard = page, clip, guard
        self.frames = []  # (GIF image, MP4 image, ms, label); a label marks a held frame, which is checked
        self.facts = {}

    def snap(self, ms, label=None):
        from PIL import Image

        if label and self.guard:
            problems = self.guard(self.page)
            if problems:
                self.page.screenshot(path=str(FAILED / f"failed-{label.replace(' ', '_')}.png"))
                raise SystemExit(f"held frame {label!r} failed its check: {problems}")
        raw = Image.open(io.BytesIO(self.page.screenshot(clip=self.clip, caret="initial"))).convert("RGB")
        w, h = raw.size
        gif = raw.resize((GIF_WIDTH, round(h * GIF_WIDTH / w)), Image.LANCZOS)
        mp4 = raw.crop((0, 0, w, round(w * MP4_SIZE[1] / MP4_SIZE[0]))).resize(MP4_SIZE, Image.LANCZOS)
        self.frames.append((gif, mp4, ms, label))

    def glide(self, target, steps=5, ms=40):
        """Scroll to `target` in `steps` eased steps, keeping a frame at each one but the last (the caller's)."""
        start = self.page.evaluate("scrollY")
        for i in range(1, steps):
            t = i / steps
            ease = 4 * t ** 3 if t < 0.5 else 1 - (-2 * t + 2) ** 3 / 2
            scroll_to(self.page, start + (target - start) * ease)
            self.snap(ms)
        scroll_to(self.page, target)


def scroll_to(page, y):
    """Scroll at once (the page's CSS asks for smooth scrolling) and return the position after two frames."""
    page.evaluate("y => window.scrollTo({top: y, behavior: 'instant'})", y)
    page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
    return page.evaluate("scrollY")


def wait_still(page, quiet=0.3, limit=5.0):
    """Wait until the scroll position has not changed for `quiet` seconds (the page focuses a result heading)."""
    last, since, end = page.evaluate("scrollY"), time.time(), time.time() + limit
    while time.time() < end:
        time.sleep(0.05)
        now = page.evaluate("scrollY")
        if now != last:
            last, since = now, time.time()
        elif time.time() - since >= quiet:
            return
    raise SystemExit("the page kept scrolling")


def nav_bottom(page):
    return page.evaluate("document.querySelector('header nav').getBoundingClientRect().bottom")


def clear_of_nav(page):
    """Text beside or under the fixed navigation bar (an empty list is a clean frame)."""
    return page.evaluate(TEXT_IN_BAND, [0, nav_bottom(page) + 4])


def clean_position(page, focal, gap=GAP):
    """The scroll position that puts `focal` `gap` px below the viewport top, moved down until no text is beside the
    nav (while the focal element stays below it). Fails when no such position exists near the first one."""
    start, nav = page.evaluate("scrollY"), nav_bottom(page)
    y = scroll_to(page, page.evaluate(TOP_OF, focal) + page.evaluate("scrollY") - gap)
    for _ in range(6):
        stray = clear_of_nav(page)
        if not stray:
            scroll_to(page, start)
            return y
        lowest = max(bottom for _, _, bottom in stray)
        if page.evaluate(TOP_OF, focal) - lowest - 1 < nav + 8:
            break
        y = scroll_to(page, y + lowest + 1)
    raise SystemExit(f"no clean scroll position for {focal}: {clear_of_nav(page)}")


def load(page, url):
    page.goto(url, wait_until="networkidle", timeout=90_000)
    page.wait_for_selector("#demo-question", timeout=60_000)
    page.wait_for_selector("#pipeline", timeout=60_000)  # rendered once the page has read /health
    page.evaluate("document.fonts.ready.then(() => true)")
    time.sleep(2.0)  # the entrance animation (.rise, 1.1 s) has finished


def search(page, take, question, hold, label):
    """Click Search, wait for the excerpts, record what the page lists, then scroll from the top of the page (where
    the question was typed) to the results heading and hold there for `hold` ms."""
    button = page.get_by_role("button", name="Search", exact=True)
    button.hover()
    time.sleep(0.35)
    take.snap(700, f"{label}: question")
    button.click()
    page.wait_for_function(
        "q => { const h = document.querySelector('#search h2'); return h && h.innerText.includes(q); }",
        arg=question, timeout=60_000)
    page.wait_for_load_state("networkidle")
    wait_still(page)  # the page focuses the result heading, which scrolls it into view
    facts = {"question": question, **page.evaluate(SEARCH_FACTS)}
    if " excerpts for " not in facts["heading"]:
        raise SystemExit(f"the search did not list excerpts: {facts['heading']!r}")
    take.facts.setdefault("searches", []).append(facts)
    scroll_to(page, 0)  # undo the focus jump off camera; the recording scrolls down from where the question was typed
    take.glide(clean_position(page, "#search h2"), steps=5)
    take.snap(hold, label)


def record_search(page, url, question, hero, hold, followup=None):
    """Type `question` and Search; with `followup`, scroll back up, pick that example question and Search again.

    The question is typed at the top of the page: there the box sits far below the page's scroll-padding-top (the
    height of the fixed nav), so focusing it does not scroll the page."""
    take = Take(page, guard=clear_of_nav)
    load(page, url)
    take.snap(1600 if hero else 700, "hero")
    box = page.locator("#demo-question")
    box.click()
    step = 3 if len(question) <= 40 else 4
    for i in range(0, len(question), step):
        box.press_sequentially(question[i:i + step], delay=10)
        take.snap(90)
    if page.evaluate("scrollY") != 0:
        raise SystemExit("typing scrolled the page")
    search(page, take, question, hold, "results")
    if followup:
        take.glide(0, steps=4)
        page.get_by_role("button", name=followup, exact=True).click()
        if page.evaluate("scrollY") != 0:
            raise SystemExit("picking the example scrolled the page")
        take.snap(700, "example picked")
        search(page, take, followup, hold, "results 2")
    return take


def record_pipeline(page, url):
    """Open each stage in turn inside one fixed 16:9 clip; the page scrolls down for Dense, the tallest, and back."""
    clip, edges = PIPELINE_CLIP, (PIPELINE_CLIP["y"], PIPELINE_CLIP["y"] + PIPELINE_CLIP["height"])

    def guard(page):
        cut = {edge: page.evaluate(TEXT_ACROSS, edge) for edge in edges}
        problems = {f"text cut at y={edge}": texts for edge, texts in cut.items() if texts}
        if nav_bottom(page) > clip["y"]:
            problems["nav inside the clip"] = nav_bottom(page)
        return problems

    take = Take(page, clip=clip, guard=guard)
    load(page, url)
    section = page.locator("#pipeline")

    def stage(name):
        before = page.evaluate("scrollY")
        section.get_by_role("button", name=name, exact=True).click()
        time.sleep(0.4)  # the stage list's colour transition (300 ms)
        if page.evaluate("scrollY") != before:
            raise SystemExit(f"clicking {name} scrolled the page")
        card = page.evaluate("document.querySelector('#pipeline .rounded-card').innerText")
        take.facts.setdefault("stages", {})[name] = card

    doc_top = "s => document.querySelector(s).getBoundingClientRect().top + scrollY"
    top_view = scroll_to(page, page.evaluate(doc_top, "#pipeline") - clip["y"] - 8)
    # The Dense view starts just under the section heading, so its paragraph and the whole Dense card are in the clip.
    heading_bottom = page.evaluate(
        "() => document.querySelector('#pipeline-title').getBoundingClientRect().bottom + scrollY")
    dense_view = heading_bottom + 8 - clip["y"]
    stage("Route")
    take.snap(1600, "Route")
    stage("Lexical")
    take.snap(1500, "Lexical")
    stage("Dense")
    page.mouse.move(1250, 400)  # off the stage list, so the list scrolling under the pointer hovers no other stage
    take.glide(dense_view)  # the open card runs past the clip until the page has scrolled
    grid_bottom = page.evaluate("document.querySelector('#pipeline > div.grid').getBoundingClientRect().bottom")
    if grid_bottom > edges[1] - 12:
        raise SystemExit(f"the Dense card does not fit the clip (bottom {grid_bottom}, clip ends {edges[1]})")
    take.snap(2600, "Dense")
    take.glide(top_view)
    for name, hold in (("Fuse", 1300), ("Rerank", 2200), ("Cited answer", 2200)):
        stage(name)
        take.snap(hold, name)
    take.facts["clip"] = clip
    return take


def write_gif(frames, path):
    from PIL import Image

    held = [gif for gif, _, _, label in frames if label] or [frames[0][0]]
    montage = Image.new("RGB", (held[0].width, sum(im.height for im in held)))
    y = 0
    for im in held:
        montage.paste(im, (0, y))
        y += im.height
    palette = montage.quantize(colors=GIF_COLORS, method=Image.Quantize.MEDIANCUT)
    images = [gif.quantize(palette=palette, dither=Image.Dither.NONE) for gif, _, _, _ in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=[ms for _, _, ms, _ in frames], loop=0,
                   optimize=True)


def write_mp4(frames, path):
    """H.264, yuv420p, faststart: each frame is repeated for the 40 ms ticks it is held."""
    import imageio_ffmpeg

    writer = imageio_ffmpeg.write_frames(
        str(path), MP4_SIZE, fps=FPS, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", quality=None,
        macro_block_size=16, output_params=["-crf", CRF, "-preset", "slow", "-movflags", "+faststart"])
    writer.send(None)
    elapsed = ticks = 0
    for _, image, ms, _ in frames:
        elapsed += ms
        data = image.tobytes()
        while ticks < round(elapsed * FPS / 1000):
            writer.send(data)
            ticks += 1
    writer.close()


def write_poster(frames, label, path):
    image = next(mp4 for _, mp4, _, name in frames if name == label)
    image.save(path, quality=88, optimize=True, progressive=True)


def describe(path):
    """Size, duration and frame count read back from the written file."""
    out = {"bytes": path.stat().st_size}
    if path.suffix == ".gif":
        from PIL import Image

        with Image.open(path) as im:
            durations = []
            for i in range(im.n_frames):
                im.seek(i)
                durations.append(im.info.get("duration", 0))
            out.update(frames=im.n_frames, size=list(im.size), seconds=round(sum(durations) / 1000, 2))
    elif path.suffix == ".mp4":
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(str(path))
        meta = next(reader)
        reader.close()
        data = path.read_bytes()
        n, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
        out.update(frames=n, seconds=round(seconds, 2), size=list(meta["size"]), codec=meta.get("codec"),
                   pix_fmt=meta.get("pix_fmt"), fps=meta.get("fps"), faststart=data.find(b"moov") < data.find(b"mdat"))
    elif path.suffix == ".jpg":
        from PIL import Image

        with Image.open(path) as im:
            out["size"] = list(im.size)
    return out


def contact_sheet(path, held_ms, sheet_path):
    """Frames read back out of `path` at the middle of each held frame (`held_ms`: (label, start, ms)), 2 columns."""
    from PIL import Image, ImageDraw

    times = [(label, start + ms / 2) for label, start, ms in held_ms]
    picks = []
    if path.suffix == ".gif":
        with Image.open(path) as im:
            start = 0
            for i in range(im.n_frames):
                im.seek(i)
                end = start + im.info.get("duration", 0)
                for label, t in times:
                    if start <= t < end:
                        picks.append((label, t, im.convert("RGB")))
                start = end
    else:
        import imageio_ffmpeg

        reader = imageio_ffmpeg.read_frames(str(path))
        meta = next(reader)
        wanted = {round(t * FPS / 1000): (label, t) for label, t in times}
        for i, data in enumerate(reader):
            if i in wanted:
                picks.append((*wanted[i], Image.frombytes("RGB", meta["size"], data)))
    tile_w = 640
    tiles = [(f"{label} @ {t / 1000:.2f} s", im.resize((tile_w, round(im.height * tile_w / im.width)), Image.LANCZOS))
             for label, t, im in picks]
    tile_h = max(im.height for _, im in tiles) + 20
    rows = (len(tiles) + 1) // 2
    sheet = Image.new("RGB", (2 * tile_w + 10, rows * tile_h), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for i, (caption, im) in enumerate(tiles):
        x, y = (i % 2) * (tile_w + 10), (i // 2) * tile_h
        draw.text((x + 2, y + 4), caption, fill=(200, 0, 0))
        sheet.paste(im, (x, y + 20))
    sheet.save(sheet_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--url", default=URL)
    parser.add_argument("--chrome", help="a Chrome or Chromium executable (default: Playwright's own Chromium)")
    parser.add_argument("--takes", default=",".join(TAKES))
    parser.add_argument("--sheets", type=Path, help="write a contact sheet per file here")
    args = parser.parse_args()
    takes = args.takes.split(",")
    if set(takes) - set(TAKES):
        parser.error(f"--takes: choose from {', '.join(TAKES)}")
    from playwright.sync_api import sync_playwright

    global FAILED
    date = dt.date.today().isoformat()
    args.out.mkdir(parents=True, exist_ok=True)
    FAILED = args.out
    manifest_path = args.out / "meta.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest.update(recorded=date, url=args.url, viewport=VIEWPORT, device_scale_factor=SCALE)
    manifest.setdefault("takes", {})
    manifest.setdefault("files", {})
    outputs = []  # (file, take)
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome, headless=True, args=["--no-sandbox"])
        for name in takes:
            page = browser.new_page(viewport=VIEWPORT, color_scheme="light", device_scale_factor=SCALE)
            if name == "search":
                take = record_search(page, args.url, SEARCH_QUESTION, hero=True, hold=3000,
                                     followup=FOLLOWUP_QUESTION)
                files = [("demo-search.gif", None), (f"search-live-{date}.mp4", None),
                         (f"search-live-{date}.jpg", "results")]
            elif name == "pipeline":
                take = record_pipeline(page, args.url)
                files = [("demo-pipeline.gif", None), (f"pipeline-live-{date}.mp4", None),
                         (f"pipeline-live-{date}.jpg", "Dense")]
            else:
                take = record_search(page, args.url, STALENESS_QUESTION, hero=False, hold=3200)
                files = [("demo-staleness-question.gif", None)]
            manifest["health"] = page.evaluate("fetch('/health').then(r => r.json())")
            page.close()
            for file, poster in files:
                path = args.out / file
                if path.suffix == ".gif":
                    write_gif(take.frames, path)
                elif path.suffix == ".mp4":
                    write_mp4(take.frames, path)
                else:
                    write_poster(take.frames, poster, path)
                outputs.append((path, take))
                manifest["files"][file] = {"take": name, **describe(path)}
            start, held = 0, []
            for _, _, ms, label in take.frames:
                if label:
                    held.append((label, start, ms))
                start += ms
            manifest["takes"][name] = {
                **take.facts, "frames": len(take.frames), "ms": start,
                "held_frames": [{"label": label, "start_ms": s, "ms": ms} for label, s, ms in held]}
        browser.close()
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    if args.sheets:
        args.sheets.mkdir(parents=True, exist_ok=True)
        for path, _ in outputs:
            if path.suffix in (".gif", ".mp4"):
                take = manifest["takes"][manifest["files"][path.name]["take"]]
                held = [(h["label"], h["start_ms"], h["ms"]) for h in take["held_frames"]]
                contact_sheet(path, held, args.sheets / f"rec-{date}-{path.name}.png")
    for file, info in manifest["files"].items():
        print(file, json.dumps(info))


if __name__ == "__main__":
    main()
