"""What is written out: subtitles (srt, vtt), json, tsv, a Praat TextGrid, and a page to hear it."""

from __future__ import annotations

import base64
import html
import json
import os
import struct
from typing import Iterable, Sequence

import numpy as np

from .errors import EtalonError

FORMATS = ("srt", "vtt", "json", "tsv", "textgrid", "html")
_MIN_SUBTITLE_S = 0.3


def _timestamp(seconds: float, separator: str = ",") -> str:
    seconds = max(0.0, seconds)
    millis = int(round(seconds % 1 * 1000)) % 1000
    return f"{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}:{int(seconds % 60):02d}{separator}{millis:03d}"


def subtitle_lines(
    result: dict, max_chars: int = 42, pause_s: float = 0.6, max_s: float = 6.0
) -> list[tuple[float, float, str]]:
    """The laid words as subtitle lines [(start, end, text)].

    A new line begins at a pause, when the line is full or too long, and - if the lines of the
    text are short enough to be subtitle lines themselves - at every new line of the text.
    """
    words = [word for word in result["words"] if word["start"] is not None]
    lines_are_short = (
        bool(result["lines"]) and np.mean([len(line) for line in result["lines"]]) <= max_chars * 1.5
    )
    groups: list[list[dict]] = []
    current: list[dict] = []
    for word in words:
        if current:
            length = len(" ".join(w["word"] for w in current)) + 1 + len(word["word"])
            if (
                word["start"] - current[-1]["end"] >= pause_s
                or (lines_are_short and word["line"] != current[-1]["line"])
                or length > max_chars
                or word["end"] - current[0]["start"] > max_s
            ):
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)
    return [
        (
            group[0]["start"],
            max(group[-1]["end"], group[0]["start"] + _MIN_SUBTITLE_S),
            " ".join(w["word"] for w in group),
        )
        for group in groups
    ]


def _srt(result: dict) -> str:
    return "".join(
        f"{n + 1}\n{_timestamp(start)} --> {_timestamp(end)}\n{text}\n\n"
        for n, (start, end, text) in enumerate(subtitle_lines(result))
    )


def _vtt(result: dict) -> str:
    return "WEBVTT\n\n" + "".join(
        f"{_timestamp(start, '.')} --> {_timestamp(end, '.')}\n{text}\n\n"
        for start, end, text in subtitle_lines(result)
    )


def _tsv(result: dict) -> str:
    rows = (
        f"{w['start']:.3f}\t{w['end']:.3f}\t{w['mark']:.2f}\t{w['doubt']}\t{w['word']}\n"
        for w in result["words"]
        if w["start"] is not None
    )
    return "start\tend\tmark\tdoubt\tword\n" + "".join(rows)


def _tier(name: str, intervals: Iterable[tuple[float, float, str]], end: float) -> str:
    """One tier of a TextGrid: intervals that touch, with empty ones between the words."""
    filled: list[tuple[float, float, str]] = []
    at = 0.0
    for start, stop, text in intervals:
        start = max(start, at)
        stop = max(stop, start + 0.001)
        if start > at:
            filled.append((at, start, ""))
        filled.append((start, stop, text))
        at = stop
    if end > at:
        filled.append((at, end, ""))
    head = (
        f'    item []:\n        class = "IntervalTier"\n        name = "{name}"\n'
        f"        xmin = 0\n        xmax = {end:.3f}\n        intervals: size = {len(filled)}\n"
    )
    body = "".join(
        f"        intervals [{n + 1}]:\n            xmin = {start:.3f}\n            xmax = {stop:.3f}\n"
        f'            text = "{text.replace(chr(34), chr(34) * 2)}"\n'
        for n, (start, stop, text) in enumerate(filled)
    )
    return head + body


def _textgrid(result: dict) -> str:
    words = [w for w in result["words"] if w["start"] is not None]
    end = max(result["minutes"] * 60, words[-1]["end"] if words else 0)
    head = f'File type = "ooTextFile"\nObject class = "TextGrid"\n\nxmin = 0\nxmax = {end:.3f}\ntiers? <exists>\nsize = 2\nitem []:\n'
    word_tier = _tier("words", [(w["start"], w["end"], w["word"]) for w in words], end)
    letter_tier = _tier("letters", [(a, b, letter) for w in words for letter, a, b in w["letters"]], end)
    return head + word_tier + letter_tier


_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Etalon</title><style>
:root{color-scheme:dark;--bg:#16191e;--ink:#d9dee6;--mut:#929cab;--line:#2f3641;--on:#d3a64e;--d1:#4a3f24;--d2:#5a332c}

body{margin:0;background:var(--bg);color:var(--ink);font:19px/1.9 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:0 16px 80px}
.top{position:sticky;top:0;background:var(--bg);padding:12px 0 8px;border-bottom:1px solid var(--line)}
audio{width:100%}.i{font-size:13px;color:var(--mut);line-height:1.5}
.w{cursor:pointer;padding:1px 2px;border-radius:4px}.w:hover{outline:1px solid var(--mut)}
.d1{background:var(--d1)}.d2{background:var(--d2)}.x{color:var(--mut);text-decoration:line-through}
.on{background:var(--on)!important;color:#1a1407}label{margin-right:14px}</style></head><body><main>
<div class="top"><audio id="a" controls src="__AUDIO__"></audio><div class="i">__INFO__<br>
<label><input type="checkbox" id="one"> a click plays only that word</label>
<label><input type="checkbox" id="slow"> half speed</label>
The word that sounds is lit. A click on a word plays from it.
<span class="w d2">Red</span>: the tenth of the words that fit the sound least.
<span class="w d1">Yellow</span>: the next 15%. <span class="x">Struck out</span>: not laid.
Red and yellow are not errors, only the places worth hearing first.</div></div>
__BODY__
<script>
const audio = document.getElementById("a");
const words = [...document.querySelectorAll(".w[data-s]")];
const starts = words.map(e => +e.dataset.s), ends = words.map(e => +e.dataset.e);
let current = -1, stopAt = null;
document.getElementById("slow").onchange = e => { audio.playbackRate = e.target.checked ? 0.5 : 1; };
words.forEach((e, i) => e.onclick = () => {
  audio.currentTime = starts[i]; audio.play();
  stopAt = document.getElementById("one").checked ? ends[i] : null;
});
function tick() {
  const t = audio.currentTime;
  if (stopAt !== null && t >= stopAt) { audio.pause(); stopAt = null; }
  let lo = 0, hi = words.length - 1, k = -1;
  while (lo <= hi) { const m = (lo + hi) >> 1; if (starts[m] <= t) { k = m; lo = m + 1; } else hi = m - 1; }
  if (k >= 0 && t > ends[k] + 0.15) k = -1;
  if (k !== current) {
    if (current >= 0) words[current].classList.remove("on");
    if (k >= 0) {
      words[k].classList.add("on");
      const r = words[k].getBoundingClientRect();
      if (r.top < 130 || r.bottom > innerHeight - 40) words[k].scrollIntoView({block: "center", behavior: "smooth"});
    }
    current = k;
  }
  requestAnimationFrame(tick);
}
tick();
</script></main></body></html>"""


def _page(result: dict, path: str) -> str:
    """A page to HEAR the laying: the word that sounds is lit, a click on a word plays from it.

    The page points at the recording where it lies (the sound is not copied into the page), so it
    is to be opened on the computer the recording is on.
    """
    body = ""
    line = None
    for word in result["words"]:
        if word["line"] != line:
            body += ("</p>\n" if line is not None else "") + "<p>"
            line = word["line"]
        text = html.escape(word["word"])
        if word["start"] is None:
            body += f'<span class="x">{text}</span> '
            continue
        doubt = f' d{word["doubt"]}' if word["doubt"] else ""
        body += (
            f'<span class="w{doubt}" data-s="{word["start"]:.3f}" data-e="{word["end"]:.3f}"'
            f' title="{word["start"]:.2f}-{word["end"]:.2f} s">{text}</span> '
        )
    source = ""
    if result.get("sound"):
        source = os.path.relpath(result["sound"], os.path.dirname(os.path.abspath(path))).replace(os.sep, "/")
    n_laid = sum(word["start"] is not None for word in result["words"])
    info = (
        f'{result["minutes"]:.1f} min · {n_laid} words · bank {html.escape(str(result["bank"]))}'
        f' · slide {result["slide"]:.2f} · voices: {"several" if result["voices"] == "several" else "one"}'
        f' · the text explains {result["fit"]:.0f}% of the start of the sound'
    )
    if not result["match"]:
        info += " · <b>THIS TEXT IS PROBABLY NOT WHAT IS SAID</b>"
    if not source:
        info += " · <b>the sound was not given as a file, so there is nothing to play</b>"
    return (
        _PAGE.replace("__AUDIO__", html.escape(source))
        .replace("__INFO__", info)
        .replace("__BODY__", body + "</p>")
    )


_ROWS_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Etalon - rows of a dataset</title><style>
:root{color-scheme:dark;--bg:#16191e;--card:#1d2128;--ink:#d9dee6;--mut:#929cab;--line:#2f3641;--on:#d3a64e}

body{margin:0;background:var(--bg);color:var(--ink);font:18px/1.8 system-ui,sans-serif}
main{max-width:860px;margin:0 auto;padding:16px 16px 80px}h1{font-size:21px;margin:0 0 4px}
.i{font-size:13px;color:var(--mut);line-height:1.5;margin-bottom:8px}
.r{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px;margin:12px 0}
audio{width:100%;height:36px}.w{cursor:pointer;padding:1px 2px;border-radius:4px}
.w:hover{outline:1px solid var(--mut)}.on{background:var(--on);color:#1a1407}label{margin-right:14px}
</style></head><body><main>
<h1>__TITLE__</h1>
<div class="i">__INFO__<br>Play a row: the word that sounds is lit. A click on a word plays from it.
<label><input type="checkbox" id="one"> a click plays only that word</label>
<label><input type="checkbox" id="slow"> half speed</label></div>
__BODY__
<script>
const one = document.getElementById("one"), slow = document.getElementById("slow");
document.querySelectorAll(".r").forEach(row => {
  const audio = row.querySelector("audio"), words = [...row.querySelectorAll(".w")];
  const starts = words.map(e => +e.dataset.s), ends = words.map(e => +e.dataset.e);
  let current = -1, stopAt = null;
  words.forEach((e, i) => e.onclick = () => {
    audio.playbackRate = slow.checked ? 0.5 : 1; audio.currentTime = starts[i]; audio.play();
    stopAt = one.checked ? ends[i] : null;
  });
  audio.onplay = () => { audio.playbackRate = slow.checked ? 0.5 : 1; };
  function tick() {
    const t = audio.currentTime;
    if (stopAt !== null && t >= stopAt) { audio.pause(); stopAt = null; }
    let k = -1;
    for (let i = 0; i < words.length; i++) if (starts[i] <= t && t <= ends[i] + 0.1) k = i;
    if (audio.paused && stopAt === null && t === 0) k = -1;
    if (k !== current) {
      if (current >= 0) words[current].classList.remove("on");
      if (k >= 0) words[k].classList.add("on");
      current = k;
    }
    requestAnimationFrame(tick);
  }
  tick();
});
</script></main></body></html>"""


def _wav_data_uri(samples) -> str:
    """Samples at 16 kHz as a .wav inside the page itself."""
    data = np.asarray(samples, "<i2").tobytes()
    header = (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
        + b"data"
        + struct.pack("<I", len(data))
    )
    return "data:audio/wav;base64," + base64.b64encode(header + data).decode()


def rows_page(rows: Sequence[dict], title: str) -> str:
    """A page to HEAR the rows of a dataset: every row with its player and its words.

    Each row is a dict with "samples" (int16 at 16 kHz), "words" [{word, start, end}],
    "etalon_slide" and "etalon_mark". The sound is put inside the page, so the page stands alone.
    """
    body = ""
    for n, row in enumerate(rows):
        spans = " ".join(
            f'<span class="w" data-s="{w["start"]:.3f}" data-e="{w["end"]:.3f}"'
            f' title="{w["start"]:.2f}-{w["end"]:.2f} s">{html.escape(w["word"])}</span>'
            for w in row["words"]
        )
        body += (
            f'<div class="r"><div class="i">row {n + 1} · slide {row["etalon_slide"]:.2f}'
            f' · mark {row["etalon_mark"]:.1f}</div>'
            f'<audio controls preload="none" src="{_wav_data_uri(row["samples"])}"></audio><div>{spans}</div></div>\n'
        )
    info = f"{len(rows)} rows · word times laid by Etalon (no model)"
    return (
        _ROWS_PAGE.replace("__TITLE__", html.escape(title))
        .replace("__INFO__", info)
        .replace("__BODY__", body)
    )


def save(result: dict, base: str, formats: Sequence[str] = ("srt", "json")) -> list[str]:
    """Write the result of `align` as `base`.srt, .vtt, .json, .tsv, .TextGrid and/or .html.

    Returns the paths of the files written.
    """
    wanted = [name.strip().lower() for name in formats]
    for name in wanted:
        if name not in FORMATS:
            raise EtalonError(f"'{name}' is no format this writes ({', '.join(FORMATS)})")
    os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
    written = []
    for name in wanted:
        path = base + (".TextGrid" if name == "textgrid" else "." + name)
        if name == "srt":
            content = _srt(result)
        elif name == "vtt":
            content = _vtt(result)
        elif name == "json":
            content = json.dumps(result, ensure_ascii=False, indent=1)
        elif name == "tsv":
            content = _tsv(result)
        elif name == "textgrid":
            content = _textgrid(result)
        else:
            content = _page(result, path)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(content)
        written.append(path)
    return written
