"""Subtitles (srt, vtt), a table (tsv) and a Praat TextGrid from the result of `align`."""

from __future__ import annotations

from typing import Iterable

import numpy as np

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
