"""The text: from a word as written to the letters that are said, and reading a text file."""

from __future__ import annotations

import html
import os
import re
from typing import Sequence

from .languages import language

_CYRILLIC = dict(zip("абвгдђежзијклмнопрстћуфхцчш", "abvgdđežzijklmnoprstćufhcčš"))
_CYRILLIC.update({"љ": "lj", "њ": "nj", "џ": "dž"})

_SUBTITLE_NOISE = re.compile(r"<[^>]*>|\[[^\]]*\]|\([^)]*\)|>>|♪")
_CUE = re.compile(r"[\d:.,]+\s*-->\s*[\d:.,]+[^\n]*\n(.*)", re.S)


def letters_of(word: str) -> str:
    """A word as written -> its letters: lower case, Cyrillic to Latin, anything else dropped."""
    latin = "".join(_CYRILLIC.get(char, char) for char in str(word).lower())
    return re.sub(f"[^{language().letters}]", "", latin)


def letters_of_any_language(text: str) -> str:
    """The letters of a text whatever its language: lower case, only what is a letter."""
    latin = "".join(_CYRILLIC.get(char, char) for char in str(text).lower())
    return "".join(char for char in latin if char.isalpha())


def number(n: int) -> str:
    """A whole number as it is said in the language in use (Serbian: 2014 -> "dve hiljade četrnaest")."""
    reader = language().number
    return reader(n) if reader else ""


def said(word: str) -> str:
    """A word as written -> the letters that are said for it.

    Digits are read out in the language in use; in a language that has no reader of numbers they
    are dropped, so numbers must be written there as words.
    """
    return letters_of(re.sub(r"\d+", lambda match: " " + number(int(match.group())) + " ", str(word)))


def _subtitle_lines(raw: str) -> list[str]:
    """The text of .srt / .vtt subtitles, without their times."""
    lines: list[str] = []
    for block in re.split(r"\n\s*\n", raw.replace("\r", "")):
        match = _CUE.search(block)
        if not match:
            continue
        text = html.unescape(match.group(1).replace("\n", " "))
        text = re.sub(r"\s+", " ", _SUBTITLE_NOISE.sub(" ", text)).strip()
        if text and (not lines or text != lines[-1]):
            lines.append(text)
    return lines


def read_text(text: str | Sequence[str]) -> list[str]:
    """The lines of a text: a string, a list of lines, a text file, or subtitles (.srt, .vtt).

    Of subtitles only the text is taken, never their times.
    """
    if isinstance(text, (list, tuple)):
        return [str(line) for line in text]
    if isinstance(text, str) and len(text) < 500 and os.path.isfile(text):
        with open(text, encoding="utf-8-sig") as handle:
            raw = handle.read()
        if text.lower().endswith((".srt", ".vtt")):
            return _subtitle_lines(raw)
        text = raw
    return [line.strip() for line in str(text).replace("\r", "").split("\n") if line.strip()]
