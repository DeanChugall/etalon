"""Write the result of `align` to files."""

from __future__ import annotations

import json
import os
from typing import Sequence

from ..errors import EtalonError
from .pages import _page
from .subtitles import _srt, _textgrid, _tsv, _vtt

FORMATS = ("srt", "vtt", "json", "tsv", "textgrid", "html")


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
