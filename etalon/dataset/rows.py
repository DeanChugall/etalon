"""A whole dataset: every row has a sound and its text, and gets the times of its words and letters.

    etalon dataset OWNER/NAME --audio_column audio --text_column text

The dataset is a Hugging Face repository of parquet files (read as a stream, never downloaded as a
whole) or a folder of parquet files on this disk. The rows are written out as they are, with new
columns added:

    words          [{word, start, end}]       the words as written, seconds from the start of the row
    letters        [{letter, start, end}]
    etalon_slide   the slide the row was laid in
    etalon_mark    how well the text lies on the sound (the mean fit per row of 10 ms; higher = better)
    etalon_ok      False where the text could not be laid on the sound at all

This part needs `pyarrow`, and `huggingface_hub` for a repository:  pip install "cawn-etalon[hf]"
"""

from __future__ import annotations

import os
import time

import numpy as np

from ..config import SAMPLE_RATE, SLIDES, row_to_seconds
from ..audio.features import rows
from ..laying.align import align
from ..laying.path import Laid, lay
from ..laying.slide import lay_on_every_slide
from ..output import rows_page
from ..soundbank import Bank
from ..text.languages import default_bank
from ..text.words import said
from .files import _groups, _need, _parquet_files, _sound_of, _text_of
from .language_bank import ROWS_TO_FIND_A_SLIDE

LONG_ROW_S = 30.0  # a longer row is laid as a whole recording (with gaps), not as one piece

_CARD = """---
tags:
- etalon
- forced-alignment
---
# {name}

The rows of [{source}](https://huggingface.co/datasets/{source}) with the times of their words and
letters added by [Etalon](https://cawnai.com/blog/etalon) (no model; Serbian).

New columns: `words` [{{word, start, end}}], `letters` [{{letter, start, end}}], `etalon_slide`,
`etalon_mark`, `etalon_ok`. Times are seconds from the start of the row.

**Licence:** this set is derived from the one above and must carry a licence that set allows.
It is not set here - set it before the repository is made public.
"""


def _columns(laid: Laid, written: list[str], slide_index: int) -> dict:
    return {
        "words": [
            {"word": word, "start": round(row_to_seconds(a), 3), "end": round(row_to_seconds(b), 3)}
            for word, (a, b) in zip(written, laid.words)
        ],
        "letters": [
            {"letter": letter, "start": round(row_to_seconds(a), 3), "end": round(row_to_seconds(b), 3)}
            for word in laid.letters
            for letter, a, b in word
        ],
        "etalon_slide": float(SLIDES[slide_index]),
        "etalon_mark": round(float(laid.fit), 3),
        "etalon_ok": True,
    }


_NOT_LAID = {"words": [], "letters": [], "etalon_slide": None, "etalon_mark": None, "etalon_ok": False}


def _lay_long_row(samples: np.ndarray, text: str) -> dict:
    """A row longer than LONG_ROW_S: laid as a whole recording."""
    result = align(samples, text, slide="video", quiet=True)
    words = [w for w in result["words"] if w["start"] is not None]
    if not words:
        return dict(_NOT_LAID)
    return {
        "words": [{"word": w["word"], "start": w["start"], "end": w["end"]} for w in words],
        "letters": [{"letter": letter, "start": a, "end": b} for w in words for letter, a, b in w["letters"]],
        "etalon_slide": float(result["slide"]),
        "etalon_mark": round(float(np.mean([w["mark"] for w in words])), 3),
        "etalon_ok": True,
    }


class _Rows:
    """Lays rows one group at a time, remembering the slide of every speaker."""

    def __init__(self, bank: Bank) -> None:
        self.bank = bank
        self.slide_of_speaker: dict[str, int] = {}

    def _find_slides(self, pieces: list[dict | None], speakers: list) -> None:
        """Every speaker who has no slide yet gets the one his rows of this group fit best."""
        by_speaker: dict[str, list[dict]] = {}
        for piece, speaker in zip(pieces, speakers):
            if piece and speaker is not None and str(speaker) not in self.slide_of_speaker:
                by_speaker.setdefault(str(speaker), []).append(piece)
        for speaker, own in by_speaker.items():
            total = np.zeros(len(SLIDES))
            for piece in sorted(own, key=lambda p: -len(p["lay"]))[:ROWS_TO_FIND_A_SLIDE]:
                every = lay_on_every_slide(self.bank, piece)
                if every is not None:
                    total += np.array([result.fit * len(result.row_fit) for result in every])
            if total.any():
                self.slide_of_speaker[speaker] = int(np.argmax(total))

    def lay_group(self, sounds: list, texts: list, speakers: list | None) -> tuple[list[dict], list]:
        """The new columns of every row of a group, and the samples of every row (None if unreadable)."""
        pieces: list[dict | None] = []
        for cell, text in zip(sounds, texts):
            samples = _sound_of(cell) if cell is not None else None
            text = _text_of(text)
            written = [word for word in text.split() if said(word)]
            ok = samples is not None and len(samples) >= SAMPLE_RATE // 10 and written
            pieces.append(
                {"x": samples, "lay": [said(word) for word in written], "written": written, "text": text}
                if ok
                else None
            )
        if speakers is not None:
            self._find_slides(pieces, speakers)

        out = []
        for index, piece in enumerate(pieces):
            if piece is None:
                out.append(dict(_NOT_LAID))
                continue
            if len(piece["x"]) > LONG_ROW_S * SAMPLE_RATE:
                out.append(_lay_long_row(piece["x"], piece["text"]))
                continue
            speaker = str(speakers[index]) if speakers is not None and speakers[index] is not None else None
            if speaker in self.slide_of_speaker:
                slide_index = self.slide_of_speaker[speaker]
                laid = lay(self.bank, rows(piece["x"], slide_index), piece["lay"])
            else:  # no speaker is known: the row takes the slide that fits it best
                every = lay_on_every_slide(self.bank, piece)
                slide_index = int(np.argmax([result.fit for result in every])) if every else 0
                laid = every[slide_index] if every else None
            out.append(_columns(laid, piece["written"], slide_index) if laid else dict(_NOT_LAID))
        return out, [piece["x"] if piece else None for piece in pieces]


def align_dataset(
    source: str,
    audio_column: str,
    text_column: str,
    speaker_column: str | None = None,
    out: str | None = None,
    split: str | None = None,
    limit: int = 0,
    push: str | None = None,
    html: int = 0,
    lang: str | None = None,
) -> dict:
    """Lay every row of a dataset and write the rows out with their times.

    source          OWNER/NAME on Hugging Face, or a folder (or one file) of parquet on this disk
    audio_column    the column with the sound
    text_column     the column with what is said in it: a string, or a list of words
    speaker_column  a column that says who speaks. With it every speaker gets ONE slide, found on
                    several of his rows; without it every row picks its own, which is slower and,
                    for a short row, less sure.
    out             the folder to write to (default: ./NAME-etalon)
    split           only the files of this split (e.g. "train")
    limit           only the first so many rows (0 = all), to try it
    push            OWNER/NAME: send the result to this repository, made PRIVATE
    lang            the language (see languages.py); when not given: ETALON_LANG, else Serbian
    html            also write `preview.html` with the first so many laid rows, to HEAR them: every
                    row with its player, the word that sounds is lit (the sound is inside the page)

    Returns {"rows", "laid", "hours", "seconds", "files", "out"}.
    """
    arrow = _need("pyarrow")
    parquet = _need("pyarrow.parquet")
    files, opener = _parquet_files(source, split)
    out = out or os.path.join(".", os.path.basename(source.rstrip("/")).replace(".parquet", "") + "-etalon")
    os.makedirs(out, exist_ok=True)
    needed = [audio_column, text_column] + ([speaker_column] if speaker_column else [])
    layer = _Rows(default_bank(lang))

    n_rows = n_laid = 0
    seconds_of_sound = 0.0
    started = time.time()
    writer = None
    examples: list[dict] = []
    page_rows: list[dict] = []
    written_files: list[str] = []
    current = None
    for path, table, total in _groups(files, opener, needed, limit):
        if limit and n_rows >= limit:
            break
        if limit and n_rows + table.num_rows > limit:
            table = table.slice(0, limit - n_rows)
        if path != current:
            if writer:
                writer.close()
            writer = None
            current = path
        sounds = table.column(audio_column).to_pylist()
        texts = table.column(text_column).to_pylist()
        speakers = table.column(speaker_column).to_pylist() if speaker_column else None
        new, samples = layer.lay_group(sounds, texts, speakers)
        for row, sound in zip(new, samples):
            if len(page_rows) < html and row["etalon_ok"]:
                page_rows.append({**row, "samples": sound})
        for name in ("words", "letters", "etalon_slide", "etalon_mark", "etalon_ok"):
            if name in table.column_names:
                table = table.drop([name])
        table = table.append_column(
            "words",
            arrow.array(
                [row["words"] for row in new],
                arrow.list_(
                    arrow.struct(
                        [("word", arrow.string()), ("start", arrow.float32()), ("end", arrow.float32())]
                    )
                ),
            ),
        )
        table = table.append_column(
            "letters",
            arrow.array(
                [row["letters"] for row in new],
                arrow.list_(
                    arrow.struct(
                        [("letter", arrow.string()), ("start", arrow.float32()), ("end", arrow.float32())]
                    )
                ),
            ),
        )
        table = table.append_column(
            "etalon_slide", arrow.array([row["etalon_slide"] for row in new], arrow.float32())
        )
        table = table.append_column(
            "etalon_mark", arrow.array([row["etalon_mark"] for row in new], arrow.float32())
        )
        table = table.append_column(
            "etalon_ok", arrow.array([row["etalon_ok"] for row in new], arrow.bool_())
        )
        if writer is None:
            target = os.path.join(out, f"{len(written_files):05d}-{os.path.basename(path)}")
            writer = parquet.ParquetWriter(target, table.schema)
            written_files.append(target)
        writer.write_table(table)

        examples += [row for row in new if row["etalon_ok"]][: 3 - len(examples)]
        n_rows += table.num_rows
        n_laid += sum(row["etalon_ok"] for row in new)
        seconds_of_sound += sum(row["words"][-1]["end"] for row in new if row["words"])
        elapsed = time.time() - started
        left = elapsed / max(1, n_rows) * (total - n_rows)
        print(
            f"\r    Etalon lays the rows | {n_rows}/{total} | laid {n_laid}"
            f" | {seconds_of_sound / 3600:.2f} hours of speech | speakers with a slide: {len(layer.slide_of_speaker)}"
            f" | {elapsed:.0f}s, about {left:.0f}s left   ",
            end="",
            flush=True,
        )
    if writer:
        writer.close()
    print()

    result = {
        "rows": n_rows,
        "laid": n_laid,
        "hours": round(seconds_of_sound / 3600, 3),
        "seconds": round(time.time() - started, 1),
        "files": written_files,
        "out": os.path.abspath(out),
    }
    print(
        f"   {n_laid} of {n_rows} rows laid | {result['hours']:.2f} hours of speech | {result['seconds']:.0f}s\n-> {result['out']}",
        flush=True,
    )
    for row in examples:
        shown = "  ".join(f"{w['word']} {w['start']:.2f}-{w['end']:.2f}" for w in row["words"][:7])
        print(
            f"      e.g. (slide {row['etalon_slide']:.2f}, mark {row['etalon_mark']:.1f}):  {shown}",
            flush=True,
        )
    if page_rows:
        page = os.path.join(out, "preview.html")
        with open(page, "w", encoding="utf-8") as handle:
            handle.write(rows_page(page_rows, source))
        result["page"] = os.path.abspath(page)
        print(f"-> {result['page']}  ({len(page_rows)} rows to hear)", flush=True)
    if push:
        _push(out, push, source)
    return result


def _push(folder: str, repository: str, source: str) -> None:
    """Send the written files to a Hugging Face dataset repository, made private."""
    hub = _need("huggingface_hub")
    with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as handle:
        handle.write(_CARD.format(name=repository.split("/")[-1], source=source))
    api = hub.HfApi()
    api.create_repo(repository, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(folder_path=folder, repo_id=repository, repo_type="dataset", ignore_patterns=["*.html"])
    print(
        f"-> https://huggingface.co/datasets/{repository}  (PRIVATE; its licence is to be set by hand)",
        flush=True,
    )
