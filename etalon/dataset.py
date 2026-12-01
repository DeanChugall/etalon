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

import glob
import os
import time
from typing import Iterator

import numpy as np

from .align import align
from .audio import decode_bytes
from .bank import LETTER_IDS, Bank, Sums, fit_of_known_times, save_language_bank
from .languages import default_bank
from .config import SAMPLE_RATE, SLIDES, row_to_seconds
from .errors import EtalonError
from .features import power, rows, rows_from_power
from .output import rows_page
from .path import Laid, lay
from .slide import lay_on_every_slide
from .text import letters_of_any_language, said

LONG_ROW_S = 30.0  # a longer row is laid as a whole recording (with gaps), not as one piece
_ROWS_TO_FIND_A_SLIDE = 8  # the slide of a speaker is found on this many of his rows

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


def _need(module: str):
    try:
        return __import__(module, fromlist=["_"])
    except ImportError as error:
        raise EtalonError(
            f"this needs the package '{module.split('.')[0]}':  pip install 'cawn-etalon[hf]'"
        ) from error


def _parquet_files(source: str, split: str | None) -> tuple[list[str], object]:
    """The parquet files of a folder on this disk or of a Hugging Face dataset, and how to open them."""
    if os.path.isdir(source) or os.path.isfile(source):
        files = (
            [source]
            if os.path.isfile(source)
            else sorted(glob.glob(os.path.join(source, "**", "*.parquet"), recursive=True))
        )
        opener = lambda path: open(path, "rb")  # noqa: E731
    else:
        filesystem = _need("huggingface_hub").HfFileSystem()
        try:
            files = sorted(filesystem.glob(f"datasets/{source}/**/*.parquet"))
        except Exception as error:  # a name that is no repository, no network, no right to read it
            raise EtalonError(
                f"'{source}' could not be read from Hugging Face: {str(error)[:200]}"
            ) from error
        opener = lambda path: filesystem.open(path, "rb", block_size=1 << 22)  # noqa: E731
    if not files:
        raise EtalonError(
            f"no parquet file was found in '{source}' (is the name right? is this computer logged in?)"
        )
    if split:
        chosen = [
            f
            for f in files
            if f"/{split}-" in f or f"/{split}/" in f or os.path.basename(f).startswith(split)
        ]
        if not chosen:
            raise EtalonError(
                f"no file of the split '{split}' in '{source}'; its files: {', '.join(files[:8])}"
            )
        files = chosen
    return files, opener


def _sound_of(cell) -> np.ndarray | None:
    """The samples of one cell of the audio column (a dict with "bytes", or bytes)."""
    data = cell.get("bytes") if isinstance(cell, dict) else cell
    return decode_bytes(data) if isinstance(data, (bytes, bytearray)) and data else None


def _text_of(cell) -> str:
    """The text of one cell: a string, or a list of words (plain, or dicts with "word")."""
    if isinstance(cell, (list, tuple)):
        return " ".join(str(item.get("word", "")) if isinstance(item, dict) else str(item) for item in cell)
    return "" if cell is None else str(cell)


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
            for piece in sorted(own, key=lambda p: -len(p["lay"]))[:_ROWS_TO_FIND_A_SLIDE]:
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


def _groups(
    files: list[str], opener, columns: list[str], limit: int = 0, count: bool = True
) -> Iterator[tuple[str, object, int]]:
    """Every row group of every file as (file, table, rows to do in all - 0 when not counted).

    A file that lacks one of the columns is passed over (a dataset may keep an index file beside
    its sound); it is an error only if no file has them all.

    The files are opened one by one, as their turn comes: a dataset may have hundreds of them,
    and opening each is a round trip. Only when ALL the rows are wanted (no limit) and `count` is
    set are they all looked at first, to know how many rows there are.
    """
    parquet = _need("pyarrow.parquet")
    total = limit
    if count and not limit:
        started = time.time()
        for n, path in enumerate(files):
            with opener(path) as handle:
                reader = parquet.ParquetFile(handle)
                if all(name in reader.schema_arrow.names for name in columns):
                    total += reader.metadata.num_rows
            print(
                f"\r    counting the rows | file {n + 1}/{len(files)} | {total} rows | {time.time() - started:.0f}s   ",
                end="",
                flush=True,
            )
        print()
    seen = []
    found = False
    for path in files:
        with opener(path) as handle:
            reader = parquet.ParquetFile(handle)
            names = reader.schema_arrow.names
            if not all(name in names for name in columns):
                seen.append(f"{os.path.basename(path)}: {', '.join(names)}")
                continue
            found = True
            for group in range(reader.metadata.num_row_groups):
                yield path, reader.read_row_group(group), total
    if not found:
        raise EtalonError(
            f"no file has the columns {', '.join(columns)}. The files have - " + " | ".join(seen[:4])
        )


def _first_rows(files: list[str], opener, columns: list[str], n: int = 3):
    """The first few rows, only of the named columns, of the first file that has them all."""
    parquet = _need("pyarrow.parquet")
    arrow = _need("pyarrow")
    seen = []
    for path in files[:12]:
        with opener(path) as handle:
            reader = parquet.ParquetFile(handle)
            names = reader.schema_arrow.names
            if all(name in names for name in columns):
                batch = next(reader.iter_batches(batch_size=n, columns=columns), None)
                if batch is not None:
                    return arrow.Table.from_batches([batch])
            else:
                seen.append(f"{os.path.basename(path)}: {', '.join(names)}")
    raise EtalonError(
        f"no file has the columns {', '.join(columns)}. The files have - " + " | ".join(seen[:4])
    )


def columns_of(source: str, split: str | None = None) -> list[tuple[str, list[tuple[str, str]]]]:
    """The columns of a dataset and their types, for every different kind of file it has."""
    parquet = _need("pyarrow.parquet")
    files, opener = _parquet_files(source, split)
    kinds: dict[tuple, str] = {}
    # the first few files are enough to see what a dataset is made of, and each one is a round trip
    for path in files[:6]:
        with opener(path) as handle:
            schema = parquet.ParquetFile(handle).schema_arrow
        kinds.setdefault(tuple((field.name, str(field.type)[:70]) for field in schema), path)
    return [(path, list(columns)) for columns, path in kinds.items()]


def check_columns(
    source: str,
    audio_column: str | None = None,
    text_column: str | None = None,
    letters_column: str | None = None,
    split: str | None = None,
) -> dict:
    """Look at the first row of a dataset and say whether the chosen columns hold what they should.

    Returns, for every column that was named, {"ok": bool, "what": a short description of what
    was found there} - so that a wrong choice is seen before any work is started.
    """
    files, opener = _parquet_files(source, split)
    named = [name for name in (audio_column, text_column, letters_column) if name]
    table = _first_rows(files, opener, named)
    found: dict[str, dict] = {}

    def first(name: str):
        return next((cell for cell in table.column(name).to_pylist() if cell is not None), None)

    if audio_column:
        cell = first(audio_column)
        data = cell.get("bytes") if isinstance(cell, dict) else cell
        if not isinstance(data, (bytes, bytearray)) or not data:
            kind = (
                "text"
                if isinstance(cell, str)
                else "a list" if isinstance(cell, list) else type(cell).__name__
            )
            found["audio"] = {"ok": False, "what": f"this column holds {kind}, not sound"}
        else:
            samples = decode_bytes(bytes(data))
            if samples is None:
                found["audio"] = {
                    "ok": False,
                    "what": "there are bytes here, but they could not be read as sound",
                }
            else:
                found["audio"] = {
                    "ok": True,
                    "what": f"sound, {len(samples) / SAMPLE_RATE:.1f} s in the first row",
                }
    if text_column:
        cell = first(text_column)
        if isinstance(cell, (bytes, bytearray)) or (isinstance(cell, dict) and "bytes" in cell):
            found["text"] = {"ok": False, "what": "this column holds sound or bytes, not text"}
        elif isinstance(cell, (int, float, bool)) or cell is None:
            found["text"] = {"ok": False, "what": "this column holds numbers or nothing, not text"}
        elif isinstance(cell, list) and cell and not isinstance(cell[0], (str, dict)):
            found["text"] = {"ok": False, "what": "this column holds a list of numbers, not words"}
        elif isinstance(cell, list) and cell and isinstance(cell[0], dict) and "word" not in cell[0]:
            found["text"] = {
                "ok": False,
                "what": "a list of records with no 'word' in them: not the words of the row",
            }
        elif isinstance(cell, dict):
            found["text"] = {"ok": False, "what": "this column holds a record, not text"}
        else:
            text = _text_of(cell)
            words = [word for word in text.split() if said(word)]
            if not words:
                found["text"] = {"ok": False, "what": "no word here can be read in the chosen language"}
            else:
                found["text"] = {
                    "ok": True,
                    "what": f"text, {len(words)} words: “{text[:70]}{'…' if len(text) > 70 else ''}”",
                }
    if letters_column:
        cell = first(letters_column)
        good = (
            isinstance(cell, list)
            and cell
            and isinstance(cell[0], dict)
            and {"letter", "start", "end"} <= set(cell[0])
        )
        if good:
            found["letters"] = {"ok": True, "what": f"letter times, {len(cell)} letters in the first row"}
        else:
            found["letters"] = {
                "ok": False,
                "what": "not a list of {letter, start, end}: letter times are needed here",
            }
    return found


def _timed_letters(letters) -> list[tuple[str, int, int]]:
    """[{letter, start, end}] in seconds -> [(letter, first row, row after the last)]."""
    timed = []
    for item in letters or []:
        text = letters_of_any_language(str(item.get("letter", "")))
        if not text:
            continue
        start, end = float(item["start"]), float(item["end"])
        share = (end - start) / len(text)  # "lj" kept as one sound: its letters share its time
        for k, letter in enumerate(text):
            first = int(round((start + k * share) * 100 - 1.25))
            after_last = int(round((start + (k + 1) * share) * 100 - 1.25))
            timed.append((letter, first, after_last))
    return timed


def _speech_with_letters(files, opener, audio_column, letters_column, speaker_column, hours, label):
    """Every usable row as (samples, timed letters, speaker), until `hours` of speech were read."""
    needed = [audio_column, letters_column] + ([speaker_column] if speaker_column else [])
    seconds = 0.0
    n_rows = 0
    started = time.time()
    for _, table, _ in _groups(files, opener, needed, count=False):
        sounds = table.column(audio_column).to_pylist()
        letters = table.column(letters_column).to_pylist()
        speakers = table.column(speaker_column).to_pylist() if speaker_column else [None] * len(sounds)
        for cell, row_letters, speaker in zip(sounds, letters, speakers):
            samples = _sound_of(cell) if cell is not None else None
            timed = _timed_letters(row_letters)
            if samples is None or not timed:
                continue
            seconds += len(samples) / SAMPLE_RATE
            n_rows += 1
            yield samples, timed, speaker
        print(
            f"\r    Etalon: {label} | {n_rows} rows | {seconds / 3600:.2f} of {hours:g} hours"
            f" | letters: {len(LETTER_IDS) - 1} | {time.time() - started:.0f}s   ",
            end="",
            flush=True,
        )
        if seconds >= hours * 3600:
            break
    print()


def make_language_bank(
    source: str,
    lang: str,
    audio_column: str,
    letters_column: str,
    split: str | None = None,
    hours: float = 8.0,
    speaker_column: str | None = None,
) -> str:
    """Make the bank of sounds of a language from a dataset that has the times of its letters.

    Every row needs its sound and, in `letters_column`, a list of {letter, start, end} (seconds).
    Such a dataset comes from another aligner, once; from then on Etalon lays that language itself.
    `hours` of speech are read (8 are enough: 8 and 32 hours gave the same bank for Serbian).

    The bank is made in two rounds, as the Serbian one was:
      1. a first bank with every speaker in the plain slide 1.00;
      2. with `speaker_column`: that bank finds the slide of every speaker (the one in which his
         rows fit their letters best), and the bank is made again with everybody slid to the
         standard voice. Without a speaker column only round 1 is done, and the bank is blunter.

    Returns the file the bank was written to.
    """
    plain_slide = SLIDES.index(1.0)
    files, opener = _parquet_files(source, split)
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    sums = Sums()
    seconds = 0.0
    for samples, timed, _ in _speech_with_letters(
        files, opener, audio_column, letters_column, None, hours, f"the bank of '{lang}', round 1"
    ):
        sums.add(rows(samples, plain_slide), timed)
        seconds += len(samples) / SAMPLE_RATE
    if seconds < 600:
        raise EtalonError(
            f"only {seconds / 60:.0f} minutes of speech with letter times were read; a bank needs more"
        )
    made = sums.bank()

    picked: dict[str, int] = {}
    if speaker_column:
        first_bank = made
        sums = Sums()
        waiting: dict[str, list] = {}  # the first rows of a speaker, until his slide is found

        def find_slide(speaker: str) -> None:
            total = np.zeros(len(SLIDES))
            for samples, timed in waiting[speaker]:
                spectrum = power(samples)
                total += [
                    fit_of_known_times(first_bank, rows_from_power(spectrum, k), timed)
                    for k in range(len(SLIDES))
                ]
            picked[speaker] = int(np.argmax(total))
            for samples, timed in waiting.pop(speaker):
                sums.add(rows(samples, picked[speaker]), timed)

        for samples, timed, speaker in _speech_with_letters(
            files,
            opener,
            audio_column,
            letters_column,
            speaker_column,
            hours,
            f"the bank of '{lang}', round 2",
        ):
            speaker = str(speaker)
            if speaker in picked:
                sums.add(rows(samples, picked[speaker]), timed)
                continue
            waiting.setdefault(speaker, []).append((samples, timed))
            if len(waiting[speaker]) >= _ROWS_TO_FIND_A_SLIDE:
                find_slide(speaker)
        for speaker in list(waiting):
            find_slide(speaker)
        made = sums.bank()

    path = save_language_bank(lang, made)
    alphabet = " ".join(letter for letter in LETTER_IDS if letter != "#")
    slides = ""
    if picked:
        counts = np.bincount(list(picked.values()), minlength=len(SLIDES))
        slides = f"\n   the slides of its {len(picked)} speakers: " + "  ".join(
            f"{SLIDES[k]:.2f}: {int(n)}" for k, n in enumerate(counts)
        )
    else:
        slides = "\n   made in one round, every speaker in the plain slide (no --speaker_column was given)"
    print(
        f"   the bank of '{lang}': {seconds / 3600:.1f} hours, {made.n_etalons} etalons | its letters: {alphabet}"
        f"{slides}\n-> {path}\n   now:  etalon recording.wav text.txt --lang {lang}",
        flush=True,
    )
    return path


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
