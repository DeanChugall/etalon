"""The parquet files of a dataset: finding them, reading them group by group, and looking at their columns."""

from __future__ import annotations

import glob
import os
import time
from typing import Iterator

import numpy as np

from ..audio.reading import decode_bytes
from ..config import SAMPLE_RATE
from ..errors import EtalonError
from ..text.words import said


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
