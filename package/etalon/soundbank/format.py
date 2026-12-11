"""The file a bank of sounds is kept in: NAME.etalon.

One file is one bank, with everything that belongs to it. It is a plain zip archive (any unzip
opens it) holding:

    mimetype              the words "application/x-etalon-bank"
    card.json             what the bank is: its name, language, when and from what it was made, its
                          licence, its check, the numbers of its letters, the number of this format,
                          and the SHA-256 of its numbers
    mean.npy              the middle of all rows                       (130 numbers)
    projection.npy        the turn that pulls the sounds apart         (130 x 40)
    alone.npy             the etalon of every half of a letter on its own
    with_neighbour.npy    the etalon of every half of a letter with its neighbour

There is NO code in it, and none is run when it is read: the four tables are numpy arrays read with
pickling switched off, the card is JSON. That is why a bank file from somebody else can be opened
safely - which could not be said of the pickle files Etalon wrote up to 0.1.3. Those are still
read, from this disk only, and never fetched from anywhere.

The SHA-256 in the card is taken over the numbers and the letters. A file whose numbers do not
give that SHA-256 was damaged or changed after it was written, and is not used.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import pickle
import zipfile

import numpy as np

from ..config import BANK_DIM, FRAME_DIM
from ..errors import EtalonError
from .model import Bank

EXTENSION = ".etalon"
FORMAT = 1  # raised when the file is laid out otherwise; a newer Etalon still reads the older numbers
MIMETYPE = "application/x-etalon-bank"
_TABLES = ("mean", "projection", "alone", "with_neighbour")


def fingerprint(bank: Bank, letters: dict[str, int]) -> str:
    """The SHA-256 of a bank: of its four tables (their type, shape and numbers) and of its letters."""
    digest = hashlib.sha256()
    for name, table in zip(_TABLES, bank[:4]):
        table = np.ascontiguousarray(table)
        digest.update(f"{name}|{table.dtype.str}|{table.shape}|".encode())
        digest.update(table.tobytes())
    digest.update(json.dumps(sorted(letters.items(), key=lambda item: item[1]), ensure_ascii=False).encode())
    digest.update(f"|{int(bank.n_etalons)}".encode())
    return digest.hexdigest()


def write_bank_file(path: str, bank: Bank, letters: dict[str, int], card: dict) -> dict:
    """Write a bank as a .etalon file, whole or not at all. Returns the card as it was written.

    `card` is what is known of the bank (name, language, made, hours, source, licence, check ...).
    The format, the letters, the number of etalons and the SHA-256 are written into it here.
    """
    written = {
        **card,
        "format": FORMAT,
        "kind": "etalon-bank",
        "dim": BANK_DIM,
        "etalons": int(bank.n_etalons),
        "letters": dict(letters),
        "sha256": fingerprint(bank, letters),
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(zipfile.ZipInfo("mimetype"), MIMETYPE)  # first and not packed, as such files have it
        archive.writestr("card.json", json.dumps(written, ensure_ascii=False, indent=1))
        for name, table in zip(_TABLES, bank[:4]):
            buffer = io.BytesIO()
            np.save(buffer, np.ascontiguousarray(table), allow_pickle=False)
            archive.writestr(name + ".npy", buffer.getvalue())
    os.replace(tmp, path)
    return written


def read_card(path: str) -> dict:
    """Only the card of a .etalon file (quick: the tables are not read)."""
    try:
        with zipfile.ZipFile(path) as archive:
            card = json.loads(archive.read("card.json").decode("utf-8"))
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as problem:
        raise EtalonError(f"{path} is not a bank file of Etalon ({type(problem).__name__})") from None
    if not isinstance(card, dict) or card.get("kind") != "etalon-bank":
        raise EtalonError(f"{path} is not a bank file of Etalon (its card says so)")
    if int(card.get("format", 0)) > FORMAT:
        raise EtalonError(
            f"{path} was written by a newer Etalon (format {card.get('format')}; this one reads up to {FORMAT}): "
            "pip install -U cawn-etalon"
        )
    return card


def read_bank_file(path: str) -> tuple[Bank, dict[str, int], dict]:
    """A .etalon file -> (the bank, the numbers of its letters, its card). Nothing in it is run.

    The file is refused when it is no such file, when its tables have another shape than this
    Etalon works with, or when its numbers do not give the SHA-256 its card names.
    """
    card = read_card(path)
    tables = []
    try:
        with zipfile.ZipFile(path) as archive:
            for name in _TABLES:
                tables.append(np.load(io.BytesIO(archive.read(name + ".npy")), allow_pickle=False))
    except (KeyError, ValueError, OSError) as problem:
        raise EtalonError(
            f"{path}: a table of the bank is missing or cannot be read ({type(problem).__name__})"
        ) from None
    letters = {str(letter): int(number) for letter, number in dict(card.get("letters") or {}).items()}
    bank = Bank(*tables, int(card.get("etalons", 0)))
    width = (
        bank.projection.shape[1] if bank.projection.ndim == 2 else -1
    )  # a bank of few sounds is turned into fewer numbers
    fits = (
        bank.mean.shape == (FRAME_DIM,)
        and bank.projection.shape == (FRAME_DIM, width)
        and 0 < width <= BANK_DIM
        and bank.alone.ndim == 2
        and bank.with_neighbour.ndim == 2
        and bank.alone.shape[1] == bank.with_neighbour.shape[1] == width
    )
    if not fits:
        raise EtalonError(
            f"{path} was made with other settings than this Etalon uses (its tables are {bank.projection.shape}, "
            f"{bank.alone.shape}, {bank.with_neighbour.shape}; a row here is {FRAME_DIM} numbers, turned into {BANK_DIM} at most)"
        )
    if not letters or fingerprint(bank, letters) != card.get("sha256"):
        raise EtalonError(
            f"{path} was damaged or changed after it was written (its numbers do not give its SHA-256): it is not used"
        )
    return bank, letters, card


def read_old_pickle(path: str) -> dict | None:
    """A bank file of Etalon up to 0.1.3 (a pickle), from THIS disk: its content, or None if it is not there
    or was made with other settings. A pickle can run code when it is read, so such files are never
    fetched from anywhere - only the ones this computer wrote itself are read."""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        kept = pickle.load(handle)
    from ..config import BANK_RUNS

    return (
        kept
        if isinstance(kept, dict) and kept.get("npar") == BANK_RUNS and kept.get("dim") == BANK_DIM
        else None
    )
