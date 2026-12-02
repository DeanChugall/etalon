"""Where the banks of sounds lie on the disk: reading, keeping, listing and removing them.

There are three kinds of bank:

  the parliament's   comes with the package (`BANK_FILE`). Serbian, Croatian, Bosnian and
                     Montenegrin are laid with it. It can be neither replaced nor removed.
  more Serbian ones  kept together in one file beside it (`MORE_BANKS_FILE`), if that file is
                     there; for a recording every one of them is tried and the best fit is kept.
  a language's own   made by the user with `etalon bank`, one file per language: bank_<code>.pkl
                     in `USER_DIR` (~/.etalon, or ETALON_DATA).

A bank is made once and kept. Making a bank again never silently replaces the one that is there:
it has to be asked for, and the bank that was there is kept beside the new one as a .bak file.
"""

from __future__ import annotations

import glob
import os
import pickle
import random
import re
import time
from typing import NamedTuple

import numpy as np

from ..config import (
    BANK_DIM,
    BANK_FILE,
    BANK_RUNS,
    BANK_SEED,
    BUILT_IN_LANGUAGES,
    DATA_DIR,
    MORE_BANKS_FILE,
    PARLIAMENT,
    PARLIAMENT_LESSONS_FILE,
    PARLIAMENT_ROWS_FILE,
    USER_DIR,
)
from ..errors import EtalonError
from .model import LETTER_IDS, Bank, Sums, is_held_out_speaker, make_sums, timed_letters

_CODE = re.compile(r"[a-z][a-z0-9_-]{0,15}")


class BankInfo(NamedTuple):
    """One bank on this disk, as `etalon banks` shows it."""

    name: str  # the name it is asked for by: --bank NAME, or --lang NAME for a language's own
    kind: str  # "built in" | "more" | "language"
    languages: str  # the languages it is used for
    path: str
    made: str  # when its file was written, YYYY-MM-DD HH:MM
    etalons: int  # how many classes of sound have an etalon of their own
    letters: str  # the letters it knows
    info: dict  # what was written down when it was made (hours, rows, speakers, source, check); may be empty
    removable: bool
    backup: str  # the bank that was there before it, if one is kept ("" if none)


# ------------------------------------------------------------------------------------------------
# reading and writing one file
# ------------------------------------------------------------------------------------------------
def _save(path: str, content: dict) -> None:
    """Write a bank file whole, so that a stop in the middle cannot leave half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as handle:
        pickle.dump(
            {**content, "lid": dict(LETTER_IDS), "npar": BANK_RUNS, "dim": BANK_DIM}, handle, protocol=4
        )
    os.replace(tmp, path)


def _load(path: str) -> dict | None:
    """A kept file, if it was made with the same settings."""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        kept = pickle.load(handle)
    return kept if kept.get("npar") == BANK_RUNS and kept.get("dim") == BANK_DIM else None


def _use_letters(ids: dict[str, int]) -> None:
    """Make these the numbers of the letters (a bank only makes sense with its own numbers)."""
    LETTER_IDS.clear()
    LETTER_IDS.update(ids)


def _written(path: str) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))


def _alphabet(ids: dict[str, int]) -> str:
    return " ".join(letter for letter in ids if letter != "#")


# ------------------------------------------------------------------------------------------------
# the bank of the parliament, and the other Serbian banks kept beside it
# ------------------------------------------------------------------------------------------------
def _parliament_sums() -> Sums:
    for path in (PARLIAMENT_ROWS_FILE, PARLIAMENT_LESSONS_FILE):
        if not os.path.isfile(path):
            raise EtalonError(f"{path} is not there: the bank of the parliament is made from it")
    rows_ = np.load(PARLIAMENT_ROWS_FILE, mmap_mode="r")
    with open(PARLIAMENT_LESSONS_FILE, "rb") as handle:
        lessons = [run for run in pickle.load(handle) if run["speed"] == 1.0]
    random.Random(BANK_SEED).shuffle(lessons)
    runs = [run for run in lessons if not is_held_out_speaker(run["sp"])][:BANK_RUNS]
    started = time.time()

    def report(index: int) -> None:
        if index % 200 == 0 or index == len(runs) - 1:
            elapsed = time.time() - started
            left = elapsed / (index + 1) * (len(runs) - index - 1)
            print(
                f"\r    Etalon: the bank of sounds of the parliament | run {index + 1}/{len(runs)}"
                f" | {elapsed:.0f}s, about {left:.0f}s left   ",
                end="",
                flush=True,
            )

    sums = make_sums(((rows_[run["bank"][0] : run["bank"][1]], timed_letters(run)) for run in runs), report)
    print()
    return sums


_parliament: list[Bank] = []
_parliament_ids: dict[str, int] = {}
_all_banks: list[dict[str, Bank]] = []
_all_banks_ids: dict[str, int] = {}


def bank() -> Bank:
    """The bank of the parliament: read from disk, or made once (about a minute) and kept."""
    if _parliament:
        _use_letters(_parliament_ids)
        return _parliament[0]
    kept = _load(BANK_FILE)
    if kept:
        _use_letters(kept["lid"])
        _parliament_ids.update(kept["lid"])
        _parliament.append(Bank(*kept["bank"]))
        return _parliament[0]
    if not (os.path.isfile(PARLIAMENT_ROWS_FILE) and os.path.isfile(PARLIAMENT_LESSONS_FILE)):
        raise EtalonError(
            f"neither the bank ({BANK_FILE}) nor what it is made of "
            f"(sound_bank10.npy, lessons10.pkl) is in {DATA_DIR}"
        )
    _use_letters({"#": 0})
    made = _parliament_sums().bank()
    _save(BANK_FILE, {"bank": tuple(made)})
    _parliament_ids.update(LETTER_IDS)
    _parliament.append(made)
    return made


def banks() -> dict[str, Bank]:
    """Every Serbian bank there is: 'parliament', and any others kept beside it in `MORE_BANKS_FILE`."""
    if not _all_banks:
        found = {PARLIAMENT: bank()}
        kept = _load(MORE_BANKS_FILE)
        # the other banks may only be used if they number the parliament's letters the same way
        if kept and all(kept["lid"].get(letter) == number for letter, number in LETTER_IDS.items()):
            LETTER_IDS.update(kept["lid"])
            found.update({name: Bank(*b) for name, b in kept["banks"].items()})
        _all_banks.append(found)
        _all_banks_ids.clear()
        _all_banks_ids.update(LETTER_IDS)
    _use_letters(_all_banks_ids)
    return _all_banks[0]


# ------------------------------------------------------------------------------------------------
# the bank of a language, made by the user
# ------------------------------------------------------------------------------------------------
def check_code(code: str) -> str:
    """The code a new language may be called by, in lower case - or an error that says why not.

    A code is a short name: a letter, then letters, digits, - or _ (16 characters at most). It
    becomes part of a file name, so nothing else is let through. The languages that come with the
    package keep their codes: a bank made under one of them would never be used.
    """
    code = str(code or "").strip().lower()
    if code in BUILT_IN_LANGUAGES:
        raise EtalonError(
            f"'{code}' comes with Etalon ({', '.join(BUILT_IN_LANGUAGES)} are laid with the bank of the "
            "parliament), so a bank made under that code would never be used. Give the new bank a code of "
            "its own, e.g. sl"
        )
    if code == PARLIAMENT:
        raise EtalonError(
            f"'{PARLIAMENT}' is the name of the bank that comes with Etalon; choose another code"
        )
    if not _CODE.fullmatch(code):
        raise EtalonError(
            f"'{code}' cannot be the code of a language: a code is a short name such as sl or pl-radio "
            "(a letter first, then letters, digits, - or _; 16 characters at most)"
        )
    return code


def _folders() -> list[str]:
    """Where a language's bank is looked for, in this order (the user's folder first)."""
    out = []
    for folder in (USER_DIR, os.path.join(DATA_DIR, "slaganje"), DATA_DIR):
        if folder not in out:
            out.append(folder)
    return out


def language_bank_file(code: str) -> str:
    """Where the bank of a language is kept, or would be written."""
    name = f"bank_{code}.pkl"
    for folder in _folders():
        if os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return os.path.join(USER_DIR, name)


def bank_of_language_exists(code: str) -> str:
    """The file of the bank of a language if there is one, else ''."""
    path = language_bank_file(code)
    return path if os.path.isfile(path) else ""


def save_language_bank(code: str, made: Bank, info: dict | None = None, overwrite: bool = False) -> str:
    """Keep a bank made for a language, with the numbers of its letters and what is known of it.

    A bank that is already there is not replaced unless `overwrite` says so; when it is, the old
    one is kept beside the new one as bank_<code>.pkl.bak (one step back, no more).
    """
    code = check_code(code)
    path = os.path.join(USER_DIR, f"bank_{code}.pkl")
    there = bank_of_language_exists(code)
    if there and not overwrite:
        raise EtalonError(
            f"there is a bank for '{code}' already ({there}, written {_written(there)}). To replace it, "
            "say so: --overwrite (the old one is then kept as a .bak file). To keep both, give the new "
            "one another code"
        )
    if os.path.isfile(path):
        os.replace(path, path + ".bak")
    _save(path, {"bank": tuple(made), "info": dict(info or {})})
    return path


def load_language_bank(code: str) -> Bank:
    """The bank of a language, and its letters become the letters in use."""
    path = language_bank_file(code)
    kept = _load(path)
    if not kept:
        raise EtalonError(
            f"there is no bank for the language '{code}' ({path}). Make one from speech of that language "
            f"with known letter times:  etalon bank OWNER/NAME --lang {code} "
            "--audio_column audio --letters_column letters      (the banks there are:  etalon banks)"
        )
    _use_letters(kept["lid"])
    return Bank(*kept["bank"])


# ------------------------------------------------------------------------------------------------
# every bank on this disk: listing and removing
# ------------------------------------------------------------------------------------------------
def _info_of(
    name: str, kind: str, languages: str, path: str, kept: dict, made: tuple, removable: bool
) -> BankInfo:
    backup = path + ".bak" if os.path.isfile(path + ".bak") else ""
    return BankInfo(
        name, kind, languages, path, _written(path), int(made[4]), _alphabet(kept.get("lid", {})),
        dict(kept.get("info") or {}), removable, backup,
    )  # fmt: skip


def list_banks() -> list[BankInfo]:
    """Every bank on this disk: the parliament's, the other Serbian ones, and the languages' own.

    Nothing is changed by looking: the letters in use stay as they were.
    """
    before = dict(LETTER_IDS)
    found: list[BankInfo] = []
    shared = ", ".join(BUILT_IN_LANGUAGES)
    try:
        kept = _load(BANK_FILE)
        if kept:
            found.append(_info_of(PARLIAMENT, "built in", shared, BANK_FILE, kept, kept["bank"], False))
        more = _load(MORE_BANKS_FILE)
        if more:
            for name, made in more.get("banks", {}).items():
                entry = {"lid": more.get("lid", {}), "info": (more.get("info") or {}).get(name)}
                found.append(_info_of(name, "more", shared, MORE_BANKS_FILE, entry, made, True))
        seen = {PARLIAMENT}
        for folder in _folders():
            for path in sorted(glob.glob(os.path.join(folder, "bank_*.pkl"))):
                code = os.path.basename(path)[len("bank_") : -len(".pkl")]
                if code in seen or code in BUILT_IN_LANGUAGES or not _CODE.fullmatch(code):
                    continue  # a file that Etalon would never read as the bank of a language
                kept = _load(path)
                if kept and "bank" in kept:
                    seen.add(code)
                    found.append(_info_of(code, "language", code, path, kept, kept["bank"], True))
    finally:
        _use_letters(before)
    return found


def remove_bank(name: str) -> str:
    """Remove a bank from this disk; returns the file it was in.

    A language's own bank: its file is deleted (and the .bak kept beside it, if any). One of the
    other Serbian banks: it is taken out of the file they share; the file as it was is kept as
    .bak. The bank that comes with the package cannot be removed.
    """
    name = str(name or "").strip()
    known = {entry.name: entry for entry in list_banks()}
    if name == PARLIAMENT or name in BUILT_IN_LANGUAGES:
        raise EtalonError(
            f"the bank of the parliament comes with Etalon and is what {', '.join(BUILT_IN_LANGUAGES)} are laid "
            "with: it cannot be removed"
        )
    if name not in known:
        others = ", ".join(entry.name for entry in known.values() if entry.removable) or "none"
        raise EtalonError(
            f"there is no bank called '{name}' on this disk. The banks that can be removed: {others}"
        )
    entry = known[name]
    if entry.kind == "language":
        os.remove(entry.path)
        if entry.backup:
            os.remove(entry.backup)
        return entry.path
    with open(entry.path, "rb") as handle:  # one of several banks kept in one file
        kept = pickle.load(handle)
    with open(entry.path + ".bak", "wb") as handle:
        pickle.dump(kept, handle, protocol=4)
    kept["banks"] = {other: made for other, made in kept["banks"].items() if other != name}
    if kept["banks"]:
        tmp = entry.path + ".tmp"
        with open(tmp, "wb") as handle:
            pickle.dump(kept, handle, protocol=4)
        os.replace(tmp, entry.path)
    else:
        os.remove(entry.path)
    _all_banks.clear()  # the next laying reads the banks again
    return entry.path
