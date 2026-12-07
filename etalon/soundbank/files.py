"""The banks of sounds on this disk: finding, reading, keeping, listing and removing them.

A bank is a file NAME.etalon (see format.py). Three kinds are told apart:

  built in   the parliament's bank, which comes with the package. Serbian, Croatian, Bosnian and
             Montenegrin are laid with it. It can be neither replaced nor removed.
             Since 0.2.0 a bank of Slovenian (sl-v2.etalon), and since 0.3.0 one of Czech
             (cs-v1.etalon), come with the package too: each is a "language" bank like any other,
             only it lies in the package and cannot be removed.
  language   the FIRST bank of another language: the one of its banks that was made earliest.
             It may be called by the code of the language (sk.etalon) or by any name (sk-v1.etalon);
             the language it is for is written in its card. A language is there as soon as one
             bank has it in its card, and is asked for with --lang sk.
  more       one more bank for a language that has a bank already - for Serbian beside the
             parliament's (youtube-v1.etalon), or beside a user's own (sk-v2.etalon beside
             sk-v1.etalon). For a recording every bank of its language is tried and the best fit
             is taken, or one is asked for by name. When the first bank of a language is removed,
             the earliest of the others is its first bank from then on.

The banks a user makes lie in `USER_DIR` (~/.etalon, or ETALON_DATA), one file each, so that one
can be removed, sent or fetched without touching another.

A bank is made once and kept. Making one again never silently replaces the one that is there: it
has to be asked for, and the bank that was there is kept beside the new one as a .bak file.

THE NUMBERS OF THE LETTERS. Every bank numbers the letters it knows. The banks of one language are
used together, so they must agree: a bank made later numbers the letters of the earlier ones the
same way and gives new letters the next free numbers. A bank that does not agree (it was made on
another computer, beside other banks) is listed, with the reason, and not used.

Files Etalon wrote up to 0.1.3 (pickles: bank_<code>.pkl, and several Serbian banks in one file)
are still found and read.
"""

from __future__ import annotations

import glob
import os
import pickle
import random
import re
import shutil
import time
from typing import NamedTuple

import numpy as np

from ..config import (
    BANK_DIM,
    BANK_FILE,
    BANK_RUNS,
    BANK_SEED,
    BUILT_IN_LANGUAGES,
    BUNDLED_DATA_DIR,
    DATA_DIR,
    MORE_BANKS_FILE,
    PARLIAMENT,
    PARLIAMENT_LESSONS_FILE,
    PARLIAMENT_ROWS_FILE,
    USER_DIR,
)
from ..errors import EtalonError
from .format import EXTENSION, read_bank_file, read_card, read_old_pickle, write_bank_file
from .model import LETTER_IDS, Bank, Sums, is_held_out_speaker, make_sums, timed_letters

_CODE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
SERBIAN = BUILT_IN_LANGUAGES[0]  # the languages that come with the package are one family, kept under "sr"
RESERVED = BUILT_IN_LANGUAGES + (PARLIAMENT, "auto")
_PARLIAMENT_CARD = {
    "name": PARLIAMENT,
    "language": SERBIAN,
    "source": "ParlaSpeech-RS 4.0, speech of the Serbian parliament (8000 runs)",
    "licence": "CC BY-SA 4.0",
}


class BankInfo(NamedTuple):
    """One bank on this disk, as `etalon banks` shows it."""

    name: str  # the name it is asked for by: --bank NAME, or --lang NAME for a language's own
    kind: str  # "built in" | "language" | "more"
    languages: str  # the languages it is used for, in words
    path: str
    made: str  # when it was made (its card), or when its file was written, YYYY-MM-DD HH:MM
    etalons: int  # how many classes of sound have an etalon of their own
    letters: str  # the letters it knows
    info: dict  # its card: hours, rows, speakers, source, licence, check, sha256 ... (may be nearly empty)
    removable: bool
    backup: str  # the bank that was there before it, if one is kept ("" if none)
    language: str = SERBIAN  # the code of its language ("sr" for the family that comes with the package)
    file_format: str = "etalon"  # "etalon", or "pickle" for a file written up to 0.1.3
    usable: bool = True
    problem: str = ""  # why it is not used, if it is not


class _Record(NamedTuple):
    """A bank found on the disk, before it is read."""

    name: str
    kind: str
    language: str
    path: str
    file_format: str
    made: str
    letters: dict
    card: dict
    etalons: int


# ------------------------------------------------------------------------------------------------
# small things
# ------------------------------------------------------------------------------------------------
def _use_letters(ids: dict[str, int]) -> None:
    """Make these the numbers of the letters (a bank only makes sense with its own numbers)."""
    LETTER_IDS.clear()
    LETTER_IDS.update(ids)


def _written(path: str) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))


def _alphabet(ids: dict[str, int]) -> str:
    return " ".join(letter for letter in ids if letter != "#")


def family(code: str) -> str:
    """The language a bank is kept under: 'sr' for every language that comes with the package."""
    code = str(code or "").strip().lower()
    return SERBIAN if code in BUILT_IN_LANGUAGES else code


def _in_words(language: str) -> str:
    return ", ".join(BUILT_IN_LANGUAGES) if language == SERBIAN else language


def _agrees(ids: dict[str, int], letters: dict[str, int]) -> bool:
    """May a bank with these letters be used beside banks whose letters are `ids`? It must number
    every letter they know the same way (its own further letters come after)."""
    return all(letters.get(letter) == number for letter, number in ids.items())


def _folders() -> list[str]:
    """Where bank files are looked for, in this order (the user's folder first)."""
    out = []
    for folder in (USER_DIR, os.path.join(DATA_DIR, "slaganje"), DATA_DIR):
        if folder not in out:
            out.append(folder)
    return out


def _save_pickle(path: str, content: dict) -> None:
    """A file of the old kind, written whole (only for the files that are of the old kind already)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as handle:
        pickle.dump(
            {**content, "lid": dict(LETTER_IDS), "npar": BANK_RUNS, "dim": BANK_DIM}, handle, protocol=4
        )
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------
# the names
# ------------------------------------------------------------------------------------------------
def check_name(name: str) -> str:
    """The name a bank may be called by, in lower case - or an error that says why not.

    A name is short: a letter, then letters, digits, - or _ (32 characters at most), e.g. sk or
    youtube-v2. It becomes a file name, so nothing else is let through. The names that mean
    something to Etalon already (sr, hr, bs, me, parliament, auto) cannot be taken.
    """
    name = str(name or "").strip().lower()
    if name in BUILT_IN_LANGUAGES:
        raise EtalonError(
            f"'{name}' comes with Etalon ({', '.join(BUILT_IN_LANGUAGES)} are laid with the bank of the "
            "parliament), so a bank called that would never be used. To make ONE MORE bank for these languages "
            f"give it a name of its own:  --lang {name} --name youtube-v1.   For another language give its own "
            "code, e.g.  --lang sk"
        )
    if name in RESERVED:
        raise EtalonError(f"'{name}' means something to Etalon already; choose another name")
    if not _CODE.fullmatch(name):
        raise EtalonError(
            f"'{name}' cannot be the name of a bank or the code of a language: a name is short, such as sk or "
            "youtube-v2 (a letter first, then letters, digits, - or _; 32 characters at most)"
        )
    return name


def check_code(code: str) -> str:
    """The code a NEW language may be called by (the same rule as for the name of a bank)."""
    return check_name(code)


# ------------------------------------------------------------------------------------------------
# what is on the disk
# ------------------------------------------------------------------------------------------------
def _records() -> list[_Record]:
    """Every bank on this disk, the parliament's first. Only the cards are read (and the old files,
    which have no card, whole)."""
    found: list[_Record] = []
    if os.path.isfile(BANK_FILE):
        if BANK_FILE.endswith(EXTENSION):
            card = read_card(BANK_FILE)
            found.append(_Record(PARLIAMENT, "built in", SERBIAN, BANK_FILE, "etalon", card.get("made") or _written(BANK_FILE), card.get("letters", {}), card, int(card.get("etalons", 0))))  # fmt: skip
        else:
            kept = read_old_pickle(BANK_FILE)
            if kept:
                found.append(_Record(PARLIAMENT, "built in", SERBIAN, BANK_FILE, "pickle", _written(BANK_FILE), kept["lid"], dict(_PARLIAMENT_CARD), int(kept["bank"][4])))  # fmt: skip
    more = read_old_pickle(MORE_BANKS_FILE)
    if more:
        for name, made in more.get("banks", {}).items():
            card = dict((more.get("info") or {}).get(name) or {})
            found.append(_Record(name, "more", SERBIAN, MORE_BANKS_FILE, "pickle", _written(MORE_BANKS_FILE), more.get("lid", {}), card, int(made[4])))  # fmt: skip
    seen = {record.name for record in found}
    for folder in _folders():
        for path in sorted(glob.glob(os.path.join(folder, "*" + EXTENSION))):
            name = os.path.basename(path)[: -len(EXTENSION)]
            if (
                os.path.abspath(path) == os.path.abspath(BANK_FILE)
                or name in seen
                or name in RESERVED
                or not _CODE.fullmatch(name)
            ):
                continue
            try:
                card = read_card(path)
            except EtalonError:
                continue  # not a bank file, whatever its name says
            language = family(card.get("language") or name)
            seen.add(name)
            found.append(_Record(name, "more", language, path, "etalon", card.get("made") or _written(path), card.get("letters", {}), card, int(card.get("etalons", 0))))  # fmt: skip
    for folder in _folders():  # a language's own bank, as Etalon up to 0.1.3 wrote it
        for path in sorted(glob.glob(os.path.join(folder, "bank_*.pkl"))):
            code = os.path.basename(path)[len("bank_") : -len(".pkl")]
            if code in seen or code in RESERVED or not _CODE.fullmatch(code):
                continue
            kept = read_old_pickle(path)
            if kept and "bank" in kept:
                seen.add(code)
                found.append(_Record(code, "more", code, path, "pickle", _written(path), kept.get("lid", {}), dict(kept.get("info") or {}), int(kept["bank"][4])))  # fmt: skip
    firsts = {id(_first_of(found, language)) for language in {record.language for record in found}}
    return [
        record._replace(kind="language") if id(record) in firsts and record.kind != "built in" else record
        for record in found
    ]


def _first_of(records: list[_Record], language: str) -> _Record | None:
    """The first bank of a language among these: the one that comes with Etalon, else the one made
    earliest (of two made in the same minute, the one called by the code of the language). The
    banks made after it were made beside it, so they number its letters as it does. For Serbian
    and its kin nothing but the parliament's bank is the first."""
    mine = [record for record in records if record.language == language]
    built_in = [record for record in mine if record.kind == "built in"]
    if built_in or language == SERBIAN or not mine:
        return built_in[0] if built_in else None
    return min(mine, key=lambda record: (record.made, record.name != language, record.name))


def _in_use(records: list[_Record]) -> dict[str, str]:
    """name -> why it is NOT used ('' = it is used). The banks of a language are taken in the order
    they were made, its first bank first; one that numbers the letters otherwise is left out."""
    verdict: dict[str, str] = {}
    for language in {record.language for record in records}:
        mine = [record for record in records if record.language == language]
        first = [record for record in mine if record.kind in ("built in", "language")]
        if not first:
            for record in mine:
                verdict[record.name] = f"the bank '{PARLIAMENT}' it was made beside is not on this disk"
            continue
        ids = dict(first[0].letters)
        verdict[first[0].name] = ""
        for record in sorted((r for r in mine if r is not first[0]), key=lambda r: (r.made, r.name)):
            if _agrees(ids, record.letters):
                ids.update(record.letters)
                verdict[record.name] = ""
            else:
                verdict[record.name] = (
                    "it numbers its letters otherwise than the banks it would be used with (it was made beside other banks)"
                )
    return verdict


def _read(record: _Record) -> tuple[Bank, dict[str, int]]:
    """The bank of a record and the numbers of its letters."""
    if record.file_format == "etalon":
        bank, letters, _ = read_bank_file(record.path)
        return bank, letters
    kept = read_old_pickle(record.path)
    if not kept:
        raise EtalonError(f"{record.path} cannot be read any more")
    made = kept["banks"][record.name] if "banks" in kept else kept["bank"]
    return Bank(*made), dict(kept["lid"])


# ------------------------------------------------------------------------------------------------
# the bank of the parliament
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
_loaded: dict[str, tuple[dict[str, Bank], dict[str, int]]] = (
    {}
)  # language -> (its banks by name, the letters of them all)


def forget() -> None:
    """The banks are read from the disk again the next time they are needed (one was added or removed)."""
    _loaded.clear()


def bank() -> Bank:
    """The bank of the parliament: read from disk, or made once (about a minute) and kept."""
    if _parliament:
        _use_letters(_parliament_ids)
        return _parliament[0]
    if os.path.isfile(BANK_FILE) and BANK_FILE.endswith(EXTENSION):
        made, letters, _ = read_bank_file(BANK_FILE)
    else:
        kept = read_old_pickle(BANK_FILE)
        made, letters = (Bank(*kept["bank"]), dict(kept["lid"])) if kept else (None, {})
    if made is None:
        if not (os.path.isfile(PARLIAMENT_ROWS_FILE) and os.path.isfile(PARLIAMENT_LESSONS_FILE)):
            raise EtalonError(
                f"neither the bank ({BANK_FILE}) nor what it is made of "
                f"(sound_bank10.npy, lessons10.pkl) is in {DATA_DIR}"
            )
        _use_letters({"#": 0})
        made = _parliament_sums().bank()
        letters = dict(LETTER_IDS)
        if BANK_FILE.endswith(EXTENSION):
            write_bank_file(
                BANK_FILE, made, letters, {**_PARLIAMENT_CARD, "made": time.strftime("%Y-%m-%d %H:%M")}
            )
        else:
            _save_pickle(BANK_FILE, {"bank": tuple(made)})
    _use_letters(letters)
    _parliament_ids.clear()
    _parliament_ids.update(letters)
    _parliament.append(made)
    return made


# ------------------------------------------------------------------------------------------------
# the banks of a language, ready for use
# ------------------------------------------------------------------------------------------------
def banks_of(code: str) -> dict[str, Bank]:
    """Every bank that can be used for a language, by name, its first bank first; and the letters of
    them all become the letters in use. For the languages that come with the package: the
    parliament's, then any made beside it."""
    language = family(code)
    if language not in _loaded:
        records = [record for record in _records() if record.language == language]
        left_out = _in_use(records)
        found: dict[str, Bank] = {}
        ids: dict[str, int] = {}
        if language == SERBIAN:
            found[PARLIAMENT] = bank()  # made, if it is not there yet
            ids = dict(LETTER_IDS)
        ordered = sorted(records, key=lambda r: (r.kind == "more", r.made, r.name))
        for record in ordered:
            if record.name in found or left_out.get(record.name, "?"):
                continue
            made, letters = _read(record)
            found[record.name] = made
            ids.update(letters)
        if not found:
            raise EtalonError(
                f"there is no bank for the language '{language}'. Make one from speech of that language "
                f"with known letter times:  etalon bank OWNER/NAME --lang {language} "
                "--audio_column audio --letters_column letters      (the banks there are:  etalon banks)"
            )
        _loaded[language] = (found, ids)
    found, ids = _loaded[language]
    _use_letters(ids)
    return found


def banks() -> dict[str, Bank]:
    """Every bank for Serbian and its kin: 'parliament', and any made beside it."""
    return banks_of(SERBIAN)


def load_language_bank(code: str) -> Bank:
    """The first bank of a language, and the letters of its banks become the letters in use."""
    return next(iter(banks_of(code).values()))


# ------------------------------------------------------------------------------------------------
# keeping a bank
# ------------------------------------------------------------------------------------------------
def bank_file(name: str) -> str:
    """The file of the bank of this name if there is one, else ''."""
    for record in _records():
        if record.name == name:
            return record.path
    return ""


def bank_of_language_exists(code: str) -> str:
    """The file of the bank called `code` if there is one, else '' (the name of 0.1.3 for `bank_file`)."""
    return bank_file(str(code or "").strip().lower())


def language_bank_file(code: str) -> str:
    """Where the bank of a language is kept, or would be written."""
    return bank_file(code) or os.path.join(USER_DIR, code + EXTENSION)


def _make_room(name: str, overwrite: bool) -> str:
    """The path NAME.etalon in the user's folder, free to be written: a bank of that name that is
    there is an error, or - with `overwrite` - is put aside as .bak (taken out of the shared file
    of old banks, if that is where it was)."""
    path = os.path.join(USER_DIR, name + EXTENSION)
    there = next((record for record in _records() if record.name == name), None)
    if there is not None and not overwrite:
        raise EtalonError(
            f"there is a bank called '{name}' already ({there.path}, made {there.made}). To replace it, say so: "
            "--overwrite (the old one is then kept as a .bak file). To keep both, give the new one another "
            "name - a bank that changes gets a new number: youtube-v1, youtube-v2 ..."
        )
    if there is not None:
        if there.path == MORE_BANKS_FILE:
            _take_out_of_shared_file(name)
        else:
            os.replace(there.path, there.path + ".bak")
    return path


def save_bank(name: str, made: Bank, language: str, info: dict | None = None, overwrite: bool = False) -> str:
    """Keep a bank as NAME.etalon in the user's folder, with the numbers of its letters (the ones in
    use now) and what is known of it. Returns the file.

    A bank that is already there is not replaced unless `overwrite` says so; when it is, the old one
    is kept beside the new one as a .bak file (one step back, no more).
    """
    name = check_name(name)
    path = _make_room(name, overwrite)
    card = {
        "name": name,
        "language": family(language),
        "made": time.strftime("%Y-%m-%d %H:%M"),
        **dict(info or {}),
    }
    write_bank_file(path, made, dict(LETTER_IDS), card)
    forget()
    return path


def save_language_bank(code: str, made: Bank, info: dict | None = None, overwrite: bool = False) -> str:
    """Keep the bank a language is named by (the bank 'sk' of the language sk)."""
    return save_bank(code, made, code, info, overwrite)


def import_bank(source: str, overwrite: bool = False) -> str:
    """Take a .etalon file from anywhere into the user's folder, under the name its card gives.

    The file is read in full first: a file that is no bank, was written with other settings, or
    does not give its own SHA-256 is refused and nothing is kept.
    """
    _, _, card = read_bank_file(source)
    name = check_name(card.get("name") or os.path.basename(source)[: -len(EXTENSION)])
    path = _make_room(name, overwrite)
    os.makedirs(USER_DIR, exist_ok=True)
    shutil.copyfile(source, path + ".tmp")
    os.replace(path + ".tmp", path)
    forget()
    return path


def convert_bank(name: str) -> str:
    """A bank kept in a file of the old kind (a pickle) is written again as NAME.etalon; the old
    file is kept as .bak. Returns the new file."""
    name = str(name or "").strip().lower()
    record = next((r for r in _records() if r.name == name), None)
    if record is None:
        raise EtalonError(f"there is no bank called '{name}' on this disk (the names:  etalon banks)")
    if record.kind == "built in":
        raise EtalonError("the bank of the parliament comes with Etalon as it is")
    if record.file_format == "etalon":
        raise EtalonError(f"'{name}' is a .etalon file already ({record.path})")
    made, letters = _read(record)
    path = os.path.join(USER_DIR, name + EXTENSION)
    card = {"name": name, "language": record.language, "made": record.made, **record.card}
    write_bank_file(path, made, letters, card)
    if record.path == MORE_BANKS_FILE:
        _take_out_of_shared_file(name)
    else:
        os.replace(record.path, record.path + ".bak")
    forget()
    return path


# ------------------------------------------------------------------------------------------------
# listing and removing
# ------------------------------------------------------------------------------------------------
def _of_the_package(path: str) -> bool:
    """Does this bank file lie in the package itself (the Slovenian and the Czech bank do)? Such a bank stays."""
    return os.path.dirname(os.path.abspath(path)) == os.path.abspath(BUNDLED_DATA_DIR)


def list_banks() -> list[BankInfo]:
    """Every bank on this disk: the parliament's first, then the others.

    The files are only looked at: nothing that is in use (the letters, the banks in memory) is
    touched, so this may be called while something is being laid.
    """
    records = _records()
    left_out = _in_use(records)
    out = []
    for record in records:
        backup = (
            record.path + ".bak" if record.kind != "built in" and os.path.isfile(record.path + ".bak") else ""
        )
        out.append(
            BankInfo(
                record.name, record.kind, _in_words(record.language), record.path, record.made, record.etalons,
                _alphabet(record.letters), dict(record.card),
                record.kind != "built in" and not _of_the_package(record.path), backup, record.language,
                record.file_format, not left_out.get(record.name, ""), left_out.get(record.name, ""),
            )  # fmt: skip
        )
    return out


def _take_out_of_shared_file(name: str) -> None:
    """One of several old banks kept in one file is taken out of it; the file as it was is kept as .bak."""
    with open(MORE_BANKS_FILE, "rb") as handle:
        kept = pickle.load(handle)
    with open(MORE_BANKS_FILE + ".bak", "wb") as handle:
        pickle.dump(kept, handle, protocol=4)
    kept["banks"] = {other: made for other, made in kept["banks"].items() if other != name}
    if kept["banks"]:
        tmp = MORE_BANKS_FILE + ".tmp"
        with open(tmp, "wb") as handle:
            pickle.dump(kept, handle, protocol=4)
        os.replace(tmp, MORE_BANKS_FILE)
    else:
        os.remove(MORE_BANKS_FILE)


def remove_bank(name: str) -> str:
    """Remove a bank from this disk; returns the file it was in.

    Its file is deleted (and the .bak kept beside it, if any). An old bank that shares its file
    with others is taken out of that file, and the file as it was is kept as .bak. The bank that
    comes with the package cannot be removed.
    """
    name = str(name or "").strip().lower()
    if name == PARLIAMENT or name in BUILT_IN_LANGUAGES:
        raise EtalonError(
            f"the bank of the parliament comes with Etalon and is what {', '.join(BUILT_IN_LANGUAGES)} are laid "
            "with: it cannot be removed"
        )
    records = _records()
    record = next((r for r in records if r.name == name), None)
    if record is None:
        others = ", ".join(r.name for r in records if r.kind != "built in") or "none"
        raise EtalonError(
            f"there is no bank called '{name}' on this disk. The banks that can be removed: {others}"
        )
    if _of_the_package(record.path):
        raise EtalonError(
            f"the bank '{name}' comes with Etalon: it cannot be removed. A bank of your own for the same "
            "language is used beside it, or instead of it when asked for by name (--bank)"
        )
    if record.path == MORE_BANKS_FILE:
        _take_out_of_shared_file(name)
    else:
        os.remove(record.path)
        if os.path.isfile(record.path + ".bak"):
            os.remove(record.path + ".bak")
    forget()
    return record.path
