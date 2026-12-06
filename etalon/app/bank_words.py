"""A bank said in words: the lines the command line and the page both show for it."""

from __future__ import annotations

import os

from ..config import BUNDLED_DATA_DIR, PARLIAMENT
from ..dataset.bank_check import check_in_words
from ..soundbank import BankInfo


def what_it_is(entry: BankInfo) -> str:
    """What kind of bank it is and how it is asked for."""
    if entry.kind == "built in":
        return f"comes with Etalon · lays {entry.languages}"
    if entry.kind == "more":
        beside = entry.info.get("beside") or (PARLIAMENT if entry.language == "sr" else "")
        return (
            f"one more bank for {entry.languages}"
            + (f", made beside '{beside}'" if beside else "")
            + f" · --lang {entry.language} --bank {entry.name}"
        )
    if os.path.dirname(os.path.abspath(entry.path)) == os.path.abspath(BUNDLED_DATA_DIR):
        return f"comes with Etalon · --lang {entry.language}"
    return f"the first bank of a language you added · --lang {entry.language}"


def facts(entry: BankInfo) -> str:
    """How big it is and what it was made from."""
    card = entry.info
    out = [f"{entry.etalons} etalons", f"made {entry.made}"]
    if card.get("hours"):
        out.append(
            f"{card['hours']:g} hours of speech" + (f" in {card['rows']} rows" if card.get("rows") else "")
        )
    if card.get("speakers"):
        out.append(f"{card['speakers']} speakers")
    if card.get("source"):
        out.append(f"from {card['source']}")
    return " · ".join(out)


def licence(entry: BankInfo) -> str:
    return str(entry.info.get("licence") or "")


def note(entry: BankInfo) -> str:
    """What its maker wrote down about it (how it was measured, what it is good for)."""
    return str(entry.info.get("note") or "")


def check(entry: BankInfo) -> str:
    """Its check in words ('' for the bank that comes with Etalon and for banks with no check kept)."""
    if entry.kind == "built in" or (entry.file_format == "pickle" and not entry.info.get("check")):
        return ""
    return check_in_words(entry.info.get("check"))


def kept_as(entry: BankInfo) -> str:
    """The file format, and its fingerprint if it has one."""
    if entry.kind == "built in":
        sha = str(entry.info.get("sha256") or "")
        return "comes with the package" + (f" · SHA-256 {sha[:16]}…" if sha else "")
    if entry.file_format == "pickle":
        return (
            "a file of the old kind (pickle): `etalon banks convert "
            + entry.name
            + "` writes it as a .etalon file"
        )
    sha = str(entry.info.get("sha256") or "")
    return ".etalon file" + (f" · SHA-256 {sha[:16]}…" if sha else "")
