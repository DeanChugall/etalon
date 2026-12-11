"""The languages Etalon can lay.

A language is: the letters a word is reduced to, how a number written in digits is said, and a bank
of sounds. Serbian, Croatian, Bosnian and Montenegrin share their letters and their sounds, so they
share the bank of the Serbian parliament. Slovenian has a bank of its own, which comes with the
package since 0.2.0, and so has Czech since 0.3.0. Measured on Serbian, Croatian, Slovenian and
Czech (see MEASURED).

Any other language whose words are said the way they are written needs only a bank of its own,
made once from speech with known letter times:

    etalon bank OWNER/NAME --lang sk --audio_column audio --letters_column letters

After that `--lang sk` works everywhere. Its letters are the ones its bank has seen. Numbers written
in digits are read out if the package `num2words` is installed and knows the language; otherwise
they are dropped, and must be written as words.
"""

from __future__ import annotations

import os
import re
from typing import NamedTuple

from ..config import BUILT_IN_LANGUAGES, LANGUAGE_NAMES

from . import numbers
from ..soundbank import LETTER_IDS, Bank, banks as serbian_banks, banks_of

DEFAULT_LANGUAGE = "sr"
_SOUTH_SLAVIC_LETTERS = "a-zčćžšđ"


class Language(NamedTuple):
    code: str
    name: str
    letters: str  # a regular-expression character class
    number: numbers.NumberReader | None  # None: digits cannot be read out
    shares_serbian_bank: bool


BUILT_IN = {
    "sr": Language("sr", "Serbian", _SOUTH_SLAVIC_LETTERS, numbers.serbian, True),
    "hr": Language("hr", "Croatian", _SOUTH_SLAVIC_LETTERS, numbers.croatian, True),
    "bs": Language("bs", "Bosnian", _SOUTH_SLAVIC_LETTERS, numbers.ijekavian, True),
    "me": Language("me", "Montenegrin", _SOUTH_SLAVIC_LETTERS, numbers.ijekavian, True),
}

# The languages whose accuracy was measured against the word times of another aligner.
MEASURED = ("sr", "hr", "sl", "cs")

assert tuple(BUILT_IN) == BUILT_IN_LANGUAGES  # config.py names them too, for the bank files

_current = [BUILT_IN[DEFAULT_LANGUAGE]]


def language() -> Language:
    """The language in use."""
    return _current[0]


def use_language(code: str | None = None) -> dict[str, Bank]:
    """Switch to a language and return its banks, by name.

    `code`: the argument; else ETALON_LANG of the environment; else Serbian.
    """
    code = (code or os.environ.get("ETALON_LANG") or DEFAULT_LANGUAGE).strip().lower()
    if code in BUILT_IN:
        _current[0] = BUILT_IN[code]
        return serbian_banks()
    own = banks_of(code)  # its own bank first, then any made beside it; sets the letters of them all
    alphabet = "".join(re.escape(letter) for letter in LETTER_IDS if letter != "#")
    _current[0] = Language(code, LANGUAGE_NAMES.get(code, code), alphabet, _number_reader(code), False)
    return own


def _number_reader(code: str) -> numbers.NumberReader | None:
    """A reader of numbers for a language Etalon has no table for: the package num2words.

    num2words is installed with Etalon and knows several dozen languages. For a language it does not
    know - or if it is missing, or a later version of it behaves otherwise - there is no reader:
    numbers written in digits are then dropped from the text and must be written as words. Etalon
    never stops because of it.
    """
    try:
        from num2words import num2words

        num2words(21, lang=code)
    except Exception:  # not installed, or the language is not known to it
        return None

    def read(n: int) -> str:
        try:
            return str(num2words(n, lang=code))
        except Exception:  # a number this language's reader cannot say
            return ""

    return read


def default_bank(code: str | None = None) -> Bank:
    """The first bank of a language (for Serbian and its kin: the parliament's)."""
    return next(iter(use_language(code).values()))
