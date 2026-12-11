"""Whole numbers as they are said, in their basic form (cases and ordinals are not known here)."""

from __future__ import annotations

from typing import Callable, NamedTuple

_UNITS = (
    "nula jedan dva tri četiri pet šest sedam osam devet deset jedanaest dvanaest trinaest "
    "četrnaest petnaest šesnaest sedamnaest osamnaest devetnaest"
).split()
_TENS = "dvadeset trideset četrdeset pedeset šezdeset sedamdeset osamdeset devedeset".split()


class _Words(NamedTuple):
    hundreds: list[str]
    two_feminine: str  # "dve hiljade" / "dvije tisuće"
    one_thousand: str  # 1000
    thousands_few: str  # after 2, 3, 4
    thousands_many: str  # after 5 and more, and after 1 in 21, 31 ...


_SERBIAN = _Words(
    "sto dvesta trista četiristo petsto šeststo sedamsto osamsto devetsto".split(),
    "dve",
    "hiljadu",
    "hiljade",
    "hiljada",
)
_IJEKAVIAN = _Words(
    "sto dvjesta trista četiristo petsto šeststo sedamsto osamsto devetsto".split(),
    "dvije",
    "hiljadu",
    "hiljade",
    "hiljada",
)
_CROATIAN = _Words(
    "sto dvjesto tristo četiristo petsto šesto sedamsto osamsto devetsto".split(),
    "dvije",
    "tisuću",
    "tisuće",
    "tisuća",
)


def _say(n: int, words: _Words) -> str:
    if n < 20:
        return _UNITS[n]
    if n < 100:
        return _TENS[n // 10 - 2] + (" " + _UNITS[n % 10] if n % 10 else "")
    if n < 1000:
        return words.hundreds[n // 100 - 1] + (" " + _say(n % 100, words) if n % 100 else "")
    if n < 1000000:
        thousands = n // 1000
        count = _say(thousands, words)
        if thousands % 10 == 2 and thousands % 100 != 12:
            count = count[:-3] + words.two_feminine  # "dva" -> "dve"
        elif thousands % 10 == 1 and thousands % 100 != 11:
            count = count[:-5] + "jedna"  # "jedan" -> "jedna"
        if thousands == 1:
            head = words.one_thousand
        elif thousands % 10 in (2, 3, 4) and thousands % 100 not in (12, 13, 14):
            head = count + " " + words.thousands_few
        else:
            head = count + " " + words.thousands_many
        return head + (" " + _say(n % 1000, words) if n % 1000 else "")
    return " ".join(_UNITS[int(digit)] for digit in str(n))


def serbian(n: int) -> str:
    """14 -> "četrnaest", 2014 -> "dve hiljade četrnaest"."""
    return _say(n, _SERBIAN)


def ijekavian(n: int) -> str:
    """Bosnian and Montenegrin: 2200 -> "dvije hiljade dvjesta"."""
    return _say(n, _IJEKAVIAN)


def croatian(n: int) -> str:
    """2014 -> "dvije tisuće četrnaest"."""
    return _say(n, _CROATIAN)


NumberReader = Callable[[int], str]
