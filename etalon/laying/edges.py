"""TRIALS, off unless asked for: the END of a word found in another way. One at a time:

    ETALON_END=fall     the end is moved to where the high tones fall (below; `end_by_fall`)
    ETALON_END=pause    the last letter of a word may also sound as it does before a pause
                        (in path.py, `lay(..., pause_ends=True)`): the bank knows "this letter
                        before nothing" from the ends of the runs it was made of, and the path
                        takes it wherever it fits better than "this letter before the next word"
    anything else, or nothing: off - Etalon as it is

--- fall ---------------------------------------------------------------------------------------

The path puts the end of a word where its last letter stops fitting the bank. A voice does not
stop at once: it dies away, and the high tones (the second and third formant) go first. The rule
of the phoneticians is that a vowel ends where those high tones fall, not where the last hum does.

`end_by_fall` moves the end of a word, by at most `REACH` rows, to the row where the loudness of
the bands above 1 kHz falls half way from what the end of the word had to the lowest it gets
nearby. ONLY an end with a pause after it is looked at: the path left at least one row of silence
between the word and the next one, or the word is the last. Where the next word follows in one
breath the path is left alone - there the two words share one edge, and no pause tells them apart.
Where the high tones do not fall nothing is moved either. The start of a word is never moved, and
an end never passes the start of the next word.
"""

from __future__ import annotations

import os

import numpy as np

from ..audio.features import FILTERBANKS, _mel_to_hz, _hz_to_mel, power
from ..config import BAND_HIGH_HZ, BAND_LOW_HZ, N_BANDS
from .path import Laid

REACH = 4  # rows (10 ms each) an end may be moved, either way
_BEFORE = 8  # the rows of the end of the word in which its high tones are looked for
_MIN_FALL = 1.0  # in log loudness (about 4 dB): a smaller fall is no fall
_HIGH_FROM_HZ = 1000.0

_centres = _mel_to_hz(np.linspace(_hz_to_mel(BAND_LOW_HZ), _hz_to_mel(BAND_HIGH_HZ), N_BANDS + 2))[1:-1]
_HIGH = _centres >= _HIGH_FROM_HZ


def end_mode() -> str:
    """What ETALON_END asks for: "fall", "pause" or "" (off)."""
    mode = (os.environ.get("ETALON_END") or "").strip().lower()
    return mode if mode in ("fall", "pause") else ""


def high_tones(samples, slide_index: int) -> np.ndarray:
    """The log loudness of the bands above 1 kHz, one number for every row."""
    log_bands = np.log(power(samples) @ FILTERBANKS[slide_index].T + 1.0)
    return log_bands[:, _HIGH].mean(1)


def fall_near(high: np.ndarray, start: int, end: int, limit: int) -> int:
    """Where a word laid on the rows start..end-1 ends by the fall of its high tones.

    `limit` is the first row the end may not pass (the start of the next word, or the last row).
    Returns `end` itself when there is no fall near it.
    """
    n = len(high)
    low_row, high_row = max(start + 1, end - REACH), min(limit, n, end + REACH)
    if high_row <= low_row:
        return end
    top = float(high[max(start, end - _BEFORE) : max(start + 1, end)].max())
    lowest = low_row + int(np.argmin(high[low_row : min(high_row + 1, n)]))
    bottom = float(high[lowest])
    if top - bottom < _MIN_FALL:
        return end
    half_way = 0.5 * (top + bottom)
    row = lowest
    while row > low_row and high[row - 1] < half_way:
        row -= 1  # back to the first row of the fall that is under half way
    return int(min(max(row, start + 1), limit))


def end_by_fall(laid: Laid, samples, slide_index: int) -> Laid:
    """The same laying with the end of every word (and of its last letter) moved to the fall."""
    high = high_tones(samples, slide_index)
    words = list(laid.words)
    letters = [list(word) for word in laid.letters]
    for k, (start, end) in enumerate(words):
        limit = words[k + 1][0] if k + 1 < len(words) else len(high)
        if limit <= end:
            continue  # the next word follows in one breath
        last_letter, first_of_last, _ = letters[k][-1]
        moved = fall_near(high, max(start, first_of_last), end, limit)
        if moved != end:
            words[k] = (start, moved)
            letters[k][-1] = (last_letter, first_of_last, moved)
    return Laid(laid.fit, words, letters, laid.row_fit)
