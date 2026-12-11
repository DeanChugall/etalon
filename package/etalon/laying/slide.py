"""Step 4 - the slide: which of the 9 slides a recording or a piece is laid in.

People's voices differ; a slide moves the bands of a speaker towards a standard voice. A recording
with one voice needs one slide. A recording in which several people talk needs one per piece.
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from ..soundbank import Bank
from ..config import DEFAULT_SLIDE, SLIDES
from ..audio.features import power, rows_from_power
from .path import Laid, lay

MODES = ("auto", "video", "piece")
_MIN_WORDS = 4  # a piece with fewer words is not laid at all
_MIN_WORDS_TO_JUDGE = 8  # a piece must have this many words for its pick of a slide to be trusted
_ONE_VOICE_SHARE = 0.85  # this share of the speech on one slide or the one beside it = one voice


def slide_mode() -> str:
    """How the slide is chosen when the caller does not say: ETALON_SLIDE, else 'auto'.

    auto   Etalon decides: one voice -> one slide for the recording; several -> one per piece.
    video  one slide for the whole recording (the fastest).
    piece  every piece its own slide, whatever the recording is.
    (EP_SLIDE, the older name of the variable, is read too.)
    """
    mode = (os.environ.get("ETALON_SLIDE") or os.environ.get("EP_SLIDE") or "auto").strip().lower()
    return mode if mode in MODES else "auto"


def lay_on_every_slide(bank: Bank, piece: dict) -> list[Laid] | None:
    """One piece laid in each of the 9 slides, or None if it cannot be laid in one of them."""
    spectrum = power(piece["x"])
    laid = []
    for slide_index in range(len(SLIDES)):
        result = lay(bank, rows_from_power(spectrum, slide_index), piece["lay"])
        if result is None:
            return None
        laid.append(result)
    return laid


def slide_of_first_pieces(bank: Bank, pieces: Sequence[dict], n: int = 8) -> int:
    """The slide in which the first `n` pieces with text fit best, taken together."""
    total = np.zeros(len(SLIDES))
    n_rows = 0
    for piece in [p for p in pieces if len(p.get("lay") or []) >= _MIN_WORDS][:n]:
        laid = lay_on_every_slide(bank, piece)
        if laid is not None:
            rows_in_piece = len(laid[0].row_fit)
            total += np.array([result.fit * rows_in_piece for result in laid])
            n_rows += rows_in_piece
    return int(np.argmax(total)) if n_rows else DEFAULT_SLIDE


def one_voice(bank: Bank, pieces: Sequence[dict], n: int = 30) -> tuple[int | None, np.ndarray]:
    """Is this recording one voice?

    `n` pieces spread over the whole recording each pick the slide that fits them best. If 85 % of
    that speech lies on one slide or the one beside it, the recording is one voice and gets ONE
    slide - the best one for those pieces together. Otherwise several people talk in it.

    Returns (the slide, or None for several voices; how many pieces picked which slide).
    """
    sample = [p for p in pieces if len(p.get("lay") or []) >= _MIN_WORDS_TO_JUDGE]
    if len(sample) < 10:
        sample = [p for p in pieces if len(p.get("lay") or []) >= _MIN_WORDS]
    if sample:
        spread = np.linspace(0, len(sample) - 1, min(n, len(sample))).astype(int).tolist()
        sample = [sample[i] for i in sorted(set(spread))]

    fits = []
    lengths = []
    for index, piece in enumerate(sample):
        laid = lay_on_every_slide(bank, piece)
        print(f"\r    Etalon: one voice or several? piece {index + 1}/{len(sample)}   ", end="", flush=True)
        if laid is not None:
            fits.append([result.fit for result in laid])
            lengths.append(len(piece["x"]))
    if sample:
        print("\r" + " " * 60 + "\r", end="", flush=True)
    if len(fits) < 4:
        return slide_of_first_pieces(bank, pieces), np.zeros(len(SLIDES), int)

    fits_ = np.array(fits)
    lengths_ = np.array(lengths, float)
    picked = fits_.argmax(1)
    weight = lengths_ / lengths_.sum()
    share_near = np.array([weight[np.abs(picked - k) <= 1].sum() for k in range(len(SLIDES))])
    centre = int(share_near.argmax())
    histogram = np.bincount(picked, minlength=len(SLIDES))
    if share_near[centre] < _ONE_VOICE_SHARE:
        return None, histogram
    total = (fits_ * lengths_[:, None]).sum(0)
    near_centre = [k for k in range(len(SLIDES)) if abs(k - centre) <= 1]
    return int(max(near_centre, key=lambda k: total[k])), histogram
