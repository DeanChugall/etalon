"""What a bank of sounds is, and how one is made.

From speech whose letter times are known: the mean row of every HALF of a letter together with its
neighbour - the first half with the letter before it, the second half with the letter after it. The
rows are first turned into `BANK_DIM` numbers that pull the sounds apart (a linear discriminant
projection).
"""

from __future__ import annotations

import hashlib
from typing import Callable, Iterable, NamedTuple, Sequence

import numpy as np

from ..audio.features import with_context
from ..config import BANK_DIM, FRAME_DIM, MAX_LETTERS, MIN_ROWS_PER_ETALON, SILENCE

# letter -> its number. 0 is "nothing": the edge of a run, or a letter the bank has never seen.
LETTER_IDS: dict[str, int] = {"#": 0}

# A letter with the rows it sounds in: (letter, first row, row after the last).
TimedLetter = tuple[str, int, int]


class Bank(NamedTuple):
    """Everything needed to score a row against a class of sound."""

    mean: np.ndarray  # the middle of all rows (FRAME_DIM)
    projection: np.ndarray  # FRAME_DIM x BANK_DIM
    alone: np.ndarray  # the etalon of every half of a letter on its own
    with_neighbour: np.ndarray  # the etalon of every half of a letter with its neighbour
    n_etalons: int  # how many classes got an etalon of their own


def letter_id(letter: str) -> int:
    """The number of a letter; a new letter gets the next free number (while making a bank)."""
    if letter not in LETTER_IDS:
        if len(LETTER_IDS) >= MAX_LETTERS:
            return 0
        LETTER_IDS[letter] = len(LETTER_IDS)
    return LETTER_IDS[letter]


def is_held_out_speaker(speaker) -> bool:
    """One speaker in eight is kept aside for the tests of the ear and never enters a bank."""
    return int(hashlib.sha1(("e4" + str(speaker)).encode()).hexdigest(), 16) % 8 == 0


def timed_letters(run: dict) -> list[TimedLetter]:
    """The letters of a run of the lessons with their rows (the lessons keep rows of 20 ms)."""
    letters = []
    start = 0
    spans = run["spans"]
    for word in run["words"].split():
        stop = start + len(word)
        if stop > len(spans):
            break
        for k in range(start, stop):
            first_row = int(round(2 * spans[k][0] - 1))
            after_last = int(round(2 * spans[k][1] - 1))
            letters.append((word[k - start], first_row, after_last))
        start = stop
    return letters


def class_of_every_row(n_rows: int, letters: Sequence[TimedLetter], learn: bool = True) -> np.ndarray:
    """The class of sound of every row of a run whose letter times are known.

    The first half of a letter belongs to the class "this letter after the previous one", the second
    half to "this letter before the next one"; a row no letter covers is silence. With `learn` a
    letter never seen before gets a number; without it, it counts as "nothing".
    """
    labels = np.full(n_rows, SILENCE, int)
    if learn:
        ids = [letter_id(letter) for letter, _, _ in letters]
    else:
        ids = [LETTER_IDS.get(letter, 0) for letter, _, _ in letters]
    for k, (_, first, after_last) in enumerate(letters):
        first = max(0, first)
        after_last = min(n_rows, after_last)
        if after_last <= first:
            continue
        half = first + max(1, (after_last - first + 1) // 2)
        previous = ids[k - 1] if k > 0 else 0
        following = ids[k + 1] if k + 1 < len(ids) else 0
        labels[first:half] = previous * MAX_LETTERS + ids[k]
        labels[half:after_last] = MAX_LETTERS * MAX_LETTERS + following * MAX_LETTERS + ids[k]
    return labels


def fit_of_known_times(bank_: "Bank", rows_: np.ndarray, letters: Sequence[TimedLetter]) -> float:
    """How well rows fit the sounds their letters say they are (a sum over the rows; no path is sought)."""
    labels = class_of_every_row(len(rows_), letters, learn=False)
    etalons = np.where(
        (labels == SILENCE)[:, None], bank_.alone[-1], bank_.with_neighbour[np.minimum(labels, SILENCE - 1)]
    )
    projected = (
        with_context(np.asarray(rows_, np.float32)).astype(np.float64) - bank_.mean
    ) @ bank_.projection
    return float(
        (projected * etalons).sum() - 0.5 * (etalons * etalons).sum() - 0.5 * (projected * projected).sum()
    )


class Sums:
    """What a bank is made of: the sums of the rows of every class. Sums can be added and weighed."""

    def __init__(self) -> None:
        self.class_sum = np.zeros((SILENCE + 1, FRAME_DIM))
        self.class_count = np.zeros(SILENCE + 1)
        self.scatter = np.zeros((FRAME_DIM, FRAME_DIM))
        self.total = np.zeros(FRAME_DIM)
        self.n_rows = 0

    def add(self, rows_: np.ndarray, letters: Sequence[TimedLetter]) -> None:
        """Add one run: its rows and its letters with their rows."""
        n = len(rows_)
        if n < 8:
            return
        labels = class_of_every_row(n, letters)
        frames = with_context(np.asarray(rows_, np.float32)).astype(np.float64)
        np.add.at(self.class_sum, labels, frames)
        self.class_count += np.bincount(labels, minlength=SILENCE + 1)
        self.scatter += frames.T @ frames
        self.total += frames.sum(0)
        self.n_rows += n

    def scaled(self, weight: float) -> "Sums":
        """These sums, counted `weight` times."""
        out = Sums()
        out.class_sum = self.class_sum * weight
        out.class_count = self.class_count * weight
        out.scatter = self.scatter * weight
        out.total = self.total * weight
        out.n_rows = self.n_rows * weight
        return out

    def plus(self, other: "Sums") -> "Sums":
        """These sums and the other ones together."""
        out = Sums()
        out.class_sum = self.class_sum + other.class_sum
        out.class_count = self.class_count + other.class_count
        out.scatter = self.scatter + other.scatter
        out.total = self.total + other.total
        out.n_rows = self.n_rows + other.n_rows
        return out

    def bank(self) -> Bank:
        """Turn the sums into a bank."""
        n_alone = 2 * MAX_LETTERS + 1
        # the class of a half of a letter WITHOUT its neighbour (the last one is silence)
        alone_of = (np.arange(SILENCE) // (MAX_LETTERS * MAX_LETTERS)) * MAX_LETTERS + np.arange(
            SILENCE
        ) % MAX_LETTERS
        alone_sum = np.zeros((n_alone, FRAME_DIM))
        alone_count = np.zeros(n_alone)
        np.add.at(alone_sum, alone_of, self.class_sum[:SILENCE])
        np.add.at(alone_count, alone_of, self.class_count[:SILENCE])
        alone_sum[-1] = self.class_sum[SILENCE]
        alone_count[-1] = self.class_count[SILENCE]

        seen = alone_count > 0
        class_means = alone_sum[seen] / alone_count[seen, None]
        mean = self.total / self.n_rows
        within = (self.scatter - (class_means * alone_count[seen, None]).T @ class_means) / self.n_rows
        centred = class_means - mean
        between = (centred * alone_count[seen, None]).T @ centred / self.n_rows
        within += np.eye(FRAME_DIM) * 1e-3 * np.trace(within) / FRAME_DIM

        # the directions in which the classes lie furthest apart for their own spread
        eigenvalues, eigenvectors = np.linalg.eigh(within)
        whiten = eigenvectors / np.sqrt(np.maximum(eigenvalues, 1e-12))
        _, directions = np.linalg.eigh(whiten.T @ between @ whiten)
        projection = whiten @ directions[:, ::-1][:, : min(BANK_DIM, int(seen.sum()) - 1)]

        alone = np.zeros((n_alone, projection.shape[1]))
        alone[seen] = centred @ projection
        enough = self.class_count[:SILENCE] >= MIN_ROWS_PER_ETALON
        with_neighbour = alone[alone_of].copy()
        with_neighbour[enough] = (
            self.class_sum[:SILENCE][enough] / self.class_count[:SILENCE][enough, None] - mean
        ) @ projection
        return Bank(mean, projection, alone, with_neighbour, int(enough.sum()))


def make_sums(
    runs: Iterable[tuple[np.ndarray, Sequence[TimedLetter]]],
    on_run: Callable[[int], None] | None = None,
) -> Sums:
    """The sums of an iterable of (rows of a run, its letters with their rows)."""
    sums = Sums()
    for index, (rows_, letters) in enumerate(runs):
        sums.add(rows_, letters)
        if on_run:
            on_run(index)
    return sums


def make_bank(
    runs: Iterable[tuple[np.ndarray, Sequence[TimedLetter]]],
    on_run: Callable[[int], None] | None = None,
) -> Bank:
    """A bank from speech with known letter times - the way to add another language."""
    return make_sums(runs, on_run).bank()
