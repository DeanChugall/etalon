"""Step 2 - the bank of sounds.

From speech whose letter times are known, the mean row of every HALF of a letter together with its
neighbour: the first half with the letter before it, the second half with the letter after it. The
rows are first turned into `BANK_DIM` numbers that pull the sounds apart (a linear discriminant
projection). A bank is made once and then kept on disk.
"""

from __future__ import annotations

import hashlib
import os
import pickle
import random
import time
from typing import Callable, Iterable, NamedTuple, Sequence

import numpy as np

from .config import (
    BANK_DIM,
    BANK_FILE,
    BANK_RUNS,
    BANK_SEED,
    DATA_DIR,
    FRAME_DIM,
    MAX_LETTERS,
    MIN_ROWS_PER_ETALON,
    MORE_BANKS_FILE,
    OTHER_LESSONS_FILE,
    OTHER_ROWS_FILE,
    PARLIAMENT_LESSONS_FILE,
    PARLIAMENT_ROWS_FILE,
    SILENCE,
    USER_DIR,
)
from .errors import EtalonError
from .features import with_context

# letter -> its number. 0 is "nothing": the edge of a run, or a letter the bank has never seen.
LETTER_IDS: dict[str, int] = {"#": 0}

# A letter with the rows it sounds in: (letter, first row, row after the last).
TimedLetter = tuple[str, int, int]

# The kinds of speech `make_banks` knows: the tag in the lessons -> the name of the bank.
OTHER_KINDS = (("yt", "youtube"), ("jv", "juzne-vesti"), ("cv", "common-voice"))
_MIN_ROWS_FOR_OWN_BANK = 60000  # ten minutes
_PARLIAMENT_SHARE = 0.25  # how much of the parliament's sums is mixed into another bank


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


def _save(path: str, content: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(
            {**content, "lid": dict(LETTER_IDS), "npar": BANK_RUNS, "dim": BANK_DIM}, handle, protocol=4
        )


def _load(path: str) -> dict | None:
    """A kept file, if it was made with the same settings."""
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as handle:
        kept = pickle.load(handle)
    return kept if kept.get("npar") == BANK_RUNS and kept.get("dim") == BANK_DIM else None


_parliament: list[Bank] = []
_parliament_ids: dict[str, int] = {}
_all_banks: list[dict[str, Bank]] = []
_all_banks_ids: dict[str, int] = {}


def _use_letters(ids: dict[str, int]) -> None:
    """Make these the numbers of the letters (a bank only makes sense with its own numbers)."""
    LETTER_IDS.clear()
    LETTER_IDS.update(ids)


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


def make_banks() -> dict[str, Bank]:
    """The banks of other kinds of speech, made once from the lessons on this disk.

    Each is its own speech plus a part of the parliament's sums, so that rare sounds are not
    missing. Kept in `MORE_BANKS_FILE` together with the numbers of the letters.
    """
    for path in (OTHER_ROWS_FILE, OTHER_LESSONS_FILE):
        if not os.path.isfile(path):
            raise EtalonError(f"{path} is not there: the other banks are made from it")
    bank()  # the numbers of the letters must be the parliament's first
    parliament = _parliament_sums()
    rows_ = np.load(OTHER_ROWS_FILE, mmap_mode="r")
    kinds = {tag for tag, _ in OTHER_KINDS}
    with open(OTHER_LESSONS_FILE, "rb") as handle:
        lessons = [run for run in pickle.load(handle) if run.get("src") in kinds and run["speed"] == 1.0]
    made: dict[str, Bank] = {}
    started = time.time()
    for tag, name in OTHER_KINDS:
        own = Sums()
        runs = [run for run in lessons if run["src"] == tag]
        for index, run in enumerate(runs):
            own.add(rows_[run["bank"][0] : run["bank"][1]], timed_letters(run))
            if index % 100 == 0 or index == len(runs) - 1:
                print(
                    f"\r    Etalon: the bank '{name}' | run {index + 1}/{len(runs)}"
                    f" | {time.time() - started:.0f}s   ",
                    end="",
                    flush=True,
                )
        print()
        if own.n_rows < _MIN_ROWS_FOR_OWN_BANK:
            print(
                f"      {name}: too little sound for a bank of its own ({own.n_rows / 6000:.0f} minutes)",
                flush=True,
            )
            continue
        share = min(1.0, _PARLIAMENT_SHARE * own.n_rows / max(1, parliament.n_rows))
        made[name] = own.plus(parliament.scaled(share)).bank()
        print(
            f"      {name}: {own.n_rows / 360000:.1f} hours of its own sound | {made[name].n_etalons} etalons",
            flush=True,
        )
    _save(MORE_BANKS_FILE, {"banks": {name: tuple(b) for name, b in made.items()}})
    _all_banks.clear()
    print(f"-> {MORE_BANKS_FILE}", flush=True)
    return made


def banks() -> dict[str, Bank]:
    """Every bank there is: 'parliament', and those `make_banks` kept."""
    if not _all_banks:
        found = {"parliament": bank()}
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
# banks of other languages, made by the user
# ------------------------------------------------------------------------------------------------
def language_bank_file(code: str) -> str:
    """Where the bank of a language is kept, or would be written."""
    name = f"bank_{code}.pkl"
    for folder in (USER_DIR, os.path.join(DATA_DIR, "slaganje"), DATA_DIR):
        if os.path.isfile(os.path.join(folder, name)):
            return os.path.join(folder, name)
    return os.path.join(USER_DIR, name)


def save_language_bank(code: str, made: Bank) -> str:
    """Keep a bank made for a language, with the numbers of its letters."""
    path = os.path.join(USER_DIR, f"bank_{code}.pkl")
    _save(path, {"bank": tuple(made)})
    return path


def load_language_bank(code: str) -> Bank:
    """The bank of a language, and its letters become the letters in use."""
    path = language_bank_file(code)
    kept = _load(path)
    if not kept:
        raise EtalonError(
            f"there is no bank for the language '{code}' ({path}). Make one from speech of that language "
            f"with known letter times:  etalon bank OWNER/NAME --lang {code} "
            "--audio_column audio --letters_column letters"
        )
    _use_letters(kept["lid"])
    return Bank(*kept["bank"])
