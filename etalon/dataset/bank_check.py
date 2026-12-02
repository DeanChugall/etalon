"""Is a bank that was just made any good? Tried on rows that were kept out of it.

While a bank is made, some rows are kept aside. Afterwards Etalon lays their letters over their
sound with the new bank, knowing none of their times, and its letter starts are compared with the
times the dataset gives. A bank made from sound data finds most letters near where the dataset
says they are; a bank made from a wrong column, or from times in another unit, does not.

The result says how well the bank repeats the times it was made from - not how right those times
are. Etalon can only be as good as the aligner whose times it learned from.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from ..laying.slide import lay_on_every_slide
from ..soundbank import Bank, TimedLetter

MIN_ROWS_TO_CHECK = 10
POOR_WITHIN_50_MS = (
    50.0  # below this many percent the bank is called poor (a plain alarm, not a measured limit)
)


def spoken_runs(timed: Sequence[TimedLetter]) -> list[list[TimedLetter]]:
    """The letters of a row in runs said without a break: a new run begins wherever the dataset
    leaves at least one row (10 ms) of nothing between two letters. Etalon is given the runs as its
    'words', so that it may put silence only where the dataset has some."""
    runs: list[list[TimedLetter]] = []
    for letter in timed:
        if runs and letter[1] <= runs[-1][-1][2]:
            runs[-1].append(letter)
        else:
            runs.append([letter])
    return runs


def check_bank(bank: Bank, kept_aside: Sequence[tuple[np.ndarray, Sequence[TimedLetter]]]) -> dict:
    """Lay the rows kept aside with `bank` and compare the letter starts with the dataset's.

    Returns {"rows", "laid", "letters", "within_20_ms", "within_50_ms", "median_ms", "verdict"};
    verdict is "ok", "poor" or "too few rows". The letters in use must be the bank's own.
    """
    distances: list[float] = []
    laid_rows = 0
    for index, (samples, timed) in enumerate(kept_aside):
        runs = spoken_runs(timed)
        piece = {"x": samples, "lay": ["".join(letter for letter, _, _ in run) for run in runs]}
        every = lay_on_every_slide(bank, piece)
        print(
            f"\r    Etalon: trying the new bank on rows kept aside | {index + 1}/{len(kept_aside)}   ",
            end="",
            flush=True,
        )
        if every is None:
            continue
        best = max(every, key=lambda laid: laid.fit)
        laid_rows += 1
        for run, laid_word in zip(runs, best.letters):
            for (_, first, _), (_, laid_first, _) in zip(run, laid_word):
                distances.append(abs(first - laid_first) * 10.0)  # a row is 10 ms
    if kept_aside:
        print()
    result = {"rows": len(kept_aside), "laid": laid_rows, "letters": len(distances)}
    if laid_rows < MIN_ROWS_TO_CHECK or not distances:
        return {
            **result,
            "within_20_ms": None,
            "within_50_ms": None,
            "median_ms": None,
            "verdict": "too few rows",
        }
    away = np.array(distances)
    within_50 = float(100 * np.mean(away <= 50))
    return {
        **result,
        "within_20_ms": round(float(100 * np.mean(away <= 20)), 1),
        "within_50_ms": round(within_50, 1),
        "median_ms": round(float(np.median(away)), 1),
        "verdict": "ok" if within_50 >= POOR_WITHIN_50_MS else "poor",
    }


def check_in_words(check: dict | None) -> str:
    """One line a person can read."""
    if not check:
        return "not checked (made by an older version)"
    if check.get("verdict") == "too few rows":
        return f"not checked: only {check.get('laid', 0)} rows could be kept aside and laid"
    line = (
        f"on {check['laid']} rows kept out of it, {check['within_50_ms']:.0f}% of the letter starts lie within "
        f"50 ms of the dataset's times ({check['within_20_ms']:.0f}% within 20 ms; the middle one {check['median_ms']:.0f} ms)"
    )
    return line + (" - POOR" if check["verdict"] == "poor" else "")
