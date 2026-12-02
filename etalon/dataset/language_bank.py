"""Make the bank of sounds of a language from a dataset that has the times of its letters.

    etalon bank OWNER/NAME --lang sl --audio_column audio --letters_column letters [--speaker_column speaker]

What can go wrong is looked for BEFORE the long work, and said plainly:
  - the code is one that comes with Etalon (sr, hr, bs, me), or is no code at all;
  - a bank of that code is there already (it is replaced only with `overwrite`, and kept as .bak);
  - the letter times do not fit the sound (times in milliseconds, or counted from the start of
    the whole recording and not of the row).
And AFTER it the new bank is tried on rows that were kept out of it (bank_check.py).
"""

from __future__ import annotations

import time

import numpy as np

from ..audio.features import power, rows, rows_from_power
from ..config import SAMPLE_RATE, SLIDES
from ..errors import EtalonError
from ..soundbank import (
    LETTER_IDS,
    Sums,
    TimedLetter,
    bank_of_language_exists,
    check_code,
    fit_of_known_times,
    save_language_bank,
)
from ..text.words import letters_of_any_language
from .bank_check import check_bank, check_in_words
from .files import _groups, _parquet_files, _sound_of

ROWS_TO_FIND_A_SLIDE = 8  # the slide of a speaker is found on this many of his rows
MIN_MINUTES = 10  # a bank is not made of less speech than this
_ASIDE_EVERY = 20  # one row in so many is kept out of the bank, to try the bank on afterwards ...
_ASIDE_AT_MOST = 200  # ... up to so many rows
_ROWS_TO_JUDGE_TIMES = 50  # the letter times are judged on the first so many rows
_SLACK_S = 0.5  # a last letter may end this long after its sound does (rounding, a trimmed file)


def _timed_letters(letters) -> list[TimedLetter]:
    """[{letter, start, end}] in seconds -> [(letter, first row, row after the last)]."""
    timed = []
    for item in letters or []:
        text = letters_of_any_language(str(item.get("letter", "")))
        if not text:
            continue
        start, end = float(item["start"]), float(item["end"])
        share = (end - start) / len(text)  # "lj" kept as one sound: its letters share its time
        for k, letter in enumerate(text):
            first = int(round((start + k * share) * 100 - 1.25))
            after_last = int(round((start + (k + 1) * share) * 100 - 1.25))
            timed.append((letter, first, after_last))
    return timed


def _times_fit_sound(samples: np.ndarray, timed: list[TimedLetter]) -> bool:
    """Do the letter times of a row lie inside its sound, and go forward?"""
    last_row = len(samples) / SAMPLE_RATE * 100
    return timed[-1][2] <= last_row + _SLACK_S * 100 and timed[0][1] >= -5 and timed[-1][2] > timed[0][1]


def _speech_with_letters(
    files, opener, audio_column, letters_column, speaker_column, hours, label, passed_over=None
):
    """Every usable row as (its number, samples, timed letters, speaker), until `hours` of speech were read.

    The rows come in the same order every time, so a row has the same number in every round.
    A row whose letter times do not fit its sound is passed over. If most of the first rows are
    like that, the times are not what Etalon needs, and the work stops before it has begun.
    `passed_over`, a list, gets one entry for every row passed over for its times.
    """
    needed = [audio_column, letters_column] + ([speaker_column] if speaker_column else [])
    seconds = 0.0
    n_rows = 0
    judged = misfits = 0
    started = time.time()
    for _, table, _ in _groups(files, opener, needed, count=False):
        sounds = table.column(audio_column).to_pylist()
        letters = table.column(letters_column).to_pylist()
        speakers = table.column(speaker_column).to_pylist() if speaker_column else [None] * len(sounds)
        for cell, row_letters, speaker in zip(sounds, letters, speakers):
            samples = _sound_of(cell) if cell is not None else None
            timed = _timed_letters(row_letters)
            if samples is None or not timed:
                continue
            fits = _times_fit_sound(samples, timed)
            if judged < _ROWS_TO_JUDGE_TIMES:
                judged += 1
                misfits += not fits
                if judged == _ROWS_TO_JUDGE_TIMES and misfits > judged // 2:
                    print()
                    raise EtalonError(
                        f"the letter times do not fit the sound: in {misfits} of the first {judged} rows a letter "
                        "lies outside its sound. The times must be in SECONDS, counted from the start of each row "
                        "(not milliseconds, and not from the start of the whole recording)"
                    )
            if not fits:
                if passed_over is not None:
                    passed_over.append(n_rows)
                continue
            seconds += len(samples) / SAMPLE_RATE
            yield n_rows, samples, timed, speaker
            n_rows += 1
        print(
            f"\r    Etalon: {label} | {n_rows} rows | {seconds / 3600:.2f} of {hours:g} hours"
            f" | letters: {len(LETTER_IDS) - 1} | {time.time() - started:.0f}s   ",
            end="",
            flush=True,
        )
        if seconds >= hours * 3600:
            break
    print()
    if 0 < judged < _ROWS_TO_JUDGE_TIMES and misfits > judged // 2:
        raise EtalonError(
            f"the letter times do not fit the sound: in {misfits} of the {judged} rows read a letter lies outside "
            "its sound. The times must be in SECONDS, counted from the start of each row"
        )


def make_language_bank(
    source: str,
    lang: str,
    audio_column: str,
    letters_column: str,
    split: str | None = None,
    hours: float = 8.0,
    speaker_column: str | None = None,
    overwrite: bool = False,
) -> str:
    """Make the bank of sounds of a language from a dataset that has the times of its letters.

    Every row needs its sound and, in `letters_column`, a list of {letter, start, end} (seconds
    from the start of the row). Such a dataset comes from another aligner, once; from then on
    Etalon lays that language itself. `hours` of speech are read (8 are enough: 8 and 32 hours gave
    the same bank for Serbian).

    `lang` is the code the language will be called by. It may not be one that comes with Etalon
    (sr, hr, bs, me). If a bank of that code is there already, nothing is read and an error says
    so - unless `overwrite`: then the old bank is kept as a .bak file beside the new one.

    The bank is made in two rounds, as the Serbian one was:
      1. a first bank with every speaker in the plain slide 1.00;
      2. with `speaker_column`: that bank finds the slide of every speaker (the one in which his
         rows fit their letters best), and the bank is made again with everybody slid to the
         standard voice. Without a speaker column only round 1 is done, and the bank is blunter.

    One row in 20 (200 at most) is kept out of the bank; when it is made, it is tried on them
    (see bank_check.py) and the result is printed and kept with the bank.

    Returns the file the bank was written to.
    """
    lang = check_code(lang)
    there = bank_of_language_exists(lang)
    if there and not overwrite:
        raise EtalonError(
            f"there is a bank for '{lang}' already ({there}). Nothing was read. To replace it, say so: "
            "--overwrite (the old one is then kept as a .bak file). To keep both, give the new one another code"
        )
    if not hours or hours <= 0:
        raise EtalonError("the hours of speech to read must be more than 0")

    plain_slide = SLIDES.index(1.0)
    files, opener = _parquet_files(source, split)
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    aside: dict[int, tuple[np.ndarray, list[TimedLetter]]] = (
        {}
    )  # the rows kept out of the bank, by their number

    def is_aside(number: int) -> bool:
        return number % _ASIDE_EVERY == _ASIDE_EVERY - 1 and number // _ASIDE_EVERY < _ASIDE_AT_MOST

    sums = Sums()
    seconds = 0.0
    n_rows = 0
    passed_over: list[int] = []
    for number, samples, timed, _ in _speech_with_letters(
        files,
        opener,
        audio_column,
        letters_column,
        None,
        hours,
        f"the bank of '{lang}', round 1",
        passed_over,
    ):
        seconds += len(samples) / SAMPLE_RATE
        n_rows += 1
        if is_aside(number):
            aside[number] = (samples, timed)
            continue
        sums.add(rows(samples, plain_slide), timed)
    if seconds < MIN_MINUTES * 60:
        raise EtalonError(
            f"only {seconds / 60:.0f} minutes of speech with letter times were read; a bank needs at least "
            f"{MIN_MINUTES} (and is better with hours)"
        )
    made = sums.bank()

    picked: dict[str, int] = {}
    if speaker_column:
        first_bank = made
        sums = Sums()
        waiting: dict[str, list] = {}  # the first rows of a speaker, until his slide is found

        def find_slide(speaker: str) -> None:
            total = np.zeros(len(SLIDES))
            for samples, timed in waiting[speaker]:
                spectrum = power(samples)
                total += [
                    fit_of_known_times(first_bank, rows_from_power(spectrum, k), timed)
                    for k in range(len(SLIDES))
                ]
            picked[speaker] = int(np.argmax(total))
            for samples, timed in waiting.pop(speaker):
                sums.add(rows(samples, picked[speaker]), timed)

        for number, samples, timed, speaker in _speech_with_letters(
            files,
            opener,
            audio_column,
            letters_column,
            speaker_column,
            hours,
            f"the bank of '{lang}', round 2",
        ):
            if is_aside(number):
                continue
            speaker = str(speaker)
            if speaker in picked:
                sums.add(rows(samples, picked[speaker]), timed)
                continue
            waiting.setdefault(speaker, []).append((samples, timed))
            if len(waiting[speaker]) >= ROWS_TO_FIND_A_SLIDE:
                find_slide(speaker)
        for speaker in list(waiting):
            find_slide(speaker)
        made = sums.bank()

    check = check_bank(made, list(aside.values()))
    info = {
        "made": time.strftime("%Y-%m-%d %H:%M"),
        "source": str(source),
        "hours": round(seconds / 3600, 2),
        "rows": n_rows,
        "passed_over": len(passed_over),
        "speakers": len(picked) if picked else None,
        "rounds": 2 if picked else 1,
        "check": check,
    }
    path = save_language_bank(lang, made, info, overwrite)
    alphabet = " ".join(letter for letter in LETTER_IDS if letter != "#")
    if picked:
        counts = np.bincount(list(picked.values()), minlength=len(SLIDES))
        slides = f"\n   the slides of its {len(picked)} speakers: " + "  ".join(
            f"{SLIDES[k]:.2f}: {int(n)}" for k, n in enumerate(counts)
        )
    else:
        slides = "\n   made in one round, every speaker in the plain slide (no --speaker_column was given)"
    print(
        f"   the bank of '{lang}': {seconds / 3600:.1f} hours, {made.n_etalons} etalons | its letters: {alphabet}"
        f"{slides}\n   THE CHECK: {check_in_words(check)}",
        flush=True,
    )
    if passed_over:
        print(
            f"   {len(passed_over)} rows were passed over: their letter times lie outside their sound",
            flush=True,
        )
    if check["verdict"] == "poor":
        print(
            "   MIND: this bank does not find the letters where its own dataset says they are. Something is wrong "
            "with what it was made from - the letters column, the times, or too little speech. It is kept, but do "
            f"not trust it; to take it away:  etalon banks remove {lang}",
            flush=True,
        )
    print(
        f"-> {path}\n   now:  etalon recording.wav text.txt --lang {lang}      (every bank there is:  etalon banks)",
        flush=True,
    )
    return path
