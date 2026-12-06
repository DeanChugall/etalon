"""Make a bank of sounds from a dataset that has the times of its letters.

    etalon bank OWNER/NAME --lang sk --name sk-v1 --audio_column audio --letters_column letters [--speaker_column speaker]
        the FIRST bank of a new language, under a name of its own (without --name it is called sk)

    etalon bank OWNER/NAME --lang sk --name sk-v2 --audio_column audio --letters_column letters
    etalon bank OWNER/NAME --lang sr --name youtube-v1 --audio_column audio --letters_column letters
        ONE MORE bank for a language that has a bank (beside sk-v1; beside the parliament's)

    etalon bank OWNER/ONE OWNER/TWO --lang sr --name mix-v1 --audio_column audio --letters_column letters
        ONE bank from SEVERAL datasets: each must have the columns, their files are read in turns

Which of the two it is, is not said: a language that has no bank on this disk gets its first, a
language that has one gets one more.

What can go wrong is looked for BEFORE the long work, and said plainly:
  - the code is one that comes with Etalon (sr, hr, bs, me), or is no code at all;
  - a bank of that code is there already (it is replaced only with `overwrite`, and kept as .bak);
  - the letter times do not fit the sound (times in milliseconds, or counted from the start of
    the whole recording and not of the row).
And AFTER it the new bank is tried on rows that were kept out of it (bank_check.py).
"""

from __future__ import annotations

import time
from itertools import zip_longest

import numpy as np

from ..audio.features import power, rows, rows_from_power
from ..config import SAMPLE_RATE, SLIDES
from ..errors import EtalonError
from ..soundbank import (
    LETTER_IDS,
    Bank,
    Sums,
    TimedLetter,
    bank_file,
    banks_of,
    check_name,
    family,
    list_banks,
    fit_of_known_times,
    save_bank,
)
from ..soundbank.files import SERBIAN
from ..text.words import letters_of_any_language
from .bank_check import check_bank, check_in_words
from .files import _first_rows, _groups, _parquet_files, _sound_of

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


def sources_of(source) -> list[str]:
    """The datasets a bank is asked to be made from: one name, or several - each once, in the order given."""
    given = [source] if isinstance(source, str) else list(source or [])
    out: list[str] = []
    for name in given:
        name = str(name or "").strip()
        if name and name not in out:
            out.append(name)
    if not out:
        raise EtalonError("say which dataset the bank is made from: OWNER/NAME on Hugging Face, or a folder")
    return out


def _files_of(sources: list[str], split, needed: list[str]):
    """The parquet files of every dataset, how to open any of them, and which dataset each belongs to.

    With several datasets every one must have the columns (looked at before anything is read, and
    said by name - `_groups` alone would quietly pass a whole dataset over), and their files are
    listed in turns; in what order they are READ is decided by `_in_turns`, as the reading goes.
    """
    lists, openers, which = [], {}, {}
    for n, name in enumerate(sources):
        files, opener = _parquet_files(name, split)
        if len(sources) > 1:
            try:
                _first_rows(files, opener, needed, 1)
            except EtalonError as problem:
                raise EtalonError(f"the dataset '{name}': {problem}") from None
        for path in files:
            openers[path] = opener
            which[path] = n
        lists.append(files)
    mixed = [path for turn in zip_longest(*lists) for path in turn if path is not None]
    return mixed, (lambda path: openers[path](path)), (which if len(sources) > 1 else None)


def _in_turns(files, opener, needed, which, share, read):
    """The row groups of several datasets as (file, table): always from the dataset LEAST READ so far.

    `read` (the number of a dataset -> the seconds taken from it) is kept by whoever takes the
    rows. A dataset that has had its `share` of seconds waits while another still has files, so
    one big file does not use up the hours alone; what a short dataset cannot give, the others do.
    The order depends only on what was read, so it is the same in every round.
    """
    queues: dict[int, list[str]] = {}
    for path in files:
        queues.setdefault(which[path], []).append(path)
    found = False
    passed: list[str] = []
    while any(queues.values()):
        turn = min((n for n, left in queues.items() if left), key=lambda n: (read.get(n, 0.0), n))
        path = queues[turn].pop(0)
        try:
            for _, table, _ in _groups([path], opener, needed, count=False):
                found = True
                yield path, table
                if read.get(turn, 0.0) >= share and any(left for n, left in queues.items() if n != turn):
                    break  # its share is read; the others have their turn
        except EtalonError as problem:  # a file without the columns (an index beside the sound)
            passed.append(str(problem))
    if not found:
        raise EtalonError(passed[0] if passed else f"no file has the columns {', '.join(needed)}")


def _speech_with_letters(
    files, opener, audio_column, letters_column, speaker_column, hours, label, passed_over=None, which=None
):
    """Every usable row as (its number, samples, timed letters, speaker), until `hours` of speech were read.

    The rows come in the same order every time, so a row has the same number in every round.
    A row whose letter times do not fit its sound is passed over. If most of the first rows are
    like that, the times are not what Etalon needs, and the work stops before it has begun.
    `passed_over`, a list, gets one entry for every row passed over for its times. `which` (a file
    -> the number of its dataset) is given when the files are of several datasets.
    """
    needed = [audio_column, letters_column] + ([speaker_column] if speaker_column else [])
    seconds = 0.0
    n_rows = 0
    judged = misfits = 0
    started = time.time()
    read: dict[int, float] = {}  # with several datasets: the seconds taken from each
    if which is None:
        tables = ((path, table) for path, table, _ in _groups(files, opener, needed, count=False))
    else:
        tables = _in_turns(files, opener, needed, which, hours * 3600 / len(set(which.values())), read)
    for path, table in tables:
        sounds = table.column(audio_column).to_pylist()
        letters = table.column(letters_column).to_pylist()
        speakers = table.column(speaker_column).to_pylist() if speaker_column else [None] * len(sounds)
        if which is not None and speaker_column:  # the same label in two datasets is two speakers
            speakers = [f"{which[path]}:{speaker}" for speaker in speakers]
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
            if which is not None:
                read[which[path]] = read.get(which[path], 0.0) + len(samples) / SAMPLE_RATE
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


def names_of_a_new_bank(lang: str, name: str | None = None) -> tuple[str, str]:
    """(the name of the bank, the language it is kept under) for what was asked - or an error.

    Without a name the bank is called by the code of its language, which must then be a new one
    (not sr, hr, bs, me). With a name it is a bank of that language under a name of its own: the
    language's first bank if it has none on this disk, one more if it has.
    """
    language = family(lang)
    if not language:
        raise EtalonError("say which language the bank is for:  --lang sk")
    if not name or str(name).strip().lower() == language:
        return check_name(lang), check_name(lang)  # says why not, for sr, hr, bs, me
    name = check_name(name)
    if language != SERBIAN:
        check_name(language)  # the code of a language follows the rule of a name
    for entry in list_banks():
        if entry.language == name:
            raise EtalonError(
                f"'{name}' is the code of a language that has a bank here ('{entry.name}'), so a bank of "
                f"'{language}' cannot be called that; choose another name, e.g. {language}-v1"
            )
        if entry.name == language and entry.language != language:
            raise EtalonError(
                f"'{language}' is the name of a bank of '{entry.language}' on this disk, so it cannot be the code "
                "of a language as well; choose another code"
            )
    return name, language


def make_language_bank(
    source: str,
    lang: str,
    audio_column: str,
    letters_column: str,
    split: str | None = None,
    hours: float = 8.0,
    speaker_column: str | None = None,
    overwrite: bool = False,
    name: str | None = None,
    licence: str | None = None,
) -> str:
    """Make a bank of sounds from a dataset that has the times of its letters.

    `source` is one dataset or a list of them (OWNER/NAME on Hugging Face, or a folder). With
    several, every one must have the same columns - that is looked at first, and a dataset that
    lacks one is named - and they are read in turns, always the one least read so far, so the
    hours asked for are shared among them (what a short dataset cannot give, the others do).

    Every row needs its sound and, in `letters_column`, a list of {letter, start, end} (seconds
    from the start of the row). Such a dataset comes from another aligner, once; from then on
    Etalon lays that language itself. `hours` of speech are read (8 are enough: 8 and 32 hours gave
    the same bank for Serbian).

    The bank is called `name`; without one it is called by `lang`, which then may not be a code
    that comes with Etalon (sr, hr, bs, me). A bank that will be made again one day is better
    named with its number from the start: sk-v1, then sk-v2.

    THE FIRST BANK OF A LANGUAGE (no other bank of `lang` is on this disk) is made in two rounds,
    as the Serbian one was:
      1. a first bank with every speaker in the plain slide 1.00;
      2. with `speaker_column`: that bank finds the slide of every speaker (the one in which his
         rows fit their letters best), and the bank is made again with everybody slid to the
         standard voice. Without a speaker column only round 1 is done, and the bank is blunter.

    ONE MORE BANK (the language has a bank already - always so for sr, hr, bs, me, which are one
    family) is made in one round: the first bank of the language finds the slide of every speaker
    (or, with no speaker column, of every row). It numbers the letters as the banks of that
    language on this disk do, so that it can be used beside them.

    If a bank of that name is there already, nothing is read and an error says so - unless
    `overwrite`: then the old bank is kept as a .bak file beside the new one. A bank that changes
    is better given a new name (youtube-v1, youtube-v2): then both can be compared and kept.

    One row in 20 (200 at most) is kept out of the bank; when it is made, it is tried on them
    (see bank_check.py) and the result is printed and kept in the card of the bank. `licence` is
    written into the card as it is given (the licence of the speech the bank was made from).

    Returns the file the bank was written to (NAME.etalon).
    """
    name, language = names_of_a_new_bank(lang, name)
    there = bank_file(name)
    if there and not overwrite:
        raise EtalonError(
            f"there is a bank called '{name}' already ({there}). Nothing was read. To replace it, say so: "
            "--overwrite (the old one is then kept as a .bak file). To keep both, give the new one another "
            "name (youtube-v1, youtube-v2 ...)"
        )
    if not hours or hours <= 0:
        raise EtalonError("the hours of speech to read must be more than 0")

    plain_slide = SLIDES.index(1.0)
    guide: Bank | None = None
    beside = ""
    others = [
        entry.name
        for entry in list_banks()
        if entry.language == language and entry.usable and entry.name != name
    ]
    one_more = bool(others) or language == SERBIAN
    if one_more:
        known = banks_of(
            language
        )  # and its letters become the letters in use: the new bank numbers them the same
        beside, guide = next((other, made) for other, made in known.items() if other != name)
    sources = sources_of(source)
    files, opener, which = _files_of(
        sources, split, [audio_column, letters_column] + ([speaker_column] if speaker_column else [])
    )
    if not one_more:
        LETTER_IDS.clear()
        LETTER_IDS["#"] = 0
    aside: dict[int, tuple[np.ndarray, list[TimedLetter]]] = (
        {}
    )  # the rows kept out of the bank, by their number
    passed_over: list[int] = []
    counted = {"seconds": 0.0, "rows": 0}
    picked: dict[str, int] = {}  # the slide of every speaker
    row_slides = np.zeros(len(SLIDES), int)  # with no speaker column: the slides the rows took

    def is_aside(number: int) -> bool:
        return number % _ASIDE_EVERY == _ASIDE_EVERY - 1 and number // _ASIDE_EVERY < _ASIDE_AT_MOST

    def slides_fit(with_bank: Bank, samples: np.ndarray, timed: list[TimedLetter]) -> np.ndarray:
        spectrum = power(samples)
        return np.array(
            [fit_of_known_times(with_bank, rows_from_power(spectrum, k), timed) for k in range(len(SLIDES))]
        )

    def guided_pass(with_bank: Bank, label: str, first: bool) -> Sums:
        """Every row slid to the standard voice, its slide found with `with_bank`: the slide of its
        speaker (on his first rows), or - with no speaker column - its own."""
        sums = Sums()
        waiting: dict[str, list] = {}  # the first rows of a speaker, until his slide is found

        def find_slide(speaker: str) -> None:
            total = np.zeros(len(SLIDES))
            for samples, timed in waiting[speaker]:
                total += slides_fit(with_bank, samples, timed)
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
            label,
            passed_over if first else None,
            which,
        ):
            if first:
                counted["seconds"] += len(samples) / SAMPLE_RATE
                counted["rows"] += 1
            if is_aside(number):
                if first:
                    aside[number] = (samples, timed)
                continue
            if not speaker_column:
                k = int(np.argmax(slides_fit(with_bank, samples, timed)))
                row_slides[k] += 1
                sums.add(rows(samples, k), timed)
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
        return sums

    def enough() -> None:
        if counted["seconds"] < MIN_MINUTES * 60:
            raise EtalonError(
                f"only {counted['seconds'] / 60:.0f} minutes of speech with letter times were read; a bank needs at "
                f"least {MIN_MINUTES} (and is better with hours)"
            )

    if one_more:
        sums = guided_pass(guide, f"the bank '{name}', beside '{beside}'", True)
        enough()
        made = sums.bank()
        rounds = 1
    else:
        sums = Sums()
        for number, samples, timed, _ in _speech_with_letters(
            files,
            opener,
            audio_column,
            letters_column,
            None,
            hours,
            f"the bank of '{name}', round 1",
            passed_over,
            which,
        ):
            counted["seconds"] += len(samples) / SAMPLE_RATE
            counted["rows"] += 1
            if is_aside(number):
                aside[number] = (samples, timed)
                continue
            sums.add(rows(samples, plain_slide), timed)
        enough()
        made = sums.bank()
        rounds = 1
        if speaker_column:
            made = guided_pass(made, f"the bank of '{name}', round 2", False).bank()
            rounds = 2

    seconds, n_rows = counted["seconds"], counted["rows"]
    check = check_bank(made, list(aside.values()))
    info = {
        "source": ", ".join(sources),
        "sources": sources,
        "licence": str(licence).strip() if licence else "",
        "hours": round(seconds / 3600, 2),
        "rows": n_rows,
        "passed_over": len(passed_over),
        "speakers": len(picked) if picked else None,
        "rounds": rounds,
        "beside": beside,
        "check": check,
    }
    path = save_bank(name, made, language, info, overwrite)
    alphabet = " ".join(letter for letter in LETTER_IDS if letter != "#")
    if picked:
        counts = np.bincount(list(picked.values()), minlength=len(SLIDES))
        slides = f"\n   the slides of its {len(picked)} speakers: " + "  ".join(
            f"{SLIDES[k]:.2f}: {int(n)}" for k, n in enumerate(counts)
        )
    elif one_more:
        slides = (
            "\n   the slides its rows took (no --speaker_column was given, so every row found its own): "
            + "  ".join(f"{SLIDES[k]:.2f}: {int(n)}" for k, n in enumerate(row_slides))
        )
    else:
        slides = "\n   made in one round, every speaker in the plain slide (no --speaker_column was given)"
    what = (
        f"the bank '{name}', one more for {language} beside '{beside}'"
        if one_more
        else f"the bank '{name}', the first of the language {language}"
    )
    print(
        f"   {what}: {seconds / 3600:.1f} hours, {made.n_etalons} etalons | its letters: {alphabet}"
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
            f"not trust it; to take it away:  etalon banks remove {name}",
            flush=True,
        )
    use = f"--lang {language} --bank {name}" if one_more else f"--lang {language}"
    print(
        f"-> {path}\n   now:  etalon recording.wav text.txt {use}      (every bank there is:  etalon banks)",
        flush=True,
    )
    return path
