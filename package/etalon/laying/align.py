"""What is called from outside.

`align_all`  pieces already cut, each with its own text (the way the lessons of the ear are made).
`align`      a whole recording and its plain text.
"""

from __future__ import annotations

import os
import time
from typing import Sequence

import numpy as np

from ..audio.reading import read_sound
from ..soundbank import Bank
from ..text.languages import default_bank, use_language
from ..config import DEFAULT_FIT_LIMIT, SAMPLE_RATE, SLIDES, START_ROWS, START_WORDS, row_to_seconds
from ..errors import EtalonError
from ..audio.features import band_spread, level, log_bands_long, power, rows, rows_from_power, with_context
from .edges import end_by_fall, end_mode
from .path import Laid, lay, lay_long
from .slide import MODES, lay_on_every_slide, one_voice, slide_mode, slide_of_first_pieces
from ..text.words import read_text, said

_MIN_WORDS = 4  # a piece with fewer words is not laid
_UNEXPLAINED_WEIGHT = 5.0  # how heavily sound that the text does not explain counts against a fit
_NOTHING_LAID = -50.0  # the score of a text of which no word could be laid

# cutting a laid recording into pieces, to look for several voices
_PAUSE_S = 0.25  # a piece may end at a pause this long ...
_MIN_PIECE_S = 4.0  # ... once it is this long,
_MAX_PIECE_S = 20.0  # and must end when it is this long
_PIECE_MARGIN_S = 0.2

_NO_MATCH_WARNING = (
    "MIND: THIS TEXT DOES NOT SEEM TO BE WHAT IS SAID IN THIS SOUND (another recording? another "
    "language? a long stretch of music at the start?) - the times below are not to be trusted"
)


# ------------------------------------------------------------------------------------------------
# pieces
# ------------------------------------------------------------------------------------------------
def _store(piece: dict, laid: Laid, slide_index: int) -> None:
    """Write what was laid into the piece, in seconds from its start."""
    piece["ws"] = [
        (row_to_seconds(first), row_to_seconds(after_last), word)
        for (first, after_last), word in zip(laid.words, piece["lay"])
    ]
    piece["ls"] = [
        [(letter, row_to_seconds(first), row_to_seconds(after_last)) for letter, first, after_last in word]
        for word in laid.letters
    ]
    piece["mark"] = laid.fit
    piece["rs"] = laid.row_fit
    piece["k"] = slide_index


def align_all(pieces: Sequence[dict], how: str | None = None, bank: Bank | None = None):
    """Lay every piece over its own sound.

    A piece is a dict with "x" (its samples at 16 kHz) and "lay" (its words: Latin, lower case).
    Every piece with at least 4 words gets:

        "ws"    [(start, end, word)]                      seconds from the start of the piece
        "ls"    one list of (letter, start, end) per word
        "k"     the index of the slide it was laid in
        "mark"  the mean fit per row;  "rs": the fit of every row

    A piece whose text does not fit its sound gets none of them.

    `how` is auto | video | piece (see `slide.slide_mode`; when not given, ETALON_SLIDE decides).
    `bank` is the bank to use; the parliament's when not given.

    Returns (pieces laid, 100.0, a description of what was done, 0.0) - the shape the MFA step of
    the lesson pipeline returns, so that this function can stand in its place.
    """
    how = how or slide_mode()
    if how not in MODES:
        raise EtalonError(f"'{how}' is no way of choosing the slide (there are: {', '.join(MODES)})")
    bank = bank or default_bank()

    slide_index = None
    histogram = None
    if how == "video":
        slide_index = slide_of_first_pieces(bank, pieces)
    elif how == "auto":
        slide_index, histogram = one_voice(bank, pieces)

    for piece in pieces:
        for key in ("ws", "ls", "rs", "k"):
            piece.pop(key, None)
        piece["unk"] = set()

    todo = [piece for piece in pieces if len(piece.get("lay") or []) >= _MIN_WORDS]
    total_s = sum(len(piece["x"]) for piece in todo) / SAMPLE_RATE
    done_s = 0.0
    n_laid = 0
    n_words = 0
    started = time.time()
    if slide_index is not None:
        label = f"slide {SLIDES[slide_index]:.2f}"
    else:
        label = "several voices: a slide for every piece"

    pause_ends = end_mode() == "pause"  # a trial: see edges.py
    for index, piece in enumerate(todo):
        done_s += len(piece["x"]) / SAMPLE_RATE
        laid = None
        if slide_index is not None:
            used = slide_index
            laid = lay(bank, rows(piece["x"], used), piece["lay"], pause_ends)
        else:
            every = lay_on_every_slide(bank, piece)
            if every is not None:
                used = int(np.argmax([result.fit for result in every]))
                laid = every[used]
                if pause_ends:  # the slide is chosen as always; the piece is laid once more in it
                    laid = lay(bank, rows(piece["x"], used), piece["lay"], True) or laid
        if laid is not None:
            if end_mode() == "fall":
                laid = end_by_fall(laid, piece["x"], used)
            _store(piece, laid, used)
            n_laid += 1
            n_words += len(laid.words)
        if index % 10 == 9 or index == len(todo) - 1:
            elapsed = time.time() - started
            left = elapsed / max(done_s, 1e-6) * (total_s - done_s)
            print(
                f"\r    Etalon lays the text over the sound ({label}) | {index + 1}/{len(todo)} pieces"
                f" | {done_s / 60:.1f} of {total_s / 60:.1f} min of sound"
                f" | {elapsed:.0f}s, about {left:.0f}s left   ",
                end="",
                flush=True,
            )
    if todo:
        print()

    description = {
        "acoustic": "Etalon (no model; the etalons of sounds of the parliament)",
        "g2p": "-",
        "slide": "video" if how == "video" else ("one" if slide_index is not None else "piece"),
        "picked": None if histogram is None else [int(count) for count in histogram],
    }
    return n_laid, 100.0 if n_words else 0.0, description, 0.0


# ------------------------------------------------------------------------------------------------
# does the text belong to the sound
# ------------------------------------------------------------------------------------------------
def start_score(
    frames: np.ndarray, words: Sequence[str], bank: Bank, progress: str = ""
) -> tuple[float, float]:
    """How well the start of a text lies on the start of a sound.

    Returns (the score: the mean mark of the words, less for sound the text does not explain;
    the percent of the sound that is neither a word of the text nor silence).
    """
    laid, unexplained, _ = lay_long(frames, words, bank, progress)
    marks = [word.mark for word in laid if word is not None]
    share = float(np.mean(unexplained))
    score = (float(np.mean(marks)) if marks else _NOTHING_LAID) - _UNEXPLAINED_WEIGHT * share
    return score, 100 * share


def fit_limit(fit: float | None = None) -> float:
    """The limit of "does the text belong to the sound", in percent.

    The argument; else ETALON_FIT of the environment; else `config.DEFAULT_FIT_LIMIT`.
    """
    if fit is not None:
        return float(fit)
    try:
        return float(os.environ["ETALON_FIT"])
    except (KeyError, ValueError):
        return DEFAULT_FIT_LIMIT


def text_fit(power_spectrum: np.ndarray, words: Sequence[str], bank: Bank, slide_index: int) -> float:
    """The percent of the start of the sound that the start of the text explains.

    A text that is said there explains nearly all of it; a text that is not said there (another
    recording, another language) leaves most of the sound unexplained. Only the first minute and a
    half is looked at, and the check tells only where the recording is mostly speech.
    """
    frames = with_context(rows_from_power(power_spectrum, slide_index))
    return 100.0 - start_score(frames, words[:START_WORDS], bank)[1]


# ------------------------------------------------------------------------------------------------
# a whole recording
# ------------------------------------------------------------------------------------------------
def _choose_bank_and_slide(samples, words, candidates: dict[str, Bank], quiet: bool):
    """Try every bank in every slide on the start of the recording; the best fit is taken.

    Returns (name of the bank, index of the slide, percent of the start the text explains).
    """
    spectrum = power(samples[: SAMPLE_RATE * 92])[:START_ROWS]
    scores = {}
    unexplained = {}
    for name, candidate in candidates.items():
        for slide_index in range(len(SLIDES)):
            progress = (
                "" if quiet else f"which bank and which slide: {name}, slide {slide_index + 1}/{len(SLIDES)}"
            )
            frames = with_context(rows_from_power(spectrum, slide_index))
            key = (name, slide_index)
            scores[key], unexplained[key] = start_score(frames, words[:START_WORDS], candidate, progress)
    best = max(scores, key=scores.get)
    return best[0], best[1], 100.0 - unexplained[best]


def _cut_at_pauses(words: list[dict], samples: np.ndarray) -> list[dict]:
    """Cut a laid recording into pieces at its pauses; every piece knows which words it holds."""
    laid = [i for i, word in enumerate(words) if word["start"] is not None]
    groups: list[list[int]] = []
    current: list[int] = []
    for i in laid:
        if current:
            pause = words[i]["start"] - words[current[-1]]["end"]
            length = words[current[-1]]["end"] - words[current[0]]["start"]
            too_long = words[i]["end"] - words[current[0]]["start"] >= _MAX_PIECE_S
            if (pause >= _PAUSE_S and length >= _MIN_PIECE_S) or too_long:
                groups.append(current)
                current = []
        current.append(i)
    if current:
        groups.append(current)

    pieces = []
    for group in groups:
        start = max(0.0, words[group[0]]["start"] - _PIECE_MARGIN_S)
        stop = min(len(samples) / SAMPLE_RATE, words[group[-1]]["end"] + _PIECE_MARGIN_S)
        first_sample = int(start * SAMPLE_RATE)
        pieces.append(
            {
                "x": samples[first_sample : int(stop * SAMPLE_RATE)],
                "lay": [words[i]["said"] for i in group],
                "start": first_sample / SAMPLE_RATE,
                "words": group,
            }
        )
    return pieces


def _relay_per_piece(words: list[dict], pieces: list[dict], bank: Bank) -> None:
    """Several voices: lay every piece again in the slide that fits it, and take those times."""
    align_all(pieces, "piece", bank)
    for piece in pieces:
        if "ws" not in piece:
            continue  # the times of the first laying stay
        offset = piece["start"]
        for i, (start, end, _), letters in zip(piece["words"], piece["ws"], piece["ls"]):
            words[i].update(
                start=round(offset + start, 3),
                end=round(offset + end, 3),
                letters=[(letter, round(offset + a, 3), round(offset + b, 3)) for letter, a, b in letters],
                slide_index=piece["k"],
            )


def align(
    sound,
    text,
    bank: str = "auto",
    slide: str | None = None,
    minutes: float = 0,
    quiet: bool = False,
    fit: float | None = None,
    lang: str | None = None,
) -> dict:
    """Lay a whole text over a whole recording: where every word and every letter is.

    sound    a file, or samples at 16 kHz
    text     a string, a list of lines, a text file, or subtitles (only their text is used)
    bank     "auto" (every bank, in every slide, is tried on the first minute and a half and the
             best fit is taken) or the name of one bank
    slide    auto | video | piece; when not given, ETALON_SLIDE decides.
             video: the recording is laid once, in one slide.
             auto:  after that laying the recording is cut at its pauses and `one_voice` looks at
                    the pieces. One voice -> nothing more. Several voices -> every piece is laid
                    again in the slide that fits it.
             piece: the second laying is always done.
    minutes  only the first so many minutes of the recording (0 = all of it)
    quiet    print nothing
    fit      the limit of "does the text belong to the sound", in percent (see `text_fit`)
    lang     the language (see languages.py); when not given: ETALON_LANG, else Serbian

    Returns a dict:
        "words"    one dict per word: "word" (as written), "said" (its letters), "line",
                   "start", "end" (seconds), "mark" (higher = fits better), "doubt" (0, 1, or 2 for
                   the worst tenth), "letters" [(letter, start, end)], "slide"
        "fit"      the percent of the start of the sound the text explains; "match": fit >= limit
        "bank", "slide", "voices" ("one" | "several")
        "no_text"  the percent of the sound that is neither a word of the text nor silence
        "whole"    the text fitted to its end
        "sound", "lines", "minutes", "seconds" (the work), "fit_limit"
    """
    started = time.time()

    def say(message: str) -> None:
        if not quiet:
            print(message, flush=True)

    candidates = use_language(lang)
    samples = read_sound(sound)
    how = slide or slide_mode()
    if how not in MODES:
        raise EtalonError(f"'{how}' is no way of choosing the slide (there are: {', '.join(MODES)})")
    if minutes:
        samples = samples[: int(minutes * 60 * SAMPLE_RATE)]
    lines = read_text(text)
    words = [
        {"word": word, "said": said(word), "line": n} for n, line in enumerate(lines) for word in line.split()
    ]
    words = [word for word in words if word["said"]]
    spoken = [word["said"] for word in words]
    if len(samples) < SAMPLE_RATE or not spoken:
        raise EtalonError("the recording is shorter than a second, or the text has no word in it")

    if bank != "auto":
        if bank not in candidates:
            raise EtalonError(f"there is no bank '{bank}' (there are: {', '.join(candidates)})")
        candidates = {bank: candidates[bank]}
    say(
        f"   {len(samples) / SAMPLE_RATE / 60:.1f} minutes of sound, {len(spoken)} words in {len(lines)} lines | banks: {', '.join(candidates)}"
    )

    bank_name, slide_index, explained = _choose_bank_and_slide(samples, spoken, candidates, quiet)
    chosen = candidates[bank_name]
    say(f"   taken: the bank '{bank_name}', the slide {SLIDES[slide_index]:.2f}")

    limit = fit_limit(fit)
    match = bool(explained >= limit)
    verdict = "the text belongs to this sound" if match else _NO_MATCH_WARNING
    say(
        f"   the text explains {explained:.0f}% of the start of the sound (the limit: {limit:g}%) -> {verdict}"
    )

    log_bands = log_bands_long(samples, slide_index, "" if quiet else "the rows of the whole sound")
    frames = with_context(level(log_bands) / band_spread()).astype(np.float32)
    laid, unexplained, fitted_to_end = lay_long(
        frames, spoken, chosen, "" if quiet else "the whole text over the whole sound"
    )
    del frames, log_bands

    for word, result in zip(words, laid):
        if result is None:
            word.update(start=None, end=None, mark=None, letters=[])
            continue
        word.update(
            start=round(row_to_seconds(result.first_row), 3),
            end=round(row_to_seconds(result.after_last), 3),
            mark=round(result.mark, 3),
            letters=[
                (letter, round(row_to_seconds(a), 3), round(row_to_seconds(b), 3))
                for letter, a, b in result.letters
            ],
            slide_index=slide_index,
        )

    voices = "one"
    if how in ("auto", "piece"):
        pieces = _cut_at_pauses(words, samples)
        several = how == "piece" or one_voice(chosen, pieces)[0] is None
        if several and pieces:
            voices = "several"
            say("   SEVERAL VOICES: every piece is laid again in the slide that fits it")
            _relay_per_piece(words, pieces, chosen)

    marks = np.array([word["mark"] for word in words if word["mark"] is not None])
    worst_tenth, worst_quarter = (
        (np.percentile(marks, 10), np.percentile(marks, 25)) if len(marks) else (0, 0)
    )
    for word in words:
        if word["mark"] is None:
            word["doubt"] = None
        elif word["mark"] <= worst_tenth:
            word["doubt"] = 2
        elif word["mark"] <= worst_quarter:
            word["doubt"] = 1
        else:
            word["doubt"] = 0
        word["slide"] = SLIDES[word.pop("slide_index")] if "slide_index" in word else None

    result = {
        "sound": os.path.abspath(sound) if isinstance(sound, str) else None,
        "words": words,
        "lines": lines,
        "bank": bank_name,
        "slide": SLIDES[slide_index],
        "voices": voices,
        "fit": round(float(explained), 1),
        "fit_limit": limit,
        "match": match,
        "no_text": round(100 * float(np.mean(unexplained)), 1),
        "whole": bool(fitted_to_end),
        "minutes": round(len(samples) / SAMPLE_RATE / 60, 2),
        "seconds": round(time.time() - started, 1),
    }
    n_laid = sum(word["start"] is not None for word in words)
    say(
        f"   {n_laid} of {len(words)} words laid | {'several voices' if voices == 'several' else 'one voice'}"
        f" | sound that is not in the text (music, other speech): {result['no_text']:.0f}%"
        + ("" if fitted_to_end else " | NOTE: the text did not fit to its end")
        + f" | {result['seconds']:.0f}s"
    )
    return result
