"""Step 3 - the path: a text stretched over the rows of its sound.

The words become a chain of states: silence, the two halves of every letter, silence between
words (which may be skipped). The chain is stretched over the rows so that every row gets exactly
one state, the states come in order, and the sum of the fits is the largest (dynamic programming).

`lay` does this for one piece. `lay_long` does it for a whole recording, where between any two
words there may also be a gap: silence, or any sound at all at a price (music, other speech).
"""

from __future__ import annotations

import time
from typing import NamedTuple, Sequence

import numpy as np

from ..soundbank import LETTER_IDS, Bank
from ..config import BEAM, GAP_PENALTY, MAX_LETTERS, SILENCE
from ..audio.features import with_context

_IMPOSSIBLE = -1e18
_LONG_BLOCK = 4000  # rows scored at a time in lay_long

# A state of the chain: (class of sound, may it be skipped).
State = tuple[int, bool]


class Laid(NamedTuple):
    """One piece laid over its sound. Rows are 10 ms; `after_last` is exclusive."""

    fit: float  # the mean fit per row
    words: list[tuple[int, int]]  # (first row, after_last) of every word
    letters: list[list[tuple[str, int, int]]]  # per word: (letter, first row, after_last)
    row_fit: np.ndarray  # the fit of every row


class LaidWord(NamedTuple):
    """One word of a whole recording laid over its sound."""

    first_row: int
    after_last: int
    mark: float  # how well its sounds fit, against the best any sound could fit there
    letters: list[tuple[str, int, int]]


def chain(words: Sequence[str]) -> tuple[list[State], list[tuple[int, int]]]:
    """The states of a text, and for every word the index of its first and last state."""
    ids = [LETTER_IDS.get(letter, 0) for word in words for letter in word]
    states: list[State] = [(SILENCE, True)]
    word_states = []
    k = 0
    for word in words:
        first = len(states)
        for _ in word:
            previous = ids[k - 1] if k > 0 else 0
            following = ids[k + 1] if k + 1 < len(ids) else 0
            states.append((previous * MAX_LETTERS + ids[k], False))
            states.append((MAX_LETTERS * MAX_LETTERS + following * MAX_LETTERS + ids[k], False))
            k += 1
        word_states.append((first, len(states) - 1))
        states.append((SILENCE, True))
    return states, word_states


def best_path(scores: np.ndarray, optional: np.ndarray) -> np.ndarray | None:
    """The state of every row: in order, every row one state, the sum of `scores` the largest.

    `scores[t, k]` says how well row t fits state k; `optional[k]` says state k may be skipped.
    Returns None when the chain cannot be laid over the rows at all.
    """
    n_rows, n_states = scores.shape
    best = np.full(n_states, _IMPOSSIBLE)
    best[0] = scores[0, 0]
    if optional[0] and n_states > 1:
        best[1] = scores[0, 1]
    came_from = np.zeros((n_rows, n_states), np.int8)
    may_skip_into = np.zeros(n_states, bool)
    may_skip_into[2:] = optional[1:-1]
    for t in range(1, n_rows):
        stay = best
        step = np.concatenate([[_IMPOSSIBLE], best[:-1]])
        skip = np.concatenate([[_IMPOSSIBLE, _IMPOSSIBLE], best[:-2]])
        skip = np.where(may_skip_into, skip, _IMPOSSIBLE)
        top = np.maximum(stay, np.maximum(step, skip))
        came_from[t] = np.where(top == stay, 0, np.where(top == step, 1, 2))
        best = top + scores[t]
    last = n_states - 1
    if optional[-1] and n_states > 1 and best[n_states - 2] > best[n_states - 1]:
        last = n_states - 2
    if best[last] < -1e17:
        return None
    path = np.zeros(n_rows, int)
    for t in range(n_rows - 1, -1, -1):
        path[t] = last
        last -= int(came_from[t, last])
    return path


def lay(bank: Bank, rows_: np.ndarray, words: Sequence[str], pause_ends: bool = False) -> Laid | None:
    """Lay the words of one piece over its rows. None when the text cannot lie on this sound.

    The last letter of a word is looked for as "this letter before the first letter of the next
    word" - which is not what it sounds like when a pause follows. With `pause_ends` (a trial, see
    edges.py) every row may also take it as "this letter before nothing", whichever fits better.
    """
    states, word_states = chain(words)
    if not words or len(rows_) < len(states) - len(words) - 1:
        return None  # fewer rows than halves of letters
    optional = np.array([skippable for _, skippable in states])
    etalons = np.stack([bank.alone[-1] if cls == SILENCE else bank.with_neighbour[cls] for cls, _ in states])
    half_norm = 0.5 * (etalons * etalons).sum(1)[None, :]
    projected = (with_context(np.asarray(rows_, np.float32)).astype(np.float64) - bank.mean) @ bank.projection
    scores = projected @ etalons.T - half_norm
    if pause_ends and len(words) > 1:
        finals = [last for _, last in word_states[:-1]]  # the last half of the last letter of every word but the last
        before_nothing = np.stack(
            [bank.with_neighbour[MAX_LETTERS * MAX_LETTERS + states[k][0] % MAX_LETTERS] for k in finals]
        )
        other = projected @ before_nothing.T - 0.5 * (before_nothing * before_nothing).sum(1)[None, :]
        scores[:, finals] = np.maximum(scores[:, finals], other)
    path = best_path(scores, optional)
    if path is None:
        return None
    row_fit = scores[np.arange(len(path)), path] - 0.5 * (projected * projected).sum(1)
    fit = float(row_fit.sum()) / len(rows_)

    # the path never goes back, so every state is one stretch of rows
    all_states = np.arange(len(states))
    first_row = np.searchsorted(path, all_states, side="left")
    after_last = np.searchsorted(path, all_states, side="right")
    word_rows = []
    letter_rows = []
    for word, (first, last) in zip(words, word_states):
        if after_last[last] <= first_row[first]:
            return None
        word_rows.append((int(first_row[first]), int(after_last[last])))
        letter_rows.append(
            [
                (letter, int(first_row[first + 2 * j]), int(after_last[first + 2 * j + 1]))
                for j, letter in enumerate(word)
            ]
        )
    return Laid(fit, word_rows, letter_rows, row_fit.astype(np.float32))


def lay_long(
    frames: np.ndarray, words: Sequence[str], bank: Bank, progress: str = ""
) -> tuple[list[LaidWord | None], np.ndarray, bool]:
    """Lay a whole text over a whole recording, with no times given.

    `frames` are the rows of the sound, each already with its context (see `with_context`).
    Between any two words there may be a gap: silence, or any sound at the price `GAP_PENALTY`
    per row. Only the states within `BEAM` of the best one are kept at every row, so the work
    grows with the length of the recording and not with length times length.

    Returns the words (None for a word that got no rows), a mask of the rows that hold a sound
    which is neither of the text nor silence, and whether the text fitted to its end.
    """
    mean = bank.mean.astype(np.float32)
    projection = bank.projection.astype(np.float32)
    seen = np.abs(bank.alone).sum(1) > 0
    any_sound = bank.alone[seen].astype(np.float32)
    any_sound_norm = 0.5 * (any_sound * any_sound).sum(1)[None, :]
    silence = bank.alone[-1].astype(np.float32)
    silence_norm = 0.5 * float(silence @ silence)

    states, word_states = chain(words)
    n_states = len(states)
    used = sorted({cls for cls, _ in states if cls != SILENCE})
    column_of = {cls: i for i, cls in enumerate(used)}
    column = np.array([-1 if cls == SILENCE else column_of[cls] for cls, _ in states])  # -1: a gap
    etalons = bank.with_neighbour[used].astype(np.float32)
    etalon_norm = 0.5 * (etalons * etalons).sum(1)[None, :]
    optional = np.array([skippable for _, skippable in states])
    last_state_of_word = np.array([last for _, last in word_states])

    n_rows = len(frames)
    impossible = np.float32(-1e30)
    low, high = 0, min(n_states, 3)  # the window of states that are kept
    previous_low = 0
    best = np.full(high - low, impossible, np.float32)
    came_from: list[np.ndarray] = []
    lows: list[int] = []
    started = time.time()
    text_scores = gap_scores = None

    for t in range(n_rows):
        if t % _LONG_BLOCK == 0:
            projected = (frames[t : t + _LONG_BLOCK] - mean) @ projection
            text_scores = projected @ etalons.T - etalon_norm
            best_any = (projected @ any_sound.T - any_sound_norm).max(1)
            gap_scores = np.maximum(projected @ silence - silence_norm, best_any - GAP_PENALTY)
            if t and progress:
                elapsed = time.time() - started
                near = int(np.searchsorted(last_state_of_word, low + int(np.argmax(best))))
                print(
                    f"\r    {progress} | {t / 6000:.1f}/{n_rows / 6000:.1f} min of sound"
                    f" | near word {near}/{len(words)}"
                    f" | {elapsed:.0f}s, about {elapsed / t * (n_rows - t):.0f}s left   ",
                    end="",
                    flush=True,
                )
        r = t % _LONG_BLOCK
        cols = column[low:high]
        emit = np.where(cols < 0, gap_scores[r], text_scores[r, np.maximum(cols, 0)])
        if t == 0:
            best = np.full(high - low, impossible, np.float32)
            best[0] = emit[0]
            if optional[0] and high > 1:
                best[1] = emit[1]
            came_from.append(np.zeros(high - low, np.int8))
            lows.append(low)
        else:
            n = high - low
            # the last values of the states low-2 .. high-1
            before = np.full(n + 2, impossible, np.float32)
            source = best[max(0, low - 2 - previous_low) :]
            offset = max(0, previous_low - (low - 2))
            count = min(len(source), n + 2 - offset)
            before[offset : offset + count] = source[:count]
            step = before[1:-1]
            state_before = low - 1 + np.arange(n)
            skip = np.where(
                optional[np.maximum(state_before, 0)] & (state_before >= 1), before[:-2], impossible
            )
            stay = before[2:]
            top = np.maximum(stay, np.maximum(step, skip))
            came_from.append(np.where(top == stay, 0, np.where(top == step, 1, 2)).astype(np.int8))
            lows.append(low)
            best = top + emit
        previous_low = low
        alive = np.flatnonzero(best > best.max() - BEAM)
        new_low = max(0, previous_low + int(alive[0]))
        new_high = min(n_states, previous_low + int(alive[-1]) + 3)
        low, high = new_low, max(new_high, new_low + 1)
    if progress:
        print()

    # where the path ends
    end = None
    if previous_low + len(best) >= n_states and best[n_states - 1 - previous_low] > -1e29:
        end = n_states - 1
        before_end = n_states - 2 - previous_low
        if n_states >= 2 and before_end >= 0 and best[before_end] > best[n_states - 1 - previous_low]:
            end = n_states - 2
    fitted_to_end = end is not None
    if end is None:
        end = previous_low + int(np.argmax(best))  # the text is longer than the sound

    path = np.zeros(n_rows, np.int64)
    state = end
    for t in range(n_rows - 1, -1, -1):
        path[t] = state
        state -= int(came_from[t][state - lows[t]])

    # the mark of every row, and the rows that are neither text nor silence
    unexplained = np.zeros(n_rows, bool)
    got = np.empty(n_rows, np.float32)
    best_possible = np.empty(n_rows, np.float32)
    for t in range(0, n_rows, _LONG_BLOCK):
        block = slice(t, t + _LONG_BLOCK)
        projected = (frames[block] - mean) @ projection
        text_scores = projected @ etalons.T - etalon_norm
        best_possible[block] = (projected @ any_sound.T - any_sound_norm).max(1)
        cols = column[path[block]]
        got[block] = np.where(cols < 0, 0, text_scores[np.arange(len(cols)), np.maximum(cols, 0)])
        not_silence = (projected @ silence - silence_norm) < best_possible[block] - GAP_PENALTY
        unexplained[block] = (cols < 0) & not_silence

    all_states = np.arange(n_states)
    first_row = np.searchsorted(path, all_states, side="left")
    after_last = np.searchsorted(path, all_states, side="right")
    laid: list[LaidWord | None] = []
    for word, (first, last) in zip(words, word_states):
        start, stop = int(first_row[first]), int(after_last[last])
        if stop <= start:
            laid.append(None)
            continue
        letters = [
            (letter, int(first_row[first + 2 * j]), int(after_last[first + 2 * j + 1]))
            for j, letter in enumerate(word)
        ]
        laid.append(
            LaidWord(start, stop, float((got[start:stop] - best_possible[start:stop]).mean()), letters)
        )
    return laid, unexplained, fitted_to_end
