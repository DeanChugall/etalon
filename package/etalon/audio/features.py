"""Step 1 - the rows: the sound becomes one row of 26 bands every 10 ms.

Every row is levelled (the microphone and the loudness go away) and divided by the usual spread of
its band. A slide moves all the bands of a speaker towards a standard voice.
"""

from __future__ import annotations

import os
import time

import numpy as np

from ..config import (
    BAND_HIGH_HZ,
    BAND_LOW_HZ,
    BAND_SPREAD_FILE,
    CONTEXT,
    FFT_SIZE,
    HOP,
    LEVEL_ROWS,
    N_BANDS,
    SAMPLE_RATE,
    SLIDES,
    WINDOW,
)
from ..errors import EtalonError

_PREEMPHASIS = 0.97
_LONG_BLOCK = 6000  # rows computed at a time for a long recording (one minute)


def _hz_to_mel(hz):
    return 2595 * np.log10(1 + hz / 700.0)


def _mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595.0) - 1)


def filterbank(slide: float, n_bands: int = N_BANDS) -> np.ndarray:
    """The triangular mel bands (60-7600 Hz) as they lie for a voice slid by `slide`."""
    edges_hz = _mel_to_hz(np.linspace(_hz_to_mel(BAND_LOW_HZ), _hz_to_mel(BAND_HIGH_HZ), n_bands + 2))
    points = np.minimum(SAMPLE_RATE / 2 - 1, edges_hz / slide)
    bins = np.floor((FFT_SIZE + 1) * points / SAMPLE_RATE).astype(int)
    bank = np.zeros((n_bands, FFT_SIZE // 2 + 1), np.float32)
    for i in range(n_bands):
        left, centre, right = bins[i], bins[i + 1], bins[i + 2]
        for k in range(left, centre):
            bank[i, k] = (k - left) / max(1, centre - left)
        for k in range(centre, max(right, centre + 1)):
            bank[i, k] = (right - k) / max(1, right - centre) if right > centre else 1.0
    return bank


FILTERBANKS = [filterbank(slide) for slide in SLIDES]
_HANN = np.hanning(WINDOW).astype(np.float32)
_band_spread: list[np.ndarray] = []


def band_spread() -> np.ndarray:
    """The usual spread of every band (read once from its file)."""
    if not _band_spread:
        if not os.path.isfile(BAND_SPREAD_FILE):
            raise EtalonError(f"{BAND_SPREAD_FILE} is not there (the usual spread of every band)")
        _band_spread.append(np.load(BAND_SPREAD_FILE).astype(np.float32))
    return _band_spread[0]


def _preemphasised(samples) -> np.ndarray:
    y = np.asarray(samples, np.float32).reshape(-1)
    return np.append(y[:1], y[1:] - _PREEMPHASIS * y[:-1])


def power(samples) -> np.ndarray:
    """The power spectrum of every 25 ms window, one window every 10 ms."""
    y = _preemphasised(samples)
    if len(y) < WINDOW:
        y = np.pad(y, (0, WINDOW - len(y)))
    n_rows = 1 + (len(y) - WINDOW) // HOP
    index = np.arange(WINDOW)[None, :] + HOP * np.arange(n_rows)[:, None]
    return (np.abs(np.fft.rfft(y[index] * _HANN, n=FFT_SIZE, axis=1)) ** 2).astype(np.float32)


def level(bands) -> np.ndarray:
    """Take the mean of the 25 rows to each side off every band."""
    bands = np.asarray(bands, np.float32)
    n = len(bands)
    cumulative = np.concatenate([np.zeros((1, bands.shape[1])), np.cumsum(bands, 0, dtype=np.float64)])
    first = np.maximum(0, np.arange(n) - LEVEL_ROWS)
    last = np.minimum(n, np.arange(n) + LEVEL_ROWS + 1)
    return (bands - (cumulative[last] - cumulative[first]) / (last - first)[:, None]).astype(np.float32)


def rows_from_power(power_spectrum: np.ndarray, slide_index: int) -> np.ndarray:
    """The rows of a piece in one slide, from its power spectrum."""
    log_bands = np.log(power_spectrum @ FILTERBANKS[slide_index].T + 1.0)
    return (level(log_bands) / band_spread()).astype(np.float32)


def rows(samples, slide_index: int) -> np.ndarray:
    """The rows of a piece in one slide, from its samples."""
    return rows_from_power(power(samples), slide_index)


def with_context(rows_: np.ndarray) -> np.ndarray:
    """Every row with the 2 rows before it and the 2 after it, side by side (130 numbers)."""
    n = len(rows_)
    padded = np.concatenate([np.repeat(rows_[:1], CONTEXT, 0), rows_, np.repeat(rows_[-1:], CONTEXT, 0)])
    return np.concatenate([padded[k : k + n] for k in range(2 * CONTEXT + 1)], 1)


def log_bands_long(samples, slide_index: int, progress: str = "") -> np.ndarray:
    """The log bands of a LONG recording, not levelled yet, computed a minute at a time.

    The same numbers as `power` gives, without holding the whole spectrum in memory.
    """
    y = _preemphasised(samples)
    n_rows = 1 + (len(y) - WINDOW) // HOP
    out = np.empty((n_rows, N_BANDS), np.float32)
    started = time.time()
    for start in range(0, n_rows, _LONG_BLOCK):
        stop = min(n_rows, start + _LONG_BLOCK)
        index = np.arange(WINDOW)[None, :] + HOP * np.arange(start, stop)[:, None]
        spectrum = (np.abs(np.fft.rfft(y[index] * _HANN, n=FFT_SIZE, axis=1)) ** 2).astype(np.float32)
        out[start:stop] = np.log(spectrum @ FILTERBANKS[slide_index].T + 1.0)
        if progress:
            print(
                f"\r    {progress} | {stop / _LONG_BLOCK:.0f}/{n_rows / _LONG_BLOCK:.0f} min"
                f" | {time.time() - started:.0f}s   ",
                end="",
                flush=True,
            )
    if progress:
        print()
    return out
