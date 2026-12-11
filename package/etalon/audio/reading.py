"""The sound: a file or samples -> int16 samples at 16 kHz, one channel."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import wave

import numpy as np

from ..config import SAMPLE_RATE
from ..errors import EtalonError


def _read_plain_wav(path: str) -> np.ndarray | None:
    """A 16 kHz, mono, 16-bit .wav is read directly; anything else returns None."""
    try:
        with wave.open(path, "rb") as wav:
            if wav.getframerate() == SAMPLE_RATE and wav.getnchannels() == 1 and wav.getsampwidth() == 2:
                return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").copy()
    except (wave.Error, EOFError):
        pass
    return None


def decode_bytes(data: bytes) -> np.ndarray | None:
    """The bytes of a sound file (as a dataset keeps them) -> int16 samples at 16 kHz, or None."""
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            if wav.getframerate() == SAMPLE_RATE and wav.getnchannels() == 1 and wav.getsampwidth() == 2:
                return np.frombuffer(wav.readframes(wav.getnframes()), "<i2").copy()
    except (wave.Error, EOFError):
        pass
    if not shutil.which("ffmpeg"):
        raise EtalonError("ffmpeg is needed to read the sound of this dataset")
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        "pipe:0",
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
    ]
    decoded = subprocess.run(command, input=data, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    if decoded.returncode != 0 or len(decoded.stdout) < 2 * SAMPLE_RATE // 10:
        return None
    return np.frombuffer(decoded.stdout, "<i2").copy()


def read_sound(sound) -> np.ndarray:
    """A recording as int16 samples at 16 kHz.

    `sound` is a file, or samples already at 16 kHz (int16, or float in -1..1).
    Any file other than a plain 16 kHz mono .wav is decoded with ffmpeg.
    """
    if not isinstance(sound, str):
        samples = np.asarray(sound).reshape(-1)
        if samples.dtype.kind in "iu":
            return samples.astype(np.int16)
        return (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    if not os.path.isfile(sound):
        raise EtalonError(f"the recording {sound} is not there")
    if sound.lower().endswith(".wav"):
        samples = _read_plain_wav(sound)
        if samples is not None:
            return samples
    if not shutil.which("ffmpeg"):
        raise EtalonError(
            "ffmpeg is needed to read this recording "
            "(only a plain 16 kHz, one channel, 16 bit .wav is read without it)"
        )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        sound,
        "-f",
        "s16le",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "pipe:1",
    ]
    decoded = subprocess.run(command, stdout=subprocess.PIPE)
    if decoded.returncode != 0 or len(decoded.stdout) < 2 * SAMPLE_RATE // 10:
        raise EtalonError(f"ffmpeg could not read {sound}")
    return np.frombuffer(decoded.stdout, "<i2").copy()
