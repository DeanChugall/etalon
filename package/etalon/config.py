"""Constants and file locations. Nothing in this module does any work."""

from __future__ import annotations

import os

# --- where the data lies ------------------------------------------------------------------------
# ETALON_DATA of the environment; else the folder data/ inside the package (an installed package
# carries its bank there); else the folder the package lies in (a working copy among scripts).
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_BUNDLED_DATA = os.path.join(_PACKAGE_DIR, "data")
DATA_DIR = os.environ.get("ETALON_DATA") or (
    _BUNDLED_DATA
    if os.path.isfile(os.path.join(_BUNDLED_DATA, "band_spread.npy"))
    else os.path.dirname(_PACKAGE_DIR)
)

# The folder of the data that comes with an installed package: the banks in it cannot be removed.
BUNDLED_DATA_DIR = _BUNDLED_DATA

# The banks the user makes are written here, one file each (and looked for here first).
USER_DIR = os.environ.get("ETALON_DATA") or os.path.join(os.path.expanduser("~"), ".etalon")


def _first_there(*names: str) -> str:
    """The first of these files that is in DATA_DIR; the first name if none is there yet."""
    for name in names:
        if os.path.isfile(os.path.join(DATA_DIR, name)):
            return os.path.join(DATA_DIR, name)
    return os.path.join(DATA_DIR, names[0])


# An installed package carries its data under plain names; a working copy among the scripts it
# grew from keeps the names those scripts gave them.
BAND_SPREAD_FILE = _first_there("band_spread.npy", "band_spread10.npy")
BANK_FILE = _first_there(
    "bank_parliament.etalon", "bank_parliament.pkl", os.path.join("slaganje", "etalon_poravnanje_banka.pkl")
)
MORE_BANKS_FILE = _first_there("banks_more.pkl", os.path.join("slaganje", "etalon_banke.pkl"))

# Speech with known letter times, needed only to MAKE a bank (not to use one).
PARLIAMENT_ROWS_FILE = os.path.join(DATA_DIR, "sound_bank10.npy")
PARLIAMENT_LESSONS_FILE = os.path.join(DATA_DIR, "lessons10.pkl")

# --- the names of the banks ---------------------------------------------------------------------
# The languages that come with the package: they share the bank of the parliament, and a bank
# made by the user can never take one of their codes (it would never be used).
BUILT_IN_LANGUAGES = ("sr", "hr", "bs", "me")
PARLIAMENT = "parliament"  # the name of the bank that comes with the package
# A language with a bank of its own that comes with the package (since 0.2.0): its code, its name
# and the name of its bank. A user's own bank for it is used beside this one, or instead of it.
SLOVENIAN = "sl"
SLOVENIAN_BANK = "sl-v2"
CZECH = "cs"  # since 0.3.0
CZECH_BANK = "cs-v1"
LANGUAGE_NAMES = {SLOVENIAN: "Slovenian", CZECH: "Czech"}
# Every language whose bank comes with the package, and the name of that bank.
PACKAGE_BANKS = {SLOVENIAN: SLOVENIAN_BANK, CZECH: CZECH_BANK}

# --- the rows of the sound ----------------------------------------------------------------------
SAMPLE_RATE = 16000
FFT_SIZE = 1024
WINDOW = 400  # 25 ms
HOP = 160  # 10 ms: one row every 10 ms
LEVEL_ROWS = 25  # a row is levelled by the mean of 25 rows to each side
N_BANDS = 26
BAND_LOW_HZ, BAND_HIGH_HZ = 60, 7600

# The slides: how far the bands of a speaker are moved towards a standard voice.
SLIDES = (0.88, 0.92, 0.96, 1.0, 1.04, 1.08, 1.12, 1.16, 1.20)
DEFAULT_SLIDE = 5  # index into SLIDES, used when nothing can be measured

CONTEXT = 2  # a row is read together with 2 rows to each side
FRAME_DIM = N_BANDS * (2 * CONTEXT + 1)  # 130 numbers

# --- the classes of sound -----------------------------------------------------------------------
# A class is one HALF of a letter together with its neighbour:
#   first half:  previous letter * MAX_LETTERS + letter
#   second half: MAX_LETTERS**2 + next letter * MAX_LETTERS + letter
MAX_LETTERS = 48
SILENCE = 2 * MAX_LETTERS * MAX_LETTERS

# --- the bank -----------------------------------------------------------------------------------
BANK_DIM = 40  # the rows are turned into 40 numbers that pull the sounds apart
MIN_ROWS_PER_ETALON = 50  # a half-letter-with-neighbour needs 50 rows to get an etalon of its own
BANK_SEED = 1
BANK_RUNS = 8000  # the parliament bank is made of 8000 runs

# --- a whole recording --------------------------------------------------------------------------
GAP_PENALTY = 2.0  # the price, per row, of a sound that is neither in the text nor silence
BEAM = 800.0  # states further than this from the best one are dropped
START_ROWS = 9000  # the bank, the slide and the text check are decided on the first 90 s
START_WORDS = 500

# --- does the text belong to the sound ----------------------------------------------------------
# The text must explain at least this many percent of the start of the sound.
# Measured on 12 videos (1 Dec 2026): the right text explains 76-91 %. On 8 videos of plain speech
# a wrong text (another video's, or English) explains 30-52 %, all told apart at 65. On 4 videos of
# street noise with little speech a wrong text explains 57-96 %: there this check cannot tell.
DEFAULT_FIT_LIMIT = 65.0


def row_to_seconds(row: float) -> float:
    """The time, in seconds, at which a 10 ms row begins."""
    return (row + 1.25) / 100.0
