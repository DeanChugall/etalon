"""The command line:  etalon recording.wav text.txt   (or: python3 -m etalon ...)"""

from __future__ import annotations

import argparse
import os
import sys

from .align import align
from .bank import banks, make_banks
from .config import BANK_FILE
from .errors import EtalonError
from .output import FORMATS, save
from .slide import MODES, slide_mode

_LANG_HELP = "the language: sr (default), hr, bs, me, or one a bank was made for (also: ETALON_LANG)"
EXIT_ERROR = 1
EXIT_TEXT_DOES_NOT_MATCH = 2


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etalon",
        description="Where every word and every letter of a known text is in its sound. No model.",
        epilog="The whole description: `etalon` with no arguments.",
    )
    parser.add_argument("recording", nargs="?", help="a sound file (anything ffmpeg reads)")
    parser.add_argument("text", nargs="?", help="a text file, or subtitles (.srt, .vtt)")
    parser.add_argument(
        "--out", help="the name of the files to write, without the ending (default: beside the recording)"
    )
    parser.add_argument(
        "--format", default="srt,json", help=f"{', '.join(FORMATS)} - several with commas (default: srt,json)"
    )
    parser.add_argument(
        "--slide", choices=MODES, help="one voice or several (default: ETALON_SLIDE, else auto)"
    )
    parser.add_argument(
        "--fit",
        type=float,
        help="the text must explain at least so many percent of the start of the sound (default: ETALON_FIT, else 65)",
    )
    parser.add_argument(
        "--bank", default="auto", help="the name of a bank of sounds (default: the one that fits best)"
    )
    parser.add_argument("--minutes", type=float, default=0, help="only the first so many minutes")
    parser.add_argument("--lang", help=_LANG_HELP)
    parser.add_argument("--banks", action="store_true", help="make the banks of other kinds of speech, once")
    return parser


def _run(arguments: argparse.Namespace) -> int:
    if arguments.banks:
        make_banks()
        return 0
    if not arguments.recording or not arguments.text:
        print(sys.modules[__package__].__doc__)
        known = ", ".join(banks()) if os.path.isfile(BANK_FILE) else "none made yet"
        print(f"NOW: ETALON_SLIDE = {slide_mode()} | banks: {known}")
        return 0
    result = align(
        arguments.recording,
        arguments.text,
        arguments.bank,
        arguments.slide,
        arguments.minutes,
        fit=arguments.fit,
        lang=arguments.lang,
    )
    base = arguments.out or os.path.splitext(arguments.recording)[0]
    for path in save(result, base, arguments.format.split(",")):
        print(f"-> {path}", flush=True)
    # the files are written all the same; a script that calls this can tell by the exit code
    return 0 if result["match"] else EXIT_TEXT_DOES_NOT_MATCH


def _dataset_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etalon dataset",
        description="Lay every row of a dataset (a sound and its text) and write the rows out with the times of their words and letters.",
    )
    parser.add_argument(
        "dataset", help="OWNER/NAME on Hugging Face, or a folder of parquet files on this disk"
    )
    parser.add_argument("--audio_column", help="the column with the sound")
    parser.add_argument("--text_column", help="the column with what is said in the sound")
    parser.add_argument(
        "--speaker_column", help="a column that says who speaks: every speaker then gets one slide"
    )
    parser.add_argument("--out", help="the folder to write to (default: ./NAME-etalon)")
    parser.add_argument("--split", help="only the files of this split, e.g. train")
    parser.add_argument("--limit", type=int, default=0, help="only the first so many rows, to try it")
    parser.add_argument("--lang", help=_LANG_HELP)
    parser.add_argument(
        "--html",
        type=int,
        default=0,
        metavar="N",
        help="also write preview.html with the first N laid rows, to hear them (the sound is inside the page)",
    )
    parser.add_argument(
        "--push", metavar="OWNER/NAME", help="send the result to this Hugging Face repository, made PRIVATE"
    )
    return parser


def _show_columns(dataset: str, split: str | None) -> None:
    from .dataset import columns_of

    for path, columns in columns_of(dataset, split):
        print(f"The columns of {path}:")
        for name, kind in columns:
            print(f"   {name:<28s} {kind}")


def _bank_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etalon bank",
        description="Make the bank of sounds of a language from a dataset that has the times of its letters.",
    )
    parser.add_argument(
        "dataset", help="OWNER/NAME on Hugging Face, or a folder of parquet files on this disk"
    )
    parser.add_argument("--lang", required=True, help="the code the language will be called by, e.g. sl")
    parser.add_argument("--audio_column", help="the column with the sound")
    parser.add_argument("--letters_column", help="the column with [{letter, start, end}] of every row")
    parser.add_argument(
        "--speaker_column",
        help="a column that says who speaks: the bank is then made in two rounds, everybody slid to the standard voice",
    )
    parser.add_argument("--split", help="only the files of this split")
    parser.add_argument(
        "--hours", type=float, default=8.0, help="how many hours of speech to read (default 8)"
    )
    return parser


def _run_bank(arguments: argparse.Namespace) -> int:
    from .dataset import make_language_bank

    if not arguments.audio_column or not arguments.letters_column:
        _show_columns(arguments.dataset, arguments.split)
        print("Say which holds the sound and which the letters:   --audio_column NAME --letters_column NAME")
        return 0
    make_language_bank(
        arguments.dataset,
        arguments.lang,
        arguments.audio_column,
        arguments.letters_column,
        arguments.split,
        arguments.hours,
        arguments.speaker_column,
    )
    return 0


def _run_dataset(arguments: argparse.Namespace) -> int:
    from .dataset import align_dataset  # pyarrow and huggingface_hub are needed only here

    if not arguments.audio_column or not arguments.text_column:
        _show_columns(arguments.dataset, arguments.split)
        print("Say which holds the sound and which the text:   --audio_column NAME --text_column NAME")
        return 0

    align_dataset(
        arguments.dataset,
        arguments.audio_column,
        arguments.text_column,
        arguments.speaker_column,
        arguments.out,
        arguments.split,
        arguments.limit,
        arguments.push,
        arguments.html,
        arguments.lang,
    )
    return 0


def _ui_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etalon ui",
        description="Etalon in the browser: a page on this computer that does everything the command line does.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8765,
        help="the port of the page (default 8765; the next free one is taken)",
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="do not open the browser, only print the address"
    )
    return parser


def _run_ui(arguments: argparse.Namespace) -> int:
    from .ui import serve

    serve(arguments.port, not arguments.no_browser)
    return 0


def main() -> None:
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "dataset":
            sys.exit(_run_dataset(_dataset_parser().parse_args(sys.argv[2:])))
        if len(sys.argv) > 1 and sys.argv[1] in ("ui", "--ui"):
            sys.exit(_run_ui(_ui_parser().parse_args(sys.argv[2:])))
        if len(sys.argv) > 1 and sys.argv[1] == "bank":
            sys.exit(_run_bank(_bank_parser().parse_args(sys.argv[2:])))
        sys.exit(_run(_parser().parse_args()))
    except EtalonError as error:
        print(f"etalon: {error}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
