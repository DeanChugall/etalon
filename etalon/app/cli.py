"""The command line:  etalon recording.wav text.txt   (or: python3 -m etalon ...)"""

from __future__ import annotations

import argparse
import os
import sys

from ..config import BANK_FILE
from ..errors import EtalonError
from ..laying import MODES, align, slide_mode
from ..output import FORMATS, save
from ..soundbank import banks, list_banks, remove_bank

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
    return parser


def _run(arguments: argparse.Namespace) -> int:
    if not arguments.recording or not arguments.text:
        print(sys.modules[__package__.rpartition(".")[0]].__doc__)
        known = ", ".join(banks()) if os.path.isfile(BANK_FILE) else "none made yet"
        print(
            f"NOW: ETALON_SLIDE = {slide_mode()} | banks: {known}      (all of them, with their files:  etalon banks)"
        )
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
    from ..dataset import columns_of

    for path, columns in columns_of(dataset, split):
        print(f"The columns of {path}:")
        for name, kind in columns:
            print(f"   {name:<28s} {kind}")


def _bank_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etalon bank",
        description="Make a bank of sounds from a dataset that has the times of its letters: the bank of a new "
        "language (--lang sk), or one more bank for a language that has one (--lang sr --name youtube-v1).",
    )
    parser.add_argument(
        "dataset",
        nargs="+",
        help="OWNER/NAME on Hugging Face, or a folder of parquet files on this disk. Several may be given, one "
        "after another: the bank is then made from all of them (each must have the same columns)",
    )
    parser.add_argument(
        "--lang",
        required=True,
        help="the language of the speech: sr (hr, bs, me), or a short code of your own for another language, "
        "e.g. sk. A language that has no bank yet gets its first; one that has a bank gets one more",
    )
    parser.add_argument(
        "--name",
        help="the name of the bank, e.g. sk-v1 or youtube-v1 (needed for sr, hr, bs, me; without it the bank "
        "of another language is called by its code). A bank that changes gets a new name: sk-v2",
    )
    parser.add_argument("--audio_column", help="the column with the sound")
    parser.add_argument("--letters_column", help="the column with [{letter, start, end}] of every row")
    parser.add_argument(
        "--speaker_column",
        help="a column that says who speaks: every speaker is slid to the standard voice as a whole",
    )
    parser.add_argument("--split", help="only the files of this split")
    parser.add_argument(
        "--hours", type=float, default=8.0, help="how many hours of speech to read (default 8)"
    )
    parser.add_argument(
        "--licence",
        help="the licence of the speech the bank is made from, e.g. 'CC BY 4.0': written into the card of the bank",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the bank of this name if there is one (the old one is kept beside it as a .bak file)",
    )
    return parser


def _run_bank(arguments: argparse.Namespace) -> int:
    from ..dataset import make_language_bank, names_of_a_new_bank
    from ..soundbank import bank_file

    # what is wrong with the name or with a bank that is there already is said before anything is read
    name, _ = names_of_a_new_bank(arguments.lang, arguments.name)
    there = bank_file(name)
    if there and not arguments.overwrite:
        raise EtalonError(
            f"there is a bank called '{name}' already ({there}). To replace it add --overwrite (the old one is "
            "kept as a .bak file); to keep both, give the new one another name. Every bank:  etalon banks"
        )
    if not arguments.audio_column or not arguments.letters_column:
        for dataset in arguments.dataset:
            _show_columns(dataset, arguments.split)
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
        arguments.overwrite,
        arguments.name,
        arguments.licence,
    )
    return 0


_BANKS_HELP = """\
etalon banks                              every bank on this computer
etalon banks remove NAME                  take a bank you made away
etalon banks convert NAME                 write a bank kept in an old file (pickle) as NAME.etalon

A store of banks on Hugging Face (a private model repository; needs  pip install "cawn-etalon[hf]"):
etalon banks --repo OWNER/NAME            what the store holds
etalon banks push NAME --repo OWNER/NAME  send a bank to the store (the repository is made, private, if it is not there)
etalon banks pull NAME --repo OWNER/NAME  fetch a bank from the store
ETALON_BANKS_REPO of the environment is the store when --repo is not given."""


def _banks_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="etalon banks",
        description="The banks of sounds: on this computer, and in a store on Hugging Face.",
        epilog=_BANKS_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "action", nargs="?", choices=("list", "remove", "convert", "push", "pull"), default="list"
    )
    parser.add_argument("name", nargs="?", help="the bank, by the name the list shows")
    parser.add_argument("--repo", help="the store: OWNER/NAME of a model repository on Hugging Face")
    parser.add_argument("--yes", action="store_true", help="remove without asking")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="push: write over the bank of that name in the store. pull: replace the one here (kept as .bak)",
    )
    parser.add_argument(
        "--public", action="store_true", help="push: send even though the store is a PUBLIC repository"
    )
    return parser


def _show_banks() -> None:
    from . import bank_words

    found = list_banks()
    print("THE BANKS OF SOUNDS ON THIS COMPUTER")
    if not found:
        print("   none: the bank that comes with Etalon is not where it should be")
    for entry in found:
        print(f"\n   {entry.name}")
        print(f"      {bank_words.what_it_is(entry)}")
        if not entry.usable:
            print(f"      NOT USED: {entry.problem}")
        print(f"      {bank_words.facts(entry)}")
        if bank_words.licence(entry):
            print(f"      licence of the speech: {bank_words.licence(entry)}")
        print(f"      letters: {entry.letters}")
        if bank_words.check(entry):
            print(f"      check: {bank_words.check(entry)}")
        if bank_words.note(entry):
            print(f"      note: {bank_words.note(entry)}")
        if entry.backup:
            print(f"      the bank that was there before it is kept: {entry.backup}")
        print(f"      {bank_words.kept_as(entry)}")
        print(f"      {entry.path}")
    if any(entry.removable for entry in found):
        print(
            "\nTo remove one you made:  etalon banks remove NAME      To send one to a store:  etalon banks push NAME --repo OWNER/NAME"
        )
    else:
        print(
            "\nTo make one:  etalon bank OWNER/NAME --lang CODE --audio_column .. --letters_column ..      (all of it:  etalon banks -h)"
        )


def _show_store(repo: str | None) -> None:
    from ..dataset.bank_check import check_in_words
    from ..soundbank.repo import place, repo_banks, the_repo

    repo = the_repo(repo)
    cards = repo_banks(repo)
    here = {entry.name: entry for entry in list_banks()}
    print(f"THE BANKS IN THE STORE {repo}")
    if not cards:
        print("   none yet. Send one:  etalon banks push NAME --repo " + repo)
    for card in cards:
        name = str(card.get("name"))
        same = here.get(name) is not None and here[name].info.get("sha256") == card.get("sha256")
        where = (
            "the same bank is on this computer"
            if same
            else "ANOTHER bank of this name is on this computer" if name in here else "not on this computer"
        )
        print(f"\n   {name}      ({where})")
        facts = [
            f"for {card.get('language', '?')}",
            f"{card.get('etalons', '?')} etalons",
            f"made {card.get('made', '?')}",
        ]
        if card.get("hours"):
            facts.append(f"{card['hours']:g} hours of speech")
        if card.get("source"):
            facts.append(f"from {card['source']}")
        print("      " + " · ".join(facts))
        if card.get("licence"):
            print(f"      licence of the speech: {card['licence']}")
        if card.get("check"):
            print(f"      check: {check_in_words(card['check'])}")
        if card.get("note"):
            print(f"      note: {card['note']}")
        print(f"      {place(name)}/{name}.etalon · SHA-256 {str(card.get('sha256', ''))[:16]}…")
    if cards:
        print(f"\nTo fetch one:  etalon banks pull NAME --repo {repo}")


def _run_banks(arguments: argparse.Namespace) -> int:
    from ..soundbank import convert_bank, pull_bank, push_bank

    if arguments.action == "list":
        if arguments.repo:
            _show_store(arguments.repo)
        else:
            _show_banks()
        return 0
    if not arguments.name:
        raise EtalonError(
            f"say which bank:  etalon banks {arguments.action} NAME      (the names:  etalon banks)"
        )
    if arguments.action == "convert":
        print(
            f"written as a .etalon file: {convert_bank(arguments.name)}      (the old file is kept as .bak)"
        )
        return 0
    if arguments.action == "push":
        where = push_bank(arguments.name, arguments.repo, arguments.overwrite, arguments.public)
        print(f"sent: the bank '{arguments.name}' is in the store {where}")
        return 0
    if arguments.action == "pull":
        path = pull_bank(arguments.name, arguments.repo, arguments.overwrite)
        print(f"fetched: the bank '{arguments.name}' -> {path}      (every bank here:  etalon banks)")
        return 0
    known = {entry.name: entry for entry in list_banks()}
    entry = known.get(arguments.name)
    if entry is not None and entry.removable and not arguments.yes:
        if not sys.stdin.isatty():
            raise EtalonError(f"to remove '{entry.name}' without being asked, add --yes")
        print(
            f"The bank '{entry.name}' ({entry.path}, made {entry.made}) will be removed from this computer. It cannot be brought back."
        )
        if input("Remove it? [y/N] ").strip().lower() not in ("y", "yes"):
            print("Nothing was removed.")
            return 0
    path = remove_bank(arguments.name)  # says why not, if it cannot be
    print(f"removed: the bank '{arguments.name}' ({path})")
    return 0


def _run_dataset(arguments: argparse.Namespace) -> int:
    from ..dataset import align_dataset  # pyarrow and huggingface_hub are needed only here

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
        if len(sys.argv) > 1 and sys.argv[1] == "banks":
            sys.exit(_run_banks(_banks_parser().parse_args(sys.argv[2:])))
        sys.exit(_run(_parser().parse_args()))
    except EtalonError as error:
        print(f"etalon: {error}", file=sys.stderr)
        sys.exit(EXIT_ERROR)
