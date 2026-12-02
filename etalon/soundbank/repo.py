"""A store of banks on Hugging Face: a repository the banks are sent to and fetched from.

    etalon banks push youtube-v1 --repo OWNER/NAME      send a bank of this disk to the store
    etalon banks pull youtube-v1 --repo OWNER/NAME      fetch one from the store to this disk
    etalon banks --repo OWNER/NAME                      what the store holds

The store is a MODEL repository. It is made PRIVATE when it is made here, and a bank is not sent
to a repository that is public unless that is asked for in so many words (`public=True`,
--public): a bank may be made from speech that is not free to hand on.

HOW THE STORE IS LAID OUT. Every bank has a folder of its own, and a name that ends in a version
(-v1, -v2 ...) is a folder inside the folder of its family:

    README.md                          the card of the store: every bank it holds, what each was made
                                       from, its licence, its check, how to fetch it. Written anew at every push.
    youtube/v1/youtube-v1.etalon       the bank
    youtube/v1/card.json               its card (a copy of the one inside the file, so that the store
                                       can be listed without fetching every bank)
    youtube/v2/youtube-v2.etalon ...
    sl/sl.etalon, sl/card.json         a bank whose name has no version

A name in the store is a version: it is not written over by ANOTHER bank unless `overwrite` says
so - a bank that changes gets a new name (youtube-v2). Sending the very same bank again (the same
SHA-256) is always allowed: it only brings its card and the card of the store up to date.

Only .etalon files travel. They hold numbers and a card, no code (format.py), and a fetched file
is checked against its own SHA-256 before it is kept. The old pickle files are never sent or
fetched.

Needs huggingface_hub (pip install "cawn-etalon[hf]") and a login of this computer
(huggingface-cli login) that may read, or write, the repository.
"""

from __future__ import annotations

import json
import os
import re

from ..errors import EtalonError
from .files import _records, check_name, import_bank
from .format import EXTENSION, read_card

REPO_ENV = "ETALON_BANKS_REPO"  # the store used when --repo is not given
_TYPE = "model"


def _hub():
    try:
        import huggingface_hub
    except ImportError:
        raise EtalonError(
            'the store of banks needs huggingface_hub:  pip install "cawn-etalon[hf]"'
        ) from None
    return huggingface_hub


def the_repo(repo: str | None) -> str:
    """The store to use: the argument, else ETALON_BANKS_REPO of the environment - or an error."""
    repo = (repo or os.environ.get(REPO_ENV) or "").strip()
    if repo.count("/") != 1 or not all(repo.split("/")):
        raise EtalonError(
            f"say which store:  --repo OWNER/NAME  (or set {REPO_ENV}). It is a model repository on Hugging Face; "
            "`etalon banks push` makes it, private, if it is not there"
        )
    return repo


def _said(problem: Exception, repo: str) -> EtalonError:
    kinds = " ".join(kind.__name__ for kind in type(problem).__mro__)
    if "RepositoryNotFound" in kinds or "401" in str(problem)[:60] or "404" in str(problem)[:60]:
        return EtalonError(
            f"the store {repo} is not there, or this computer's login may not see it (it is private). "
            "Log in as someone who may:  huggingface-cli login"
        )
    return EtalonError(
        f"the store {repo} could not be reached ({type(problem).__name__}: {str(problem)[:160]})"
    )


def place(name: str) -> str:
    """The folder of a bank in the store: FAMILY/VERSION for a name that ends in a version
    (youtube-v2 -> youtube/v2), else the name itself (sl -> sl)."""
    versioned = re.fullmatch(r"(.+)-(v[0-9][a-z0-9._]*)", name)
    return f"{versioned.group(1)}/{versioned.group(2)}" if versioned else name


def _in_store(names: list[str]) -> dict[str, tuple[str, str]]:
    """What the store holds: name of a bank -> (the path of its file, the path of its card).
    Banks sent by the first 0.1.4 trial lie at the top, NAME.etalon beside NAME.json; they are still found."""
    found: dict[str, tuple[str, str]] = {}
    for path in names:
        if not path.endswith(EXTENSION):
            continue
        name = path.rsplit("/", 1)[-1][: -len(EXTENSION)]
        folder = path.rsplit("/", 1)[0] if "/" in path else ""
        card = f"{folder}/card.json" if folder else name + ".json"
        if card in names and (folder == place(name) or not folder):
            if name not in found or folder:  # its own folder wins over a file left at the top
                found[name] = (path, card)
    return found


def _cards(hub, repo: str, names: list[str]) -> list[dict]:
    cards = []
    for name, (_, card_path) in sorted(_in_store(names).items()):
        try:
            with open(hub.hf_hub_download(repo, card_path, repo_type=_TYPE), encoding="utf-8") as handle:
                card = json.load(handle)
        except Exception as problem:
            raise _said(problem, repo) from None
        if isinstance(card, dict) and card.get("kind") == "etalon-bank" and card.get("name") == name:
            cards.append(card)
    return cards


def repo_banks(repo: str | None = None) -> list[dict]:
    """The cards of the banks in the store, by name."""
    repo = the_repo(repo)
    hub = _hub()
    try:
        names = list(hub.HfApi().list_repo_files(repo, repo_type=_TYPE))
    except Exception as problem:
        raise _said(problem, repo) from None
    return _cards(hub, repo, names)


def _languages(card: dict) -> list[str]:
    """The languages of a bank as Hugging Face names them in the head of a card."""
    code = str(card.get("language") or "")
    if code == "sr":
        return ["sr", "hr", "bs"]  # and Montenegrin, which has no two-letter code
    return [code] if re.fullmatch(r"[a-z]{2,3}", code) else []


def _check_words(card: dict) -> str:
    check = card.get("check") or {}
    if check.get("within_50_ms") is None:
        return "see its note" if card.get("note") else "not checked"
    return f"{check['within_50_ms']:.0f}% of letter starts within 50 ms on {check.get('laid', '?')} rows kept out of it"


def store_card(cards: list[dict], repo: str) -> str:
    """README.md of the store: the card Hugging Face shows on the page of the repository."""
    cards = sorted(cards, key=lambda card: str(card.get("name")))
    languages = sorted({code for card in cards for code in _languages(card)})
    head = [
        "---",
        "license: other",
        "library_name: cawn-etalon",
        "tags:",
        "- etalon",
        "- forced-alignment",
        "- speech",
    ]
    if languages:
        head += ["language:"] + [f"- {code}" for code in languages]
    head.append("---")
    lines = head + [
        "",
        "# Banks of sounds for Etalon",
        "",
        "[Etalon](https://github.com/DeanChugall/etalon) lays a known text over its sound: where every word and every "
        "letter begins and ends. It does so by comparing the sound with a **bank of sounds** - the usual sound of every "
        "half of every letter next to each of its neighbours - made once from speech whose letter times were known. "
        "This repository is a store of such banks. Each is one file, `NAME.etalon`.",
        "",
        "| bank | for | made | hours of speech | licence of the speech | check | SHA-256 |",
        "|---|---|---|---|---|---|---|",
    ]
    for card in cards:
        name = str(card.get("name"))
        lines.append(
            f"| [`{name}`](https://huggingface.co/{repo}/tree/main/{place(name)}) | {'sr, hr, bs, me' if card.get('language') == 'sr' else card.get('language', '')} | "
            f"{card.get('made', '')} | {card.get('hours', '')} | {card.get('licence') or 'not stated'} | {_check_words(card)} | "
            f"`{str(card.get('sha256', ''))[:16]}…` |"
        )
    lines += [
        "",
        "## Using a bank",
        "",
        "```",
        'pip install "cawn-etalon[hf]"',
        "huggingface-cli login                                   # an account that may read this repository",
        f"etalon banks --repo {repo}                 # what the store holds",
        f"etalon banks pull NAME --repo {repo}       # fetch a bank; it is checked against its SHA-256",
        "etalon recording.wav text.txt --bank NAME               # lay a recording with it",
        "```",
        "",
        "Without `--bank`, Etalon tries every bank of the language on the start of a recording and lays with the one "
        "that fits best.",
        "",
        "## What a bank file is",
        "",
        "`NAME.etalon` is a zip archive: four tables of numbers (`mean.npy`, `projection.npy`, `alone.npy`, "
        "`with_neighbour.npy`) and `card.json`, which says what the bank is. There is no code in it and none is run "
        "when it is read. The SHA-256 in the card is taken over the numbers and the letters; a file that was changed "
        "is refused. A name is a version: a bank that changes gets a new name (`-v2`), the old one stays.",
        "",
        "A bank is made *from* speech, and the licence of that speech decides what may be done with the bank. It is "
        "written in the card of every bank as its maker stated it.",
        "",
        "## The banks",
    ]
    for card in cards:
        name = str(card.get("name"))
        lines += ["", f"### {name}", "", f"`{place(name)}/{name}{EXTENSION}`", "", "| | |", "|---|---|"]
        rows = [
            ("for", "Serbian, Croatian, Bosnian, Montenegrin (`--lang sr`, `hr`, `bs`, `me`)" if card.get("language") == "sr" else f"`--lang {card.get('language', '')}`"),
            ("made", card.get("made")),
            ("made from", card.get("source")),
            ("hours of speech", card.get("hours")),
            ("rows", card.get("rows")),
            ("speakers", card.get("speakers")),
            ("made beside the bank", card.get("beside")),
            ("licence of the speech", card.get("licence") or "not stated"),
            ("check", _check_words(card)),
            ("note", card.get("note")),
            ("etalons", card.get("etalons")),
            ("letters", " ".join(letter for letter in (card.get("letters") or {}) if letter != "#")),
            ("format", card.get("format")),
            ("SHA-256", f"`{card.get('sha256', '')}`"),
        ]  # fmt: skip
        lines += [f"| {what} | {value} |" for what, value in rows if value not in (None, "")]
    return "\n".join(lines) + "\n"


def push_bank(name: str, repo: str | None = None, overwrite: bool = False, public: bool = False) -> str:
    """Send a bank of this disk to the store, into its own folder, and write the card of the store
    anew. Returns the address of the store.

    The repository is made, private, if it is not there. A bank is not sent to a public repository
    unless `public`. A name that is in the store is not written over by another bank unless
    `overwrite`; the very same bank (the same SHA-256) may always be sent again.
    """
    repo = the_repo(repo)
    name = str(name or "").strip().lower()
    record = next((r for r in _records() if r.name == name), None)
    if record is None:
        raise EtalonError(f"there is no bank called '{name}' on this disk (the names:  etalon banks)")
    if record.kind == "built in":
        raise EtalonError("the bank of the parliament comes with Etalon: everybody who has Etalon has it")
    if record.file_format != "etalon":
        raise EtalonError(
            f"'{name}' is kept in a file of the old kind, which is never sent anywhere. Write it as a .etalon file "
            f"first:  etalon banks convert {name}"
        )
    hub = _hub()
    api = hub.HfApi()
    try:
        api.create_repo(repo, repo_type=_TYPE, private=True, exist_ok=True)
        is_private = bool(api.repo_info(repo, repo_type=_TYPE).private)
        names = list(api.list_repo_files(repo, repo_type=_TYPE))
    except Exception as problem:
        raise _said(problem, repo) from None
    if not is_private and not public:
        raise EtalonError(
            f"the store {repo} is PUBLIC: everybody could fetch the bank. Nothing was sent. Make the repository "
            "private on Hugging Face, or - if the bank may be given to everybody - add --public"
        )
    card = read_card(record.path)
    held = _cards(hub, repo, names)
    same_name = next((other for other in held if other.get("name") == name), None)
    if same_name is not None and same_name.get("sha256") != card.get("sha256") and not overwrite:
        raise EtalonError(
            f"the store {repo} holds ANOTHER bank called '{name}'. A name in the store is a version and is not "
            "written over: give the changed bank a new name (youtube-v2). To write over it all the same: --overwrite"
        )
    folder = place(name)
    operations = [
        hub.CommitOperationAdd(path_in_repo=f"{folder}/{name}{EXTENSION}", path_or_fileobj=record.path),
        hub.CommitOperationAdd(
            path_in_repo=f"{folder}/card.json",
            path_or_fileobj=json.dumps(card, ensure_ascii=False, indent=1).encode("utf-8"),
        ),
        hub.CommitOperationAdd(
            path_in_repo="README.md",
            path_or_fileobj=store_card(
                [other for other in held if other.get("name") != name] + [card], repo
            ).encode("utf-8"),
        ),
    ]
    for left_at_the_top in (name + EXTENSION, name + ".json"):  # as the first trial of 0.1.4 sent it
        if left_at_the_top in names:
            operations.append(hub.CommitOperationDelete(path_in_repo=left_at_the_top))
    try:
        api.create_commit(repo, repo_type=_TYPE, operations=operations, commit_message=f"the bank {name}")
    except Exception as problem:
        raise _said(problem, repo) from None
    return f"https://huggingface.co/{repo}"


def pull_bank(name: str, repo: str | None = None, overwrite: bool = False) -> str:
    """Fetch a bank from the store to this disk. Returns its file.

    The fetched file is read in full and checked against its own SHA-256 before it is kept. A bank
    of that name that is here already is not replaced unless `overwrite` (it is then kept as .bak).
    """
    repo = the_repo(repo)
    name = check_name(name)
    hub = _hub()
    try:
        names = list(hub.HfApi().list_repo_files(repo, repo_type=_TYPE))
    except Exception as problem:
        raise _said(problem, repo) from None
    held = _in_store(names)
    if name not in held:
        raise EtalonError(
            f"the store {repo} holds no bank called '{name}' (what it holds:  etalon banks --repo {repo})"
        )
    try:
        fetched = hub.hf_hub_download(repo, held[name][0], repo_type=_TYPE)
    except Exception as problem:
        raise _said(problem, repo) from None
    card = read_card(fetched)
    if card.get("name") != name:
        raise EtalonError(
            f"the file {held[name][0]} of the store says it is the bank '{card.get('name')}': it is not kept"
        )
    return import_bank(fetched, overwrite)
