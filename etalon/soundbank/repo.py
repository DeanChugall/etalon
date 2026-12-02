"""A store of banks on Hugging Face: a repository the banks are sent to and fetched from.

    etalon banks push youtube-v1 --repo OWNER/NAME      send a bank of this disk to the store
    etalon banks pull youtube-v1 --repo OWNER/NAME      fetch one from the store to this disk
    etalon banks --repo OWNER/NAME                      what the store holds

The store is a MODEL repository. It is made PRIVATE when it is made here, and a bank is not sent
to a repository that is public unless that is asked for in so many words (`public=True`,
--public): a bank may be made from speech that is not free to hand on.

In the store a bank is two files: NAME.etalon (the bank) and NAME.json (its card, so that the
store can be listed without fetching every bank). A name in the store is a version: it is not
written over unless `overwrite` says so - a bank that changes gets a new name (youtube-v2).

Only .etalon files travel. They hold numbers and a card, no code (format.py), and a fetched file
is checked against its own SHA-256 before it is kept. The old pickle files are never sent or
fetched.

Needs huggingface_hub (pip install "cawn-etalon[hf]") and a login of this computer
(huggingface-cli login) that may read, or write, the repository.
"""

from __future__ import annotations

import json
import os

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


def repo_banks(repo: str | None = None) -> list[dict]:
    """The cards of the banks in the store, by name."""
    repo = the_repo(repo)
    hub = _hub()
    try:
        names = hub.HfApi().list_repo_files(repo, repo_type=_TYPE)
    except Exception as problem:
        raise _said(problem, repo) from None
    cards = []
    for name in sorted(names):
        if not name.endswith(".json") or "/" in name or name[: -len(".json")] + EXTENSION not in names:
            continue
        try:
            with open(hub.hf_hub_download(repo, name, repo_type=_TYPE), encoding="utf-8") as handle:
                card = json.load(handle)
        except Exception as problem:
            raise _said(problem, repo) from None
        if isinstance(card, dict) and card.get("kind") == "etalon-bank":
            cards.append(card)
    return cards


def push_bank(name: str, repo: str | None = None, overwrite: bool = False, public: bool = False) -> str:
    """Send a bank of this disk to the store. Returns the address of the store.

    The repository is made, private, if it is not there. A bank is not sent to a public repository
    unless `public`; a name that is in the store is not written over unless `overwrite`.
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
        there = api.list_repo_files(repo, repo_type=_TYPE)
    except Exception as problem:
        raise _said(problem, repo) from None
    if not is_private and not public:
        raise EtalonError(
            f"the store {repo} is PUBLIC: everybody could fetch the bank. Nothing was sent. Make the repository "
            "private on Hugging Face, or - if the bank may be given to everybody - add --public"
        )
    if name + EXTENSION in there and not overwrite:
        raise EtalonError(
            f"the store {repo} holds a bank called '{name}' already. A name in the store is a version and is not "
            "written over: give the changed bank a new name (youtube-v2). To write over it all the same: --overwrite"
        )
    card = read_card(record.path)
    try:
        api.create_commit(
            repo,
            repo_type=_TYPE,
            operations=[
                hub.CommitOperationAdd(path_in_repo=name + EXTENSION, path_or_fileobj=record.path),
                hub.CommitOperationAdd(
                    path_in_repo=name + ".json",
                    path_or_fileobj=json.dumps(card, ensure_ascii=False, indent=1).encode("utf-8"),
                ),
            ],
            commit_message=f"the bank {name}",
        )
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
        fetched = hub.hf_hub_download(repo, name + EXTENSION, repo_type=_TYPE)
    except Exception as problem:
        kinds = " ".join(kind.__name__ for kind in type(problem).__mro__)
        if "EntryNotFound" in kinds:
            raise EtalonError(
                f"the store {repo} holds no bank called '{name}' (what it holds:  etalon banks --repo {repo})"
            ) from None
        raise _said(problem, repo) from None
    card = read_card(fetched)
    if card.get("name") != name:
        raise EtalonError(
            f"the file {name}{EXTENSION} of the store says it is the bank '{card.get('name')}': it is not kept"
        )
    return import_bank(fetched, overwrite)
