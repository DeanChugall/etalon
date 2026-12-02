"""The store of banks on Hugging Face, tried against a made-up Hugging Face (a folder on this disk):
what is sent, what is refused, and that a fetched bank is checked before it is kept."""

import json
import os

import numpy as np
import pytest

from etalon.errors import EtalonError
from etalon.soundbank import (
    LETTER_IDS,
    files,
    list_banks,
    make_bank,
    read_bank_file,
    remove_bank,
    repo,
    save_language_bank,
)


class EntryNotFoundError(Exception):
    pass


class RepositoryNotFoundError(Exception):
    pass


class _Hub:
    """What repo.py uses of huggingface_hub, over a folder: one sub-folder is one repository."""

    def __init__(self, root):
        self.root = str(root)
        self.private: dict[str, bool] = {}
        self.commits: list[tuple[str, list[str]]] = []

    def _folder(self, name):
        return os.path.join(self.root, name.replace("/", "__"))

    class _Info:
        def __init__(self, private):
            self.private = private

    def HfApi(self):
        return self

    def CommitOperationAdd(self, path_in_repo, path_or_fileobj):
        return (path_in_repo, path_or_fileobj)

    def create_repo(self, name, repo_type, private, exist_ok):
        assert repo_type == "model" and exist_ok
        os.makedirs(self._folder(name), exist_ok=True)
        self.private.setdefault(name, private)

    def repo_info(self, name, repo_type):
        if name not in self.private:
            raise RepositoryNotFoundError("404")
        return self._Info(self.private[name])

    def list_repo_files(self, name, repo_type):
        if name not in self.private:
            raise RepositoryNotFoundError("404 Client Error")
        return sorted(os.listdir(self._folder(name)))

    def create_commit(self, name, repo_type, operations, commit_message):
        for path, content in operations:
            data = content if isinstance(content, bytes) else open(content, "rb").read()
            with open(os.path.join(self._folder(name), path), "wb") as handle:
                handle.write(data)
        self.commits.append((name, [path for path, _ in operations]))

    def hf_hub_download(self, name, filename, repo_type):
        if name not in self.private:
            raise RepositoryNotFoundError("404 Client Error")
        path = os.path.join(self._folder(name), filename)
        if not os.path.isfile(path):
            raise EntryNotFoundError(filename)
        return path


@pytest.fixture
def world(tmp_path, monkeypatch):
    """An empty folder of the user's, an empty Hugging Face, and one bank ('sl') on the disk."""
    before = dict(LETTER_IDS)
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(files, "USER_DIR", str(home))
    monkeypatch.setattr(files, "MORE_BANKS_FILE", str(home / "banks_more.pkl"))
    monkeypatch.delenv(repo.REPO_ENV, raising=False)
    hub = _Hub(tmp_path / "hf")
    monkeypatch.setattr(repo, "_hub", lambda: hub)
    files.forget()
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    rng = np.random.default_rng(0)
    made = make_bank(
        (rng.standard_normal((30, 26)).astype(np.float32), [("a", 0, 10), ("b", 10, 20), ("c", 20, 30)])
        for _ in range(20)
    )
    save_language_bank("sl", made, {"hours": 2, "licence": "CC BY 4.0", "source": "owner/set"})
    yield hub
    LETTER_IDS.clear()
    LETTER_IDS.update(before)
    files.forget()


def test_a_bank_is_sent_to_a_store_that_is_made_private(world):
    assert repo.push_bank("sl", "me/banks") == "https://huggingface.co/me/banks"
    assert world.private == {"me/banks": True}
    assert world.commits == [("me/banks", ["sl.etalon", "sl.json"])]  # the bank and its card, in one commit
    cards = repo.repo_banks("me/banks")
    assert (
        [card["name"] for card in cards] == ["sl"]
        and cards[0]["licence"] == "CC BY 4.0"
        and cards[0]["hours"] == 2
    )
    assert cards[0]["sha256"] == {e.name: e for e in list_banks()}["sl"].info["sha256"]


def test_a_name_in_the_store_is_a_version_and_is_not_written_over_unasked(world):
    repo.push_bank("sl", "me/banks")
    with pytest.raises(EtalonError, match="is a version"):
        repo.push_bank("sl", "me/banks")
    repo.push_bank("sl", "me/banks", overwrite=True)
    assert len(world.commits) == 2


def test_nothing_is_sent_to_a_public_store_unless_that_is_said(world):
    world.create_repo("me/open", "model", False, True)
    with pytest.raises(EtalonError, match="PUBLIC"):
        repo.push_bank("sl", "me/open")
    assert world.commits == []
    repo.push_bank("sl", "me/open", public=True)
    assert world.commits == [("me/open", ["sl.etalon", "sl.json"])]


def test_the_bank_that_comes_with_etalon_and_banks_that_are_not_there_are_not_sent(world):
    with pytest.raises(EtalonError, match="no bank called"):
        repo.push_bank("pl", "me/banks")
    with pytest.raises(EtalonError):
        repo.push_bank("parliament", "me/banks")
    assert world.commits == []


def test_a_bank_in_a_file_of_the_old_kind_is_never_sent(world, tmp_path):
    import pickle

    from etalon.config import BANK_DIM, BANK_RUNS

    made, letters, _ = read_bank_file(os.path.join(files.USER_DIR, "sl.etalon"))
    with open(os.path.join(files.USER_DIR, "bank_old.pkl"), "wb") as handle:
        pickle.dump({"bank": tuple(made), "lid": letters, "npar": BANK_RUNS, "dim": BANK_DIM}, handle)
    with pytest.raises(EtalonError, match="old kind"):
        repo.push_bank("old", "me/banks")
    assert world.commits == []


def test_a_bank_is_fetched_checked_and_kept(world):
    repo.push_bank("sl", "me/banks")
    here = os.path.join(files.USER_DIR, "sl.etalon")
    sent = open(here, "rb").read()
    remove_bank("sl")
    assert repo.pull_bank("sl", "me/banks") == here and open(here, "rb").read() == sent
    assert {e.name: e.usable for e in list_banks()}["sl"]
    with pytest.raises(EtalonError, match="already"):
        repo.pull_bank("sl", "me/banks")
    repo.pull_bank("sl", "me/banks", overwrite=True)
    assert os.path.isfile(here + ".bak")


def test_a_fetched_file_that_was_changed_is_not_kept(world):
    import zipfile

    repo.push_bank("sl", "me/banks")
    remove_bank("sl")
    in_store = os.path.join(world._folder("me/banks"), "sl.etalon")
    with zipfile.ZipFile(in_store) as archive:
        content = {name: archive.read(name) for name in archive.namelist()}
    card = json.loads(content["card.json"])
    card["letters"] = {"#": 0, "a": 3, "b": 2, "c": 1}
    content["card.json"] = json.dumps(card).encode()
    with zipfile.ZipFile(in_store, "w") as archive:
        for name, data in content.items():
            archive.writestr(name, data)
    with pytest.raises(EtalonError, match="damaged or changed"):
        repo.pull_bank("sl", "me/banks")
    assert "sl" not in {e.name for e in list_banks()}


def test_a_file_that_says_it_is_another_bank_is_not_kept(world):
    repo.push_bank("sl", "me/banks")
    folder = world._folder("me/banks")
    os.replace(os.path.join(folder, "sl.etalon"), os.path.join(folder, "other.etalon"))
    with pytest.raises(EtalonError, match="says it is the bank 'sl'"):
        repo.pull_bank("other", "me/banks")


def test_what_is_not_in_the_store_and_a_store_that_is_not_there_are_said_plainly(world):
    repo.push_bank("sl", "me/banks")
    with pytest.raises(EtalonError, match="holds no bank called 'pl'"):
        repo.pull_bank("pl", "me/banks")
    with pytest.raises(EtalonError, match="is not there, or this computer's login may not see it"):
        repo.repo_banks("me/nothing")
    with pytest.raises(EtalonError, match="is not there, or this computer's login may not see it"):
        repo.pull_bank("sl", "me/nothing")


@pytest.mark.parametrize("name", ["", "banks", "a/b/c", "/x", "x/"])
def test_the_store_must_be_named_owner_and_name(world, name):
    with pytest.raises(EtalonError, match="say which store"):
        repo.the_repo(name)


def test_the_store_of_the_environment_is_used_when_none_is_given(world, monkeypatch):
    monkeypatch.setenv(repo.REPO_ENV, "me/banks")
    repo.push_bank("sl")
    assert [card["name"] for card in repo.repo_banks()] == ["sl"]
