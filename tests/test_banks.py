"""The bank files: names that are taken, keeping, replacing, listing and removing. No sound is needed:
the banks here are made of random rows, in a folder of their own."""

import os
import pickle

import numpy as np
import pytest

import etalon
from etalon.config import BUILT_IN_LANGUAGES, PARLIAMENT
from etalon.dataset import make_language_bank
from etalon.dataset.bank_check import check_in_words, spoken_runs
from etalon.errors import EtalonError
from etalon.soundbank import (
    LETTER_IDS,
    check_code,
    files,
    list_banks,
    make_bank,
    remove_bank,
    save_language_bank,
)
from etalon.text import BUILT_IN


@pytest.fixture
def own_folder(tmp_path, monkeypatch):
    """The user's folder is an empty one, and the letters in use are put back afterwards."""
    before = dict(LETTER_IDS)
    monkeypatch.setattr(files, "USER_DIR", str(tmp_path))
    monkeypatch.setattr(files, "MORE_BANKS_FILE", str(tmp_path / "banks_more.pkl"))
    yield tmp_path
    LETTER_IDS.clear()
    LETTER_IDS.update(before)
    files._all_banks.clear()


def a_bank(seed=0):
    rng = np.random.default_rng(seed)
    letters = [("a", 0, 10), ("b", 10, 20), ("c", 20, 30)]
    return make_bank((rng.standard_normal((30, 26)).astype(np.float32), letters) for _ in range(20))


def test_the_codes_that_come_with_etalon_are_named_in_one_place():
    assert tuple(BUILT_IN) == BUILT_IN_LANGUAGES


@pytest.mark.parametrize("code", ["sl", "pl-radio", "SL", " cz_2 "])
def test_a_code_of_its_own_is_let_through(code):
    assert check_code(code) == code.strip().lower()


@pytest.mark.parametrize(
    "code",
    ["sr", "hr", "bs", "me", "SR", PARLIAMENT, "", "../x", "a/b", "1sl", "sl sl", "x" * 17, "bank.pkl"],
)
def test_a_code_that_is_taken_or_is_no_code_is_refused(code):
    with pytest.raises(EtalonError):
        check_code(code)


def test_a_bank_under_a_built_in_code_is_refused_before_anything_is_read(own_folder):
    with pytest.raises(EtalonError, match="comes with Etalon"):
        make_language_bank("no/such-dataset-anywhere", "sr", "audio", "letters")


def test_a_bank_is_never_replaced_unasked_and_the_old_one_is_kept(own_folder):
    first = save_language_bank("sl", a_bank(0), {"hours": 1.5, "rows": 20})
    assert os.path.isfile(first) and not os.path.isfile(first + ".bak")
    with pytest.raises(EtalonError, match="already"):
        save_language_bank("sl", a_bank(1))
    with pytest.raises(EtalonError, match="Nothing was read"):
        make_language_bank("no/such-dataset-anywhere", "sl", "audio", "letters")
    before = open(first, "rb").read()
    assert save_language_bank("sl", a_bank(1), {"hours": 2.0}, overwrite=True) == first
    assert open(first + ".bak", "rb").read() == before and open(first, "rb").read() != before


def test_the_banks_are_listed_with_what_is_known_of_them(own_folder):
    save_language_bank("sl", a_bank(), {"hours": 1.5, "rows": 20, "source": "owner/name"})
    found = {entry.name: entry for entry in list_banks()}
    assert found["sl"].kind == "language" and found["sl"].removable and found["sl"].info["hours"] == 1.5
    assert found["sl"].letters == "a b c" and found["sl"].backup == ""
    if PARLIAMENT in found:  # an installed package, or a working copy with its bank
        assert found[PARLIAMENT].kind == "built in" and not found[PARLIAMENT].removable


def test_listing_does_not_touch_the_letters_in_use(own_folder):
    save_language_bank("sl", a_bank())
    before = dict(LETTER_IDS)
    list_banks()
    assert dict(LETTER_IDS) == before


def test_a_bank_of_ones_own_is_removed_with_its_backup(own_folder):
    path = save_language_bank("sl", a_bank(0))
    save_language_bank("sl", a_bank(1), overwrite=True)
    assert remove_bank("sl") == path
    assert not os.path.exists(path) and not os.path.exists(path + ".bak")
    assert "sl" not in {entry.name for entry in list_banks()}


@pytest.mark.parametrize("name", [PARLIAMENT, "sr", "hr"])
def test_the_bank_that_comes_with_etalon_cannot_be_removed(own_folder, name):
    with pytest.raises(EtalonError, match="cannot be removed"):
        remove_bank(name)


def test_removing_a_bank_that_is_not_there_says_which_are(own_folder):
    save_language_bank("sl", a_bank())
    with pytest.raises(EtalonError, match="sl"):
        remove_bank("pl")


def test_one_of_several_banks_in_one_file_is_taken_out_and_the_file_is_kept_as_it_was(own_folder):
    more = str(own_folder / "banks_more.pkl")
    files._save(more, {"banks": {"youtube": tuple(a_bank(0)), "radio": tuple(a_bank(1))}})
    names = {entry.name: entry.kind for entry in list_banks()}
    assert names["youtube"] == "more" and names["radio"] == "more"
    remove_bank("youtube")
    with open(more, "rb") as handle:
        assert list(pickle.load(handle)["banks"]) == ["radio"]
    with open(more + ".bak", "rb") as handle:
        assert sorted(pickle.load(handle)["banks"]) == ["radio", "youtube"]
    remove_bank("radio")
    assert not os.path.exists(more)


def test_letters_said_without_a_break_make_one_run():
    timed = [("d", 0, 5), ("a", 5, 9), ("n", 9, 14), ("j", 20, 24), ("e", 24, 30)]
    assert ["".join(l for l, _, _ in run) for run in spoken_runs(timed)] == ["dan", "je"]


def test_the_check_is_said_in_words():
    assert "not checked" in check_in_words(None)
    assert "not checked" in check_in_words({"verdict": "too few rows", "laid": 3})
    good = {"verdict": "ok", "laid": 40, "within_50_ms": 91.0, "within_20_ms": 70.0, "median_ms": 10.0}
    assert "91%" in check_in_words(good) and "POOR" not in check_in_words(good)
    assert check_in_words({**good, "verdict": "poor", "within_50_ms": 12.0}).endswith("POOR")


def test_the_code_lies_in_folders_and_nothing_of_the_flat_layout_is_left():
    here = os.path.dirname(etalon.__file__)
    modules = {name for name in os.listdir(here) if name.endswith(".py")}
    assert modules == {"__init__.py", "__main__.py", "config.py", "errors.py"}
    folders = {name for name in os.listdir(here) if os.path.isfile(os.path.join(here, name, "__init__.py"))}
    assert folders == {"app", "audio", "dataset", "laying", "output", "soundbank", "text"}


def test_what_the_readme_shows_can_still_be_imported():
    from etalon.dataset import align_dataset, make_language_bank

    assert callable(align_dataset) and callable(make_language_bank)

    for name in (
        "align",
        "align_all",
        "save",
        "bank",
        "banks",
        "list_banks",
        "remove_bank",
        "make_bank",
        "read_sound",
        "said",
    ):
        assert callable(getattr(etalon, name))
