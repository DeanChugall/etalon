"""The banks on a disk: names that are taken, keeping, replacing, listing and removing; one more bank
beside a language's first; the files of Etalon up to 0.1.3. No sound is needed: the banks here are
made of random rows, in a folder of their own."""

import os
import pickle

import numpy as np
import pytest

import etalon
from etalon.config import BANK_DIM, BANK_RUNS, BUILT_IN_LANGUAGES, PARLIAMENT
from etalon.dataset import make_language_bank, names_of_a_new_bank
from etalon.dataset.bank_check import check_in_words, spoken_runs
from etalon.errors import EtalonError
from etalon.soundbank import (
    LETTER_IDS,
    banks_of,
    check_code,
    check_name,
    convert_bank,
    files,
    import_bank,
    list_banks,
    make_bank,
    read_bank_file,
    remove_bank,
    save_bank,
    save_language_bank,
)
from etalon.text import BUILT_IN, languages, use_language


@pytest.fixture
def own_folder(tmp_path, monkeypatch):
    """The user's folder is an empty one, no old shared file is there, and the letters in use are put back afterwards."""
    before = dict(LETTER_IDS)
    monkeypatch.setattr(files, "USER_DIR", str(tmp_path))
    monkeypatch.setattr(files, "DATA_DIR", str(tmp_path / "no-data-of-the-package"))  # the Slovenian bank of the package is not seen here
    monkeypatch.setattr(files, "MORE_BANKS_FILE", str(tmp_path / "banks_more.pkl"))
    files.forget()
    spoken = languages._current[0]
    yield tmp_path
    languages._current[0] = spoken  # a test may have switched the language
    LETTER_IDS.clear()
    LETTER_IDS.update(before)
    files.forget()


def a_bank(seed=0, letters="abc"):
    rng = np.random.default_rng(seed)
    timed = [(letter, 10 * i, 10 * i + 10) for i, letter in enumerate(letters)]
    return make_bank(
        (rng.standard_normal((10 * len(letters), 26)).astype(np.float32), timed) for _ in range(20)
    )


def a_new_language(code, seed=0, letters="abc", **more):
    """The first bank of a language, as `etalon bank --lang CODE` keeps it (its letters numbered from nothing)."""
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    return save_language_bank(code, a_bank(seed, letters), **more)


def has_the_parliament():
    return any(entry.name == PARLIAMENT for entry in list_banks())


def test_the_codes_that_come_with_etalon_are_named_in_one_place():
    assert tuple(BUILT_IN) == BUILT_IN_LANGUAGES


@pytest.mark.parametrize("name", ["sl", "pl-radio", "SL", " cz_2 ", "youtube-v1", "a" * 32])
def test_a_name_of_its_own_is_let_through(name):
    assert check_name(name) == name.strip().lower() == check_code(name)


@pytest.mark.parametrize("name", ["sr", "hr", "bs", "me", "SR", PARLIAMENT, "auto", "", "../x", "a/b", "1sl", "sl sl", "x" * 33, "bank.etalon"])  # fmt: skip
def test_a_name_that_is_taken_or_is_no_name_is_refused(name):
    with pytest.raises(EtalonError):
        check_name(name)


def test_what_a_new_bank_is_called():
    assert names_of_a_new_bank("sl") == ("sl", "sl")
    assert names_of_a_new_bank("sr", "youtube-v1") == ("youtube-v1", "sr")
    assert names_of_a_new_bank("hr", "radio") == (
        "radio",
        "sr",
    )  # the languages that come with Etalon are one family
    assert names_of_a_new_bank("sl", "sl-radio") == ("sl-radio", "sl")
    with pytest.raises(EtalonError, match="comes with Etalon"):
        names_of_a_new_bank("sr")
    with pytest.raises(EtalonError):
        names_of_a_new_bank("sr", "parliament")


def test_a_bank_under_a_built_in_code_is_refused_before_anything_is_read(own_folder):
    with pytest.raises(EtalonError, match="comes with Etalon"):
        make_language_bank("no/such-dataset-anywhere", "sr", "audio", "letters")


def test_the_first_bank_of_a_language_may_have_a_name_of_its_own(own_folder):
    assert names_of_a_new_bank("sl", "sl-v1") == ("sl-v1", "sl")
    assert names_of_a_new_bank("SL", " SL-v1 ") == ("sl-v1", "sl")
    assert names_of_a_new_bank("sl") == ("sl", "sl") == names_of_a_new_bank("sl", "sl")
    assert names_of_a_new_bank("hr", "youtube-v1") == ("youtube-v1", "sr")
    with pytest.raises(EtalonError, match="which language"):
        names_of_a_new_bank("", "sl-v1")
    with pytest.raises(EtalonError, match="cannot be the name"):
        names_of_a_new_bank("no such code", "sl-v1")
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    save_bank("sl-v1", a_bank(0), "sl")
    with pytest.raises(EtalonError, match="code of a language that has a bank"):
        names_of_a_new_bank("pl", "sl")
    with pytest.raises(EtalonError, match="name of a bank of 'sl'"):
        names_of_a_new_bank("sl-v1", "x-v1")


def test_a_language_is_there_as_soon_as_one_bank_names_it_whatever_the_bank_is_called(own_folder):
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    save_bank("sl-v1", a_bank(0), "sl", {"hours": 1.0})
    first = {entry.name: entry for entry in list_banks()}["sl-v1"]
    assert first.kind == "language" and first.language == "sl" and first.usable
    assert list(banks_of("sl")) == ["sl-v1"] and list(use_language("sl")) == ["sl-v1"]
    files.forget()
    banks_of("sl")
    save_bank("sl-v2", a_bank(1, "abcd"), "sl", {"beside": "sl-v1"})
    found = {entry.name: entry for entry in list_banks()}
    assert (found["sl-v1"].kind, found["sl-v2"].kind) == ("language", "more") and found["sl-v2"].usable
    assert list(banks_of("sl")) == ["sl-v1", "sl-v2"]


def test_when_the_first_bank_of_a_language_is_removed_the_next_one_is_its_first(own_folder):
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    save_bank("sl-v1", a_bank(0), "sl")
    banks_of("sl")
    save_bank("sl-v2", a_bank(1, "abcd"), "sl")
    remove_bank("sl-v1")
    left = {entry.name: entry for entry in list_banks()}
    assert list(left) == [name for name in left if name != "sl-v1"] and left["sl-v2"].kind == "language"
    assert left["sl-v2"].usable and list(banks_of("sl")) == ["sl-v2"]
    remove_bank("sl-v2")
    with pytest.raises(EtalonError, match="no bank for the language"):
        banks_of("sl")


def test_the_first_bank_is_the_one_made_earliest_not_the_one_called_by_the_code(own_folder, monkeypatch):
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    monkeypatch.setattr(files.time, "strftime", lambda *a: "2026-01-01 10:00")
    save_bank("sl-v1", a_bank(0), "sl")
    banks_of("sl")
    monkeypatch.setattr(files.time, "strftime", lambda *a: "2026-02-01 10:00")
    save_bank("sl", a_bank(1, "abcd"), "sl")
    found = {entry.name: entry for entry in list_banks()}
    assert found["sl-v1"].kind == "language" and found["sl"].kind == "more" and found["sl"].usable
    assert list(banks_of("sl")) == ["sl-v1", "sl"]


def test_a_bank_is_never_replaced_unasked_and_the_old_one_is_kept(own_folder):
    first = a_new_language("sl", 0, info={"hours": 1.5, "rows": 20})
    assert first.endswith("sl.etalon") and os.path.isfile(first) and not os.path.isfile(first + ".bak")
    with pytest.raises(EtalonError, match="already"):
        save_language_bank("sl", a_bank(1))
    with pytest.raises(EtalonError, match="Nothing was read"):
        make_language_bank("no/such-dataset-anywhere", "sl", "audio", "letters")
    before = open(first, "rb").read()
    assert save_language_bank("sl", a_bank(1), {"hours": 2.0}, overwrite=True) == first
    assert open(first + ".bak", "rb").read() == before and open(first, "rb").read() != before


def test_the_banks_are_listed_with_what_is_known_of_them(own_folder):
    a_new_language("sl", info={"hours": 1.5, "rows": 20, "source": "owner/name", "licence": "CC BY 4.0"})
    found = {entry.name: entry for entry in list_banks()}
    sl = found["sl"]
    assert (
        sl.kind == "language"
        and sl.language == "sl"
        and sl.removable
        and sl.usable
        and sl.file_format == "etalon"
    )
    assert sl.info["hours"] == 1.5 and sl.info["licence"] == "CC BY 4.0" and len(sl.info["sha256"]) == 64
    assert sl.letters == "a b c" and sl.backup == "" and sl.etalons == a_bank().n_etalons
    if PARLIAMENT in found:  # an installed package, or a working copy with its bank
        assert found[PARLIAMENT].kind == "built in" and not found[PARLIAMENT].removable


def test_listing_does_not_touch_the_letters_in_use(own_folder):
    a_new_language("sl")
    LETTER_IDS.clear()
    LETTER_IDS.update({"#": 0, "q": 1})
    list_banks()
    assert dict(LETTER_IDS) == {"#": 0, "q": 1}


def test_a_bank_of_ones_own_is_removed_with_its_backup(own_folder):
    path = a_new_language("sl", 0)
    save_language_bank("sl", a_bank(1), overwrite=True)
    assert remove_bank("sl") == path
    assert not os.path.exists(path) and not os.path.exists(path + ".bak")
    assert "sl" not in {entry.name for entry in list_banks()}


@pytest.mark.parametrize("name", [PARLIAMENT, "sr", "hr"])
def test_the_bank_that_comes_with_etalon_cannot_be_removed(own_folder, name):
    with pytest.raises(EtalonError, match="cannot be removed"):
        remove_bank(name)


def test_removing_a_bank_that_is_not_there_says_which_are(own_folder):
    a_new_language("sl")
    with pytest.raises(EtalonError, match="sl"):
        remove_bank("pl")


# ---- one more bank beside the first one of a language
def test_one_more_bank_is_used_beside_the_first_and_can_be_asked_for_by_name(own_folder):
    a_new_language("sl", 0)
    banks_of("sl")  # the letters of the language are in use: the new bank numbers them the same way
    path = save_bank("sl-radio", a_bank(1, "abcd"), "sl", {"hours": 3})
    assert path.endswith("sl-radio.etalon")
    kinds = {
        entry.name: (entry.kind, entry.language, entry.usable)
        for entry in list_banks()
        if entry.language == "sl"
    }
    assert kinds == {"sl": ("language", "sl", True), "sl-radio": ("more", "sl", True)}
    found = use_language("sl")
    assert list(found) == ["sl", "sl-radio"]  # the language's own bank first
    assert LETTER_IDS["d"] == 4 and LETTER_IDS["a"] == 1


def test_a_bank_that_numbers_the_letters_otherwise_is_listed_but_not_used(own_folder):
    a_new_language("sl", 0, "abc")
    LETTER_IDS.clear()
    LETTER_IDS.update({"#": 0, "c": 1, "b": 2, "a": 3})  # as if made on another computer, beside other banks
    save_bank("sl-odd", a_bank(1, "cba"), "sl")
    odd = {entry.name: entry for entry in list_banks()}["sl-odd"]
    assert not odd.usable and "numbers its letters otherwise" in odd.problem
    assert list(banks_of("sl")) == ["sl"]


def test_one_more_bank_whose_first_bank_is_gone_becomes_the_first(own_folder):
    a_new_language("sl", 0)
    banks_of("sl")
    save_bank("sl-radio", a_bank(1), "sl")
    remove_bank("sl")
    left = {entry.name: entry for entry in list_banks()}["sl-radio"]
    assert left.usable and left.kind == "language" and list(banks_of("sl")) == ["sl-radio"]


def test_one_more_bank_for_serbian_lies_beside_the_parliaments(own_folder):
    if not has_the_parliament():
        pytest.skip("the bank of the parliament is not on this disk")
    known = etalon.banks()  # and its letters are in use
    assert list(known) == [PARLIAMENT]
    save_bank("youtube-v1", a_bank(2, "abc"), "hr", {"licence": "none: this computer only"})
    entry = {e.name: e for e in list_banks()}["youtube-v1"]
    assert entry.kind == "more" and entry.language == "sr" and entry.usable
    assert list(etalon.banks()) == [PARLIAMENT, "youtube-v1"] == list(use_language("hr"))
    remove_bank("youtube-v1")
    assert list(etalon.banks()) == [PARLIAMENT]


# ---- a bank file from elsewhere
def test_a_bank_file_is_taken_in_under_the_name_its_card_gives(own_folder, tmp_path_factory):
    path = a_new_language("sl", 0, info={"hours": 2})
    elsewhere = str(tmp_path_factory.mktemp("elsewhere") / "whatever.etalon")
    os.replace(path, elsewhere)
    files.forget()
    assert "sl" not in {entry.name for entry in list_banks()}
    assert import_bank(elsewhere) == path and read_bank_file(path)[2]["hours"] == 2
    with pytest.raises(EtalonError, match="already"):
        import_bank(elsewhere)
    assert import_bank(elsewhere, overwrite=True) == path and os.path.isfile(path + ".bak")


# ---- the files of Etalon up to 0.1.3
def old_file(path, content, letters):
    with open(path, "wb") as handle:
        pickle.dump({**content, "lid": letters, "npar": BANK_RUNS, "dim": BANK_DIM}, handle, protocol=4)


def test_a_language_bank_of_0_1_3_is_still_found_used_and_can_be_written_anew(own_folder):
    made = a_bank(0)
    old = str(own_folder / "bank_sl.pkl")
    old_file(old, {"bank": tuple(made), "info": {"hours": 4}}, {"#": 0, "a": 1, "b": 2, "c": 3})
    entry = {e.name: e for e in list_banks()}["sl"]
    assert entry.file_format == "pickle" and entry.kind == "language" and entry.info["hours"] == 4
    assert np.array_equal(banks_of("sl")["sl"].alone, made.alone)
    new = convert_bank("sl")
    assert new.endswith("sl.etalon") and os.path.isfile(old + ".bak") and not os.path.exists(old)
    again, letters, card = read_bank_file(new)
    assert (
        np.array_equal(again.with_neighbour, made.with_neighbour)
        and letters == {"#": 0, "a": 1, "b": 2, "c": 3}
        and card["hours"] == 4
    )
    with pytest.raises(EtalonError, match="already"):
        convert_bank("sl")


def test_one_of_several_old_banks_in_one_file_is_taken_out_and_the_file_is_kept_as_it_was(own_folder):
    if not has_the_parliament():
        pytest.skip("the bank of the parliament is not on this disk")
    more = str(own_folder / "banks_more.pkl")
    letters = dict(etalon.soundbank.banks() and LETTER_IDS)
    old_file(more, {"banks": {"youtube": tuple(a_bank(0)), "radio": tuple(a_bank(1))}}, dict(LETTER_IDS))
    files.forget()
    names = {entry.name: (entry.kind, entry.file_format) for entry in list_banks()}
    assert names["youtube"] == ("more", "pickle") and names["radio"] == ("more", "pickle")
    assert list(etalon.banks()) == [PARLIAMENT, "radio", "youtube"] and letters
    remove_bank("youtube")
    with open(more, "rb") as handle:
        assert list(pickle.load(handle)["banks"]) == ["radio"]
    with open(more + ".bak", "rb") as handle:
        assert sorted(pickle.load(handle)["banks"]) == ["radio", "youtube"]
    assert convert_bank("radio").endswith("radio.etalon") and not os.path.exists(more)
    assert {e.name: e.file_format for e in list_banks()}["radio"] == "etalon"


# ---- the check of a new bank, and the layout of the package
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
    for name in ("align", "align_all", "save", "bank", "banks", "list_banks", "remove_bank", "make_bank", "read_sound",
                 "said", "save_bank", "import_bank", "convert_bank", "read_bank_file", "push_bank", "pull_bank", "repo_banks"):  # fmt: skip
        assert callable(getattr(etalon, name))
