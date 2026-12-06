"""Slovenian comes with the package since 0.2.0: a bank of its own, found with no bank made by the user,
and not to be removed. The bank here is made of random rows; the true one lies in etalon/data/."""

import os

import numpy as np
import pytest

from etalon.config import LANGUAGE_NAMES, SLOVENIAN, SLOVENIAN_BANK
from etalon.errors import EtalonError
from etalon.soundbank import LETTER_IDS, files, list_banks, make_bank, remove_bank, write_bank_file
from etalon.text import MEASURED, language, languages, use_language


@pytest.fixture
def package_with_slovenian(tmp_path, monkeypatch):
    """A package folder that carries a Slovenian bank, and an empty folder of the user."""
    before = dict(LETTER_IDS)
    data = tmp_path / "data"
    home = tmp_path / "home"
    data.mkdir()
    home.mkdir()
    rng = np.random.default_rng(0)
    letters = "abc"
    timed = [(letter, 10 * i, 10 * i + 10) for i, letter in enumerate(letters)]
    LETTER_IDS.clear()
    LETTER_IDS["#"] = 0
    bank = make_bank((rng.standard_normal((30, 26)).astype(np.float32), timed) for _ in range(20))
    write_bank_file(
        str(data / (SLOVENIAN_BANK + ".etalon")),
        bank,
        dict(LETTER_IDS),
        {"name": SLOVENIAN_BANK, "language": SLOVENIAN, "licence": "CC BY-SA 4.0"},
    )
    monkeypatch.setattr(files, "USER_DIR", str(home))
    monkeypatch.setattr(files, "DATA_DIR", str(data))
    monkeypatch.setattr(files, "BUNDLED_DATA_DIR", str(data))
    monkeypatch.setattr(files, "MORE_BANKS_FILE", str(home / "banks_more.pkl"))
    files.forget()
    spoken = languages._current[0]
    yield data
    languages._current[0] = spoken
    LETTER_IDS.clear()
    LETTER_IDS.update(before)
    files.forget()


def test_slovenian_is_there_with_no_bank_made_by_the_user(package_with_slovenian):
    banks = use_language(SLOVENIAN)
    assert list(banks) == [SLOVENIAN_BANK]
    assert language().code == SLOVENIAN and language().name == "Slovenian"
    entry = {e.name: e for e in list_banks()}[SLOVENIAN_BANK]
    assert entry.kind == "language" and entry.languages == SLOVENIAN


def test_slovenian_is_named_and_counted_as_measured():
    assert LANGUAGE_NAMES[SLOVENIAN] == "Slovenian" and SLOVENIAN in MEASURED


def test_the_slovenian_bank_of_the_package_cannot_be_removed(package_with_slovenian):
    with pytest.raises(EtalonError, match="comes with Etalon"):
        remove_bank(SLOVENIAN_BANK)
    assert os.path.isfile(package_with_slovenian / (SLOVENIAN_BANK + ".etalon"))


def test_the_slovenian_bank_of_the_package_is_not_offered_for_removal(package_with_slovenian):
    entry = {e.name: e for e in list_banks()}[SLOVENIAN_BANK]
    assert not entry.removable


def test_slovenian_is_not_called_your_bank_on_the_page_even_beside_a_bank_of_ones_own(package_with_slovenian, monkeypatch):
    from etalon.app import ui
    from etalon.soundbank import save_bank

    monkeypatch.setattr(ui, "BUNDLED_DATA_DIR", str(package_with_slovenian))
    use_language(SLOVENIAN)  # the letters in use are the ones of the Slovenian bank
    rng = np.random.default_rng(1)
    timed = [(letter, 10 * i, 10 * i + 10) for i, letter in enumerate("abc")]
    mine = make_bank((rng.standard_normal((30, 26)).astype(np.float32), timed) for _ in range(20))
    save_bank("sl-mine", mine, SLOVENIAN)
    slovenian = [entry for entry in ui._languages() if entry["code"] == SLOVENIAN]
    assert len(slovenian) == 1
    assert slovenian[0]["name"] == "Slovenian" and not slovenian[0]["own"] and slovenian[0]["measured"]
