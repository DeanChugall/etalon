"""Czech comes with the package since 0.3.0, beside Slovenian: a bank of its own, found with no bank made
by the user, and not to be removed. The banks here are made of random rows; the true ones lie in etalon/data/."""

import os

import numpy as np
import pytest

from etalon.config import CZECH, CZECH_BANK, LANGUAGE_NAMES, PACKAGE_BANKS, SLOVENIAN, SLOVENIAN_BANK
from etalon.errors import EtalonError
from etalon.soundbank import LETTER_IDS, files, list_banks, make_bank, remove_bank, write_bank_file
from etalon.text import MEASURED, language, languages, said, use_language


def _random_bank(seed, letters):
    rng = np.random.default_rng(seed)
    timed = [(letter, 10 * i, 10 * i + 10) for i, letter in enumerate(letters)]
    return make_bank((rng.standard_normal((30, 26)).astype(np.float32), timed) for _ in range(20))


@pytest.fixture
def package_with_czech(tmp_path, monkeypatch):
    """A package folder that carries a Slovenian and a Czech bank, and an empty folder of the user."""
    before = dict(LETTER_IDS)
    data = tmp_path / "data"
    home = tmp_path / "home"
    data.mkdir()
    home.mkdir()
    for seed, (code, name, letters) in enumerate(((SLOVENIAN, SLOVENIAN_BANK, "abc"), (CZECH, CZECH_BANK, "abcřěů"))):
        LETTER_IDS.clear()
        LETTER_IDS["#"] = 0
        bank = _random_bank(seed, letters)
        write_bank_file(
            str(data / (name + ".etalon")), bank, dict(LETTER_IDS), {"name": name, "language": code, "licence": "CC BY-SA 4.0"}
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


def test_both_banks_of_the_package_are_named():
    assert PACKAGE_BANKS == {SLOVENIAN: SLOVENIAN_BANK, CZECH: CZECH_BANK}
    assert (CZECH, CZECH_BANK) == ("cs", "cs-v1")


def test_czech_is_there_with_no_bank_made_by_the_user(package_with_czech):
    banks = use_language(CZECH)
    assert list(banks) == [CZECH_BANK]
    assert language().code == CZECH and language().name == "Czech"
    entry = {e.name: e for e in list_banks()}[CZECH_BANK]
    assert entry.kind == "language" and entry.languages == CZECH


def test_czech_and_slovenian_do_not_take_each_others_bank(package_with_czech):
    assert list(use_language(SLOVENIAN)) == [SLOVENIAN_BANK]
    assert list(use_language(CZECH)) == [CZECH_BANK]


def test_czech_keeps_its_own_letters(package_with_czech):
    use_language(CZECH)
    assert said("Bůř") == "bůř"  # ů and ř are letters of their own (the bank here knows a b c ř ě ů)


def test_czech_is_named_and_counted_as_measured():
    assert LANGUAGE_NAMES[CZECH] == "Czech" and CZECH in MEASURED


def test_the_czech_bank_of_the_package_cannot_be_removed(package_with_czech):
    with pytest.raises(EtalonError, match="comes with Etalon"):
        remove_bank(CZECH_BANK)
    assert os.path.isfile(package_with_czech / (CZECH_BANK + ".etalon"))
    assert not {e.name: e for e in list_banks()}[CZECH_BANK].removable


def test_czech_is_not_called_your_bank_on_the_page_even_beside_a_bank_of_ones_own(package_with_czech, monkeypatch):
    from etalon.app import ui
    from etalon.soundbank import save_bank

    monkeypatch.setattr(ui, "BUNDLED_DATA_DIR", str(package_with_czech))
    use_language(CZECH)  # the letters in use are the ones of the Czech bank
    save_bank("cs-mine", _random_bank(5, "abc"), CZECH)
    czech = [entry for entry in ui._languages() if entry["code"] == CZECH]
    assert len(czech) == 1
    assert czech[0]["name"] == "Czech" and not czech[0]["own"] and czech[0]["measured"]
