"""The file a bank is kept in (NAME.etalon): what is in it, that nothing in it is code, and that a file
that was changed is not used."""

import json
import os
import zipfile

import numpy as np
import pytest

from etalon.errors import EtalonError
from etalon.soundbank import Bank, make_bank, read_bank_file, read_card, write_bank_file
from etalon.soundbank.format import FORMAT, MIMETYPE, fingerprint

LETTERS = {"#": 0, "a": 1, "b": 2, "c": 3}


@pytest.fixture
def bank(monkeypatch):
    from etalon.soundbank import model

    monkeypatch.setattr(model, "LETTER_IDS", dict(LETTERS))  # the making below numbers no letter anew
    rng = np.random.default_rng(0)
    return make_bank(
        (rng.standard_normal((30, 26)).astype(np.float32), [("a", 0, 10), ("b", 10, 20), ("c", 20, 30)])
        for _ in range(20)
    )


def rewrite(path, changed):
    """The same archive, with some of its files replaced."""
    with zipfile.ZipFile(path) as archive:
        content = {name: archive.read(name) for name in archive.namelist()}
    content.update(changed)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in content.items():
            archive.writestr(name, data)


def test_a_bank_comes_back_as_it_was_written(tmp_path, bank):
    path = str(tmp_path / "sl.etalon")
    card = write_bank_file(
        path, bank, LETTERS, {"name": "sl", "language": "sl", "hours": 2.5, "licence": "CC0"}
    )
    again, letters, read = read_bank_file(path)
    assert isinstance(again, Bank) and again.n_etalons == bank.n_etalons and letters == LETTERS
    for a, b in zip(again[:4], bank[:4]):
        assert a.dtype == b.dtype and np.array_equal(a, b)
    assert read == card == read_card(path)
    assert (
        read["format"] == FORMAT
        and read["hours"] == 2.5
        and read["licence"] == "CC0"
        and read["sha256"] == fingerprint(bank, LETTERS)
    )
    assert not os.path.exists(path + ".tmp")


def test_the_file_is_a_zip_of_numbers_and_a_card_and_holds_no_code(tmp_path, bank):
    path = str(tmp_path / "sl.etalon")
    write_bank_file(path, bank, LETTERS, {"name": "sl"})
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        assert names == [
            "mimetype",
            "card.json",
            "mean.npy",
            "projection.npy",
            "alone.npy",
            "with_neighbour.npy",
        ]
        assert (
            archive.read("mimetype").decode() == MIMETYPE
            and archive.getinfo("mimetype").compress_type == zipfile.ZIP_STORED
        )
        json.loads(archive.read("card.json"))
        for name in names[2:]:
            data = archive.read(name)
            assert data[:6] == b"\x93NUMPY" and b"pickle" not in data[:200]
    assert not any(name.endswith((".pkl", ".py", ".pyc")) for name in names)


def test_a_table_that_would_need_pickle_to_be_read_is_refused(tmp_path, bank):
    import io

    path = str(tmp_path / "sl.etalon")
    write_bank_file(path, bank, LETTERS, {"name": "sl"})
    evil = io.BytesIO()
    np.save(evil, np.array([{"code": "would run"}], dtype=object), allow_pickle=True)
    rewrite(path, {"mean.npy": evil.getvalue()})
    with pytest.raises(EtalonError, match="cannot be read"):
        read_bank_file(path)


def test_a_file_whose_numbers_were_changed_is_not_used(tmp_path, bank):
    import io

    path = str(tmp_path / "sl.etalon")
    write_bank_file(path, bank, LETTERS, {"name": "sl"})
    changed = np.array(bank.alone)
    changed[0, 0] += 1.0
    buffer = io.BytesIO()
    np.save(buffer, changed, allow_pickle=False)
    rewrite(path, {"alone.npy": buffer.getvalue()})
    with pytest.raises(EtalonError, match="damaged or changed"):
        read_bank_file(path)


def test_a_file_whose_letters_were_changed_is_not_used(tmp_path, bank):
    path = str(tmp_path / "sl.etalon")
    card = write_bank_file(path, bank, LETTERS, {"name": "sl"})
    rewrite(path, {"card.json": json.dumps({**card, "letters": {"#": 0, "a": 2, "b": 1, "c": 3}})})
    with pytest.raises(EtalonError, match="damaged or changed"):
        read_bank_file(path)


def test_the_words_of_the_card_may_be_changed_but_not_what_the_bank_is(tmp_path, bank):
    path = str(tmp_path / "sl.etalon")
    card = write_bank_file(path, bank, LETTERS, {"name": "sl", "source": "a"})
    rewrite(path, {"card.json": json.dumps({**card, "source": "b"})})
    assert read_bank_file(path)[2]["source"] == "b"  # the SHA-256 is of the numbers and the letters


@pytest.mark.parametrize("content", [b"", b"not a zip at all", b"PK\x03\x04 broken"])
def test_what_is_no_bank_file_is_said_to_be_none(tmp_path, content):
    path = str(tmp_path / "x.etalon")
    with open(path, "wb") as handle:
        handle.write(content)
    with pytest.raises(EtalonError, match="not a bank file"):
        read_card(path)


def test_a_zip_that_is_something_else_is_no_bank_file(tmp_path):
    path = str(tmp_path / "x.etalon")
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("card.json", json.dumps({"kind": "something else"}))
    with pytest.raises(EtalonError, match="not a bank file"):
        read_card(path)


def test_a_file_of_a_newer_format_asks_for_a_newer_etalon(tmp_path, bank):
    path = str(tmp_path / "sl.etalon")
    card = write_bank_file(path, bank, LETTERS, {"name": "sl"})
    rewrite(path, {"card.json": json.dumps({**card, "format": FORMAT + 1})})
    with pytest.raises(EtalonError, match="newer Etalon"):
        read_card(path)
