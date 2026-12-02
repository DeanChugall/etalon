"""One bank from several datasets: the names given, the columns looked at dataset by dataset, the
files read in turns. Small parquet files in a folder of their own; no sound is decoded here."""

import pytest

from etalon.dataset import sources_of
from etalon.dataset.language_bank import _files_of, _in_turns
from etalon.errors import EtalonError

pq = pytest.importorskip("pyarrow.parquet")
pa = pytest.importorskip("pyarrow")


def a_dataset(folder, files, columns=("audio", "letters", "speaker")):
    folder.mkdir()
    for n in range(files):
        pq.write_table(
            pa.table({name: [f"{folder.name}-{n}"] for name in columns}), folder / f"train-{n:04d}.parquet"
        )
    return str(folder)


def test_the_datasets_are_taken_once_each_in_the_order_given():
    assert sources_of("owner/one") == ["owner/one"]
    assert sources_of([" owner/one ", "owner/two", "owner/one", "", None]) == ["owner/one", "owner/two"]
    for nothing in ("", [], ["", "  "], None):
        with pytest.raises(EtalonError, match="which dataset"):
            sources_of(nothing)


def test_the_files_of_several_datasets_are_read_in_turns(tmp_path):
    one, two = a_dataset(tmp_path / "one", 3), a_dataset(tmp_path / "two", 1)
    files, opener, which = _files_of([one, two], None, ["audio", "letters"])
    assert [which[path] for path in files] == [0, 1, 0, 0] and len(set(files)) == 4
    with opener(files[1]) as handle:
        assert pq.read_table(handle).column("audio").to_pylist() == ["two-0"]
    alone, _, no_map = _files_of([one], None, ["audio", "letters"])
    assert len(alone) == 3 and no_map is None  # one dataset: nothing is told apart, as before


def test_a_dataset_that_lacks_a_column_is_named_before_anything_is_read(tmp_path):
    one = a_dataset(tmp_path / "one", 2)
    other = a_dataset(tmp_path / "other", 2, ("audio", "ltrs", "speaker"))
    with pytest.raises(EtalonError, match=r"the dataset '.*other'.*letters"):
        _files_of([one, other], None, ["audio", "letters"])
    with pytest.raises(EtalonError, match=r"the dataset '.*one'.*ltrs"):
        _files_of([one, other], None, ["audio", "ltrs"])


def test_the_dataset_least_read_has_the_next_turn_and_a_short_one_does_not_stop_the_rest(tmp_path):
    big, small = a_dataset(tmp_path / "big", 4), a_dataset(tmp_path / "small", 1)
    files, opener, which = _files_of([big, small], None, ["audio"])
    read: dict[int, float] = {}
    order = []
    for path, _ in _in_turns(files, opener, ["audio"], which, 100.0, read):
        order.append(which[path])
        read[which[path]] = read.get(which[path], 0.0) + (60.0 if which[path] == 0 else 10.0)
    assert order == [0, 1, 0, 0, 0]  # the small one right after the first file of the big; then the big alone


def test_files_without_the_columns_are_passed_over_but_not_all_of_them(tmp_path):
    one, two = a_dataset(tmp_path / "one", 1), a_dataset(tmp_path / "two", 1)
    files, opener, which = _files_of([one, two], None, ["audio"])
    with pytest.raises(EtalonError, match="no file has the columns nothing"):
        list(_in_turns(files, opener, ["nothing"], which, 1.0, {}))
