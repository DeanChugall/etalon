"""Tests that need no bank and no sound: the text, the path, the outputs."""

import numpy as np
import pytest

from etalon.align import fit_limit
from etalon.config import DEFAULT_FIT_LIMIT
from etalon.errors import EtalonError
from etalon.output import _timestamp, save, subtitle_lines
from etalon.path import best_path
from etalon.slide import slide_mode
from etalon.text import letters_of, number, read_text, said


@pytest.mark.parametrize(
    "n, words",
    [
        (0, "nula"),
        (14, "četrnaest"),
        (21, "dvadeset jedan"),
        (100, "sto"),
        (342, "trista četrdeset dva"),
        (1000, "hiljadu"),
        (2014, "dve hiljade četrnaest"),
        (5000, "pet hiljada"),
        (21000, "dvadeset jedna hiljada"),
        (12000, "dvanaest hiljada"),
    ],
)
def test_number(n, words):
    assert number(n) == words


def test_letters_of_keeps_only_letters_and_turns_cyrillic_to_latin():
    assert letters_of("Здраво, Љубо!") == "zdravoljubo"
    assert letters_of("Šta-je?") == "štaje"


def test_said_reads_digits_out():
    assert said("2014.") == "dvehiljadečetrnaest"
    assert said("...") == ""


def test_read_text_takes_only_the_text_of_subtitles(tmp_path):
    srt = tmp_path / "a.srt"
    srt.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\n<i>Dobar dan</i>\n\n2\n00:00:02,000 --> 00:00:03,000\n[muzika] svima\n"
    )
    assert read_text(str(srt)) == ["Dobar dan", "svima"]
    assert read_text("prva\n\n druga ") == ["prva", "druga"]


def test_best_path_puts_every_row_in_one_state_in_order():
    # three states; the middle one may be skipped; rows 0-1 fit state 0, rows 2-3 fit state 2
    scores = np.array([[5.0, 0, 0], [5, 0, 0], [0, 0, 5], [0, 0, 5]])
    assert best_path(scores, np.array([False, True, False])).tolist() == [0, 0, 2, 2]


def test_best_path_says_when_the_chain_cannot_be_laid():
    # three states that may not be skipped cannot lie on two rows
    assert best_path(np.zeros((2, 3)), np.array([False, False, False])) is None


def test_timestamp():
    assert _timestamp(3661.5) == "01:01:01,500"
    assert _timestamp(0.25, ".") == "00:00:00.250"


def _result():
    words = [
        {
            "word": "Dobar",
            "start": 0.5,
            "end": 0.9,
            "mark": 1.0,
            "doubt": 0,
            "line": 0,
            "letters": [("d", 0.5, 0.6)],
        },
        {
            "word": "dan",
            "start": 0.9,
            "end": 1.2,
            "mark": 0.5,
            "doubt": 2,
            "line": 0,
            "letters": [("d", 0.9, 1.0)],
        },
        {"word": "svima", "start": 3.0, "end": 3.5, "mark": 0.8, "doubt": 0, "line": 0, "letters": []},
        {
            "word": "nepoloženo",
            "start": None,
            "end": None,
            "mark": None,
            "doubt": None,
            "line": 0,
            "letters": [],
        },
    ]
    return {
        "words": words,
        "lines": ["Dobar dan svima nepoloženo"],
        "minutes": 0.1,
        "sound": None,
        "bank": "parlament",
        "slide": 1.0,
        "voices": "one",
        "fit": 90.0,
        "match": True,
    }


def test_subtitles_break_at_a_pause_and_skip_words_that_were_not_laid():
    assert [text for _, _, text in subtitle_lines(_result())] == ["Dobar dan", "svima"]


def test_save_writes_every_format(tmp_path):
    written = save(_result(), str(tmp_path / "out"), ("srt", "vtt", "json", "tsv", "textgrid", "html"))
    assert [path.rsplit(".", 1)[1] for path in written] == ["srt", "vtt", "json", "tsv", "TextGrid", "html"]
    assert "00:00:00,500 --> 00:00:01,200\nDobar dan" in open(written[0], encoding="utf-8").read()
    with pytest.raises(EtalonError):
        save(_result(), str(tmp_path / "out"), ("docx",))


def test_settings_come_from_the_environment(monkeypatch):
    monkeypatch.delenv("ETALON_FIT", raising=False)
    monkeypatch.delenv("ETALON_SLIDE", raising=False)
    monkeypatch.delenv("EP_SLIDE", raising=False)
    assert fit_limit() == DEFAULT_FIT_LIMIT and slide_mode() == "auto"
    monkeypatch.setenv("ETALON_FIT", "70")
    monkeypatch.setenv("ETALON_SLIDE", "video")
    assert fit_limit() == 70.0 and fit_limit(55) == 55.0 and slide_mode() == "video"


def test_numbers_are_read_the_way_of_the_language():
    import etalon

    try:
        etalon.use_language("hr")
        assert said("2014") == "dvijetisućečetrnaest"
        etalon.use_language("bs")
        assert said("2200") == "dvijehiljadedvjesta"
    finally:
        etalon.use_language("sr")
    assert said("2200") == "dvehiljadedvesta"


def test_num2words_still_reads_numbers_the_way_etalon_expects():
    """Guards the one function of num2words that Etalon calls, so that a new version cannot change it unseen."""
    num2words = pytest.importorskip("num2words").num2words
    assert num2words(2014, lang="sl") == "dva tisoč štirinajst"
    assert num2words(21, lang="es") == "veintiuno"
