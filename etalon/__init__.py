"""Etalon - where every word and every letter of a known text begins and ends in its sound.

No model, no training, no graphics card: numpy only.
Serbian and Croatian (measured); Bosnian, Montenegrin (the same bank, not measured); any other language
that is said the way it is written, once a bank is made for it.

In the browser
--------------
    etalon ui                                        a page on this computer that does all of the below

Command line
------------
    etalon recording.wav text.txt                    -> recording.srt, recording.json
    etalon recording.mp3 text.txt --format srt,vtt,json,tsv,textgrid,html --out folder/name
    etalon recording.wav subtitles.srt               (only the TEXT of subtitles is used)
    etalon recording.wav text.txt --format html      -> a page to HEAR it: the word that sounds is lit

    --slide auto|video|piece   one voice or several (also: ETALON_SLIDE)
    --fit 65                   does the text belong to the sound (also: ETALON_FIT), see below
    --bank auto|NAME           which bank of sounds
    --minutes N                only the first N minutes
    --lang sr|hr|bs|me|...     the language (also: ETALON_LANG), see "Languages" below
    --banks                    make the banks of other kinds of speech, once

A whole dataset - every row a sound and its text (Hugging Face, read as a stream; or parquet on disk):

    etalon dataset OWNER/NAME                        (shows the columns the dataset has)
    etalon dataset OWNER/NAME --audio_column audio --text_column text
           [--speaker_column speaker] [--split train] [--limit 100] [--html 20] [--out folder] [--push OWNER/NEW]

    The rows are written out with new columns: words, letters, etalon_slide, etalon_fit, etalon_ok.
    --html 20 also writes preview.html: the first 20 rows to HEAR, the word that sounds is lit.
    --push sends them to a repository that is made PRIVATE. Needs: pip install etalon[hf]

Any sound ffmpeg can read (a plain 16 kHz mono .wav needs no ffmpeg). The text may be Cyrillic or
Latin; numbers written in digits are read out.

Python
------
    import etalon
    result = etalon.align("recording.wav", "text.txt")
    result["words"]            # word, said, start, end, mark, doubt, letters, line, slide
    result["match"], result["fit"]
    etalon.save(result, "name", ("srt", "json"))

    from etalon.dataset import align_dataset
    align_dataset("OWNER/NAME", audio_column="audio", text_column="text")

    # pieces already cut, each with its own text:
    etalon.align_all([{"x": samples, "lay": ["its", "words"]}, ...])

The method
----------
1. Rows (features.py). The sound becomes one row of 26 bands every 10 ms, levelled and divided by
   the usual spread of every band. A slide moves the bands of a speaker towards a standard voice;
   there are 9 slides (0.88 ... 1.20).
2. Bank (bank.py). From speech whose letter times are known: the mean row of every half of a letter
   together with its neighbour, in a space of 40 numbers that pulls the sounds apart.
3. Path (path.py). The words become a chain - silence, the two halves of every letter, silence
   between words - which is stretched over the rows so that the sum of the fits is the largest.
4. Slide (slide.py). `auto`: 30 pieces spread over the recording each pick their slide. If 85 % of
   that speech lies on one slide or the one beside it, it is one voice and the recording gets one
   slide; otherwise several people talk and every piece gets its own. `video`: one slide for the
   recording, the fastest. `piece`: every piece its own, always.
5. A whole recording (align.py). The whole text is laid over the whole sound with no times given;
   between two words there may be a gap: silence, or any sound at a price (music, other speech).
   Every word gets a mark; "doubt" 2 is the worst tenth of the words, "doubt" 1 the next 15 %.
   These are RELATIVE: a tenth of the words is always doubt 2, in the best laying too.

Languages
---------
sr  Serbian - what everything here was measured on.
hr, bs, me  Croatian, Bosnian, Montenegrin: the same letters and sounds, so the same bank; numbers
    are read their way ("dvije tisuće"). Croatian is measured (below); Bosnian and Montenegrin are not.
another language, if its words are said the way they are written: make its bank once, from a dataset
    that has the times of its letters (from another aligner), then use it by its code:

        etalon bank OWNER/NAME --lang sl --audio_column audio --letters_column letters
               [--speaker_column speaker]
        etalon recording.wav text.txt --lang sl

    Its letters are the ones its bank has seen. With --speaker_column the bank is made in two
    rounds, everybody slid to the standard voice, as the Serbian one was; without it, in one round
    and blunter. Numbers in digits are read out by the package `num2words` (installed with Etalon)
    where it knows the language; where it does not, write them as words. NOT MEASURED.
A language written one way and said another (English, French) is beyond this method as it stands:
it would need a dictionary of pronunciations.

Does the text belong to the sound
---------------------------------
The start of the text is laid on the first minute and a half of the sound, and `fit` is the percent
of that sound the text explains. Below the limit (65) a warning is printed, "match" is false and the
command exits with 2; the files are written all the same. It costs no extra time.
Limits of this check: only the START is looked at, and it tells only where the recording is mostly
speech - with street noise or music and little speech, a wrong text can pass.

Measured
--------
- Word starts within 50 ms of the times published with ParlaSpeech-RS: 93.8 % (MFA: 93.9 %).
- Pieces, against MFA on videos, slide video -> auto: one voice 88.4 % -> 88.5 % (14 videos),
  many voices 85.9 % -> 87.3 % (one video of 90 minutes).
- Croatian, with the Serbian bank: 81.2 % of word starts within 50 ms and 97.1 % within 100 ms of
  the word times published with ParlaSpeech-HR (300 rows, one hour).
- A whole hour from its plain text: 85.4 % of word starts within 50 ms of MFA.
- The text check: the right text explains 76-91 % (12 videos); a wrong one 30-52 % on plain speech.
Not measured: the second laying of a whole recording when several voices are found.

Data
----
The package needs the spread of the bands and the bank of the parliament. An installed package carries
them in `etalon/data/`; ETALON_DATA points at another folder. The bank of the parliament is derived
from ParlaSpeech-RS 4.0 (CLARIN.SI), licence CC BY-SA 4.0. Another language needs a bank of its own:
`etalon.make_bank` builds one from speech with known letter times.
"""

from .align import align, align_all, fit_limit, text_fit
from .audio import read_sound
from .bank import LETTER_IDS, Bank, Sums, bank, banks, make_bank, make_banks
from .config import SLIDES
from .languages import BUILT_IN as LANGUAGES, language, use_language
from .errors import EtalonError
from .features import power, rows
from .output import save, subtitle_lines
from .path import Laid, LaidWord, lay, lay_long
from .slide import one_voice, slide_mode
from .text import letters_of, number, read_text, said

__version__ = "0.1.0"

__all__ = [
    "align",
    "align_all",
    "save",
    "subtitle_lines",
    "text_fit",
    "fit_limit",
    "bank",
    "banks",
    "make_bank",
    "make_banks",
    "Bank",
    "Sums",
    "lay",
    "lay_long",
    "Laid",
    "LaidWord",
    "one_voice",
    "slide_mode",
    "power",
    "rows",
    "said",
    "letters_of",
    "number",
    "read_text",
    "read_sound",
    "EtalonError",
    "SLIDES",
    "LANGUAGES",
    "language",
    "use_language",
    "LETTER_IDS",
]
