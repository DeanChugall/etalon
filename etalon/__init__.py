"""Etalon - where every word and every letter of a known text begins and ends in its sound.

No model, no training, no graphics card: numpy only.
Serbian, Croatian, Slovenian and Czech (measured); Bosnian, Montenegrin (the Serbian bank, not measured); any
other language that is said the way it is written, once a bank is made for it.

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

A whole dataset - every row a sound and its text (Hugging Face, read as a stream; or parquet on disk):

    etalon dataset OWNER/NAME                        (shows the columns the dataset has)
    etalon dataset OWNER/NAME --audio_column audio --text_column text
           [--speaker_column speaker] [--split train] [--limit 100] [--html 20] [--out folder] [--push OWNER/NEW]

    The rows are written out with new columns: words, letters, etalon_slide, etalon_mark, etalon_ok.
    --html 20 also writes preview.html: the first 20 rows to HEAR, the word that sounds is lit.
    --push sends them to a repository that is made PRIVATE. Needs: pip install "cawn-etalon[hf]"

The banks of sounds. A bank is one file, NAME.etalon: a zip archive of numbers and a card, with no
code in it. A bank that changes gets a new name (youtube-v1, youtube-v2), so a name always means
the same bank.

    etalon banks                                     every bank on this computer: what it is for, how it was made, its file
    etalon banks remove NAME                         take a bank you made away (the one that comes with Etalon stays)
    etalon bank OWNER/NAME --lang sr --name youtube-v1 --audio_column audio --letters_column letters
                                                     ONE MORE bank for a language that has one, under its own name
    etalon recording.wav text.txt --bank youtube-v1  lay with that bank (without --bank every bank of the language
                                                     is tried on the start, and the best fit is taken)

    A store of banks on Hugging Face - a model repository, made PRIVATE (pip install "cawn-etalon[hf]"):
    etalon banks push NAME --repo OWNER/NAME         send a bank to the store
    etalon banks pull NAME --repo OWNER/NAME         fetch one from it (checked against its own SHA-256)
    etalon banks --repo OWNER/NAME                   what the store holds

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

    etalon.list_banks()        # every bank on this computer (name, kind, language, path, made, info, usable ...)
    etalon.remove_bank("sk")   # a bank you made; the one that comes with Etalon cannot be removed
    etalon.push_bank("youtube-v1", "OWNER/NAME")     # to a store on Hugging Face (made private)
    etalon.pull_bank("youtube-v1", "OWNER/NAME")     # from it
    etalon.read_bank_file("youtube-v1.etalon")       # -> (the bank, the numbers of its letters, its card)

The code, by what it does
-------------------------
    audio/      the sound: reading it, and its rows of 26 bands every 10 ms
    text/       the text: words to the letters that are said, numbers, languages
    soundbank/  the banks of sounds: what a bank is, its file (NAME.etalon), the banks on this
                disk (list, keep, remove), and a store of banks on Hugging Face (push, pull)
    laying/     laying a text over its sound: the path, the slide, pieces and whole recordings
    output/     what is written out: subtitles, json, tsv, TextGrid, pages to hear
    dataset/    a whole dataset: laying its rows, making and checking the bank of a language
    app/        the command line and the page in the browser

The method
----------
1. Rows (audio/features.py). The sound becomes one row of 26 bands every 10 ms, levelled and divided by
   the usual spread of every band. A slide moves the bands of a speaker towards a standard voice;
   there are 9 slides (0.88 ... 1.20).
2. Bank (soundbank/). From speech whose letter times are known: the mean row of every half of a letter
   together with its neighbour, in a space of 40 numbers that pulls the sounds apart.
3. Path (laying/path.py). The words become a chain - silence, the two halves of every letter, silence
   between words - which is stretched over the rows so that the sum of the fits is the largest.
4. Slide (laying/slide.py). `auto`: 30 pieces spread over the recording each pick their slide. If 85 % of
   that speech lies on one slide or the one beside it, it is one voice and the recording gets one
   slide; otherwise several people talk and every piece gets its own. `video`: one slide for the
   recording, the fastest. `piece`: every piece its own, always.
5. A whole recording (laying/align.py). The whole text is laid over the whole sound with no times given;
   between two words there may be a gap: silence, or any sound at a price (music, other speech).
   Every word gets a mark; "doubt" 2 is the worst tenth of the words, "doubt" 1 the next 15 %.
   These are RELATIVE: a tenth of the words is always doubt 2, in the best laying too.

Languages
---------
sr  Serbian - what everything here was measured on.
hr, bs, me  Croatian, Bosnian, Montenegrin: the same letters and sounds, so the same bank; numbers
    are read their way ("dvije tisuće"). Croatian is measured (below); Bosnian and Montenegrin are not.
sl  Slovenian (since 0.2.0): a bank of its own comes with the package (sl-v2). It was made with no
    other aligner: Etalon with the Serbian bank laid Slovenian speech and its text, a bank was made of
    the times it found, and that bank laid the speech again. Numbers are read by `num2words`, in their
    basic form; an abbreviation is laid by its letters; signs (%) and letters Slovenian does not have
    (q, w, x, y) are dropped - write such words the way they are said. Measured.
cs  Czech (since 0.3.0): a bank of its own comes with the package (cs-v1), made the same way from
    3 hours of the Czech parliament (ParlaSpeech-CZ 1.0); for the first laying the letters Serbian
    does not have (ě, ř, ů ...) were laid as the nearest Serbian ones, and from the bank on they are
    letters of their own. Numbers are read by `num2words`, in their basic form; signs (%) and letters
    Czech does not have are dropped. Measured.
another language, if its words are said the way they are written: make its bank once, from a dataset
    that has the times of its letters (from another aligner), then use it by its code:

        etalon bank OWNER/NAME --lang sk --audio_column audio --letters_column letters
               [--speaker_column speaker] [--licence "CC BY 4.0"] [--overwrite]
        etalon recording.wav text.txt --lang sk

    The code may not be one that comes with Etalon (sr, hr, bs, me) - unless the bank gets a name
    of its own (--lang sr --name youtube-v1): that makes one more bank for those languages. A bank
    that is there already is replaced only with --overwrite, and the old one is then kept beside
    it as a .bak file.
    When the bank is made it is tried on rows that were kept out of it: how many letter starts
    it finds within 50 ms of the dataset's own times. That says whether the bank was made from
    sound data - not how right the dataset's times are.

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
- Slovenian, with its own bank, 200 sentences of 12 speakers kept out of the bank: 84.4 % of word
  starts within 50 ms of the Slovenian model of MFA; 86.1 % within 50 ms of the word times
  ParlaSpeech-SI carries, once the constant shift is out (MFA on the same: 85.0 %).
- Czech, with its own bank, 200 sentences of 13 speakers kept out of the bank, once the constant
  shift is out: 94.7 % of word starts and 90.0 % of word ends within 50 ms of the Czech model of
  MFA; 87.1 % of word starts within 50 ms of the word times ParlaSpeech-CZ carries (MFA: 89.1 %;
  the Serbian bank with the letters mapped: 85.3 %).
- The text check: the right text explains 76-91 % (12 videos); a wrong one 30-52 % on plain speech.
Not measured: the second laying of a whole recording when several voices are found.

Data
----
The package needs the spread of the bands and the bank of the parliament. An installed package carries
them in `etalon/data/`; ETALON_DATA points at another folder. The bank of the parliament is derived
from ParlaSpeech-RS 4.0 (CLARIN.SI), licence CC BY-SA 4.0; the banks of Slovenian and Czech, which come
with it too, from ParlaSpeech-SI 4.0 and ParlaSpeech-CZ 1.0 (CLARIN.SI), under the same licence. Any
other language needs a bank of its own:
`etalon.make_bank` builds one from speech with known letter times.
"""

from .audio import power, read_sound, rows
from .config import SLIDES
from .errors import EtalonError
from .laying import (
    Laid,
    LaidWord,
    align,
    align_all,
    fit_limit,
    lay,
    lay_long,
    one_voice,
    slide_mode,
    text_fit,
)
from .output import save, subtitle_lines
from .soundbank import (
    LETTER_IDS,
    Bank,
    BankInfo,
    Sums,
    bank,
    banks,
    convert_bank,
    import_bank,
    list_banks,
    make_bank,
    pull_bank,
    push_bank,
    read_bank_file,
    remove_bank,
    repo_banks,
    save_bank,
)
from .text import BUILT_IN as LANGUAGES, language, letters_of, number, read_text, said, use_language

__version__ = "0.3.0"

__all__ = [
    "align",
    "align_all",
    "save",
    "subtitle_lines",
    "text_fit",
    "fit_limit",
    "bank",
    "banks",
    "list_banks",
    "remove_bank",
    "save_bank",
    "import_bank",
    "convert_bank",
    "read_bank_file",
    "push_bank",
    "pull_bank",
    "repo_banks",
    "BankInfo",
    "make_bank",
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
