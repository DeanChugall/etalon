<p align="center">
  <img src="assets/etalon_banner.png" alt="Etalon: where every word and every letter of a known text begins and ends in its sound" width="100%">
</p>

<h4 align="center">
  <a href="https://cawnai.com/blog/etalon" target="_blank">How it works</a> |
  <a href="https://huggingface.co/spaces/datatab/etalon-demo" target="_blank">Live demo</a> |
  <a href="https://pypi.org/project/cawn-etalon/" target="_blank">PyPI</a>
</h4>

<p align="center">
  <a href="https://pypi.org/project/cawn-etalon/" target="_blank"><img src="https://img.shields.io/pypi/v/cawn-etalon.svg?style=flat-square&color=d3a64e" alt="PyPI version"></a>
  <a href="https://pypi.org/project/cawn-etalon/" target="_blank"><img src="https://img.shields.io/badge/python-3.9%2B-3c4552?style=flat-square" alt="Python 3.9 or newer"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-Apache%202.0-3c4552?style=flat-square" alt="Code licence: Apache 2.0"></a>
  <a href="https://creativecommons.org/licenses/by-sa/4.0/" target="_blank"><img src="https://img.shields.io/badge/banks-CC%20BY--SA%204.0-3c4552?style=flat-square" alt="Licence of the banks: CC BY-SA 4.0"></a>
  <img src="https://img.shields.io/badge/languages-Serbian%20%7C%20Croatian%20%7C%20Slovenian%20%7C%20Czech-69b8a4?style=flat-square" alt="Languages: Serbian, Croatian, Slovenian, Czech">
  <img src="https://img.shields.io/badge/needs-numpy%20only-69b8a4?style=flat-square" alt="Needs numpy only">
  <a href="https://huggingface.co/spaces/datatab/etalon-demo" target="_blank"><img src="https://img.shields.io/badge/demo-Hugging%20Face-d3a64e?style=flat-square" alt="Demo on Hugging Face"></a>
</p>

Etalon finds where every word and every letter of a known text begins and ends in a recording of
it (forced alignment). It uses **no neural model**, needs **no training and no graphics card**:
the whole method is a few hundred lines of numpy and a small bank of sounds that ships with the
package.

- **Four measured languages:** Serbian, Croatian, Slovenian and Czech. Bosnian and Montenegrin work the same way and are not measured yet.
- **A new language needs no aligner and no dictionary:** the Slovenian and the Czech bank were each made from that language's speech and its text alone.
- **Fast on a plain processor:** between half a minute and two minutes of work for an hour of sound.
- **Little to prepare:** a recording and its plain text are enough; no times, no subtitles, no cutting.
- **Any size:** one recording, or a whole dataset read as a stream from Hugging Face.
- **Three ways to use it:** the command line, Python, or a page in the browser.

## Contents

- [Quick start](#quick-start)
- [Languages](#languages)
- [Accuracy](#accuracy)
- [Using Etalon](#using-etalon): [in the browser](#in-the-browser) · [command line](#command-line) · [Python](#python) · [a whole dataset](#a-whole-dataset) · [settings](#settings)
- [Banks of sounds](#banks-of-sounds): [on your computer](#the-banks-on-your-computer) · [making a bank](#making-a-bank) · [versions](#versions) · [a store on Hugging Face](#a-store-of-banks-on-hugging-face) · [the file](#the-file-nameetalon) · [in Python](#banks-in-python)
- [How it works](#how-it-works)
- [Limits](#limits)
- [Development](#development)
- [Credits and licence](#credits-and-licence)

## Quick start

```
pip install cawn-etalon
etalon recording.wav text.txt --lang sr
```

That writes two files: `recording.json`, with the second every word of `text.txt` starts and
ends and the same for every letter, and `recording.srt`, the same text as subtitles. For Croatian
use `--lang hr`, for Slovenian `--lang sl`, for Czech `--lang cs`.

Prefer to click? `etalon ui` opens a page on your own computer: drop a recording, paste its text,
and hear the result with the word that sounds lit.

What it needs:

- **Python** 3.9 or newer, and `numpy` (`num2words`, which reads out numbers, is installed with it).
- **Sound:** a plain 16 kHz mono `.wav` is read directly; any other sound needs `ffmpeg` on the path.
- **Whole datasets:** `pip install "cawn-etalon[hf]"` adds `huggingface_hub` and `pyarrow`.

The command and the Python module are both called `etalon`.

## Languages

| `--lang` | language | bank of sounds | measured |
|---|---|---|---|
| `sr` | Serbian | its own (Serbian parliament) | yes |
| `hr` | Croatian | the Serbian one | yes |
| `sl` | Slovenian | its own (Slovenian parliament), new in 0.2.0 | yes |
| `cs` | Czech | its own (Czech parliament), new in 0.3.0 | yes |
| `bs`, `me` | Bosnian, Montenegrin | the Serbian one | not yet |
| any other code | a language said the way it is written | made by you, once (see [Making a bank](#making-a-bank)) | no |

**Numbers written in digits** are read out: by Etalon's own tables for Serbian, Croatian, Bosnian
and Montenegrin, by the package `num2words` for the others it knows (Slovenian and Czech among them). Where
neither can, write the numbers as words.

**Languages written one way and said another** (English, French) are beyond this method: they
would need a dictionary of pronunciations.

### Slovenian

```
etalon recording.wav text.txt --lang sl
```

The Slovenian bank (`sl-v2`) comes with the package. It was made **with no other aligner and no
pronunciation dictionary**:

1. Etalon with its Serbian bank laid Slovenian speech and its text;
2. a bank was made from the letter times it found;
3. that bank laid the speech again, and a better bank came out. After two rounds the gain stopped.

The bank holds 1.55 hours of the Slovenian parliament (ParlaSpeech-SI 4.0): 682 sentences of 46
speakers. The first such bank, from four hours of read speech, took seven minutes on a desktop
processor.

To be exact about "no other aligner": the Serbian bank the chain started from was made from the
letter times ParlaSpeech publishes for Serbian. No tool that knows Slovenian took part.

**Not done for Slovenian yet.** The package reads a number in digits in its basic form (`2013`
as *dva tisoč trinajst*, never *dvatisočtrinajstega*), lays an abbreviation by its letters (`NLB`
as *nlb*), and drops signs (`%`) and letters Slovenian does not have (`q`, `w`, `x`, `y`, `ö`).
For the best times, write such words the way they are said.

### Czech

```
etalon recording.wav text.txt --lang cs
```

The Czech bank (`cs-v1`) comes with the package. It was made the same way as the Slovenian one,
from 3.0 hours of the Czech parliament (ParlaSpeech-CZ 1.0): 1,687 sentences of 73 speakers.
Czech is the first language in this chain with letters the Serbian bank has never heard (`ě`, `ř`,
`ů`, `ň`, `ď`, `ť` and the long vowels). For the first round only, each of them was laid as the
nearest Serbian letter (`ř` as `ž`, `ě` as `e`, `ť` as `ć` ...); the times found were given back
to the Czech letters, so in the bank `ř` is a letter of its own. Two rounds, as for Slovenian. No
tool that knows Czech took part in making it; the Czech model of the Montreal Forced Aligner was
used only to measure it.

**An honest note.** Against the word times ParlaSpeech-CZ carries, the Czech bank is only a little
better than the Serbian bank with the Czech letters mapped to Serbian ones (87.1 % against 85.3 % of
word starts within 50 ms), and the Montreal Forced Aligner does better than both (89.1 %). See
[Accuracy](#accuracy).

**Not done for Czech yet.** As for Slovenian: a number in digits is read in its basic form, an
abbreviation is laid by its letters, and signs (`%`) and letters Czech does not have (`ä`, `ö`,
`ü` ...) are dropped. For the best times, write such words the way they are said.

## Accuracy

The share of word starts that lie within 50 ms of the times of another aligner. Those times are
not the truth, only the ruler that exists.

| speech | against | within 50 ms |
|---|---|---|
| Serbian parliament, short pieces | times published with ParlaSpeech-RS | 93.8 % (MFA on the same: 93.9 %) |
| Serbian videos, short pieces, one speaker (14 videos) | Montreal Forced Aligner | 88.5 % |
| Serbian video of 90 minutes, several speakers | Montreal Forced Aligner | 87.3 % |
| Serbian, a whole hour from its plain text | Montreal Forced Aligner | 85.4 % |
| Croatian parliament, one hour, Serbian bank | times published with ParlaSpeech-HR | 81.2 % (97.1 % within 100 ms) |
| Slovenian parliament, 200 sentences of 12 speakers kept out of the bank | Montreal Forced Aligner, Slovenian model | 84.4 % |
| the same sentences | word times of ParlaSpeech-SI, the constant shift taken out | 86.1 % (MFA on the same: 85.0 %) |
| Czech parliament, 200 sentences of 13 speakers kept out of the bank | Montreal Forced Aligner, Czech model, the constant shift taken out | 94.7 % (word ends: 90.0 %) |
| the same sentences | word times of ParlaSpeech-CZ, the constant shift taken out | 87.1 % (MFA on the same: 89.1 %; the Serbian bank, letters mapped: 85.3 %) |

The times of word ends agree with other aligners less than the times of word starts (see
[Limits](#limits)).

## Using Etalon

### In the browser

```
etalon ui
```

A page opens on this computer (nothing is sent anywhere). Drop a recording, paste its text, and
hear the result with the word that sounds lit; the result can be saved as SRT, VTT, JSON, TSV or
TextGrid. The light comes 120 ms after the word's time, because the sound reaches the ear a little
after the page draws; the field "Light later by" changes that. The same page lays whole datasets and makes banks
for other languages, and shows the log of everything it works on.

### Command line

```
etalon recording.wav text.txt                       # -> recording.srt, recording.json
etalon recording.mp3 text.txt --format srt,vtt,json,tsv,textgrid,html --out folder/name
etalon recording.wav subtitles.srt                  # only the text of the subtitles is used
```

`--format html` writes a page to hear the result. On it, red words are the tenth of the words
that fit their sound worst and yellow the next 15 %. These marks are relative: a tenth of the
words is always red, in the best result too. They say where to listen first, not that a word is
wrong.

### Python

```python
import etalon

result = etalon.align("recording.wav", "text.txt", lang="sr")
for word in result["words"]:
    print(word["word"], word["start"], word["end"])     # seconds
etalon.save(result, "name", ("srt", "json"))
```

Every word also has its `letters` (letter, start, end), a `mark` (higher fits better) and a
`doubt` (0, 1 or 2). `result["fit"]` and `result["match"]` say whether the text belongs to the sound.

### A whole dataset

Every row a sound and its text. A Hugging Face repository is read as a stream, so nothing is
downloaded whole; a folder of parquet files on disk works too. This needs
`pip install "cawn-etalon[hf]"`.

```
etalon dataset OWNER/NAME                                # shows the columns it has
etalon dataset OWNER/NAME --audio_column audio --text_column text --limit 100 --html 20
etalon dataset OWNER/NAME --audio_column audio --text_column text --speaker_column speaker --push OWNER/NEW
```

The rows are written out as parquet with new columns: `words`, `letters`, `etalon_slide`,
`etalon_mark`, `etalon_ok`. `--html 20` adds a page to hear the first 20 rows. `--push` sends the
result to a new repository, which is made private; its licence is yours to set.

### Settings

Every setting is an argument of the command; some can also be set as a variable of the terminal.

| argument | variable | what it does |
|---|---|---|
| `--lang CODE` | `ETALON_LANG` | the language (default `sr`) |
| `--slide MODE` | `ETALON_SLIDE` | one voice or several. `auto` (default): Etalon decides. `video`: one voice, the fastest. `piece`: always several |
| `--fit 65` | `ETALON_FIT` | the text must explain at least so many percent of the start of the sound, or a warning is given and the command exits with 2 |
| `--bank NAME` | | which bank of sounds (default `auto`: every bank of the language is tried on the start, the best fit is taken) |
| `--repo OWNER/NAME` | `ETALON_BANKS_REPO` | the store of banks, for `etalon banks push` / `pull` |
| `--minutes N` | | only the first N minutes of the recording |
| | `ETALON_DATA` | a folder to keep the banks in, instead of `~/.etalon` |

## Banks of sounds

> You need this part only to add a language, or to add a bank for speech that sounds unlike a
> parliament hall. To lay Serbian, Croatian, Slovenian or Czech, the banks in the package are enough.

Etalon lays a text over a sound by comparing the sound with a **bank**: the usual sound of every
half of every letter, next to each of its neighbours. A bank is made once, from speech whose
letter times are already known, and then used for any recording of that language.

Three banks come with Etalon:

| bank | made from | lays |
|---|---|---|
| `parliament` | speech of the Serbian parliament (ParlaSpeech-RS 4.0) | Serbian, Croatian, Bosnian, Montenegrin |
| `sl-v2` | speech of the Slovenian parliament (ParlaSpeech-SI 4.0) | Slovenian |
| `cs-v1` | speech of the Czech parliament (ParlaSpeech-CZ 1.0) | Czech |

You can make more: the bank of a new language, or one more bank for a language that already has
one (speech from the radio, from video, from a telephone line sounds different from a parliament
hall, and a bank made from it fits it better).

### The banks on your computer

```
etalon banks                 # every bank: what it is for, what it was made from, its check, its file
etalon banks remove NAME     # take a bank you made away (it asks first; --yes does not)
```

Your banks lie in `~/.etalon/` (or in `ETALON_DATA`), one file each. The banks that come with
Etalon cannot be removed or replaced. The same list, with a Remove button for the banks you made,
is on the page `etalon ui` under "Banks of sounds", where a bank can also be made.

### Making a bank

From a dataset that has, for every row, its sound and a list of `{letter, start, end}` (seconds
from the start of the row) - the output of another aligner. Hugging Face (read as a stream) or a
folder of parquet files; this needs `pip install "cawn-etalon[hf]"`.

`--lang` says which language the bank is for, `--name` what the bank is called. Whether it is
the language's first bank or one more is not said: Etalon looks at what is on the computer.

**The first bank of a new language.** The language gets a short code of your own (`sk`), the
bank a name with its number in it:

```
etalon bank OWNER/NAME --lang sk --name sk-v1 --audio_column audio --letters_column letters --speaker_column speaker
etalon recording.wav text.txt --lang sk
```

From then on `sk` is a language Etalon lays. With `--speaker_column` the bank is made in two
rounds, every speaker moved to a standard voice first, as the parliament's was; without it in one
round, and it is blunter. Without `--name` the bank is called by the code of the language (`sk`),
as up to 0.1.4; that still works, but a name with a number leaves room for the next one.

**One more bank for a language that has one** - a better one for your language, or one beside the
parliament's for Serbian (for `sr`, `hr`, `bs`, `me` a name is always needed):

```
etalon bank OWNER/NAME --lang sk --name sk-v2 --audio_column audio --letters_column letters
etalon bank OWNER/NAME --lang sr --name youtube-v1 --audio_column audio --letters_column letters --licence "CC BY 4.0"
etalon recording.wav text.txt --lang sk --bank sk-v2
```

**One bank from several datasets.** Name them one after another; on the page, press `+` beside
the field of the dataset to add a row:

```
etalon bank OWNER/ONE OWNER/TWO --lang sr --name mix-v1 --audio_column audio --letters_column letters
```

Every dataset must have the columns you name, under the same names. That is looked at before
anything is read, dataset by dataset, and one that lacks a column is named (the page says it under
the row of that dataset). They are read in turns, always the one least read so far, so the hours
you ask for are shared among them, and what a short dataset cannot give the others do. A speaker
label that turns up in two datasets counts as two speakers.

**How the banks of one language work together.** The old bank can stay beside the new one, or go:
`etalon banks remove sk-v1`. The language stays as long as one bank of it is on the computer; the
earliest made of them is its first bank (the others were made beside it and number the letters as
it does).

A further bank is made in one round: the first bank of the language finds the voice of every
speaker (or, with no `--speaker_column`, of every row). Without `--bank`, Etalon tries every bank
of the language on the first minute and a half of a recording and lays with the one that fits
best - so a bank you add takes part from then on, also for recordings you laid before. Ask for a
bank by name when the result must not depend on which banks happen to be on the computer.

**Making a bank cannot quietly go wrong:**

- `sr`, `hr`, `bs`, `me` and `parliament` are taken. A bank simply called `sr` would never be
  used, so it is refused; `--lang sr --name youtube-v1` is how one more bank for them is made.
- A bank that is already there is not replaced unless you add `--overwrite`; the old one is then
  kept beside the new one as `NAME.etalon.bak`.
- Letter times that do not fit the sound (milliseconds instead of seconds, or counted from the
  start of the whole recording) stop the work on the first 50 rows.
- When the bank is made it is tried on rows that were kept out of it (one in 20), and you are
  told how many letter starts it finds within 50 ms of the dataset's own times. Below 50% the
  bank is called poor. This says whether the bank was made from sound data. It does not say how
  right the dataset's times are: Etalon can only be as good as the aligner it learned from.

### Versions

A name means one bank, for good. When you make a better bank - more speech, other speech - give
it a new name, `youtube-v2`, and keep `youtube-v1`: then the two can be compared on the same
recordings, a result can say which bank gave it (`result["bank"]`, and the line "taken: the bank
..."), and going back is one word. `--overwrite` exists, but a version that is written over can
no longer be told from the one before. The same goes for a language of your own: `sk-v1`, then
`sk-v2`; both are banks of `--lang sk`.

The banks of one language are used together, so they must number their letters the same way. A
bank made on this computer does: it takes the numbers of the banks that are there and gives new
letters the next ones. A bank brought from another computer, where other banks were there, may
not agree; `etalon banks` then lists it as *not used* and says why.

### A store of banks on Hugging Face

To keep your banks somewhere other than one computer, and to hand a bank to another computer of
yours - or to somebody you choose:

```
etalon banks push youtube-v1 --repo OWNER/NAME     # send a bank to the store
etalon banks --repo OWNER/NAME                     # what the store holds
etalon banks pull youtube-v1 --repo OWNER/NAME     # fetch one to this computer
```

`ETALON_BANKS_REPO` can name the store once, instead of `--repo` every time. The store is a model
repository. It needs `pip install "cawn-etalon[hf]"` and a login of this computer
(`huggingface-cli login`) that may write to it, or read it.

- **The store is private.** `push` makes the repository if it is not there, and makes it
  private. A bank is not sent to a repository that is public unless you add `--public`. Who may
  fetch is decided on Hugging Face, by who has access to the repository.
- **A name in the store is a version.** `push` does not write another bank over one that is
  there; a bank that changed goes up under a new name. (`--overwrite` forces it. Sending the very
  same bank again is always allowed: it only brings the cards up to date.)
- **Only `.etalon` files travel**, and a fetched file is read in full and checked against its
  fingerprint before it is kept. A bank of that name already on the computer is not replaced
  unless you add `--overwrite` (it is then kept as `.bak`).
- **Every bank has a folder, and the store has a card.** A name that ends in a version lies in
  the folder of its family:

  ```
  README.md                        the card of the store, written anew at every push: a table of
                                   every bank, and for each what it was made from, its licence,
                                   its check, its fingerprint, and how to fetch it
  youtube/v1/youtube-v1.etalon     the bank
  youtube/v1/card.json             a copy of its card, so that the store can be listed without
                                   fetching every bank
  youtube/v2/youtube-v2.etalon
  sk/sk.etalon                     a bank whose name has no version
  ```

**The licence of a bank.** A bank is made *from* speech, and the licence of that speech decides
what may be done with the bank. The three banks of the package come from the ParlaSpeech corpora
(Serbian and Slovenian 4.0, Czech 1.0) and are shared under the same licence, CC BY-SA 4.0. For
your own banks, write the licence of the speech into the card with `--licence` while you still
know it; before you give a bank to anybody, make sure that licence allows it. Etalon does not check this and cannot.

### The file: `NAME.etalon`

One file is one bank, with everything that belongs to it. It is a plain zip archive; any unzip
shows what is inside:

```
$ unzip -l youtube-v1.etalon
       25  mimetype              application/x-etalon-bank
      843  card.json             what the bank is (below)
     1168  mean.npy              the middle of all rows
    41728  projection.npy        the turn that pulls the sounds apart
    31168  alone.npy             every half of a letter on its own
  1474688  with_neighbour.npy    every half of a letter with its neighbour
```

`card.json` is the card of the bank:

| field | what |
|---|---|
| `name` | the name the bank is asked for by, e.g. `youtube-v1` |
| `language` | the language it is for (`sr` stands for sr, hr, bs and me together) |
| `made` | when it was made |
| `source`, `hours`, `rows`, `speakers` | what it was made from |
| `licence` | the licence of that speech, as you gave it with `--licence` |
| `beside` | for one more bank: the bank that found the voices while it was made |
| `check` | how it did on rows kept out of it (see [Making a bank](#making-a-bank)) |
| `letters` | the letters it knows and their numbers |
| `format` | the number of this file format (now 1); a newer Etalon still reads older files |
| `sha256` | the fingerprint of its numbers and letters |

**There is no code in the file, and none is run when it is read.** The four tables are numpy
arrays read with pickling switched off; the card is JSON. A bank file from somebody else can be
opened safely. The fingerprint is checked every time a bank is read: a file whose numbers or
letters were changed after it was written is refused. (The words of the card - source, licence -
are not part of the fingerprint; they describe the bank, they are not the bank.)

Up to 0.1.3 Etalon kept banks as Python pickles. A pickle can run code when it is read, so those
files are read only from your own disk and are never sent or fetched. `etalon banks convert NAME`
writes one again as `NAME.etalon` and keeps the old file as `.bak`.

### Banks in Python

```python
import etalon

etalon.list_banks()                                # BankInfo: name, kind, language, path, made, info (the card), usable ...
etalon.align("recording.wav", "text.txt", bank="youtube-v1")
bank, letters, card = etalon.read_bank_file("youtube-v1.etalon")

from etalon.dataset import make_language_bank
make_language_bank("OWNER/NAME", "sr", "audio", "letters", name="youtube-v1", licence="CC BY 4.0")

etalon.push_bank("youtube-v1", "OWNER/NAME")       # the store is made private
etalon.pull_bank("youtube-v1", "OWNER/NAME")
etalon.remove_bank("youtube-v1")
```

## How it works

1. **Rows.** The sound becomes one row of 26 frequency bands every 10 ms. A *slide* moves the
   bands of a speaker towards a standard voice; there are 9 slides.
2. **Bank.** From speech whose letter times are known, the bank keeps the usual row of every
   half of a letter together with its neighbour.
3. **Path.** The text becomes a chain of letter halves and silences, and the chain is stretched
   over the rows of the sound so that the sum of the fits is the largest.
4. **Voices.** Pieces spread over the recording each pick the slide that fits them. If they
   agree it is one voice; if they do not, several people talk and every piece gets its own slide.

The method is described at length in [Etalon](https://cawnai.com/blog/etalon).

## Limits

- **The text must be what is said.** Abbreviations must be written the way they are spoken;
  numbers in digits are read in their basic form.
- **The check "does the text belong to the sound"** looks only at the first minute and a half,
  and works only where the recording is mostly speech. With street noise or music and little
  speech a wrong text can pass.
- **Not measured:** Bosnian, Montenegrin, and banks made for other languages.
- **Word ends are less sure than word starts:** they agree with other aligners less.

## Development

```
pip install -e ".[dev]"
pytest            # needs no sound
black .           # line length 110
```

The code lies in folders by what it does:

| folder | modules | what |
|---|---|---|
| `etalon/` | `config.py`, `errors.py` | constants and file locations; the one error |
| `audio/` | `reading.py`, `features.py` | reading the sound; its rows of 26 bands, the 9 slides |
| `text/` | `words.py`, `numbers.py`, `languages.py` | words to the letters that are said, numbers, languages |
| `soundbank/` | `model.py`, `format.py`, `files.py`, `repo.py` | what a bank is; its file `NAME.etalon`; the banks on the disk; the store on Hugging Face |
| `laying/` | `path.py`, `slide.py`, `align.py` | a text stretched over its sound; the slide; `align` and `align_all` |
| `output/` | `subtitles.py`, `pages.py`, `save.py` | srt, vtt, tsv, TextGrid; pages to hear; writing the files |
| `dataset/` | `files.py`, `rows.py`, `language_bank.py`, `bank_check.py` | whole datasets; making and checking the bank of a language |
| `app/` | `cli.py`, `ui.py`, `ui.html`, `bank_words.py` | the command line and the page in the browser |

What is meant to be used from outside is on the package itself (`etalon.align`, `etalon.save`,
`etalon.list_banks` ...) and in `etalon.dataset` (`align_dataset`, `make_language_bank`).

## Credits and licence

**The code** is under the Apache License 2.0 (see `LICENSE`).

**The banks of sounds** are derived from the ParlaSpeech corpora of CLARIN.SI and are shared under
their licence, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/):

| file | derived from |
|---|---|
| `etalon/data/bank_parliament.etalon` | [ParlaSpeech-RS 4.0](http://hdl.handle.net/11356/1885) |
| `etalon/data/sl-v2.etalon` | ParlaSpeech-SI 4.0 ([transcripts](http://hdl.handle.net/11356/1885), [sound](http://hdl.handle.net/11356/1889)) |
| `etalon/data/cs-v1.etalon` | [ParlaSpeech-CZ 1.0](http://hdl.handle.net/11356/1785) |

**Thanks** to the ParlaSpeech team for the corpora and their word and letter times, which Etalon's
Serbian bank was made from and which several of the numbers above are measured against; to the authors of the
[Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/); and to J. Križaj,
J. Žganec Gros and S. Dobrišek for the Slovenian model of the Montreal Forced Aligner
([github.com/jan3zk/forced_alignment](https://github.com/jan3zk/forced_alignment)), used for the
Slovenian check. ParlaSpeech-CZ 1.0 is by M. Kopp and N. Ljubešić (CLARIN.SI, 2024).
