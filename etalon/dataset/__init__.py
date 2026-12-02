"""A whole dataset (Hugging Face, read as a stream; or parquet on this disk): its files and columns
(files.py), laying every row (rows.py), making the bank of a language from it (language_bank.py)
and trying that bank on rows kept out of it (bank_check.py).

This part needs `pyarrow`, and `huggingface_hub` for a repository:  pip install "cawn-etalon[hf]"
"""

from .bank_check import check_bank, check_in_words
from .files import _first_rows, _groups, _parquet_files, _sound_of, _text_of, check_columns, columns_of
from .language_bank import _timed_letters, make_language_bank, names_of_a_new_bank, sources_of
from .rows import LONG_ROW_S, _Rows, align_dataset

__all__ = [
    "LONG_ROW_S",
    "_Rows",
    "_first_rows",
    "_groups",
    "_parquet_files",
    "_sound_of",
    "_text_of",
    "_timed_letters",
    "align_dataset",
    "check_bank",
    "check_columns",
    "check_in_words",
    "columns_of",
    "make_language_bank",
    "names_of_a_new_bank",
    "sources_of",
]
