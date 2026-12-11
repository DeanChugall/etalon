"""The one exception Etalon raises on purpose."""


class EtalonError(Exception):
    """Something Etalon needs is missing or cannot be used: a file, a bank, a text with words in it."""
