"""Laying a text over its sound: the best path of a chain of sounds through the rows (path.py),
the slide of a voice (slide.py), and what is called from outside - pieces, or a whole recording
(align.py)."""

from .align import align, align_all, fit_limit, text_fit
from .path import Laid, LaidWord, best_path, chain, lay, lay_long
from .slide import MODES, lay_on_every_slide, one_voice, slide_mode, slide_of_first_pieces

__all__ = [
    "Laid",
    "LaidWord",
    "MODES",
    "align",
    "align_all",
    "best_path",
    "chain",
    "fit_limit",
    "lay",
    "lay_long",
    "lay_on_every_slide",
    "one_voice",
    "slide_mode",
    "slide_of_first_pieces",
    "text_fit",
]
