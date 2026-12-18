"""
Match rank and suit glyph masks against the known templates.

Scores are intersection-over-union of the ink masks (1.0 = identical), taking
the best of a few one- or two-pixel shifts so slightly misaligned slots still
match. A result is only accepted when its score is high and it clearly beats
the runner-up; otherwise the caller should treat the glyph as unknown and ask.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.vision.glyphs import RANKS, SUITS


GLYPH_TEMPLATE_DIR = Path(__file__).parent / "templates" / "glyphs"

MAX_SHIFT = 2

RANK_MIN_SCORE = 0.85
SUIT_MIN_SCORE = 0.85
MIN_MARGIN = 0.10

# Share of the ink that is red: above RED_MIN the card is red, below BLACK_MAX it
# is black, anything in between is unclear. Cards with too little ink are blank.
RED_MIN = 0.5
BLACK_MAX = 0.1
MIN_INK_PIXELS = 300

RED_SUITS = ("H", "D")
BLACK_SUITS = ("C", "S")


@dataclass(frozen=True)
class Match:
    label: str | None
    score: float
    runner_up_label: str | None
    runner_up_score: float
    min_score: float

    @property
    def margin(self):
        return self.score - self.runner_up_score

    @property
    def accepted(self):
        return (
            self.label is not None
            and self.score >= self.min_score
            and self.margin >= MIN_MARGIN
        )


@dataclass(frozen=True)
class SuitReading:
    color: str | None       # "red", "black", or None when blank or unclear
    match: Match            # shape match among the suits of that color


def load_glyph_templates(folder=GLYPH_TEMPLATE_DIR):
    """Return {"rank": {label: mask}, "suit": {label: mask}} from the template folder."""
    templates = {"rank": {}, "suit": {}}
    valid = {"rank": RANKS, "suit": SUITS}

    for path in sorted(Path(folder).glob("*.png")):
        kind, _, label = path.stem.partition("_")

        if kind not in templates or label not in valid[kind]:
            continue

        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

        if image is not None:
            templates[kind][label] = image > 127

    return templates


def shifted(mask, dy, dx):
    """Move a mask by (dy, dx) pixels, filling the gap with False."""
    moved = np.zeros_like(mask)
    height, width = mask.shape

    moved[max(dy, 0):height + min(dy, 0), max(dx, 0):width + min(dx, 0)] = (
        mask[max(-dy, 0):height + min(-dy, 0), max(-dx, 0):width + min(-dx, 0)]
    )

    return moved


def overlap_score(mask, template, max_shift=MAX_SHIFT):
    """Best intersection-over-union of two masks over small shifts (0 to 1)."""
    best = 0.0

    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            moved = shifted(template, dy, dx)
            union = np.logical_or(mask, moved).sum()

            if union:
                best = max(best, np.logical_and(mask, moved).sum() / union)

    return float(best)


def best_match(mask, templates, min_score):
    """Compare a mask with every template and report the best two."""
    scored = sorted(
        ((overlap_score(mask, template), label) for label, template in templates.items()),
        reverse=True
    )

    if not scored:
        return Match(None, 0.0, None, 0.0, min_score)

    score, label = scored[0]
    runner_up_score, runner_up_label = scored[1] if len(scored) > 1 else (0.0, None)

    return Match(label, score, runner_up_label, runner_up_score, min_score)


def match_rank(glyphs, rank_templates):
    return best_match(glyphs.rank, rank_templates, RANK_MIN_SCORE)


def suit_color(glyphs):
    """Return "red", "black", or None when the slot is blank or the color is unclear."""
    if glyphs.ink_pixels < MIN_INK_PIXELS:
        return None

    if glyphs.red_ratio >= RED_MIN:
        return "red"

    if glyphs.red_ratio <= BLACK_MAX:
        return "black"

    return None


def match_suit(glyphs, suit_templates):
    """Read the suit: color first, then the shape among suits of that color."""
    color = suit_color(glyphs)

    if color is None:
        return SuitReading(None, Match(None, 0.0, None, 0.0, SUIT_MIN_SCORE))

    family = RED_SUITS if color == "red" else BLACK_SUITS
    candidates = {label: mask for label, mask in suit_templates.items() if label in family}

    return SuitReading(color, best_match(glyphs.suit, candidates, SUIT_MIN_SCORE))