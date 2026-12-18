"""
Find the rank and suit glyphs on one community-card slot.

A slot is one fifth of the community-card row (about 101x143 pixels at
3840x1620). Every slot is resized to exactly that size first, so the glyphs
always sit in the same two bands:

    rank band: the big letter or number at the top of the card
    suit band: the suit symbol underneath it

Ink is anything dark or clearly red on the cream card. Matching on ink masks
ignores color, so a black 7 and a red 7 have the same rank mask; the color is
read separately (see matching.py). "Red" is judged by how much more red than
green or blue a pixel is, not by fixed brightness limits, so small brightness
changes do not turn red ink into background.
"""
from dataclasses import dataclass

import cv2
import numpy as np


SLOT_WIDTH = 101
SLOT_HEIGHT = 143

# (first row, last row + 1, first column, last column + 1) inside a normalized slot.
RANK_BAND = (22, 78, 20, 82)
SUIT_BAND = (80, 128, 26, 76)

# Same values and order as Card.VALID_RANKS, and the letters card_parser uses for suits.
RANKS = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
SUITS = ("H", "D", "C", "S")

# A pixel is red ink when its red channel beats green and blue by this much.
RED_GAP = 60


def split_card_code(code):
    """'10S' -> ('10', 'S'). Returns None when the text is not a card code."""
    code = code.strip().upper()
    rank, suit = code[:-1], code[-1:]

    if rank in RANKS and suit in SUITS:
        return rank, suit

    return None


@dataclass(frozen=True)
class Glyphs:
    rank: np.ndarray        # boolean ink mask of the rank band
    suit: np.ndarray        # boolean ink mask of the suit band
    ink_pixels: int         # ink in both bands together
    red_pixels: int         # how much of that ink is red

    @property
    def red_ratio(self):
        if self.ink_pixels == 0:
            return 0.0

        return self.red_pixels / self.ink_pixels


def normalize_slot(slot):
    """Resize a slot image to exactly SLOT_WIDTH x SLOT_HEIGHT (BGR)."""
    slot = slot[:, :, :3]
    height, width = slot.shape[:2]

    if (width, height) == (SLOT_WIDTH, SLOT_HEIGHT):
        return slot

    shrinking = width > SLOT_WIDTH or height > SLOT_HEIGHT
    method = cv2.INTER_AREA if shrinking else cv2.INTER_LINEAR

    return cv2.resize(slot, (SLOT_WIDTH, SLOT_HEIGHT), interpolation=method)


def ink_masks(slot):
    """Return (ink, red) boolean masks for a normalized slot."""
    blue = slot[:, :, 0].astype(np.int16)
    green = slot[:, :, 1].astype(np.int16)
    red = slot[:, :, 2].astype(np.int16)

    dark = (blue + green + red) < 420
    reddish = ((red - np.maximum(green, blue)) > RED_GAP) & (red > 110)

    return dark | reddish, reddish


def band(mask, region):
    top, bottom, left, right = region

    return mask[top:bottom, left:right]


def extract_glyphs(slot):
    """Return the rank and suit ink masks (and red/ink counts) for one slot."""
    slot = normalize_slot(slot)
    ink, red = ink_masks(slot)

    rank = band(ink, RANK_BAND)
    suit = band(ink, SUIT_BAND)

    return Glyphs(
        rank=rank,
        suit=suit,
        ink_pixels=int(rank.sum() + suit.sum()),
        red_pixels=int(band(red, RANK_BAND).sum() + band(red, SUIT_BAND).sum())
    )
