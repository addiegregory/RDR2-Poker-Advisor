"""
Build the rank and suit glyph templates from the known card images.

Reads the card images in vision/templates/community (named like QD.png or
10S.png; BACK.png is skipped) and writes one mask per rank and one per suit to
vision/templates/glyphs (rank_Q.png, suit_D.png, ...). When several cards share
a rank or suit, the mask keeps the pixels that most of them agree on.

Run it again whenever you add a new card image:
    python vision/build_glyph_templates.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np

# Let this file run as a script and still import the vision package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vision.glyphs import RANKS, SUITS, extract_glyphs


VISION_DIR = Path(__file__).parent
CARD_DIR = VISION_DIR / "templates" / "community"
GLYPH_DIR = VISION_DIR / "templates" / "glyphs"


def split_card_code(code):
    """'10S' -> ('10', 'S'). Returns None for names that are not cards."""
    rank, suit = code[:-1].upper(), code[-1:].upper()

    if rank in RANKS and suit in SUITS:
        return rank, suit

    return None


def majority(masks):
    return np.mean(np.stack(masks), axis=0) >= 0.5


def save_mask(mask, path):
    cv2.imwrite(str(path), mask.astype(np.uint8) * 255)


def main():
    ranks = {}
    suits = {}

    for path in sorted(CARD_DIR.glob("*.png")):
        card = split_card_code(path.stem)

        if card is None:
            print(f"skip {path.name} (not a card)")
            continue

        image = cv2.imread(str(path))

        if image is None:
            print(f"Could not open {path.name}")
            continue

        rank, suit = card
        glyphs = extract_glyphs(image)

        ranks.setdefault(rank, []).append((path.stem, glyphs.rank))
        suits.setdefault(suit, []).append((path.stem, glyphs.suit))

    GLYPH_DIR.mkdir(parents=True, exist_ok=True)

    for kind, found in (("rank", ranks), ("suit", suits)):
        for label, samples in sorted(found.items()):
            save_mask(majority([mask for _, mask in samples]), GLYPH_DIR / f"{kind}_{label}.png")
            sources = ", ".join(name for name, _ in samples)
            print(f"{kind}_{label}.png  from {sources}")


if __name__ == "__main__":
    main()