"""
Straighten the corner of a hole card so it looks like a community-card slot.

The two cards in the player's hand are tilted, sway between captures and use a
darker, older card design. Given the center of the rank and the center of the
suit under it, this rotates and scales that corner into the layout the readers
expect. Finding those two points automatically is the next step; for now
data/hole_card_points.csv holds hand-marked ones, used only for testing.
"""
import csv
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.paths import DATA_DIR
from rdr2_advisor.vision.glyphs import SLOT_HEIGHT, SLOT_WIDTH


POINTS_PATH = DATA_DIR / "hole_card_points.csv"

RANK_CENTER = np.array((48.0, 49.0))
SUIT_CENTER = np.array((48.0, 105.0))
HALF_STRIP = 22             # past this is the big pip, the other card or the table
PAPER = (226, 238, 245)     # BGR paper color of the community cards


def straighten(image, rank_point, suit_point):
    """Return a slot-sized picture of one hole-card corner."""
    rank_point, suit_point = np.asarray(rank_point, float), np.asarray(suit_point, float)
    across = suit_point - rank_point
    goal = SUIT_CENTER - RANK_CENTER

    # Rotation and scale that carry the rank-to-suit line onto the slot's.
    turn = complex(*goal) / complex(*across)
    matrix = np.array([[turn.real, -turn.imag, 0.0], [turn.imag, turn.real, 0.0]])
    matrix[:, 2] = RANK_CENTER - matrix[:, :2] @ rank_point
    slot = cv2.warpAffine(
        image, matrix, (SLOT_WIDTH, SLOT_HEIGHT), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    )

    # Brighten the dim paper to the color the readers know, and blank the rest.
    middle = round(RANK_CENTER[0])
    strip = slot[20:130, middle - HALF_STRIP:middle + HALF_STRIP]
    paper = np.percentile(strip.reshape(-1, 3), 75, axis=0)
    slot = np.clip(slot * (np.array(PAPER) / np.maximum(paper, 1)), 0, 255).astype(np.uint8)
    slot[:, :middle - HALF_STRIP] = PAPER
    slot[:, middle + HALF_STRIP:] = PAPER
    slot[:22] = PAPER

    return slot


def load_hole_cards(screenshot_dir, points_path=POINTS_PATH):
    """Return [(filename, card code, straightened slot)] for every marked corner."""
    corners = []

    with open(points_path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            image = cv2.imread(str(Path(screenshot_dir) / row["filename"]))

            if image is None:
                continue

            rank_point = (float(row["rank_x"]), float(row["rank_y"]))
            suit_point = (float(row["suit_x"]), float(row["suit_y"]))
            corners.append((row["filename"], row["card"], straighten(image, rank_point, suit_point)))

    return corners
