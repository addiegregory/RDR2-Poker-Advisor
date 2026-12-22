"""
Save the cards the reader got wrong or asked about, so it can learn from them.

When someone fixes or fills in a card, the desktop panel calls save_correction()
with the picture of that slot and the right answer. Only the small card crop is
kept, never the whole screenshot. Retraining with

    python -m rdr2_advisor.ml.train_cards --use-corrections

mixes damaged copies of those real cards into every epoch.
"""
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.paths import DATA_DIR
from rdr2_advisor.vision.glyphs import RANKS, SUITS, normalize_slot, split_card_code
from rdr2_advisor.vision.stress import perturb


CORRECTIONS_DIR = DATA_DIR / "corrections"
LOG_NAME = "corrections.csv"
FIELDS = ("file", "truth", "reader_status", "reader_card", "reader_confidence", "detail")


def save_correction(slot, truth, result, folder=CORRECTIONS_DIR):
    """Store one slot picture with its right answer. Returns the picture's path."""
    card = split_card_code(truth)

    if card is None:
        raise ValueError(f"'{truth}' is not a card code like QD or 10S")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    code = card[0] + card[1]
    path = folder / f"{code}_{time.time_ns()}.png"

    if not cv2.imwrite(str(path), normalize_slot(slot)):
        raise OSError(f"Could not save {path}")

    log = folder / LOG_NAME
    is_new = not log.exists()

    with open(log, "a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)

        if is_new:
            writer.writerow(FIELDS)

        writer.writerow((
            path.name, code, result.status, result.card or "", f"{result.confidence:.4f}", result.detail
        ))

    return path


def load_corrections(folder=CORRECTIONS_DIR):
    """Return (images, rank indexes, suit indexes) for every saved correction."""
    log = Path(folder) / LOG_NAME
    images, ranks, suits = [], [], []

    if log.exists():
        with open(log, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                image = cv2.imread(str(Path(folder) / row["file"]))
                card = split_card_code(row["truth"])

                if image is not None and card is not None:
                    images.append(normalize_slot(image))
                    ranks.append(RANKS.index(card[0]))
                    suits.append(SUITS.index(card[1]))

    return images, np.array(ranks, np.int64), np.array(suits, np.int64)


def damaged_copies(corrections, count, rng, damage):
    """Draw `count` damaged copies of the saved cards, spread evenly across them."""
    images, ranks, suits = corrections
    chosen = np.arange(count) % len(images)
    copies = np.stack([perturb(images[i], rng, damage) for i in chosen])

    return copies, ranks[chosen], suits[chosen]
