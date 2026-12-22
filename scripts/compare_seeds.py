"""
Check that the card reader's results do not depend on one lucky training run.

    python -m rdr2_advisor.ml.train_cards --seed 1 --checkpoint runs/card_reader_seed1.pt
    python -m rdr2_advisor.ml.train_cards --seed 2 --checkpoint runs/card_reader_seed2.pt
    python scripts/compare_seeds.py runs/card_reader.pt runs/card_reader_seed1.pt runs/card_reader_seed2.pt

Scores each checkpoint's top guess (no abstaining) on the held-out typefaces, the
real cards, and damaged copies of the real cards. Writes reports/seeds.json.
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.ml.calibration import CARD_CODES, card_indexes
from rdr2_advisor.ml.hole_cards import load_hole_cards
from rdr2_advisor.ml.model import predict_logits
from rdr2_advisor.ml.train_cards import draw_cards, load_checkpoint
from rdr2_advisor.paths import CARD_TEMPLATE_DIR, REPO_DIR, SCREENSHOT_DIR
from rdr2_advisor.vision.glyphs import normalize_slot, split_card_code
from rdr2_advisor.vision.stress import perturb


def main():
    paths = [Path(name) for name in sys.argv[1:]]

    if not paths:
        sys.exit(__doc__)

    board = {
        path.stem: normalize_slot(cv2.imread(str(path)))
        for path in sorted(CARD_TEMPLATE_DIR.glob("*.png")) if split_card_code(path.stem)
    }
    real = list(board.items()) + [(code, slot) for _, code, slot in load_hole_cards(SCREENSHOT_DIR)]
    rng = np.random.default_rng(1)
    damaged = {
        level: [(code, perturb(slot, rng, level)) for code, slot in board.items() for _ in range(200)]
        for level in ("mild", "harsh")
    }

    with ProcessPoolExecutor(2) as pool:
        images, ranks, suits = draw_cards(pool, "test", 10_000, seed=30_000)

    truth = card_indexes(ranks, suits)
    report = []

    for path in paths:
        model, saved = load_checkpoint(path)

        def guesses(slots):
            rank_logits, suit_logits = predict_logits(model, np.stack(slots))

            return card_indexes(rank_logits.argmax(1), suit_logits.argmax(1))

        def share_right(cards):
            labels = [CARD_CODES.index(code) for code, _ in cards]

            return float((guesses([slot for _, slot in cards]) == labels).mean())

        row = {
            "seed": saved["params"]["seed"],
            "held_out_typefaces": float((guesses(images) == truth).mean()),
            "real_cards": f"{round(share_right(real) * len(real))} of {len(real)}",
            "real_cards_mild_damage": share_right(damaged["mild"]),
            "real_cards_harsh_damage": share_right(damaged["harsh"])
        }
        report.append(row)
        print(row)

    target = REPO_DIR / "reports" / "seeds.json"
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
