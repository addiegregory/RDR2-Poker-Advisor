"""
Read cards with the trained network, using only ONNX Runtime and NumPy.

This is a drop-in alternative to the template matcher in vision/recognizer.py.
It returns the same SlotResult and keeps the same promise: a card is only named
when the reader is confident. Otherwise it says unknown and offers a shortlist,
so the person can pick the card instead of typing it.

    pip install -e ".[onnx]"
    python -m rdr2_advisor.ml.reader screenshot.png      # read the board from a capture
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.ml.calibration import CARD_CODES, card_probabilities, shortlist
from rdr2_advisor.vision.glyphs import extract_glyphs, normalize_slot, split_card_code
from rdr2_advisor.vision.matching import BLACK_SUITS, RED_SUITS, suit_color
from rdr2_advisor.vision.recognizer import (
    CARD,
    EMPTY,
    NO_CARD_DETAIL,
    UNKNOWN,
    SlotResult,
    load_templates,
    read_non_card
)
from rdr2_advisor.vision.regions import crop_community_slots, load_regions, split_slots


MODEL_DIR = Path(__file__).parent / "models"
MODEL_PATH = MODEL_DIR / "card_reader.onnx"
SETTINGS_PATH = MODEL_DIR / "card_reader.json"
SHORTLIST_LIMIT = 4


class CnnReader:
    """Reads slots with the ONNX model and its saved calibration settings."""

    def __init__(self, back_template, model_path=MODEL_PATH, settings_path=SETTINGS_PATH):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1        # one card is too small to share out
        self.session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        self.settings = json.loads(Path(settings_path).read_text(encoding="utf-8"))
        self.back = back_template

    def logits(self, slots):
        """Raw scores for a stack of normalized slots (N, H, W, 3)."""
        top, bottom, left, right = self.settings["input_box"]
        pixels = np.asarray(slots)[:, top:bottom, left:right].astype(np.float32) / 127.5 - 1

        return self.session.run(None, {"images": pixels.transpose(0, 3, 1, 2)})

    def probabilities(self, slots):
        """Calibrated probability of each card in CARD_CODES, one row per slot."""
        rank_logits, suit_logits = self.logits(slots)

        return card_probabilities(
            rank_logits, suit_logits,
            self.settings["rank_temperature"], self.settings["suit_temperature"]
        )

    def decide(self, slot, probabilities):
        """Turn one row of probabilities into a card or an honest "unknown"."""
        best = int(probabilities.argmax())
        code, confidence = CARD_CODES[best], float(probabilities[best])
        color = suit_color(extract_glyphs(slot))
        suit = split_card_code(code)[1]

        # The ink color is read without the network, so it is an independent check.
        if (color == "red" and suit in BLACK_SUITS) or (color == "black" and suit in RED_SUITS):
            return SlotResult(UNKNOWN, None, 0.0, f"looks like {code}, but the ink is {color}", color)

        if confidence < self.settings["threshold"]:
            options = shortlist(probabilities, self.settings["conformal_cutoff"], SHORTLIST_LIMIT)

            return SlotResult(
                UNKNOWN, None, 0.0,
                f"not sure ({confidence:.0%}), could be {' or '.join(options)}", color
            )

        return SlotResult(CARD, code, confidence, f"{code} read by the network", color)

    def read_slot(self, slot):
        """Read one slot (a BGR image, any size)."""
        slot = normalize_slot(slot)
        result = read_non_card(slot, self.back)

        return result or self.decide(slot, self.probabilities(slot[None])[0])

    def read_slots(self, slots):
        """Read a row of slots. If none of them shows a card, the HUD is hidden."""
        slots = [normalize_slot(slot) for slot in slots]
        results = [read_non_card(slot, self.back) for slot in slots]
        faces = [i for i, result in enumerate(results) if result is None]

        if faces:
            rows = self.probabilities(np.stack([slots[i] for i in faces]))

            for i, row in zip(faces, rows):
                results[i] = self.decide(slots[i], row)

        if results and all(result.detail == NO_CARD_DETAIL for result in results):
            return [SlotResult(EMPTY, None, 0.0, "HUD not visible") for _ in results]

        return results

    def read_row(self, row):
        """Read a community row that is already cropped (five slots side by side)."""
        return self.read_slots(split_slots(row))

    def read_board(self, image, regions):
        """Read the five community slots from a full screenshot."""
        return self.read_slots(crop_community_slots(image, regions))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read the community cards from a screenshot.")
    parser.add_argument("screenshot", type=Path)
    args = parser.parse_args(argv)
    image = cv2.imread(str(args.screenshot))

    if image is None:
        sys.exit(f"Could not open {args.screenshot}")

    reader = CnnReader(load_templates().back)

    for number, result in enumerate(reader.read_board(image, load_regions()), start=1):
        answer = f"{result.card} ({result.confidence:.1%} sure)" if result.card else result.status
        note = f": {result.detail}" if result.status == UNKNOWN else ""
        print(f"Slot {number}: {answer}{note}")


if __name__ == "__main__":
    main()
