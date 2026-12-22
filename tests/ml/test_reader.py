import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

from rdr2_advisor.ml.calibration import CARD_CODES
from rdr2_advisor.ml.hole_cards import RANK_CENTER, SUIT_CENTER, straighten
from rdr2_advisor.paths import CARD_TEMPLATE_DIR
from rdr2_advisor.vision.recognizer import BACK, CARD, EMPTY, UNKNOWN, load_templates

try:
    from rdr2_advisor.ml.reader import MODEL_PATH, SETTINGS_PATH, CnnReader
    import onnxruntime  # noqa: F401  (only checking that it is installed)
except ImportError:
    CnnReader = None


def row_for(code, probability, second=None):
    row = np.full(len(CARD_CODES), 1e-6)
    row[CARD_CODES.index(code)] = probability

    if second:
        row[CARD_CODES.index(second)] = 1 - probability

    return row


@unittest.skipIf(CnnReader is None, "needs onnxruntime (pip install -e .[onnx])")
class TestReader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reader = CnnReader(load_templates().back)
        cls.slots = {
            path.stem: cv2.imread(str(path)) for path in CARD_TEMPLATE_DIR.glob("*.png")
        }

    def test_never_names_a_real_card_wrongly(self):
        for code, slot in self.slots.items():
            result = self.reader.read_slot(slot)

            if code == "BACK":
                self.assertEqual(result.status, BACK)
            elif result.status == CARD:
                self.assertEqual(result.card, code)

    def test_a_row_and_a_single_slot_agree(self):
        slots = [self.slots[code] for code in ("QD", "10S", "7S", "BACK", "BACK")]
        row = self.reader.read_slots(slots)
        alone = [self.reader.read_slot(slot) for slot in slots]
        self.assertEqual([r.card for r in row], [r.card for r in alone])
        self.assertEqual([r.status for r in row[3:]], [BACK, BACK])

    def test_unsure_offers_a_shortlist(self):
        result = self.reader.decide(self.slots["7S"], row_for("7S", 0.55, "JS"))
        self.assertEqual((result.status, result.card), (UNKNOWN, None))
        self.assertIn("7S or JS", result.detail)

    def test_ink_color_overrules_the_network(self):
        result = self.reader.decide(self.slots["7S"], row_for("7H", 0.9999))
        self.assertEqual((result.status, result.card), (UNKNOWN, None))

    def test_hidden_hud_is_empty(self):
        results = self.reader.read_slots([np.full((143, 101, 3), 20, np.uint8)] * 5)
        self.assertEqual({result.status for result in results}, {EMPTY})

    def test_saved_settings_are_sensible(self):
        settings = json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(settings["threshold"], 0.5)
        self.assertGreater(settings["rank_temperature"], 0)
        self.assertTrue(MODEL_PATH.exists())


class TestStraighten(unittest.TestCase):
    def test_moves_the_marked_points_into_place(self):
        image = np.full((400, 400, 3), 200, np.uint8)
        cv2.circle(image, (150, 120), 6, (0, 0, 0), -1)
        cv2.circle(image, (165, 170), 6, (0, 0, 0), -1)
        slot = straighten(image, (150, 120), (165, 170))
        self.assertEqual(slot.shape, (143, 101, 3))

        for x, y in (RANK_CENTER, SUIT_CENTER):
            self.assertLess(slot[int(y), int(x)].max(), 60)

        self.assertGreater(slot[77, 48].min(), 180)


if __name__ == "__main__":
    unittest.main()
