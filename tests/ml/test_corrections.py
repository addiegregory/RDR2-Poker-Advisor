import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.ml.corrections import damaged_copies, load_corrections, save_correction
from rdr2_advisor.paths import CARD_TEMPLATE_DIR
from rdr2_advisor.vision.glyphs import RANKS, SUITS
from rdr2_advisor.vision.recognizer import UNKNOWN, SlotResult
from rdr2_advisor.vision.stress import MILD


class TestCorrections(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.slot = cv2.imread(str(CARD_TEMPLATE_DIR / "QD.png"))
        self.asked = SlotResult(UNKNOWN, None, 0.0, "not sure (61%), could be QD or JD")

    def test_saves_and_loads(self):
        save_correction(self.slot, "qd", self.asked, self.folder.name)
        save_correction(self.slot, "10S", self.asked, self.folder.name)
        images, ranks, suits = load_corrections(self.folder.name)
        self.assertEqual(len(images), 2)
        self.assertEqual([RANKS[i] for i in ranks], ["Q", "10"])
        self.assertEqual([SUITS[i] for i in suits], ["D", "S"])
        np.testing.assert_array_equal(images[0], self.slot)

    def test_rejects_a_bad_card_code(self):
        with self.assertRaises(ValueError):
            save_correction(self.slot, "1X", self.asked, self.folder.name)

        self.assertEqual(list(Path(self.folder.name).iterdir()), [])

    def test_no_corrections_yet(self):
        self.assertEqual(load_corrections(self.folder.name)[0], [])

    def test_copies_are_spread_across_the_cards(self):
        save_correction(self.slot, "QD", self.asked, self.folder.name)
        save_correction(self.slot, "7H", self.asked, self.folder.name)
        saved = load_corrections(self.folder.name)
        images, ranks, _ = damaged_copies(saved, 10, np.random.default_rng(0), MILD)
        self.assertEqual(images.shape, (10, 143, 101, 3))
        self.assertEqual(np.bincount(ranks)[ranks[0]], 5)


if __name__ == "__main__":
    unittest.main()
