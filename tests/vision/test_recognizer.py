import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # the command-line advisor needs neither package
    cv2 = None
    np = None

if cv2 is not None:
    from rdr2_advisor.vision.glyphs import SLOT_HEIGHT, SLOT_WIDTH
    from rdr2_advisor.vision.recognizer import (
        BACK,
        CARD,
        EMPTY,
        UNKNOWN,
        SlotResult,
        load_templates,
        recognize_row,
        recognize_slot
    )
    from rdr2_advisor.vision.stress import stress_test


from rdr2_advisor.paths import CARD_TEMPLATE_DIR as CARD_DIR
KNOWN = ("QD", "10S", "7S", "6D", "8S")
CREAM = (235, 240, 245)


def read_card(name):
    image = cv2.imread(str(CARD_DIR / f"{name}.png"))

    if image is None:
        raise FileNotFoundError(f"Could not open {name}.png")

    return image


def blank_card():
    return np.full((SLOT_HEIGHT, SLOT_WIDTH, 3), CREAM, dtype=np.uint8)


def scene():
    """Dark, textured background like the game world behind a hidden HUD."""
    rng = np.random.default_rng(1)

    return rng.integers(10, 70, size=(SLOT_HEIGHT, SLOT_WIDTH, 3)).astype(np.uint8)


def heart_card():
    card = blank_card()
    red = (40, 40, 200)

    cv2.circle(card, (42, 104), 11, red, -1)
    cv2.circle(card, (60, 104), 11, red, -1)
    cv2.fillPoly(card, [np.array([[31, 108], [71, 108], [51, 128]])], red)

    return card


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestRecognizeSlot(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.templates = load_templates()

    def test_known_cards_are_read(self):
        for name in KNOWN:
            with self.subTest(card=name):
                result = recognize_slot(read_card(name), self.templates)

                self.assertEqual(result.status, CARD)
                self.assertEqual(result.card, name)
                self.assertGreater(result.confidence, 0.85)

    def test_card_back(self):
        result = recognize_slot(read_card("BACK"), self.templates)

        self.assertEqual(result.status, BACK)
        self.assertIsNone(result.card)

    def test_slot_of_any_size_is_accepted(self):
        for width, height in ((102, 143), (51, 72), (202, 286)):
            with self.subTest(size=(width, height)):
                resized = cv2.resize(read_card("QD"), (width, height))

                result = recognize_slot(resized, self.templates)

                self.assertEqual(result.status, CARD)
                self.assertEqual(result.card, "QD")

    def test_blank_cream_card_is_unknown(self):
        result = recognize_slot(blank_card(), self.templates)

        self.assertEqual(result.status, UNKNOWN)
        self.assertIsNone(result.card)

    def test_covered_rank_is_unknown(self):
        covered = read_card("QD").copy()
        covered[20:80, 15:90] = CREAM

        result = recognize_slot(covered, self.templates)

        self.assertEqual(result.status, UNKNOWN)
        self.assertIn("rank", result.detail)

    def test_covered_suit_is_unknown(self):
        covered = read_card("10S").copy()
        covered[78:132, 20:82] = CREAM

        result = recognize_slot(covered, self.templates)

        self.assertEqual(result.status, UNKNOWN)

    def test_unfamiliar_suit_is_unknown_with_a_color_hint(self):
        card = read_card("QD").copy()
        card[78:132, 20:82] = CREAM
        heart = heart_card()
        card[78:132, 20:82] = heart[78:132, 20:82]

        result = recognize_slot(card, self.templates)

        self.assertEqual(result.status, UNKNOWN)
        self.assertEqual(result.color, "red")
        self.assertIn("suit", result.detail)

    def test_one_slot_never_claims_to_be_empty(self):
        result = recognize_slot(scene(), self.templates)

        self.assertEqual(result.status, UNKNOWN)
        self.assertEqual(result.detail, "no card visible")

    def test_hidden_hud_row_is_empty(self):
        row = np.hstack([scene() for _ in range(5)])

        results = recognize_row(row, self.templates)

        self.assertEqual([r.status for r in results], [EMPTY] * 5)

    def test_row_with_one_missing_card_is_not_empty(self):
        row = np.hstack([
            read_card("QD"), read_card("10S"), scene(), read_card("BACK"), read_card("BACK")
        ])

        statuses = [r.status for r in recognize_row(row, self.templates)]

        self.assertEqual(statuses, [CARD, CARD, UNKNOWN, BACK, BACK])

    def test_results_cannot_be_changed(self):
        result = SlotResult(UNKNOWN, None, 0.0, "x")

        with self.assertRaises(Exception):
            result.card = "AS"


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestNeverConfidentlyWrong(unittest.TestCase):
    """Damage known cards and check the recognizer abstains instead of guessing."""

    @classmethod
    def setUpClass(cls):
        cls.templates = load_templates()
        cls.cards = {name: read_card(name) for name in (*KNOWN, "BACK")}

    def test_no_confident_errors_under_mild_damage(self):
        tally = stress_test(self.cards, self.templates, 100, seed=0, severity="mild")

        self.assertEqual(tally["wrong"], 0, tally["wrong_cases"][:5])
        self.assertGreater(tally["correct"], 0.6 * 600)

    def test_no_confident_errors_under_harsh_damage(self):
        tally = stress_test(self.cards, self.templates, 100, seed=1, severity="harsh")

        self.assertEqual(tally["wrong"], 0, tally["wrong_cases"][:5])

    def test_same_seed_gives_the_same_numbers(self):
        first = stress_test(self.cards, self.templates, 20, seed=5)
        second = stress_test(self.cards, self.templates, 20, seed=5)

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
