import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # the command-line advisor needs neither package
    cv2 = None
    np = None

if cv2 is not None:
    from vision.glyphs import SLOT_HEIGHT, SLOT_WIDTH, extract_glyphs
    from vision.matching import (
        load_glyph_templates,
        match_rank,
        match_suit,
        overlap_score,
        shifted,
        suit_color
    )
    from vision.regions import crop_community_slots, load_regions


VISION_DIR = Path(__file__).resolve().parent.parent / "vision"
CARD_DIR = VISION_DIR / "templates" / "community"
SCREENSHOT_DIR = VISION_DIR / "screenshots"

CREAM = (235, 240, 245)
KNOWN_CARDS = {"QD": ("Q", "D"), "10S": ("10", "S"), "7S": ("7", "S"),
               "6D": ("6", "D"), "8S": ("8", "S")}

# What each hand01 screenshot shows (BACK = face-down card).
HAND01 = {
    "preflop": ["BACK"] * 5,
    "flop": ["QD", "10S", "7S", "BACK", "BACK"],
    "turn": ["QD", "10S", "7S", "6D", "BACK"],
    "river": ["QD", "10S", "7S", "6D", "8S"]
}


def read_card(name):
    image = cv2.imread(str(CARD_DIR / f"{name}.png"))

    if image is None:
        raise FileNotFoundError(f"Could not open {name}.png")

    return image


def blank_card():
    return np.full((SLOT_HEIGHT, SLOT_WIDTH, 3), CREAM, dtype=np.uint8)


def heart_card():
    """A crude red heart: a suit shape that is not in the templates."""
    card = blank_card()
    red = (40, 40, 200)

    cv2.circle(card, (42, 104), 11, red, -1)
    cv2.circle(card, (60, 104), 11, red, -1)
    cv2.fillPoly(card, [np.array([[31, 108], [71, 108], [51, 128]])], red)

    return card


def club_card():
    """A crude black club: a suit shape that is not in the templates."""
    card = blank_card()
    black = (30, 30, 30)

    for center in ((51, 94), (40, 110), (62, 110)):
        cv2.circle(card, center, 9, black, -1)

    cv2.rectangle(card, (48, 112), (54, 126), black, -1)

    return card


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestOverlapScore(unittest.TestCase):

    def setUp(self):
        self.mask = extract_glyphs(read_card("6D")).rank

    def test_identical_masks_score_one(self):
        self.assertEqual(overlap_score(self.mask, self.mask), 1.0)

    def test_small_shifts_are_forgiven(self):
        for dy, dx in ((2, 0), (0, -2), (1, 2), (-2, -2)):
            with self.subTest(shift=(dy, dx)):
                self.assertEqual(
                    overlap_score(self.mask, shifted(self.mask, dy, dx)),
                    1.0
                )

    def test_larger_shifts_are_not(self):
        self.assertLess(overlap_score(self.mask, shifted(self.mask, 0, 4)), 1.0)

    def test_empty_masks_score_zero(self):
        empty = np.zeros_like(self.mask)

        self.assertEqual(overlap_score(empty, empty), 0.0)
        self.assertEqual(overlap_score(empty, self.mask), 0.0)

    def test_shift_fills_with_false(self):
        mask = np.ones((4, 4), dtype=bool)

        self.assertEqual(int(shifted(mask, 1, 0).sum()), 12)
        self.assertEqual(int(shifted(mask, 1, 1).sum()), 9)


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestKnownCards(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.templates = load_glyph_templates()

    def test_templates_exist_for_the_known_cards(self):
        self.assertTrue({"Q", "10", "7", "6", "8"} <= set(self.templates["rank"]))
        self.assertTrue({"D", "S"} <= set(self.templates["suit"]))

    def test_each_known_card_reads_as_itself(self):
        for name, (rank, suit) in KNOWN_CARDS.items():
            with self.subTest(card=name):
                glyphs = extract_glyphs(read_card(name))
                rank_match = match_rank(glyphs, self.templates["rank"])
                suit_reading = match_suit(glyphs, self.templates["suit"])

                self.assertEqual(rank_match.label, rank)
                self.assertTrue(rank_match.accepted)
                self.assertEqual(suit_reading.match.label, suit)
                self.assertTrue(suit_reading.match.accepted)

    def test_six_and_eight_are_told_apart(self):
        for name, wrong in (("6D", "8"), ("8S", "6")):
            with self.subTest(card=name):
                match = match_rank(extract_glyphs(read_card(name)), self.templates["rank"])

                self.assertEqual(match.runner_up_label, wrong)
                self.assertGreaterEqual(match.margin, 0.2)

    def test_suit_color(self):
        self.assertEqual(suit_color(extract_glyphs(read_card("QD"))), "red")
        self.assertEqual(suit_color(extract_glyphs(read_card("10S"))), "black")

    def test_card_back_is_not_read_as_a_rank(self):
        match = match_rank(extract_glyphs(read_card("BACK")), self.templates["rank"])

        self.assertFalse(match.accepted)


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestUnfamiliarSlots(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.templates = load_glyph_templates()

    def test_blank_card_is_not_read(self):
        glyphs = extract_glyphs(blank_card())

        self.assertIsNone(match_suit(glyphs, self.templates["suit"]).color)
        self.assertFalse(match_rank(glyphs, self.templates["rank"]).accepted)

    def test_unknown_red_shape_is_not_guessed(self):
        reading = match_suit(extract_glyphs(heart_card()), self.templates["suit"])

        self.assertEqual(reading.color, "red")
        self.assertFalse(reading.match.accepted)

    def test_unknown_black_shape_is_not_guessed(self):
        reading = match_suit(extract_glyphs(club_card()), self.templates["suit"])

        self.assertEqual(reading.color, "black")
        self.assertFalse(reading.match.accepted)

    def test_family_with_no_templates_is_not_accepted(self):
        reading = match_suit(extract_glyphs(heart_card()), {"S": np.ones((48, 50), bool)})

        self.assertEqual(reading.color, "red")
        self.assertIsNone(reading.match.label)
        self.assertFalse(reading.match.accepted)


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestHand01Screenshots(unittest.TestCase):
    """These screenshots are where the templates came from, so this checks the
    plumbing (cropping, splitting, normalizing), not accuracy on new hands."""

    def test_every_slot_reads_correctly_or_is_not_accepted(self):
        templates = load_glyph_templates()
        regions = load_regions()

        for stage, expected in HAND01.items():
            image = cv2.imread(str(SCREENSHOT_DIR / f"hand01_{stage}_full.png"))
            self.assertIsNotNone(image)

            for number, (slot, card) in enumerate(
                zip(crop_community_slots(image, regions), expected), start=1
            ):
                with self.subTest(stage=stage, slot=number):
                    glyphs = extract_glyphs(slot)
                    rank = match_rank(glyphs, templates["rank"])
                    suit = match_suit(glyphs, templates["suit"])

                    if card == "BACK":
                        self.assertFalse(rank.accepted)
                    else:
                        self.assertEqual(rank.label, card[:-1])
                        self.assertTrue(rank.accepted)
                        self.assertEqual(suit.match.label, card[-1])
                        self.assertTrue(suit.match.accepted)


if __name__ == "__main__":
    unittest.main()