import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # the command-line advisor needs neither package
    cv2 = None
    np = None

from rdr2_advisor.engine.card import Card
from rdr2_advisor.engine.card_parser import SUIT_CODES

if cv2 is not None:
    from rdr2_advisor.vision.glyphs import (
        RANK_BAND,
        RANKS,
        SLOT_HEIGHT,
        SLOT_WIDTH,
        SUIT_BAND,
        SUITS,
        extract_glyphs,
        normalize_slot,
        split_card_code
    )


from rdr2_advisor.paths import CARD_TEMPLATE_DIR as CARD_DIR


def read_card(name):
    image = cv2.imread(str(CARD_DIR / f"{name}.png"))

    if image is None:
        raise FileNotFoundError(f"Could not open {name}.png")

    return image


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestGlyphs(unittest.TestCase):

    def test_ranks_and_suits_match_the_engine(self):
        self.assertEqual(RANKS, Card.VALID_RANKS)
        self.assertEqual(SUITS, tuple(SUIT_CODES))

    def test_split_card_code(self):
        self.assertEqual(split_card_code("10S"), ("10", "S"))
        self.assertEqual(split_card_code("qd"), ("Q", "D"))
        self.assertEqual(split_card_code(" ah "), ("A", "H"))

        for bad in ("BACK", "1S", "10", "QX", "", "S"):
            with self.subTest(code=bad):
                self.assertIsNone(split_card_code(bad))

    def test_slots_are_resized_to_one_size(self):
        for width, height in ((101, 143), (102, 143), (51, 72), (202, 286)):
            with self.subTest(size=(width, height)):
                slot = np.zeros((height, width, 3), dtype=np.uint8)

                self.assertEqual(
                    normalize_slot(slot).shape,
                    (SLOT_HEIGHT, SLOT_WIDTH, 3)
                )

    def test_alpha_channel_is_dropped(self):
        slot = np.zeros((SLOT_HEIGHT, SLOT_WIDTH, 4), dtype=np.uint8)

        self.assertEqual(normalize_slot(slot).shape[2], 3)

    def test_mask_sizes_follow_the_bands(self):
        glyphs = extract_glyphs(read_card("QD"))

        rank_top, rank_bottom, rank_left, rank_right = RANK_BAND
        suit_top, suit_bottom, suit_left, suit_right = SUIT_BAND

        self.assertEqual(
            glyphs.rank.shape,
            (rank_bottom - rank_top, rank_right - rank_left)
        )
        self.assertEqual(
            glyphs.suit.shape,
            (suit_bottom - suit_top, suit_right - suit_left)
        )

    def test_known_cards_have_a_rank_and_a_suit(self):
        for name in ("QD", "10S", "7S", "6D", "8S"):
            with self.subTest(card=name):
                glyphs = extract_glyphs(read_card(name))

                self.assertGreater(glyphs.rank.sum(), 150)
                self.assertGreater(glyphs.suit.sum(), 300)

    def test_red_and_black_cards(self):
        for name in ("QD", "6D"):
            with self.subTest(card=name):
                self.assertGreater(extract_glyphs(read_card(name)).red_ratio, 0.8)

        for name in ("10S", "7S", "8S"):
            with self.subTest(card=name):
                self.assertLess(extract_glyphs(read_card(name)).red_ratio, 0.05)

    def test_blank_card_has_no_ink(self):
        blank = np.full((SLOT_HEIGHT, SLOT_WIDTH, 3), (235, 240, 245), dtype=np.uint8)

        self.assertEqual(extract_glyphs(blank).ink_pixels, 0)

    def test_card_back_has_far_more_ink_than_a_card(self):
        back = extract_glyphs(read_card("BACK")).ink_pixels
        most_on_a_card = max(
            extract_glyphs(read_card(name)).ink_pixels
            for name in ("QD", "10S", "7S", "6D", "8S")
        )

        self.assertGreater(back, 1.5 * most_on_a_card)


if __name__ == "__main__":
    unittest.main()
