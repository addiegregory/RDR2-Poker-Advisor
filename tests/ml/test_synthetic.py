import unittest

import numpy as np

from rdr2_advisor.ml.fonts import SPLITS, load_manifest
from rdr2_advisor.vision.glyphs import SUITS
from rdr2_advisor.vision.matching import suit_color
from rdr2_advisor.vision.glyphs import extract_glyphs

try:
    from rdr2_advisor.ml.synthetic import GlyphLibrary, draw_card, draw_suit, sample_cards
except ImportError:
    draw_card = None

try:
    import torch
except ImportError:
    torch = None


class TestFontSplits(unittest.TestCase):
    def test_no_typeface_is_in_two_splits(self):
        manifest = load_manifest()
        families = [{font.split("/")[1] for font in manifest[split]} for split in SPLITS]
        self.assertEqual(len(set.union(*families)), sum(map(len, families)))


@unittest.skipIf(draw_card is None, "needs Pillow (pip install -e .[ml])")
class TestSyntheticCards(unittest.TestCase):
    def library(self):
        rng = np.random.default_rng(0)
        shapes = {suit: [draw_suit(suit, rng) for _ in range(3)] for suit in SUITS}
        ranks = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")

        return GlyphLibrary({rank: shapes["S"] for rank in ranks}, shapes)

    def test_same_seed_draws_the_same_cards(self):
        library = self.library()
        first, second = (sample_cards(library, 8, np.random.default_rng(3)) for _ in range(2))

        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_ink_color_follows_the_suit(self):
        library = self.library()
        rng = np.random.default_rng(1)

        for suit in SUITS:
            card = draw_card(library.ranks["7"][0], library.suits[suit][0], suit in "HD", rng)
            self.assertEqual(suit_color(extract_glyphs(card)), "red" if suit in "HD" else "black")


@unittest.skipIf(torch is None, "needs PyTorch (pip install -e .[ml])")
class TestCardNet(unittest.TestCase):
    def test_card_net_has_a_rank_head_and_a_suit_head(self):
        from rdr2_advisor.ml.model import CardNet, predict_logits

        ranks, suits = predict_logits(CardNet(), np.zeros((3, 143, 101, 3), np.uint8))
        self.assertEqual((ranks.shape, suits.shape), ((3, 13), (3, 4)))


if __name__ == "__main__":
    unittest.main()
