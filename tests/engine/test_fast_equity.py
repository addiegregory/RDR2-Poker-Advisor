import random
import unittest
from itertools import combinations

import numpy as np

from rdr2_advisor.engine.card import Card
from rdr2_advisor.engine.card_parser import parse_cards
from rdr2_advisor.engine.fast_equity import (
    DECK_SIZE,
    card_number,
    exact_equity,
    hand_masks,
    score_masks,
    score_to_tuple,
    simulate_equity
)
from rdr2_advisor.engine.hand_evaluator import HandEvaluator
from rdr2_advisor.engine.probability import ProbabilitySimulator


FULL_DECK = [Card(rank, suit) for suit in Card.VALID_SUITS for rank in Card.VALID_RANKS]


class TestScores(unittest.TestCase):
    def test_card_numbers_cover_the_deck(self):
        self.assertEqual([card_number(card) for card in FULL_DECK], list(range(DECK_SIZE)))

    def test_matches_the_original_evaluator(self):
        picker = random.Random(7)

        for size in (5, 6, 7):
            for _ in range(700):
                cards = picker.sample(FULL_DECK, size)
                numbers = np.array([[card_number(card) for card in cards]])
                score = score_masks(hand_masks(numbers))[0]
                self.assertEqual(score_to_tuple(score), HandEvaluator.evaluate_hand(cards)["score"])

    def test_counts_every_five_card_hand(self):
        hands = np.fromiter(
            (card for hand in combinations(range(DECK_SIZE), 5) for card in hand), np.int64
        ).reshape(-1, 5)
        kinds = np.bincount(score_masks(hand_masks(hands)) >> 20, minlength=9)

        # The known number of hands of each type, high card to straight flush.
        self.assertEqual(
            kinds.tolist(), [1302540, 1098240, 123552, 54912, 10200, 5108, 3744, 624, 40]
        )


class TestEquity(unittest.TestCase):
    def test_known_preflop_equities(self):
        for hand, expected in (("AS AH", 0.852), ("AS KS", 0.670), ("7S 2H", 0.346)):
            result = simulate_equity(parse_cards(hand), [], 1, 100_000, seed=1)
            self.assertAlmostEqual(result["equity"], expected, delta=0.008)

    def test_agrees_with_exact_enumeration(self):
        player = parse_cards("4S 2C")

        for board in ("QD 10S 7S 6D", "QD 10S 7S 6D 8S"):
            cards = parse_cards(board)
            result = simulate_equity(player, cards, 1, 100_000, seed=2)
            self.assertLess(
                abs(result["equity"] - exact_equity(player, cards)), 5 * result["standard_error"]
            )

    def test_agrees_with_the_original_simulator(self):
        player, board = parse_cards("AS KH"), parse_cards("QS JC 4D")
        random.seed(3)
        slow = ProbabilitySimulator.estimate_equity(player, board, 3, 1500)
        fast = simulate_equity(player, board, 3, 50_000, seed=3)
        self.assertAlmostEqual(slow["equity"], fast["equity"], delta=0.05)

    def test_counts_add_up_and_seed_repeats(self):
        first = simulate_equity(parse_cards("9C 9D"), [], 5, 30_001, seed=4)
        second = simulate_equity(parse_cards("9C 9D"), [], 5, 30_001, seed=4)
        self.assertEqual(first["wins"] + first["ties"] + first["losses"], 30_001)
        self.assertEqual(first, second)

    def test_royal_flush_on_the_board_splits_the_pot(self):
        result = simulate_equity(parse_cards("2C 3D"), parse_cards("AS KS QS JS 10S"), 4, 100, seed=5)
        self.assertAlmostEqual(result["equity"], 0.2)
        self.assertEqual(result["ties"], 100)

    def test_rejects_bad_requests(self):
        pair = parse_cards("AS AH")

        for player, board, opponents in (
            (pair[:1], [], 1), (pair, parse_cards("2C"), 1), (pair, [], 6), (pair, pair + parse_cards("2C"), 1)
        ):
            with self.assertRaises(ValueError):
                simulate_equity(player, board, opponents)

        with self.assertRaises(ValueError):
            exact_equity(pair, [])


if __name__ == "__main__":
    unittest.main()
