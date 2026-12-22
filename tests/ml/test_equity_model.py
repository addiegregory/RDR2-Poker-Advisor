import unittest

import numpy as np

from rdr2_advisor.engine.card_parser import parse_cards
from rdr2_advisor.engine.fast_equity import simulate_equity

try:
    from rdr2_advisor.ml.equity_reader import NeuralEquity, encode
    import onnxruntime  # noqa: F401  (only checking that it is installed)
except ImportError:
    NeuralEquity = None

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(NeuralEquity is None, "needs onnxruntime (pip install -e .[onnx])")
class TestNeuralEquity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network = NeuralEquity()

    def test_encodes_cards_as_grids(self):
        hole, board, seats = encode([[0, 51, 13, 14, 15, -1, -1]], [3])
        self.assertEqual(np.argwhere(hole[0]).tolist(), [[0, 0], [3, 12]])
        self.assertEqual(np.argwhere(board[0]).tolist(), [[1, 0], [1, 1], [1, 2]])
        self.assertEqual(seats.tolist(), [[0, 0, 1, 0, 0]])

    def test_close_to_simulation(self):
        for hand, board, opponents in (
            ("AS AH", "", 1), ("7S 2H", "", 3), ("AS KH", "QS JC 4D", 2), ("9H 8H", "7H 6H 2C KD", 1)
        ):
            player, community = parse_cards(hand), parse_cards(board)
            truth = simulate_equity(player, community, opponents, 50_000, seed=0)["equity"]
            self.assertAlmostEqual(self.network.equity(player, community, opponents), truth, delta=0.05)

    def test_swapping_suits_changes_nothing(self):
        first = self.network.equity(parse_cards("AS KS"), parse_cards("QS 7S 2D"), 2)
        second = self.network.equity(parse_cards("AH KH"), parse_cards("QH 7H 2C"), 2)
        self.assertAlmostEqual(first, second, places=5)

    def test_more_opponents_means_less_equity(self):
        hand = parse_cards("KS KD")
        values = [self.network.equity(hand, [], count) for count in range(1, 6)]
        self.assertEqual(values, sorted(values, reverse=True))


@unittest.skipIf(torch is None, "needs PyTorch (pip install -e .[ml])")
class TestDesign(unittest.TestCase):
    def test_untrained_equity_net_already_ignores_suit_names(self):
        from rdr2_advisor.ml.equity_model import EquityNet

        generator = torch.Generator().manual_seed(0)
        hole, board = (torch.randint(0, 2, (6, 4, 13), generator=generator).float() for _ in range(2))
        seats, order = torch.eye(5)[[0, 1, 2, 3, 4, 0]], [2, 0, 3, 1]
        model = EquityNet().eval()

        with torch.no_grad():
            torch.testing.assert_close(model(hole, board, seats), model(hole[:, order], board[:, order], seats))


if __name__ == "__main__":
    unittest.main()
