"""
Predict equity with the trained network, using only ONNX Runtime and NumPy.

    equity = NeuralEquity().equity(player_cards, community_cards, num_opponents)

An instant estimate, handy while someone drags an opponents slider. The Monte
Carlo engine stays the source of truth.
"""
from pathlib import Path

import numpy as np

from rdr2_advisor.engine.fast_equity import card_number, check_request


MODEL_PATH = Path(__file__).parent / "models" / "equity.onnx"


def encode(cards, opponents):
    """Turn card numbers (N, 7), with -1 for not dealt, into the network's three inputs."""
    cards = np.asarray(cards, np.int64)
    rows = np.arange(len(cards))[:, None]

    def grid(numbers):
        flat = np.zeros((len(cards), 53), np.float32)
        flat[rows, np.where(numbers < 0, 52, numbers)] = 1

        return flat[:, :52].reshape(-1, 4, 13)

    seats = np.zeros((len(cards), 5), np.float32)
    seats[rows[:, 0], np.asarray(opponents, np.int64) - 1] = 1

    return grid(cards[:, :2]), grid(cards[:, 2:]), seats


class NeuralEquity:
    def __init__(self, model_path=MODEL_PATH):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = onnxruntime.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )

    def predict(self, cards, opponents):
        """Equity (0 to 1) for many situations given as card numbers."""
        names = ("hole", "board", "opponents")
        logits = self.session.run(None, dict(zip(names, encode(cards, opponents))))[0]

        return 1 / (1 + np.exp(-logits))

    def equity(self, player_cards, community_cards, num_opponents):
        """Equity for one situation given as Card objects."""
        check_request(player_cards, community_cards, num_opponents)
        numbers = [card_number(card) for card in player_cards + community_cards]
        numbers += [-1] * (7 - len(numbers))

        return float(self.predict([numbers], [num_opponents])[0])
