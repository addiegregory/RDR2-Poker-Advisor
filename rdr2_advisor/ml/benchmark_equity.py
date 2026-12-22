"""
Time the three ways to get an equity on the same hand.

    python -m rdr2_advisor.ml.benchmark_equity

Writes reports/equity_speed.json. Accuracy is measured by train_equity.py.
"""
import json
import random
import time

import numpy as np

from rdr2_advisor.engine.card_parser import parse_cards
from rdr2_advisor.engine.fast_equity import exact_equity, simulate_equity
from rdr2_advisor.engine.probability import ProbabilitySimulator
from rdr2_advisor.ml.equity_reader import NeuralEquity
from rdr2_advisor.paths import REPO_DIR


REPORT_PATH = REPO_DIR / "reports" / "equity_speed.json"
PLAYER, BOARD, OPPONENTS, DEALS = "AS KH", "QS JC 4D", 1, 5000


def median_ms(call, repeats):
    times = []

    for _ in range(repeats):
        started = time.perf_counter()
        call()
        times.append((time.perf_counter() - started) * 1000)

    return round(float(np.median(times)), 3)


def main():
    player, board = parse_cards(PLAYER), parse_cards(BOARD)
    network = NeuralEquity()
    random.seed(0)
    report = {
        "hand": PLAYER, "board": BOARD, "opponents": OPPONENTS, "deals": DEALS,
        "exact_equity": exact_equity(player, board),
        "original_simulator": {
            "equity": ProbabilitySimulator.estimate_equity(player, board, OPPONENTS, DEALS)["equity"],
            "median_ms": median_ms(
                lambda: ProbabilitySimulator.estimate_equity(player, board, OPPONENTS, DEALS), 5
            )
        },
        "fast_simulator": {
            "equity": simulate_equity(player, board, OPPONENTS, DEALS, seed=0)["equity"],
            "median_ms": median_ms(lambda: simulate_equity(player, board, OPPONENTS, DEALS), 100)
        },
        "network": {
            "equity": network.equity(player, board, OPPONENTS),
            "median_ms": median_ms(lambda: network.equity(player, board, OPPONENTS), 500)
        }
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
