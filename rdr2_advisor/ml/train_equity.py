"""
Teach the equity network from the fast simulator, then test it.

    python -m rdr2_advisor.ml.train_equity

Every training label is a rough equity from a few dozen simulated deals. Each one
is noisy, but the noise is unbiased, so the network averages it out over millions
of situations. Test situations get 20,000 deals each. Writes models/equity.onnx
and reports/equity.json.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.nn import functional

from rdr2_advisor.engine.advisor import PokerAdvisor
from rdr2_advisor.engine.fast_equity import DECK_SIZE, play_out
from rdr2_advisor.ml.equity_model import (
    MAX_OPPONENTS,
    RANK_COUNT,
    STREETS,
    SUIT_COUNT,
    EquityNet
)
from rdr2_advisor.ml.equity_reader import MODEL_PATH, NeuralEquity, encode
from rdr2_advisor.ml.model import count_parameters
from rdr2_advisor.ml.onnx_files import strip_debug_info
from rdr2_advisor.ml.tracking import Run
from rdr2_advisor.paths import REPO_DIR


REPORT_PATH = REPO_DIR / "reports" / "equity.json"
CHUNK_SITUATIONS = 20_000


def draw_situations(job):
    """Deal random situations and estimate the equity of each one."""
    seed, count, deals, board_count, opponents = job
    rng = np.random.default_rng(seed)
    decks = rng.permuted(np.tile(np.arange(DECK_SIZE), (count, 1)), axis=1)
    share = np.zeros(count)
    square = np.zeros(count)
    repeats = max(1, min(deals, 20_000 // count))

    for start in range(0, deals, repeats):
        batch = min(repeats, deals - start)
        result = play_out(np.repeat(decks, batch, axis=0), board_count, opponents, rng)
        result = result.reshape(count, batch)
        share += result.sum(axis=1)
        square += (result ** 2).sum(axis=1)

    cards = np.full((count, 7), -1, np.int8)
    cards[:, :2 + board_count] = decks[:, :2 + board_count]
    mean = share / deals
    spread = np.sqrt(np.maximum(square / deals - mean ** 2, 0))

    return cards, np.full(count, opponents, np.int8), mean.astype(np.float32), spread.astype(np.float32)


def draw_dataset(pool, count, deals, seed, chunk=CHUNK_SITUATIONS):
    """An even mix of streets and opponent counts. Returns cards, opponents, equity, spread."""
    jobs = []

    for number in range(max(1, count // chunk)):
        kinds = [(street, seats) for street in STREETS for seats in range(1, MAX_OPPONENTS + 1)]

        for kind, (street, seats) in enumerate(kinds):
            jobs.append(((seed, number, kind), chunk // len(kinds), deals, street, seats))

    parts = list(pool.map(draw_situations, jobs, chunksize=4))

    return tuple(np.concatenate(column) for column in zip(*parts))


def predict(model, cards, opponents, batch=8192):
    model.eval()

    with torch.no_grad():
        return np.concatenate([
            torch.sigmoid(model(*map(torch.from_numpy, encode(cards[i:i + batch], opponents[i:i + batch])))).numpy()
            for i in range(0, len(cards), batch)
        ])


def train(model, data, val, epochs, batch, learning_rate, seed, run):
    cards, opponents, equity, _ = data
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, learning_rate, total_steps=epochs * (len(cards) // batch), pct_start=0.15
    )

    for epoch in range(1, epochs + 1):
        started = time.perf_counter()
        model.train()
        order = rng.permutation(len(cards))

        for start in range(0, len(order) - batch + 1, batch):
            chosen = order[start:start + batch]
            inputs = map(torch.from_numpy, encode(cards[chosen], opponents[chosen]))
            loss = functional.binary_cross_entropy_with_logits(model(*inputs), torch.from_numpy(equity[chosen]))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()

        error = float(np.abs(predict(model, val[0], val[1]) - val[2]).mean())
        run.log(epoch, val_mean_error=error)
        print(f"epoch {epoch:2d}  val mean error {error:.4f}  {time.perf_counter() - started:.0f}s", flush=True)


def actions(equity, pots, calls):
    return [
        PokerAdvisor.recommend(float(np.clip(value, 0, 1)), pot, call, 1_000.0)["action"]
        for value, pot, call in zip(equity, pots, calls)
    ]


def evaluate(network, test, seed):
    """Compare the network with truth, and with Monte Carlo runs of different lengths."""
    cards, opponents, truth, spread = test
    guess = network.predict(cards, opponents)
    error = np.abs(guess - truth)
    dealt = (cards[:, 2:] >= 0).sum(axis=1)
    rng = np.random.default_rng(seed)
    pots = np.ones(len(truth))
    calls = rng.uniform(0.05, 1.0, len(truth))      # a call of 5% to 100% of the pot
    right = actions(truth, pots, calls)

    def agreement(values):
        return float(np.mean([a == b for a, b in zip(actions(values, pots, calls), right)]))

    monte_carlo = {}

    for deals in (100, 500, 1000, 5000):
        noisy = truth + rng.normal(0, 1, len(truth)) * spread / np.sqrt(deals)
        monte_carlo[str(deals)] = {
            "mean_error": float(np.abs(noisy - truth).mean()), "same_action": agreement(noisy)
        }

    # Average of |noise| for a normal spread is sqrt(2 / pi) times its standard deviation.
    deals_to_match = (np.sqrt(2 / np.pi) * spread.mean() / error.mean()) ** 2

    return {
        "situations": len(truth),
        "mean_error": float(error.mean()),
        "p95_error": float(np.percentile(error, 95)),
        "worst_error": float(error.max()),
        "bias": float((guess - truth).mean()),
        "same_action": agreement(guess),
        "monte_carlo": monte_carlo,
        "monte_carlo_deals_to_match": int(deals_to_match),
        "by_street": {str(k): float(error[dealt == k].mean()) for k in STREETS},
        "by_opponents": {str(k): float(error[opponents == k].mean()) for k in range(1, MAX_OPPONENTS + 1)}
    }


def export(model, path=MODEL_PATH):
    example = (
        torch.zeros(2, SUIT_COUNT, RANK_COUNT), torch.zeros(2, SUIT_COUNT, RANK_COUNT),
        torch.zeros(2, MAX_OPPONENTS)
    )
    batch = torch.export.Dim("batch")
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    torch.onnx.export(
        model, example, str(path), input_names=["hole", "board", "opponents"],
        output_names=["logit"], dynamic_shapes=({0: batch}, {0: batch}, {0: batch}),
        dynamo=True, external_data=False, verbose=False
    )
    strip_debug_info(path)


def time_call(call, repeats):
    times = []

    for _ in range(repeats):
        started = time.perf_counter()
        call()
        times.append((time.perf_counter() - started) * 1000)

    return round(float(np.median(times)), 3)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the neural equity model.")
    parser.add_argument("--situations", type=int, default=3_000_000)
    parser.add_argument("--deals", type=int, default=40, help="simulated deals per training label")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test", type=int, default=4000)
    args = parser.parse_args(argv)
    torch.manual_seed(args.seed)
    model = EquityNet()
    params = {**vars(args), "parameters": count_parameters(model)}

    with Run("equity", params) as run:
        started = time.perf_counter()

        with ProcessPoolExecutor(2) as pool:
            data = draw_dataset(pool, args.situations, args.deals, seed=1)
            val = draw_dataset(pool, 4000, 5_000, seed=2, chunk=400)
            test = draw_dataset(pool, args.test, 20_000, seed=3, chunk=400)

        print(f"{len(data[0]):,} situations simulated in {time.perf_counter() - started:.0f}s", flush=True)
        train(model, data, val, args.epochs, args.batch, args.lr, args.seed, run)
        export(model)
        network = NeuralEquity()
        report = {"trained_with": params, **evaluate(network, test, args.seed)}
        report["latency_ms"] = time_call(lambda: network.predict(test[0][:1], test[1][:1]), 500)
        report["size_kb"] = round(MODEL_PATH.stat().st_size / 1024)
        run.summarize(test_mean_error=report["mean_error"], test_same_action=report["same_action"])

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
