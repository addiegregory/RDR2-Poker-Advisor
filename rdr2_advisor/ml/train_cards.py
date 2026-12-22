"""
Train the CNN card reader on synthetic cards.

    python -m rdr2_advisor.ml.fonts          # once, to download the typefaces
    python -m rdr2_advisor.ml.train_cards

Fresh cards are drawn for every epoch, so the network never sees the same
picture twice. The epoch with the lowest loss on the val typefaces is kept.
Real cards are left out by default, so benchmark_cards.py can test on them.
--use-corrections adds the ones people fixed in the app (see corrections.py).
"""
import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from rdr2_advisor.ml.corrections import damaged_copies, load_corrections
from rdr2_advisor.ml.model import CardNet, count_parameters, crop_input, predict_logits
from rdr2_advisor.ml.synthetic import TRAIN_DAMAGE, build_library, sample_cards
from rdr2_advisor.ml.tracking import Run
from rdr2_advisor.paths import REPO_DIR


CHECKPOINT = REPO_DIR / "runs" / "card_reader.pt"
CHUNK = 1000
CORRECTION_SHARE = 0.1      # copies of corrected cards per epoch, relative to synthetic ones


@lru_cache(maxsize=4)
def cached_library(split):
    return build_library(split)


def draw_chunk(job):
    split, seed, count = job
    images, ranks, suits = sample_cards(cached_library(split), count, np.random.default_rng(seed))

    return images, ranks, suits


def draw_cards(pool, split, count, seed):
    """Draw `count` cards across the worker processes. Same seed, same cards."""
    jobs = [
        (split, (seed, number), min(CHUNK, count - start))
        for number, start in enumerate(range(0, count, CHUNK))
    ]
    parts = list(pool.map(draw_chunk, jobs))

    return tuple(np.concatenate(column) for column in zip(*parts))


def card_loss(rank_logits, suit_logits, ranks, suits):
    return functional.cross_entropy(rank_logits, ranks) + functional.cross_entropy(suit_logits, suits)


def score(model, images, ranks, suits):
    """Return the loss and the share of cards with both rank and suit right."""
    rank_logits, suit_logits = predict_logits(model, images)
    loss = card_loss(*map(torch.from_numpy, (rank_logits, suit_logits, ranks, suits)))
    right = (rank_logits.argmax(1) == ranks) & (suit_logits.argmax(1) == suits)

    return float(loss), float(right.mean())


def train_epoch(model, optimizer, schedule, cards, batch, rng):
    images, ranks, suits = cards
    order = rng.permutation(len(images))
    ranks, suits = torch.from_numpy(ranks), torch.from_numpy(suits)
    model.train()
    total = 0.0

    for start in range(0, len(order) - batch + 1, batch):
        chosen = order[start:start + batch]
        pixels = torch.from_numpy(np.ascontiguousarray(crop_input(images[chosen])))
        pixels = pixels.permute(0, 3, 1, 2).float() / 127.5 - 1
        loss = card_loss(*model(pixels), ranks[chosen], suits[chosen])

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        total += float(loss.detach()) * len(chosen)

    return total / len(order)


def train(epochs, cards_per_epoch, batch, learning_rate, seed, workers=2, checkpoint=CHECKPOINT,
          corrections=None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = CardNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    steps = epochs * (cards_per_epoch // batch)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, learning_rate, total_steps=steps)
    params = {
        "epochs": epochs, "cards_per_epoch": cards_per_epoch, "batch": batch,
        "learning_rate": learning_rate, "seed": seed, "parameters": count_parameters(model),
        "corrections": len(corrections[0]) if corrections else 0
    }
    best = float("inf")
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    with Run("card_reader", params) as run, ProcessPoolExecutor(workers) as pool:
        val = draw_cards(pool, "val", 6000, seed=10_000)

        for epoch in range(1, epochs + 1):
            started = time.perf_counter()
            cards = draw_cards(pool, "train", cards_per_epoch, seed=100_000 * (seed + 1) + epoch)

            if corrections and corrections[0]:
                extra = damaged_copies(
                    corrections, int(cards_per_epoch * CORRECTION_SHARE), rng, TRAIN_DAMAGE
                )
                cards = tuple(np.concatenate(pair) for pair in zip(cards, extra))
                order = rng.permutation(len(cards[0]))[:cards_per_epoch]
                cards = tuple(column[order] for column in cards)

            train_loss = train_epoch(model, optimizer, schedule, cards, batch, rng)
            val_loss, val_accuracy = score(model, *val)
            run.log(epoch, train_loss=train_loss, val_loss=val_loss, val_accuracy=val_accuracy)
            kept = val_loss < best

            if kept:
                best = val_loss
                torch.save({"model": model.state_dict(), "params": params, "epoch": epoch}, checkpoint)
                run.summarize(best_epoch=epoch, val_loss=val_loss, val_accuracy=val_accuracy)

            print(
                f"epoch {epoch:2d}  train loss {train_loss:.3f}  val loss {val_loss:.3f}  "
                f"val cards right {val_accuracy:.1%}  {time.perf_counter() - started:.0f}s"
                f"{'  saved' if kept else ''}",
                flush=True
            )

    return checkpoint


def load_checkpoint(path=CHECKPOINT):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    model = CardNet()
    model.load_state_dict(saved["model"])
    model.eval()

    return model, saved


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train the CNN card reader.")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--cards", type=int, default=30_000, help="new cards drawn per epoch")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--use-corrections", action="store_true", help="also learn from data/corrections")
    args = parser.parse_args(argv)
    corrections = load_corrections() if args.use_corrections else None
    path = train(
        args.epochs, args.cards, args.batch, args.lr, args.seed,
        checkpoint=args.checkpoint, corrections=corrections
    )
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
