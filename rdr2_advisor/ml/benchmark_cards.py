"""
Compare the CNN card reader with the template matcher.

    python -m rdr2_advisor.ml.benchmark_cards

Three tests, all on cards the network never trained on:

    test typefaces   synthetic cards in 16 typefaces kept out of training,
                     calibration and model selection
    real cards       every face-up card in the labeled screenshots, plus the
                     straightened hole-card corners. No real card is ever used
                     for training, so this is the synthetic-to-real test.
    stress test      the real cards with the same damage given to both readers

The template matcher has a head start on the real cards, since its templates
were cut from them. The numbers go to reports/card_benchmark.json.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

from rdr2_advisor.ml import calibration
from rdr2_advisor.ml.fonts import font_paths
from rdr2_advisor.ml.hole_cards import load_hole_cards
from rdr2_advisor.ml.reader import CnnReader
from rdr2_advisor.ml.synthetic import (
    GlyphLibrary,
    build_library,
    draw_text,
    load_font_weights,
    sample_cards
)
from rdr2_advisor.ml.train_cards import draw_cards
from rdr2_advisor.paths import CARD_TEMPLATE_DIR, REPO_DIR, SCREENSHOT_DIR
from rdr2_advisor.vision.evaluate import classify, expected_slots, find_slots, read_labels
from rdr2_advisor.vision.glyphs import RANKS, SUITS, normalize_slot, split_card_code
from rdr2_advisor.vision.recognizer import load_templates, recognize_slot, recognize_slots
from rdr2_advisor.vision.regions import load_regions
from rdr2_advisor.vision.stress import SEVERITIES, perturb


REPORT_PATH = REPO_DIR / "reports" / "card_benchmark.json"


def tally(outcomes):
    outcomes = list(outcomes)

    return {name: outcomes.count(name) for name in ("correct", "unknown", "wrong")}


def test_typefaces(reader, count):
    """Score calibration, abstention and shortlists on the held-out typefaces."""
    with ProcessPoolExecutor(2) as pool:
        images, ranks, suits = draw_cards(pool, "test", count, seed=30_000)

    logits = [reader.logits(images[i:i + 256]) for i in range(0, count, 256)]
    rank_logits, suit_logits = (np.concatenate(part) for part in zip(*logits))
    labels = calibration.card_indexes(ranks, suits)
    settings = reader.settings
    raw = calibration.card_probabilities(rank_logits, suit_logits)
    fitted = calibration.card_probabilities(
        rank_logits, suit_logits, settings["rank_temperature"], settings["suit_temperature"]
    )
    correct = fitted.argmax(axis=1) == labels
    confidence = fitted.max(axis=1)
    answered = confidence >= settings["threshold"]
    held, size = calibration.coverage_and_size(
        fitted[~answered], labels[~answered], settings["conformal_cutoff"]
    )
    coverage, risk = calibration.risk_coverage(confidence, correct)
    mistakes = {}

    for truth, guess in zip(labels[~correct], fitted.argmax(axis=1)[~correct]):
        pair = f"{RANKS[truth // len(SUITS)]} read as {RANKS[guess // len(SUITS)]}"

        if truth // len(SUITS) != guess // len(SUITS):
            mistakes[pair] = mistakes.get(pair, 0) + 1

    picks = np.unique(np.linspace(count // 50, count, 60).astype(int)) - 1

    return {
        "cards": count,
        "accuracy": float(correct.mean()),
        "rank_accuracy": float((rank_logits.argmax(1) == ranks).mean()),
        "suit_accuracy": float((suit_logits.argmax(1) == suits).mean()),
        "calibration_error_before": calibration.expected_calibration_error(raw.max(1), raw.argmax(1) == labels),
        "calibration_error_after": calibration.expected_calibration_error(confidence, correct),
        "answered": float(answered.mean()),
        "error_rate_when_answering": float((~correct[answered]).mean()),
        "wrong_answers": int((~correct[answered]).sum()),
        "top_guess_right_when_unsure": float(correct[~answered].mean()),
        "shortlist_holds_card": held,
        "shortlist_size": size,
        "common_mistakes": dict(sorted(mistakes.items(), key=lambda item: -item[1])[:8]),
        "reliability_before": calibration.reliability(raw.max(1), raw.argmax(1) == labels, 10),
        "reliability_after": calibration.reliability(confidence, correct, 10),
        "risk_coverage": [[float(coverage[i]), float(risk[i])] for i in picks]
    }


def test_each_typeface(reader, count=1000):
    """Top-guess accuracy for each held-out typeface, hardest first."""
    suits = build_library("test").suits
    scores = {}

    for path in font_paths("test"):
        ranks = {rank: [] for rank in RANKS}

        for font in load_font_weights(path):
            for rank in RANKS:
                ranks[rank].append(draw_text(font, rank))

        cards = sample_cards(GlyphLibrary(ranks, suits), count, np.random.default_rng(5))
        guesses = reader.probabilities(cards[0]).argmax(axis=1)
        scores[path.stem] = float((guesses == calibration.card_indexes(*cards[1:])).mean())

    return dict(sorted(scores.items(), key=lambda item: item[1]))


def test_screenshots(reader, templates):
    """Read every labeled board with both readers."""
    regions = load_regions()
    outcomes = {"cnn": [], "template": []}
    cards = []

    for label in read_labels():
        slots = find_slots(label["filename"], regions)

        if slots is None:
            continue

        expected = expected_slots(label["community"])
        network, matcher = reader.read_slots(slots), recognize_slots(slots, templates)

        for truth, ours, theirs in zip(expected, network, matcher):
            outcomes["cnn"].append(classify(truth, ours))
            outcomes["template"].append(classify(truth, theirs))

            if truth != "BACK":
                cards.append({
                    "file": label["filename"], "truth": truth, "cnn": ours.card,
                    "confidence": round(ours.confidence, 4), "detail": ours.detail
                })

    return {**{name: tally(values) for name, values in outcomes.items()}, "cards": cards}


def test_hole_cards(reader):
    corners = load_hole_cards(SCREENSHOT_DIR)
    cards = []

    for filename, truth, slot in corners:
        row = reader.probabilities(slot[None])[0]
        result = reader.decide(slot, row)
        best = int(row.argmax())
        cards.append({
            "file": filename, "truth": truth, "top_guess": calibration.CARD_CODES[best],
            "probability": round(float(row[best]), 4), "outcome": classify(truth, result)
        })

    return {"views": len(cards), **tally(card["outcome"] for card in cards), "cards": cards}


def test_stress(reader, templates, count, seed):
    """Give both readers the same damaged copies of the real cards."""
    slots = {
        path.stem: normalize_slot(cv2.imread(str(path)))
        for path in sorted(CARD_TEMPLATE_DIR.glob("*.png")) if split_card_code(path.stem)
    }
    report = {}

    for severity in SEVERITIES:
        rng = np.random.default_rng(seed)
        outcomes = {"cnn": [], "template": []}
        mistakes = {}

        for truth, slot in slots.items():
            for _ in range(count):
                image = perturb(slot, rng, severity)
                result = reader.read_slot(image)
                outcomes["cnn"].append(classify(truth, result))
                outcomes["template"].append(classify(truth, recognize_slot(image, templates)))

                if outcomes["cnn"][-1] == "wrong":
                    pair = f"{truth} read as {result.card}"
                    mistakes[pair] = mistakes.get(pair, 0) + 1

        report[severity] = {
            "trials": count * len(slots),
            **{name: tally(values) for name, values in outcomes.items()},
            "cnn_mistakes": mistakes
        }

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark the CNN card reader.")
    parser.add_argument("--cards", type=int, default=20_000, help="synthetic test cards")
    parser.add_argument("--stress", type=int, default=400, help="damaged copies of each real card")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    templates = load_templates()
    reader = CnnReader(templates.back)
    report = {
        "test_typefaces": test_typefaces(reader, args.cards),
        "each_typeface": test_each_typeface(reader),
        "screenshots": test_screenshots(reader, templates),
        "hole_cards": test_hole_cards(reader),
        "stress": test_stress(reader, templates, args.stress, args.seed)
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    hidden = ("reliability_before", "reliability_after", "risk_coverage")
    shown = {key: value for key, value in report["test_typefaces"].items() if key not in hidden}
    print(json.dumps({**report, "test_typefaces": shown}, indent=2))
    print(f"\nSaved {REPORT_PATH}")


if __name__ == "__main__":
    main()
