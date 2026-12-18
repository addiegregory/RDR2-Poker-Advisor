"""
Measure how well the recognizer reads the community cards.

    python -m rdr2_advisor.vision.evaluate                 # score every labeled screenshot
    python -m rdr2_advisor.vision.evaluate --stress 400    # also run the synthetic stress test
    python -m rdr2_advisor.vision.evaluate --json out.json # save the numbers

Labels live in data/labels.csv: filename, player_cards, community_cards, split.
The split column keeps the evaluation honest:

    dev   hands the templates were built from (or settings were tuned on).
          Good for checking the plumbing, not for judging accuracy.
    test  hands the recognizer has never been tuned on. These are the numbers
          to quote. If you add a template from a test hand, move that hand to
          dev and capture fresh test hands.

Each hand is found as a full screenshot in data/screenshots, or, when only a
small crop is kept in git, as data/eval/<name>_community.png.

Every slot ends as one of:
    correct   read as the labeled card (or as a face-down card when undealt)
    unknown   the recognizer abstained and would ask the user
    wrong     a confident answer that does not match the label
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

# Let this file run as a script and still import the rdr2_advisor package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rdr2_advisor.vision.glyphs import split_card_code
from rdr2_advisor.vision.recognizer import BACK, CARD, UNKNOWN, load_templates, recognize_slots
from rdr2_advisor.vision.regions import COMMUNITY_SLOTS, crop_community_slots, load_regions, split_slots
from rdr2_advisor.vision.stress import SEVERITIES, stress_test


from rdr2_advisor.paths import CARD_TEMPLATE_DIR as CARD_DIR
from rdr2_advisor.paths import EVAL_DIR, LABELS_PATH, SCREENSHOT_DIR

SPLITS = ("dev", "test")
OUTCOMES = ("correct", "unknown", "wrong")


class LabelError(ValueError):
    """labels.csv has a row that cannot be right."""


def parse_cards(text, where):
    codes = []

    for part in text.split():
        card = split_card_code(part)

        if card is None:
            raise LabelError(f"{where}: '{part}' is not a card code like QD or 10S")

        codes.append(f"{card[0]}{card[1]}")

    return codes


def read_labels(path=LABELS_PATH):
    """Return a list of dicts: filename, player, community, split."""
    labels = []

    with open(path, newline="", encoding="utf-8") as handle:
        for number, row in enumerate(csv.DictReader(handle), start=2):
            where = f"{Path(path).name} line {number}"
            filename = (row.get("filename") or "").strip()

            if not filename:
                raise LabelError(f"{where}: filename is empty")

            player = parse_cards(row.get("player_cards") or "", where)
            community = parse_cards(row.get("community_cards") or "", where)
            split = (row.get("split") or "test").strip().lower()

            if split not in SPLITS:
                raise LabelError(f"{where}: split must be dev or test, not '{split}'")

            if len(community) not in (0, 3, 4, 5):
                raise LabelError(f"{where}: expected 0, 3, 4 or 5 community cards")

            if len(player) not in (0, 2):
                raise LabelError(f"{where}: expected 0 or 2 player cards")

            if len(set(player + community)) != len(player + community):
                raise LabelError(f"{where}: a card appears twice")

            labels.append({
                "filename": filename,
                "player": player,
                "community": community,
                "split": split
            })

    return labels


def expected_slots(community):
    """Labeled board cards, then BACK for every slot not dealt yet."""
    return community + ["BACK"] * (COMMUNITY_SLOTS - len(community))


def find_slots(filename, regions, screenshot_dir=SCREENSHOT_DIR, eval_dir=EVAL_DIR):
    """Return the five slot images for a labeled hand, or None if no file exists."""
    screenshot = Path(screenshot_dir) / filename

    if screenshot.exists():
        image = cv2.imread(str(screenshot))

        if image is not None:
            return crop_community_slots(image, regions)

    stem = Path(filename).stem

    if stem.endswith("_full"):
        stem = stem[:-len("_full")]

    crop = Path(eval_dir) / f"{stem}_community.png"

    if crop.exists():
        row = cv2.imread(str(crop))

        if row is not None:
            return split_slots(row)

    return None


def classify(expected, result):
    """Return correct, unknown or wrong for one slot."""
    if result.status == UNKNOWN:
        return "unknown"

    if expected == "BACK":
        return "correct" if result.status == BACK else "wrong"

    if result.status == CARD and result.card == expected:
        return "correct"

    return "wrong"


def summarize(slots):
    """Counts and rates for a list of slot records."""
    counts = {name: sum(1 for slot in slots if slot["outcome"] == name) for name in OUTCOMES}
    total = len(slots)
    answered = counts["correct"] + counts["wrong"]

    return {
        "slots": total,
        **counts,
        "accuracy": counts["correct"] / total if total else None,
        "ask_rate": counts["unknown"] / total if total else None,
        "error_rate_when_answering": counts["wrong"] / answered if answered else None
    }


def evaluate(labels, templates, regions, screenshot_dir=SCREENSHOT_DIR, eval_dir=EVAL_DIR):
    """Read every labeled hand and return the per-slot records and skipped files."""
    slots = []
    skipped = []

    for label in labels:
        images = find_slots(label["filename"], regions, screenshot_dir, eval_dir)

        if images is None:
            skipped.append(label["filename"])
            continue

        results = recognize_slots(images, templates)

        for number, (expected, result) in enumerate(
            zip(expected_slots(label["community"]), results), start=1
        ):
            slots.append({
                "filename": label["filename"],
                "split": label["split"],
                "slot": number,
                "expected": expected,
                "status": result.status,
                "card": result.card,
                "detail": result.detail,
                "outcome": classify(expected, result)
            })

    return slots, skipped


def percent(value):
    return "n/a" if value is None else f"{value:.1%}"


def print_report(slots, skipped):
    for split in SPLITS:
        chosen = [slot for slot in slots if slot["split"] == split]

        if not chosen:
            continue

        summary = summarize(chosen)
        images = len({slot["filename"] for slot in chosen})
        note = "templates came from these hands" if split == "dev" else "never tuned on"

        print(f"\n{split} split ({note}): {images} images, {summary['slots']} slots")
        print(f"  correct  {summary['correct']:4d}  ({percent(summary['accuracy'])})")
        print(f"  unknown  {summary['unknown']:4d}  ({percent(summary['ask_rate'])}) the app would ask")
        print(f"  wrong    {summary['wrong']:4d}  confident errors")

        for slot in chosen:
            if slot["outcome"] != "correct":
                print(
                    f"    {slot['outcome']:7s} {slot['filename']} slot {slot['slot']}: "
                    f"expected {slot['expected']}, got {slot['status']} "
                    f"{slot['card'] or ''} ({slot['detail']})"
                )

    if skipped:
        print(f"\nSkipped (no screenshot or eval crop found): {', '.join(skipped)}")


def run_stress(templates, count, seed):
    cards = {}

    for path in sorted(CARD_DIR.glob("*.png")):
        image = cv2.imread(str(path))

        if image is not None and (path.stem == "BACK" or split_card_code(path.stem)):
            cards[path.stem.upper()] = image

    report = {}

    for severity in SEVERITIES:
        tally = stress_test(cards, templates, count, seed, severity)
        total = tally["correct"] + tally["unknown"] + tally["wrong"]
        report[severity] = {
            "trials": total,
            "correct": tally["correct"],
            "unknown": tally["unknown"],
            "wrong": tally["wrong"]
        }
        print(
            f"\nstress ({severity}, seed {seed}): {total} damaged slots from "
            f"{len(cards)} known cards"
        )
        print(f"  correct  {tally['correct'] / total:6.1%}")
        print(f"  unknown  {tally['unknown'] / total:6.1%}")
        print(f"  wrong    {tally['wrong']:6d}")

    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate the community-card recognizer.")
    parser.add_argument("--stress", type=int, metavar="N", help="damage each known card N times per severity")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", type=Path, help="write the results to this file")
    args = parser.parse_args(argv)

    try:
        labels = read_labels()
    except (OSError, LabelError) as error:
        sys.exit(f"Could not read the labels: {error}")

    templates = load_templates()
    slots, skipped = evaluate(labels, templates, load_regions())

    print_report(slots, skipped)

    report = {
        "splits": {
            split: summarize([slot for slot in slots if slot["split"] == split])
            for split in SPLITS
        },
        "skipped": skipped
    }

    if args.stress:
        report["stress"] = run_stress(templates, args.stress, args.seed)

    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"\nSaved {args.json}")

    confident_errors = sum(1 for slot in slots if slot["outcome"] == "wrong")

    if args.stress:
        confident_errors += sum(part["wrong"] for part in report["stress"].values())

    return 1 if confident_errors else 0


if __name__ == "__main__":
    sys.exit(main())
