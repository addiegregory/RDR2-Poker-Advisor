"""
Save one slot of a screenshot as a new card template.

    python -m rdr2_advisor.vision.save_template hand02_flop_full.png 3 9H

Slot numbers count from 1, left to right. The slot image is written to
rdr2_advisor/vision/templates/community/9H.png. Then run scripts/build_glyph_templates.py so the
rank and suit glyphs are rebuilt, and move that hand to the dev split in
labels.csv (the templates now came from it).

Safety checks: it will not overwrite an existing template, and it refuses when
the slot already reads confidently as a different card (you probably picked
the wrong slot or typed the wrong code). Use --force to skip those checks.
"""
import argparse
import sys
from pathlib import Path

import cv2

# Let this file run as a script and still import the rdr2_advisor package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rdr2_advisor.vision.glyphs import normalize_slot, split_card_code
from rdr2_advisor.vision.recognizer import BACK, CARD, load_templates, recognize_slot
from rdr2_advisor.vision.regions import COMMUNITY_SLOTS, crop_community_slots, load_regions


from rdr2_advisor.paths import CARD_TEMPLATE_DIR as CARD_DIR
from rdr2_advisor.paths import SCREENSHOT_DIR


class TemplateError(ValueError):
    """The template cannot be saved, with a reason the user can act on."""


def save_template(slot, code, templates, card_dir=CARD_DIR, force=False):
    """Write a normalized slot image as <code>.png and return its path."""
    card = split_card_code(code)

    if card is None:
        raise TemplateError(f"'{code}' is not a card code like 9H, 10S or QD")

    code = f"{card[0]}{card[1]}"
    path = Path(card_dir) / f"{code}.png"

    if not force:
        if path.exists():
            raise TemplateError(f"{path.name} already exists (use --force to replace it)")

        result = recognize_slot(slot, templates)

        if result.status == BACK:
            raise TemplateError("that slot is a face-down card")

        if result.status == CARD and result.card != code:
            raise TemplateError(
                f"that slot already reads as {result.card}, not {code}. "
                "Check the slot number and the code."
            )

    Path(card_dir).mkdir(parents=True, exist_ok=True)

    if not cv2.imwrite(str(path), normalize_slot(slot)):
        raise TemplateError(f"could not write {path}")

    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Save a screenshot slot as a card template.")
    parser.add_argument("screenshot", type=Path, help="full screenshot (a path, or a name in data/screenshots)")
    parser.add_argument("slot", type=int, help="slot number from 1 to 5, left to right")
    parser.add_argument("code", help="the card, such as 9H, 10S or QD")
    parser.add_argument("--force", action="store_true", help="skip the safety checks")
    args = parser.parse_args(argv)

    if not 1 <= args.slot <= COMMUNITY_SLOTS:
        sys.exit(f"The slot must be a number from 1 to {COMMUNITY_SLOTS}.")

    path = args.screenshot if args.screenshot.exists() else SCREENSHOT_DIR / args.screenshot
    image = cv2.imread(str(path))

    if image is None:
        sys.exit(f"Could not open {path}")

    slot = crop_community_slots(image, load_regions())[args.slot - 1]

    try:
        saved = save_template(slot, args.code, load_templates(), force=args.force)
    except TemplateError as error:
        sys.exit(f"Not saved: {error}")

    print(f"Saved {saved}")
    print("Next: run scripts/build_glyph_templates.py, then move this hand to the dev split in data/labels.csv.")


if __name__ == "__main__":
    main()
