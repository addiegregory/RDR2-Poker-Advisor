"""
Crop the player's cards and the community-card row out of full screenshots.

The two boxes are drawn once and saved to rdr2_advisor/vision/regions.json as fractions of
the screenshot size, so the same boxes can be reused on any screenshot (and,
later, on a live capture from the app).

Examples (run from anywhere):
    python scripts/crop_regions.py                  # reuse regions.json, crop every *_full.png
    python scripts/crop_regions.py --recalibrate    # redraw the boxes first
    python scripts/crop_regions.py path/to/hand02_flop_full.png
    python scripts/crop_regions.py --recalibrate --reference path/to/hand02_river_full.png
"""
import argparse
import sys
from pathlib import Path

import cv2

# Let this file run as a script and still import the rdr2_advisor package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rdr2_advisor.paths import CROP_DIR, SCREENSHOT_DIR  # noqa: E402
from rdr2_advisor.vision.regions import (  # noqa: E402
    REGION_NAMES,
    REGIONS_PATH,
    RegionsError,
    box_to_fractions,
    crop_region,
    load_regions,
    save_regions
)


DEFAULT_REFERENCE = SCREENSHOT_DIR / "hand01_river_full.png"

# The drawing window is shrunk to fit a normal monitor. Only the window is
# resized, never the saved screenshots.
MAX_DISPLAY_WIDTH = 1600
MAX_DISPLAY_HEIGHT = 900

REGION_PROMPTS = {
    "player": "Draw a box around your two cards, then press Enter.",
    "community": "Draw a box around the top-right community cards, then press Enter.",
}

WINDOW_TITLES = {
    "player": "Select Player Cards",
    "community": "Select Community Cards",
}


def read_image(path):
    image = cv2.imread(str(path))

    if image is None:
        raise FileNotFoundError(f"Could not open {path}")

    return image


def draw_boxes(reference_path):
    """Let the user draw both boxes on one screenshot and return them as fractions."""
    image = read_image(reference_path)
    height, width = image.shape[:2]

    scale = min(1.0, MAX_DISPLAY_WIDTH / width, MAX_DISPLAY_HEIGHT / height)
    display_image = cv2.resize(image, None, fx=scale, fy=scale)

    regions = {}

    for name in REGION_NAMES:
        prompt = REGION_PROMPTS[name]
        print(prompt)

        x, y, box_width, box_height = cv2.selectROI(
            WINDOW_TITLES[name],
            display_image,
            showCrosshair=True
        )

        cv2.destroyAllWindows()
        cv2.waitKey(1)

        if box_width == 0 or box_height == 0:
            sys.exit(
                f"No box was drawn for the {name} region. Run again with "
                "--recalibrate, drag a box, then press Enter."
            )

        # Convert from the shrunken window back to the real screenshot.
        box = (
            round(x / scale),
            round(y / scale),
            round(box_width / scale),
            round(box_height / scale)
        )

        regions[name] = box_to_fractions(box, width, height)

    return {
        "reference_size": {"width": width, "height": height},
        "regions": regions
    }


def stage_name(path):
    """hand01_river_full.png -> hand01_river"""
    name = path.stem

    if name.endswith("_full"):
        name = name[:-len("_full")]

    return name


def warn_if_shape_differs(path, image, reference_size):
    height, width = image.shape[:2]
    reference_width = reference_size["width"]
    reference_height = reference_size["height"]

    ratio = width / height
    reference_ratio = reference_width / reference_height

    if abs(ratio - reference_ratio) / reference_ratio > 0.01:
        print(
            f"Warning: {path.name} is {width}x{height}, but the boxes were "
            f"drawn on a {reference_width}x{reference_height} screenshot. "
            "The crops may be off. Try --recalibrate."
        )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Crop the player and community cards from full screenshots."
    )

    parser.add_argument(
        "screenshots",
        nargs="*",
        type=Path,
        help="screenshots to crop (default: every *_full.png in data/screenshots)"
    )

    parser.add_argument(
        "--recalibrate",
        action="store_true",
        help="redraw the boxes even if regions.json already exists"
    )

    parser.add_argument(
        "--reference",
        type=Path,
        help="screenshot to draw the boxes on (default: hand01_river_full.png)"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    screenshots = args.screenshots or sorted(SCREENSHOT_DIR.glob("*_full.png"))

    if not screenshots:
        sys.exit(
            f"No screenshots found. Put *_full.png files in {SCREENSHOT_DIR} "
            "or pass their paths."
        )

    if args.recalibrate or not REGIONS_PATH.exists():
        reference = args.reference

        if reference is None:
            reference = (
                DEFAULT_REFERENCE if DEFAULT_REFERENCE.exists() else screenshots[0]
            )

        save_regions(draw_boxes(reference))
        print(f"Saved the boxes to {REGIONS_PATH}")

    try:
        data = load_regions()
    except RegionsError as error:
        sys.exit(f"{error}. Run again with --recalibrate.")

    CROP_DIR.mkdir(parents=True, exist_ok=True)

    for path in screenshots:
        image = cv2.imread(str(path))

        if image is None:
            print(f"Could not open {path}")
            continue

        warn_if_shape_differs(path, image, data["reference_size"])

        stage = stage_name(path)

        for name, region in data["regions"].items():
            crop = crop_region(image, region)
            output_path = CROP_DIR / f"{stage}_{name}.png"

            if crop.size == 0 or not cv2.imwrite(str(output_path), crop):
                print(f"Could not save {output_path.name}")
                continue

        print(f"Cropped {path.name}")

    print(f"Finished. Check {CROP_DIR}")


if __name__ == "__main__":
    main()
