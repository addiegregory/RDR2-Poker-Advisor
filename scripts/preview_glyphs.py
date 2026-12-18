"""
Save pictures of the rank and suit masks so you can check them by eye.

For each image it writes slot | rank mask | suit mask side by side into
data/card_crops/glyph_preview/.

    python scripts/preview_glyphs.py                    # the card templates
    python scripts/preview_glyphs.py path/to/slot1.png  # specific slot images
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Let this file run as a script and still import the rdr2_advisor package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rdr2_advisor.vision.glyphs import extract_glyphs, normalize_slot


from rdr2_advisor.paths import CARD_TEMPLATE_DIR as TEMPLATE_DIR  # noqa: E402
from rdr2_advisor.paths import CROP_DIR  # noqa: E402

OUTPUT_DIR = CROP_DIR / "glyph_preview"


def mask_to_image(mask, height):
    """Draw a mask as white-on-black, scaled up to the given height."""
    image = mask.astype(np.uint8) * 255
    scale = height / image.shape[0]
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)


def main():
    parser = argparse.ArgumentParser(description="Preview glyph masks.")
    parser.add_argument("images", nargs="*", type=Path)
    args = parser.parse_args()

    paths = args.images or sorted(TEMPLATE_DIR.glob("*.png"))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for path in paths:
        image = cv2.imread(str(path))

        if image is None:
            print(f"Could not open {path}")
            continue

        slot = normalize_slot(image)
        glyphs = extract_glyphs(slot)
        height = slot.shape[0]

        divider = np.full((height, 6, 3), (0, 140, 255), dtype=np.uint8)
        picture = np.hstack([
            slot,
            divider,
            mask_to_image(glyphs.rank, height),
            divider,
            mask_to_image(glyphs.suit, height)
        ])

        output = OUTPUT_DIR / f"{path.stem}.png"
        cv2.imwrite(str(output), picture)
        print(
            f"{path.stem}: ink {glyphs.ink_pixels}, "
            f"red share {glyphs.red_ratio:.0%} -> {output.name}"
        )


if __name__ == "__main__":
    main()