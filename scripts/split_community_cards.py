import sys
from pathlib import Path

import cv2

# Let this file run as a script and still import the rdr2_advisor package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rdr2_advisor.paths import CROP_DIR  # noqa: E402
from rdr2_advisor.vision.regions import split_slots  # noqa: E402


def main():
    crop_dir = CROP_DIR
    output_dir = crop_dir / "community_slots"
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(crop_dir.glob("*_community.png")):
        row = cv2.imread(str(path))
        if row is None:
            raise ValueError(f"Could not read {path.name}")

        for i, card in enumerate(split_slots(row), start=1):
            filename = f"{path.stem}_slot{i}.png"
            cv2.imwrite(str(output_dir / filename), card)


if __name__ == "__main__":
    main()