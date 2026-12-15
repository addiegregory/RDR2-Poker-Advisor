from pathlib import Path

import cv2

# Run this script as a file (right-click Run in PyCharm, or
# `python vision/split_community_cards.py`); the shared code lives next to it.
from regions import split_slots


def main():
    crop_dir = Path(__file__).parent / "card_crops"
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