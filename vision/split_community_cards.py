from pathlib import Path
import cv2


def main():
    crop_dir = Path(__file__).parent / "card_crops"
    output_dir = crop_dir / "community_slots"
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in sorted(crop_dir.glob("*_community.png")):
        row = cv2.imread(str(path))
        if row is None:
            raise ValueError(f"Could not read {path.name}")

        # The HUD has five evenly spaced slots, including face-down cards.
        width = row.shape[1]
        for i in range(5):
            left = i * width // 5
            right = (i + 1) * width // 5
            card = row[:, left:right]

            filename = f"{path.stem}_slot{i + 1}.png"
            cv2.imwrite(str(output_dir / filename), card)


if __name__ == "__main__":
    main()