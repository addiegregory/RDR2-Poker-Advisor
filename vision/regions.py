"""
Saved screen regions for the vision code.

regions.json stores each box as fractions of the screenshot size, so the same
boxes work on any screenshot with the same layout. This module loads them,
crops them out of an image, and splits the community-card row into slots.

Images are NumPy arrays (what cv2.imread returns). Nothing in this module
needs OpenCV itself.
"""
import json
from pathlib import Path


REGIONS_PATH = Path(__file__).parent / "regions.json"

REGION_NAMES = ("player", "community")
BOX_KEYS = ("x", "y", "width", "height")

# The HUD shows five evenly spaced slots, including face-down cards.
COMMUNITY_SLOTS = 5


class RegionsError(ValueError):
    """regions.json is missing or is not in the expected format."""


def box_to_fractions(box, image_width, image_height):
    """Turn a pixel box (x, y, width, height) into fractions of the image size."""
    x, y, width, height = box

    return {
        "x": round(x / image_width, 6),
        "y": round(y / image_height, 6),
        "width": round(width / image_width, 6),
        "height": round(height / image_height, 6)
    }


def fractions_to_box(region, image_width, image_height):
    """Turn saved fractions back into a pixel box for an image of this size."""
    x = round(region["x"] * image_width)
    y = round(region["y"] * image_height)
    width = round(region["width"] * image_width)
    height = round(region["height"] * image_height)

    # Keep the box inside the image in case the numbers are slightly off.
    x = min(max(x, 0), image_width - 1)
    y = min(max(y, 0), image_height - 1)
    width = min(width, image_width - x)
    height = min(height, image_height - y)

    return x, y, width, height


def load_regions(path=REGIONS_PATH):
    """Read regions.json, raising RegionsError if it is missing or malformed."""
    path = Path(path)

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        for name in REGION_NAMES:
            for key in BOX_KEYS:
                value = float(data["regions"][name][key])

                if not 0 <= value <= 1:
                    raise ValueError(f"{name} {key} must be between 0 and 1")

        for key in ("width", "height"):
            if float(data["reference_size"][key]) <= 0:
                raise ValueError(f"reference_size {key} must be positive")

    except (OSError, ValueError, KeyError, TypeError) as error:
        raise RegionsError(f"Could not read {path.name}: {error!r}") from error

    return data


def save_regions(data, path=REGIONS_PATH):
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def crop_region(image, region):
    """Cut one saved region (a dict of fractions) out of an image."""
    height, width = image.shape[:2]
    x, y, box_width, box_height = fractions_to_box(region, width, height)

    return image[y:y + box_height, x:x + box_width]


def crop_named(image, data, name):
    """Cut the 'player' or 'community' region out of an image."""
    return crop_region(image, data["regions"][name])


def split_slots(row, count=COMMUNITY_SLOTS):
    """Split a row image into equal-width slots, left to right."""
    width = row.shape[1]

    return [
        row[:, i * width // count:(i + 1) * width // count]
        for i in range(count)
    ]


def crop_community_slots(image, data):
    """Cut the community row out of a full screenshot and split it into slots."""
    return split_slots(crop_named(image, data, "community"))