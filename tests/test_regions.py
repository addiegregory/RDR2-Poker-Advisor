import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # the command-line advisor needs neither package
    cv2 = None
    np = None

from vision.regions import (
    COMMUNITY_SLOTS,
    RegionsError,
    box_to_fractions,
    crop_community_slots,
    crop_named,
    fractions_to_box,
    load_regions,
    save_regions,
    split_slots
)


SCREENSHOT_DIR = Path(__file__).resolve().parent.parent / "vision" / "screenshots"
STAGES = ("preflop", "flop", "turn", "river")

# The boxes originally drawn on the hand01 screenshots (3840x1620).
PLAYER_BOX = (1727, 987, 417, 370)
COMMUNITY_BOX = (3327, 17, 507, 143)

VALID_DATA = {
    "reference_size": {"width": 3840, "height": 1620},
    "regions": {
        "player": {"x": 0.4, "y": 0.6, "width": 0.1, "height": 0.2},
        "community": {"x": 0.8, "y": 0.01, "width": 0.13, "height": 0.09}
    }
}


class TestFractions(unittest.TestCase):

    def test_round_trip_is_exact(self):
        for box in (PLAYER_BOX, COMMUNITY_BOX):
            fractions = box_to_fractions(box, 3840, 1620)

            self.assertEqual(fractions_to_box(fractions, 3840, 1620), box)

    def test_box_stays_inside_the_image(self):
        region = {"x": 0.95, "y": 0.95, "width": 0.2, "height": 0.2}

        x, y, width, height = fractions_to_box(region, 1000, 500)

        self.assertLessEqual(x + width, 1000)
        self.assertLessEqual(y + height, 500)


class TestRegionsFile(unittest.TestCase):

    def test_saved_regions_match_the_original_boxes(self):
        data = load_regions()

        expected = {"player": PLAYER_BOX, "community": COMMUNITY_BOX}

        for name, box in expected.items():
            actual = fractions_to_box(data["regions"][name], 3840, 1620)

            for got, want in zip(actual, box):
                self.assertLessEqual(abs(got - want), 2, name)

    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(RegionsError):
                load_regions(Path(folder) / "nope.json")

    def test_invalid_json(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.json"
            path.write_text("{not json", encoding="utf-8")

            with self.assertRaises(RegionsError):
                load_regions(path)

    def test_missing_region(self):
        data = {
            "reference_size": VALID_DATA["reference_size"],
            "regions": {"player": VALID_DATA["regions"]["player"]}
        }

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.json"
            save_regions(data, path)

            with self.assertRaises(RegionsError):
                load_regions(path)

    def test_fraction_out_of_range(self):
        data = {
            "reference_size": VALID_DATA["reference_size"],
            "regions": {
                "player": dict(VALID_DATA["regions"]["player"], x=1.5),
                "community": VALID_DATA["regions"]["community"]
            }
        }

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.json"
            save_regions(data, path)

            with self.assertRaises(RegionsError):
                load_regions(path)

    def test_save_then_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "regions.json"
            save_regions(VALID_DATA, path)

            self.assertEqual(load_regions(path), VALID_DATA)


@unittest.skipIf(np is None, "needs numpy")
class TestCropping(unittest.TestCase):

    def test_crop_sizes_at_reference_size(self):
        image = np.zeros((1620, 3840, 3), dtype=np.uint8)
        data = load_regions()

        player = crop_named(image, data, "player")
        community = crop_named(image, data, "community")

        self.assertEqual(player.shape[:2], (370, 417))
        self.assertEqual(community.shape[:2], (143, 507))

    def test_crop_scales_with_image_size(self):
        image = np.zeros((810, 1920, 3), dtype=np.uint8)
        community = crop_named(image, load_regions(), "community")

        self.assertLessEqual(abs(community.shape[1] - 507 / 2), 1)
        self.assertLessEqual(abs(community.shape[0] - 143 / 2), 1)

    def test_split_covers_the_whole_row(self):
        row = np.tile(np.arange(507, dtype=np.int32), (143, 1))

        slots = split_slots(row)

        self.assertEqual(len(slots), COMMUNITY_SLOTS)
        self.assertEqual(sum(slot.shape[1] for slot in slots), 507)
        self.assertTrue(np.array_equal(np.concatenate(slots, axis=1), row))

    def test_split_with_another_count(self):
        row = np.zeros((10, 9), dtype=np.uint8)

        self.assertEqual([s.shape[1] for s in split_slots(row, 3)], [3, 3, 3])


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestScreenshotFixtures(unittest.TestCase):

    def test_slots_are_about_101_by_143(self):
        data = load_regions()

        for stage in STAGES:
            with self.subTest(stage=stage):
                path = SCREENSHOT_DIR / f"hand01_{stage}_full.png"
                image = cv2.imread(str(path))

                self.assertIsNotNone(image, f"Could not open {path}")

                slots = crop_community_slots(image, data)

                self.assertEqual(len(slots), COMMUNITY_SLOTS)

                for slot in slots:
                    height, width = slot.shape[:2]

                    self.assertLessEqual(abs(height - 143), 1)
                    self.assertLessEqual(abs(width - 101), 1)


if __name__ == "__main__":
    unittest.main()