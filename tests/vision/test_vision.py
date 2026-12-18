import unittest

try:
    import cv2  # noqa: F401
except ImportError:  # the command-line advisor does not need OpenCV
    cv2 = None

if cv2 is not None:
    from rdr2_advisor.vision.evaluate import evaluate, read_labels
    from rdr2_advisor.vision.recognizer import load_templates
    from rdr2_advisor.vision.regions import load_regions


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestLabeledHands(unittest.TestCase):
    """Run the recognizer on every hand in vision/labels.csv.

    - Nothing may ever be a confident error, in any split.
    - The dev hands (where the templates came from) must be read perfectly.
    - Test hands may be unknown (the app would ask) but never wrong.
    """

    @classmethod
    def setUpClass(cls):
        cls.slots, cls.skipped = evaluate(read_labels(), load_templates(), load_regions())

    def test_the_tracked_hand01_screenshots_are_all_found(self):
        images = {slot["filename"] for slot in self.slots}

        for stage in ("preflop", "flop", "turn", "river"):
            self.assertIn(f"hand01_{stage}_full.png", images)

    def test_no_confident_errors(self):
        wrong = [slot for slot in self.slots if slot["outcome"] == "wrong"]

        self.assertEqual(wrong, [])

    def test_dev_hands_are_read_perfectly(self):
        dev = [slot for slot in self.slots if slot["split"] == "dev"]

        self.assertTrue(dev)
        self.assertTrue(all(slot["outcome"] == "correct" for slot in dev))


if __name__ == "__main__":
    unittest.main()
