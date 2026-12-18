import tempfile
import unittest
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # the command-line advisor needs neither package
    cv2 = None
    np = None

if cv2 is not None:
    from rdr2_advisor.vision.evaluate import (
        LabelError,
        classify,
        evaluate,
        expected_slots,
        find_slots,
        read_labels,
        summarize
    )
    from rdr2_advisor.vision.recognizer import BACK, CARD, EMPTY, UNKNOWN, SlotResult, load_templates
    from rdr2_advisor.vision.regions import load_regions
    from rdr2_advisor.vision.save_template import TemplateError, save_template


from rdr2_advisor.paths import CARD_TEMPLATE_DIR as CARD_DIR


def write_labels(folder, text):
    path = Path(folder) / "labels.csv"
    path.write_text(text, encoding="utf-8")

    return path


def result(status, card=None):
    return SlotResult(status, card, 0.9, "test")


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestLabels(unittest.TestCase):

    def read(self, text):
        with tempfile.TemporaryDirectory() as folder:
            return read_labels(write_labels(folder, text))

    def test_valid_rows(self):
        labels = self.read(
            'filename,player_cards,community_cards,split\n'
            'a_full.png,"4S 2C","QD 10S 7S",dev\n'
            'b_full.png,"4S 2C","",\n'
        )

        self.assertEqual(labels[0]["community"], ["QD", "10S", "7S"])
        self.assertEqual(labels[0]["split"], "dev")
        self.assertEqual(labels[1]["community"], [])
        self.assertEqual(labels[1]["split"], "test")

    def test_lowercase_codes_are_normalized(self):
        labels = self.read('filename,player_cards,community_cards,split\nx.png,"4s 2c","qd 10s 7s",test\n')

        self.assertEqual(labels[0]["player"], ["4S", "2C"])

    def test_bad_rows_are_rejected(self):
        header = "filename,player_cards,community_cards,split\n"
        bad_rows = {
            "bad code": 'x.png,"4S 2C","QD 10S 1Z",test\n',
            "two cards": 'x.png,"4S 2C","QD 10S",test\n',
            "duplicate": 'x.png,"4S 2C","QD 4S 7S",test\n',
            "one player card": 'x.png,"4S","QD 10S 7S",test\n',
            "bad split": 'x.png,"4S 2C","QD 10S 7S",train\n',
            "no filename": ',"4S 2C","QD 10S 7S",test\n'
        }

        for name, row in bad_rows.items():
            with self.subTest(case=name):
                with self.assertRaises(LabelError):
                    self.read(header + row)

    def test_the_real_labels_file_is_valid(self):
        labels = read_labels()

        self.assertGreaterEqual(len(labels), 4)

    def test_expected_slots_pad_with_backs(self):
        self.assertEqual(expected_slots([]), ["BACK"] * 5)
        self.assertEqual(expected_slots(["QD", "10S", "7S"]), ["QD", "10S", "7S", "BACK", "BACK"])


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestClassify(unittest.TestCase):

    def test_outcomes(self):
        cases = [
            ("QD", result(CARD, "QD"), "correct"),
            ("QD", result(CARD, "QS"), "wrong"),
            ("QD", result(BACK), "wrong"),
            ("QD", result(EMPTY), "wrong"),
            ("QD", result(UNKNOWN), "unknown"),
            ("BACK", result(BACK), "correct"),
            ("BACK", result(CARD, "QD"), "wrong"),
            ("BACK", result(UNKNOWN), "unknown")
        ]

        for expected, got, outcome in cases:
            with self.subTest(expected=expected, status=got.status, card=got.card):
                self.assertEqual(classify(expected, got), outcome)

    def test_summary_rates(self):
        slots = [{"outcome": o} for o in ["correct"] * 6 + ["unknown"] * 2 + ["wrong"] * 2]

        summary = summarize(slots)

        self.assertEqual(summary["slots"], 10)
        self.assertAlmostEqual(summary["accuracy"], 0.6)
        self.assertAlmostEqual(summary["ask_rate"], 0.2)
        self.assertAlmostEqual(summary["error_rate_when_answering"], 2 / 8)

    def test_summary_of_nothing(self):
        summary = summarize([])

        self.assertEqual(summary["slots"], 0)
        self.assertIsNone(summary["accuracy"])


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestFindSlots(unittest.TestCase):

    def test_falls_back_to_a_small_crop_when_there_is_no_screenshot(self):
        row = np.hstack([cv2.imread(str(CARD_DIR / f"{name}.png")) for name in ("QD", "10S", "7S", "BACK", "BACK")])

        with tempfile.TemporaryDirectory() as folder:
            eval_dir = Path(folder) / "eval"
            eval_dir.mkdir()
            cv2.imwrite(str(eval_dir / "hand99_flop_community.png"), row)

            slots = find_slots("hand99_flop_full.png", load_regions(), Path(folder) / "none", eval_dir)

            self.assertEqual(len(slots), 5)

            labels = [{"filename": "hand99_flop_full.png", "player": [], "community": ["QD", "10S", "7S"], "split": "test"}]
            records, skipped = evaluate(labels, load_templates(), load_regions(), Path(folder) / "none", eval_dir)

            self.assertEqual(skipped, [])
            self.assertEqual([r["outcome"] for r in records], ["correct"] * 5)

    def test_missing_files_are_skipped_not_failed(self):
        labels = [{"filename": "nope_full.png", "player": [], "community": [], "split": "test"}]

        with tempfile.TemporaryDirectory() as folder:
            records, skipped = evaluate(labels, load_templates(), load_regions(), folder, folder)

        self.assertEqual(records, [])
        self.assertEqual(skipped, ["nope_full.png"])


@unittest.skipIf(cv2 is None, "needs opencv-python and numpy")
class TestSaveTemplate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.templates = load_templates()
        cls.qd = cv2.imread(str(CARD_DIR / "QD.png"))
        cls.back = cv2.imread(str(CARD_DIR / "BACK.png"))

    def test_saves_an_unfamiliar_card(self):
        unfamiliar = self.qd.copy()
        unfamiliar[78:132, 20:82] = (235, 240, 245)

        with tempfile.TemporaryDirectory() as folder:
            path = save_template(unfamiliar, "9h", self.templates, folder)

            self.assertEqual(path.name, "9H.png")
            self.assertTrue(path.exists())

    def test_refuses_a_confident_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(TemplateError):
                save_template(self.qd, "9H", self.templates, folder)

            with self.assertRaises(TemplateError):
                save_template(self.back, "9H", self.templates, folder)

    def test_refuses_to_overwrite_and_bad_codes(self):
        with tempfile.TemporaryDirectory() as folder:
            save_template(self.qd, "QD", self.templates, folder, force=True)

            with self.assertRaises(TemplateError):
                save_template(self.qd, "QD", self.templates, folder)

            with self.assertRaises(TemplateError):
                save_template(self.qd, "ZZ", self.templates, folder)


if __name__ == "__main__":
    unittest.main()
