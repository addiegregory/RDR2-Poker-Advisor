import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import cv2
    import numpy as np
    from rdr2_advisor.vision import capture
except ImportError:  # the command-line advisor needs none of these packages
    cv2 = None
    np = None
    capture = None


class FakeShot:
    def __init__(self, width, height, pixel):
        self.width = width
        self.height = height
        self.bgra = bytes(pixel) * (width * height)


class FakeMSS:
    """Stands in for mss.MSS so the tests need no screen."""

    monitors = [
        {"width": 4480, "height": 1440},   # 0 = all monitors combined
        {"width": 1920, "height": 1080},   # 1 = primary
        {"width": 2560, "height": 1440},   # 2
    ]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def grab(self, monitor):
        return FakeShot(monitor["width"], monitor["height"], (10, 20, 30, 255))


@unittest.skipIf(capture is None, "needs mss, numpy and opencv-python")
class TestCapture(unittest.TestCase):

    def setUp(self):
        patcher = mock.patch.object(capture.mss, "MSS", FakeMSS)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_frame_is_bgr_without_alpha(self):
        frame = capture.grab_monitor(1)

        self.assertEqual(frame.shape, (1080, 1920, 3))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertEqual(tuple(frame[0, 0]), (10, 20, 30))

    def test_second_monitor(self):
        self.assertEqual(capture.grab_monitor(2).shape, (1440, 2560, 3))

    def test_missing_monitor_is_rejected(self):
        for number in (0, 3, -1):
            with self.subTest(number=number):
                with self.assertRaises(ValueError):
                    capture.grab_monitor(number)

    def test_list_monitors_skips_the_combined_screen(self):
        self.assertEqual(
            capture.list_monitors(),
            [(1, 1920, 1080), (2, 2560, 1440)]
        )

    def test_black_frame_detection(self):
        self.assertTrue(capture.looks_black(np.zeros((10, 10, 3), np.uint8)))
        self.assertFalse(capture.looks_black(np.full((10, 10, 3), 90, np.uint8)))

    def test_list_option_prints_monitors(self):
        output = io.StringIO()

        with contextlib.redirect_stdout(output):
            capture.main(["--list"])

        self.assertIn("Monitor 1: 1920x1080", output.getvalue())

    def test_main_saves_a_png(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "shot.png"

            with contextlib.redirect_stdout(io.StringIO()):
                capture.main([str(path)])

            saved = cv2.imread(str(path))

            self.assertEqual(saved.shape, (1080, 1920, 3))
            self.assertEqual(tuple(saved[5, 5]), (10, 20, 30))


if __name__ == "__main__":
    unittest.main()