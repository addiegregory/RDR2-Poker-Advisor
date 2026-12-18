"""
Grab one screenshot of a monitor as a NumPy array (BGR, like cv2.imread).

Run it to save a screenshot while the game is open (from the project folder):
    python -m rdr2_advisor.vision.capture --list                   # show monitor numbers and sizes
    python -m rdr2_advisor.vision.capture --delay 5 out.png        # wait 5 s so you can switch to the game
    python -m rdr2_advisor.vision.capture --monitor 2 --delay 5 out.png

RDR2 must run in borderless windowed mode. In exclusive fullscreen the capture
usually comes back black.
"""

import argparse
import sys
import time
from pathlib import Path

import mss
import numpy as np


# A frame this dark on average is almost certainly a failed capture.
BLACK_FRAME_MEAN = 3.0


def list_monitors():
    """Return (number, width, height) for each monitor. Number 1 is the primary."""
    with mss.MSS() as sct:
        return [
            (number, monitor["width"], monitor["height"])
            for number, monitor in enumerate(sct.monitors)
            if number > 0
        ]


def grab_monitor(monitor=1):
    """Return a screenshot of one monitor as a BGR uint8 array (height, width, 3)."""
    with mss.MSS() as sct:
        if not 1 <= monitor < len(sct.monitors):
            raise ValueError(
                f"Monitor {monitor} does not exist. "
                f"Choose a number from 1 to {len(sct.monitors) - 1}."
            )

        shot = sct.grab(sct.monitors[monitor])

    # mss returns BGRA bytes; drop the alpha channel.
    frame = np.frombuffer(shot.bgra, dtype=np.uint8)
    frame = frame.reshape(shot.height, shot.width, 4)

    return np.ascontiguousarray(frame[:, :, :3])


def looks_black(frame):
    return float(frame.mean()) < BLACK_FRAME_MEAN


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Save a screenshot of one monitor."
    )

    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        help="PNG file to save the screenshot to"
    )

    parser.add_argument(
        "--monitor",
        type=int,
        default=1,
        help="monitor number (1 is the primary monitor)"
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=0,
        help="seconds to wait first, so you can switch to the game"
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="list the monitors and exit"
    )

    return parser, parser.parse_args(argv)


def main(argv=None):
    parser, args = parse_args(argv)

    if args.list:
        for number, width, height in list_monitors():
            print(f"Monitor {number}: {width}x{height}")
        return

    if args.output is None:
        parser.error("give a file name to save to, or use --list")

    seconds = int(args.delay)

    for remaining in range(seconds, 0, -1):
        print(f"Capturing in {remaining}...", flush=True)
        time.sleep(1)

    time.sleep(max(args.delay - seconds, 0))

    try:
        frame = grab_monitor(args.monitor)
    except ValueError as error:
        sys.exit(str(error))

    import cv2  # only needed to save the file

    if not cv2.imwrite(str(args.output), frame):
        sys.exit(f"Could not save {args.output}")

    height, width = frame.shape[:2]
    print(f"Saved {args.output} ({width}x{height}) from monitor {args.monitor}")

    if looks_black(frame):
        print(
            "Warning: the screenshot is almost entirely black. If RDR2 is in "
            "exclusive fullscreen, switch it to borderless windowed and try again."
        )


if __name__ == "__main__":
    main()