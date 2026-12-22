"""
Synthetic stress test for the recognizer.

Takes slot images of known cards and damages them in ways a real capture could
(shifts, scaling, brightness changes, noise, blur, a patch covering part of the
card), then checks what the recognizer says. The one thing that must never
happen is a confident wrong card.

Two severities:

    mild   what a real capture might do: a pixel or two of misalignment, a
           little noise or blur, a slightly different resolution. Most slots
           should still be read correctly.
    harsh  things the matcher is not built for (big brightness changes, a patch
           covering the card). It should abstain, not guess.

This is NOT held-out accuracy on new hands; it only probes how the abstain-
instead-of-guess rules behave under damage.
"""
import cv2
import numpy as np

from rdr2_advisor.vision.glyphs import SLOT_HEIGHT, SLOT_WIDTH, normalize_slot
from rdr2_advisor.vision.recognizer import BACK, CARD, UNKNOWN, recognize_slot


COVER_COLORS = ((235, 240, 245), (30, 30, 30), (60, 60, 200), (200, 80, 40))


MILD = {
    "angle": 1.0, "scale": 0.03, "shift": 2.0, "gain": 0.08, "offset": 8.0,
    "blur": 0.8, "noise": 6.0, "resize": (0.6, 1.0), "cover": 0.0
}

HARSH = {
    "angle": 3.0, "scale": 0.08, "shift": 4.0, "gain": 0.4, "offset": 20.0,
    "blur": 1.2, "noise": 20.0, "resize": (0.4, 1.0), "cover": 0.5
}

SEVERITIES = {"mild": MILD, "harsh": HARSH}


def perturb(slot, rng, severity="mild"):
    """Return a damaged copy of a slot image. rng is a numpy Generator.

    severity is a name from SEVERITIES or a dict with the same keys.
    """
    level = severity if isinstance(severity, dict) else SEVERITIES[severity]
    image = normalize_slot(slot).copy()

    # Misalignment: a little rotation, scale and shift.
    angle = rng.uniform(-level["angle"], level["angle"])
    scale = 1 + rng.uniform(-level["scale"], level["scale"])
    shift_x, shift_y = rng.uniform(-level["shift"], level["shift"], size=2)
    matrix = cv2.getRotationMatrix2D((SLOT_WIDTH / 2, SLOT_HEIGHT / 2), angle, scale)
    matrix[:, 2] += (shift_x, shift_y)
    image = cv2.warpAffine(
        image, matrix, (SLOT_WIDTH, SLOT_HEIGHT), borderMode=cv2.BORDER_REPLICATE
    )

    # A different capture resolution: shrink, then blow back up.
    if rng.random() < 0.5:
        factor = rng.uniform(*level["resize"])
        small = cv2.resize(
            image, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA
        )
        image = cv2.resize(small, (SLOT_WIDTH, SLOT_HEIGHT), interpolation=cv2.INTER_LINEAR)

    # Brightness, blur and noise.
    gain = 1 + rng.uniform(-level["gain"], level["gain"])
    offset = rng.uniform(-level["offset"], level["offset"])
    image = np.clip(image.astype(np.float32) * gain + offset, 0, 255)

    if rng.random() < 0.5:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(0.3, level["blur"] + 0.3))

    image = image + rng.normal(0, rng.uniform(0, level["noise"]), size=image.shape)
    image = np.clip(image, 0, 255).astype(np.uint8)

    # Sometimes cover part of the card with a patch.
    if rng.random() < level["cover"]:
        width = int(rng.uniform(0.10, 0.45) * SLOT_WIDTH)
        height = int(rng.uniform(0.10, 0.35) * SLOT_HEIGHT)
        left = int(rng.integers(0, SLOT_WIDTH - width))
        top = int(rng.integers(0, SLOT_HEIGHT - height))
        color = COVER_COLORS[int(rng.integers(len(COVER_COLORS)))]
        image[top:top + height, left:left + width] = color

    return image


def stress_test(cards, templates, count, seed=0, severity="mild"):
    """Damage each known card `count` times and tally what the recognizer says.
    (a slot judged "empty" never happens here: slots are read one at a time)

    cards maps a label ("QD", "BACK") to its slot image. Returns a dict with
    correct / unknown / wrong counts and a list of the wrong cases.
    """
    rng = np.random.default_rng(seed)
    tally = {"correct": 0, "unknown": 0, "wrong": 0, "wrong_cases": []}

    for label, slot in cards.items():
        for _ in range(count):
            damaged = perturb(slot, rng, severity)
            result = recognize_slot(damaged, templates)

            if result.status == UNKNOWN:
                tally["unknown"] += 1
            elif label == "BACK" and result.status == BACK:
                tally["correct"] += 1
            elif label != "BACK" and result.status == CARD and result.card == label:
                tally["correct"] += 1
            else:
                tally["wrong"] += 1
                tally["wrong_cases"].append((label, result.status, result.card))

    return tally
