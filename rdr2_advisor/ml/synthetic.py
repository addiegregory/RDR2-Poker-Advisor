"""
Draw synthetic community cards to train the CNN reader on.

The project has screenshots of only a few real cards, so the network learns
from drawings instead: a rank from a random typeface above a suit symbol, on
cream paper, in the same place the game puts them. Every card is then damaged
the way a capture might be.

No pixels from the game are used here. That is deliberate: it leaves every
real card as test data the network has never seen.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from rdr2_advisor.ml.fonts import FONT_DIR, font_paths, load_manifest, local_path
from rdr2_advisor.vision.glyphs import RANKS, SLOT_HEIGHT, SLOT_WIDTH, SUITS
from rdr2_advisor.vision.stress import perturb


SUIT_SYMBOLS = {"H": "\u2665", "D": "\u2666", "C": "\u2663", "S": "\u2660"}
RED_SUIT_CODES = ("H", "D")

GLYPH_HEIGHT = 144          # library masks are drawn this tall, then shrunk
FONT_SIZE = 220
WEIGHTS_PER_FONT = 3        # for variable fonts: thin to heavy
SHAPES_PER_SUIT = 60        # randomly drawn symbols, on top of the font ones

# Between the stress test's mild and harsh levels.
TRAIN_DAMAGE = {
    "angle": 3.0, "scale": 0.06, "shift": 3.5, "gain": 0.25, "offset": 18.0,
    "blur": 1.2, "noise": 14.0, "resize": (0.4, 1.0), "cover": 0.12
}


@dataclass(frozen=True)
class GlyphLibrary:
    ranks: dict             # rank -> list of uint8 masks, one per typeface and weight
    suits: dict             # suit -> list of uint8 masks


def trim(mask):
    """Cut a mask down to its ink and scale it to GLYPH_HEIGHT."""
    rows = np.flatnonzero(mask.max(axis=1) > 40)
    columns = np.flatnonzero(mask.max(axis=0) > 40)

    if rows.size == 0 or columns.size == 0:
        return None

    mask = mask[rows[0]:rows[-1] + 1, columns[0]:columns[-1] + 1]
    width = max(1, round(mask.shape[1] * GLYPH_HEIGHT / mask.shape[0]))

    return cv2.resize(mask, (width, GLYPH_HEIGHT), interpolation=cv2.INTER_AREA)


def draw_text(font, text):
    """Draw text with a PIL font and return its trimmed mask."""
    image = Image.new("L", (FONT_SIZE * 4, FONT_SIZE * 3), 0)
    ImageDraw.Draw(image).text((FONT_SIZE // 2, FONT_SIZE // 2), text, font=font, fill=255)

    return trim(np.asarray(image))


def load_font_weights(path):
    """Return the font at several weights when it is variable, else just once."""
    font = ImageFont.truetype(str(path), FONT_SIZE)

    try:
        axes = font.get_variation_axes()
    except OSError:
        return [font]

    fonts = []

    for step in np.linspace(0, 1, WEIGHTS_PER_FONT):
        font = ImageFont.truetype(str(path), FONT_SIZE)
        font.set_variation_by_axes([
            axis["minimum"] + step * (axis["maximum"] - axis["minimum"]) for axis in axes
        ])
        fonts.append(font)

    return fonts


def curve(points, steps=24):
    """Sample a cubic Bezier curve given its four control points."""
    t = np.linspace(0, 1, steps)[:, None]
    a, b, c, d = np.asarray(points, dtype=np.float64)

    return (1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * b + 3 * (1 - t) * t ** 2 * c + t ** 3 * d


def mirrored(half):
    """Close a right-hand outline (top to bottom) with its mirror image."""
    left = half[::-1] * (-1, 1)

    return np.vstack([half, left])


def draw_suit(suit, rng):
    """Draw one suit symbol with random proportions and return its mask."""
    size = 400
    canvas = np.zeros((size, size), np.uint8)

    def fill(outline):
        points = np.round(np.asarray(outline) * 150 + size / 2).astype(np.int32)
        cv2.fillPoly(canvas, [points], 255)

    def stem(top, spread):
        foot = rng.uniform(0.9, 1.1)
        neck = rng.uniform(0.03, 0.09)
        half = curve([(neck, top), (neck, foot * 0.7), (spread * 0.5, foot), (spread, foot)])
        fill(mirrored(half))

    if suit == "D":
        width, bend = rng.uniform(0.6, 0.95), rng.uniform(0.0, 0.35)
        inner = width * (0.5 - bend / 2)
        upper = curve([(0, -1), (inner * 0.6, -0.5 + bend * 0.2), (inner, -0.3 + bend * 0.2), (width, 0)])
        lower = upper[::-1] * (1, -1)
        fill(mirrored(np.vstack([upper, lower])))

    elif suit == "H":
        width, dip = rng.uniform(0.85, 1.05), rng.uniform(-0.65, -0.4)
        lobe = curve([(0, dip), (width * 0.25, -1.15), (width * 1.1, -1.05), (width, -0.3)])
        point = curve([(width, -0.3), (width * 0.9, 0.2), (width * 0.3, 0.5), (0, 1)])
        fill(mirrored(np.vstack([lobe, point])))

    elif suit == "S":
        width, base = rng.uniform(0.8, 1.0), rng.uniform(0.45, 0.65)
        side = curve([(0, -1), (width * 0.3, -0.55), (width, -0.25), (width, 0.2)])
        lobe = curve([(width, 0.2), (width, base + 0.25), (width * 0.35, base + 0.2), (0, base - 0.1)])
        fill(mirrored(np.vstack([side, lobe])))
        stem(0.2, rng.choice([rng.uniform(0.06, 0.12), rng.uniform(0.25, 0.5)]))

    else:
        radius = rng.uniform(0.4, 0.5)
        apart, low = rng.uniform(0.44, 0.56), rng.uniform(0.18, 0.32)

        for x, y in ((0, -0.95 + radius), (-apart, low), (apart, low)):
            center = (round(x * 150 + size / 2), round(y * 150 + size / 2))
            cv2.circle(canvas, center, round(radius * 150), 255, -1)

        fill([(-0.2, -0.1), (0.2, -0.1), (0.2, low + 0.1), (-0.2, low + 0.1)])
        stem(0.1, rng.choice([rng.uniform(0.06, 0.12), rng.uniform(0.25, 0.5)]))

    return trim(canvas)


def build_library(split, seed=0, folder=FONT_DIR):
    """Draw every rank in every typeface of a split, plus a set of suit symbols."""
    rng = np.random.default_rng([seed, ("train", "val", "test").index(split)])
    ranks = {rank: [] for rank in RANKS}
    suits = {suit: [draw_suit(suit, rng) for _ in range(SHAPES_PER_SUIT)] for suit in SUITS}

    for path in font_paths(split, folder):
        for font in load_font_weights(path):
            for rank in RANKS:
                mask = draw_text(font, rank)

                if mask is not None:
                    ranks[rank].append(mask)

    # The symbol font is shared by every split; only the drawn shapes differ.
    for name in load_manifest()["symbols"]:
        font = ImageFont.truetype(str(local_path(name, folder)), FONT_SIZE)

        for suit, symbol in SUIT_SYMBOLS.items():
            suits[suit].extend([draw_text(font, symbol)] * 5)

    return GlyphLibrary(ranks, suits)


def paste(alpha, mask, center_x, center_y, height, width):
    """Shrink a glyph mask and place it on the slot's ink layer."""
    glyph = cv2.resize(mask, (width, height), interpolation=cv2.INTER_AREA)
    left = int(np.clip(round(center_x - width / 2), 0, SLOT_WIDTH - width))
    top = int(np.clip(round(center_y - height / 2), 0, SLOT_HEIGHT - height))
    window = alpha[top:top + height, left:left + width]
    np.maximum(window, glyph, out=window)


def draw_card(rank_mask, suit_mask, red, rng):
    """Compose one clean card (BGR uint8, slot-sized) from two glyph masks."""
    alpha = np.zeros((SLOT_HEIGHT, SLOT_WIDTH), np.uint8)
    middle = rng.uniform(45, 52)

    height = int(rng.integers(38, 56))
    natural = rank_mask.shape[1] * height / rank_mask.shape[0]
    width = int(np.clip(natural * rng.uniform(0.6, 1.2), 9, 66))
    paste(alpha, rank_mask, middle + rng.normal(0, 1), rng.uniform(46, 53), height, width)

    height = int(rng.integers(29, 44))
    natural = suit_mask.shape[1] * height / suit_mask.shape[0]
    width = int(np.clip(natural * rng.uniform(0.8, 1.15), 12, 46))
    paste(alpha, suit_mask, middle + rng.normal(0, 1), rng.uniform(101, 109), height, width)

    # Worn ink: blotches where the paper shows through.
    ink = alpha.astype(np.float32) / 255

    if rng.random() < 0.3:
        blotches = cv2.resize(
            rng.random((18, 13), dtype=np.float32), (SLOT_WIDTH, SLOT_HEIGHT),
            interpolation=cv2.INTER_CUBIC
        )
        ink *= np.clip((blotches - rng.uniform(0.0, 0.2)) * 6, 0.35, 1)

    if red:
        ink_color = rng.uniform((25, 20, 130), (75, 65, 200))
    else:
        ink_color = np.full(3, rng.uniform(12, 60)) + rng.normal(0, 4, 3)

    paper = np.array((226, 238, 245), np.float32) + rng.uniform(-14, 9)
    paper = paper + rng.normal(0, 4, 3)
    scene = rng.uniform(0, 70, 3)

    image = np.empty((SLOT_HEIGHT, SLOT_WIDTH, 3), np.float32)
    image[:] = scene
    left, right = rng.uniform(3, 8), rng.uniform(88, 94)
    card = np.zeros((SLOT_HEIGHT, SLOT_WIDTH), np.uint8)
    cv2.rectangle(card, (round(left), 8), (round(right), 133), 255, -1)
    image[card > 0] = paper
    image += ink[:, :, None] * (ink_color - image)

    return np.clip(image, 0, 255).astype(np.uint8)


def sample_cards(library, count, rng, damage=TRAIN_DAMAGE):
    """Return (images, rank indexes, suit indexes) for `count` random cards."""
    images = np.empty((count, SLOT_HEIGHT, SLOT_WIDTH, 3), np.uint8)
    ranks = rng.integers(len(RANKS), size=count)
    suits = rng.integers(len(SUITS), size=count)

    for i in range(count):
        rank, suit = RANKS[ranks[i]], SUITS[suits[i]]
        rank_masks, suit_masks = library.ranks[rank], library.suits[suit]
        image = draw_card(
            rank_masks[int(rng.integers(len(rank_masks)))],
            suit_masks[int(rng.integers(len(suit_masks)))],
            suit in RED_SUIT_CODES,
            rng
        )
        images[i] = perturb(image, rng, damage) if damage else image

    return images, ranks, suits
