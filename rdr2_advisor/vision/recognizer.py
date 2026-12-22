"""
Read one community-card slot as a card, a card back, empty, or unknown.

A slot is read as exactly one of:

    card     the rank and the suit were both recognized, each with a high
             score and a clear margin over the next best template
    back     a face-down card (blue, and it matches the card-back template)
    empty    the whole row is missing (HUD hidden, nothing but scene behind it)
    unknown  something is there, or one slot shows no card, but it is
             unfamiliar or unclear: ask the user

A card code is only ever returned when both parts pass. Anything else is an
honest "I can't tell", with a short reason the app can show. A single slot
never claims to be empty on its own: a damaged or dimmed card must prompt a
question, not be silently ignored, so "empty" is only used when all five slots
show no card at once.
"""
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from rdr2_advisor.vision.glyphs import extract_glyphs, normalize_slot
from rdr2_advisor.vision.matching import (
    GLYPH_TEMPLATE_DIR,
    load_glyph_templates,
    match_rank,
    match_suit
)
from rdr2_advisor.vision.regions import crop_community_slots, split_slots


CARD_DIR = Path(__file__).parent / "templates" / "community"

CARD = "card"
BACK = "back"
EMPTY = "empty"
UNKNOWN = "unknown"

# A card back is blue and matches the back template.
BACK_MIN_BLUE_SHARE = 0.40
BACK_MIN_SCORE = 0.70

# Cream paper covers most of a face-up card (about 80%) and almost none of a
# back or of the scene behind a hidden HUD.
NO_CARD_MAX_PAPER_SHARE = 0.30
NO_CARD_DETAIL = "no card visible"


@dataclass(frozen=True)
class Templates:
    rank: dict
    suit: dict
    back: np.ndarray | None     # normalized card-back image, if available


@dataclass(frozen=True)
class SlotResult:
    status: str                 # CARD, BACK, EMPTY or UNKNOWN
    card: str | None            # such as "QD" or "10S"; only set when status is CARD
    confidence: float           # weakest score behind the answer (0 when unknown)
    detail: str                 # short reason, handy for the UI and for debugging
    color: str | None = None    # "red" or "black" when it could be read (a hint only)


def load_templates(glyph_folder=GLYPH_TEMPLATE_DIR, card_folder=CARD_DIR):
    glyphs = load_glyph_templates(glyph_folder)
    back_image = cv2.imread(str(Path(card_folder) / "BACK.png"))
    back = normalize_slot(back_image) if back_image is not None else None

    return Templates(rank=glyphs["rank"], suit=glyphs["suit"], back=back)


def blue_share(slot):
    """Share of pixels that are clearly more blue than red."""
    pixels = slot.astype(np.int16)

    return float((pixels[:, :, 0] > pixels[:, :, 2] + 40).mean())


def paper_share(slot):
    """Share of the card interior that is cream paper."""
    interior = slot[12:-12, 8:-8].astype(np.int16)
    spread = interior.max(axis=2) - interior.min(axis=2)
    paper = (interior.min(axis=2) > 180) & (spread < 45)

    return float(paper.mean())


def back_score(slot, back_template):
    """How closely a slot matches the card-back image (about -1 to 1)."""
    score = cv2.matchTemplate(slot, back_template, cv2.TM_CCOEFF_NORMED)[0, 0]

    return float(score) if np.isfinite(score) else 0.0


def read_non_card(slot, back_template):
    """Return a result for a face-down card or a slot with no card, else None.

    slot must already be normalized. Every reader shares this check, so they only
    have to deal with face-up cards.
    """
    if back_template is not None and blue_share(slot) >= BACK_MIN_BLUE_SHARE:
        score = back_score(slot, back_template)

        if score >= BACK_MIN_SCORE:
            return SlotResult(BACK, None, score, "face-down card")

    if paper_share(slot) < NO_CARD_MAX_PAPER_SHARE:
        return SlotResult(UNKNOWN, None, 0.0, NO_CARD_DETAIL)

    return None


def recognize_slot(slot, templates):
    """Read one slot (a BGR image, any size) and return a SlotResult."""
    slot = normalize_slot(slot)
    result = read_non_card(slot, templates.back)

    if result is not None:
        return result

    glyphs = extract_glyphs(slot)
    rank = match_rank(glyphs, templates.rank)
    suit = match_suit(glyphs, templates.suit)

    problems = []

    if not rank.accepted:
        problems.append(
            f"rank unclear (best {rank.label} {rank.score:.2f}, "
            f"next {rank.runner_up_label} {rank.runner_up_score:.2f})"
        )

    if suit.color is None:
        problems.append("suit color unclear")
    elif not suit.match.accepted:
        if suit.match.label is None:
            problems.append(f"no known {suit.color} suit shapes yet")
        else:
            problems.append(
                f"{suit.color} suit shape not recognized "
                f"(best {suit.match.label} {suit.match.score:.2f})"
            )

    if problems:
        return SlotResult(UNKNOWN, None, 0.0, "; ".join(problems), suit.color)

    code = f"{rank.label}{suit.match.label}"
    confidence = min(rank.score, suit.match.score)

    return SlotResult(CARD, code, confidence, f"{code} read from rank and suit", suit.color)


def recognize_slots(slots, templates):
    """Read a whole row of slots. If none of them shows a card, the HUD is hidden."""
    results = [recognize_slot(slot, templates) for slot in slots]

    if results and all(result.detail == NO_CARD_DETAIL for result in results):
        return [SlotResult(EMPTY, None, 0.0, "HUD not visible") for _ in results]

    return results


def recognize_row(row, templates):
    """Read a community row that is already cropped (five slots side by side)."""
    return recognize_slots(split_slots(row), templates)


def recognize_board(image, regions, templates):
    """Read the five community slots from a full screenshot."""
    return recognize_slots(crop_community_slots(image, regions), templates)
