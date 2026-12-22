"""
Draw the machine learning figures for the README from the saved reports.

    python scripts/make_ml_figures.py
"""
import json

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from rdr2_advisor.ml.calibration import CARD_CODES
from rdr2_advisor.ml.hole_cards import load_hole_cards
from rdr2_advisor.ml.reader import CnnReader
from rdr2_advisor.ml.synthetic import build_library, sample_cards
from rdr2_advisor.paths import CARD_TEMPLATE_DIR, REPO_DIR, SCREENSHOT_DIR
from rdr2_advisor.vision.glyphs import normalize_slot
from rdr2_advisor.vision.recognizer import load_templates


IMAGES = REPO_DIR / "docs" / "images"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
READ, ASKED, WRONG = "#257de0", "#c9c9c9", "#dc3c3d"
SHOWN = ("QD", "10S", "7S", "6D", "8S")


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "figure.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False
    })


def synthetic_to_real():
    """Drawn training cards above the real cards and what the network read."""
    drawn, _, _ = sample_cards(build_library("train"), 7, np.random.default_rng(12))
    reader = CnnReader(load_templates().back)
    real = [(code, normalize_slot(cv2.imread(str(CARD_TEMPLATE_DIR / f"{code}.png")))) for code in SHOWN]
    hole = {code: slot for _, code, slot in reversed(load_hole_cards(SCREENSHOT_DIR))}
    real += [(code, hole[code]) for code in ("4S", "2C")]
    figure, axes = plt.subplots(2, 7, figsize=(10, 5.1))
    figure.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.08, wspace=0.12, hspace=0.42)
    symbols = {"H": "\u2665", "D": "\u2666", "C": "\u2663", "S": "\u2660"}

    for axis, image in zip(axes[0], drawn):
        axis.imshow(image[:, :, ::-1])

    for axis, (code, slot) in zip(axes[1], real):
        row = reader.probabilities(slot[None])[0]
        best = CARD_CODES[int(row.argmax())]
        axis.imshow(slot[:, :, ::-1])
        axis.set_xlabel(f"read as {best[:-1]}{symbols[best[-1]]}\n{np.floor(row.max() * 1000) / 10:.1f}% sure", color=INK, fontsize=10)

    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])

        for spine in axis.spines.values():
            spine.set_visible(False)

    figure.text(0.02, 0.93, "Trained only on drawings like these", fontsize=12, weight="bold")
    figure.text(0.02, 0.475, "Tested on real game cards it had never seen", fontsize=12, weight="bold")
    figure.savefig(IMAGES / "synthetic-to-real.png", dpi=110)


def reader_results():
    """Outcomes under damage for both readers, and the risk-coverage curve."""
    report = json.loads((REPO_DIR / "reports" / "card_benchmark.json").read_text(encoding="utf-8"))
    figure, (bars, curve) = plt.subplots(1, 2, figsize=(10, 3.9), width_ratios=(1.25, 1))
    figure.subplots_adjust(left=0.09, right=0.97, top=0.78, bottom=0.15, wspace=0.42)
    rows = [
        ("Mild damage", "Templates", "mild", "template", 4.2), ("", "CNN", "mild", "cnn", 3.3),
        ("Harsh damage", "Templates", "harsh", "template", 1.7), ("", "CNN", "harsh", "cnn", 0.8)
    ]

    for title, name, severity, reader, y in rows:
        tally, trials = report["stress"][severity][reader], report["stress"][severity]["trials"]
        read, asked, wrong = (100 * tally[key] / trials for key in ("correct", "unknown", "wrong"))
        bars.barh(y, read, 0.6, color=READ, edgecolor="white", linewidth=1.5)
        bars.barh(y, asked, 0.6, left=read, color=ASKED, edgecolor="white", linewidth=1.5)
        bars.barh(y, wrong, 0.6, left=read + asked, color=WRONG)
        inside = read > 15
        bars.text(
            read - 2 if inside else read + 2, y, f"{read:.0f}% read", va="center",
            ha="right" if inside else "left", color="white" if inside else INK
        )
        bars.text(102, y, f"{tally['wrong']} wrong", va="center", color=INK)
        bars.text(-2, y, name, va="center", ha="right", color=INK)

        if title:
            bars.text(0, y + 0.45, title, color=MUTED, fontsize=9)

    bars.set(xlim=(0, 100), ylim=(0.3, 5), yticks=[], xticks=[])
    bars.spines[["left", "bottom"]].set_visible(False)
    bars.set_title("Real cards, 2,000 damaged copies per level", loc="left", weight="bold", fontsize=11, pad=24)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in (READ, ASKED, WRONG)]
    bars.legend(
        handles, ("read correctly", "asked the user", "wrong"), loc="lower left", ncols=3,
        bbox_to_anchor=(-0.01, 0.98), frameon=False, fontsize=9, handlelength=1, handleheight=1
    )

    test = report["test_typefaces"]
    coverage, risk = (np.array(column) * 100 for column in zip(*test["risk_coverage"]))
    curve.plot(coverage, risk, color=READ, linewidth=2)
    x, y = 100 * test["answered"], 100 * test["error_rate_when_answering"]
    curve.plot(x, y, "o", color=READ, markersize=9, markeredgecolor="white", markeredgewidth=2)
    curve.annotate(
        f"chosen threshold: answers {x:.0f}%\nof cards, {y:.2f}% of them wrong", (x, y), (34, 1.05),
        color=INK, fontsize=9, arrowprops={"arrowstyle": "-", "color": MUTED, "shrinkB": 6}
    )
    curve.set(xlim=(0, 101), ylim=(0, None), xlabel="cards answered (%)")
    curve.text(0, 1.04, "share of answers that are wrong (%)", transform=curve.transAxes, color=MUTED, fontsize=9)
    curve.grid(axis="y", color=GRID, linewidth=0.8)
    curve.set_axisbelow(True)
    curve.tick_params(length=0)
    curve.set_title("Asking keeps errors low (new typefaces)", loc="left", weight="bold", fontsize=11, pad=24)
    figure.savefig(IMAGES / "card-reader-results.png", dpi=110)


if __name__ == "__main__":
    style()
    synthetic_to_real()
    reader_results()
    print(f"Saved figures to {IMAGES}")
