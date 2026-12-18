"""Where the project's files live.

The templates and regions.json ship inside the package. Evaluation data
(labels, screenshots, crops) lives in the repo's data/ folder, which only
exists in a source checkout.
"""
from pathlib import Path


PACKAGE_DIR = Path(__file__).resolve().parent
REPO_DIR = PACKAGE_DIR.parent

TEMPLATE_DIR = PACKAGE_DIR / "vision" / "templates"
CARD_TEMPLATE_DIR = TEMPLATE_DIR / "community"
GLYPH_TEMPLATE_DIR = TEMPLATE_DIR / "glyphs"

DATA_DIR = REPO_DIR / "data"
LABELS_PATH = DATA_DIR / "labels.csv"
SCREENSHOT_DIR = DATA_DIR / "screenshots"
EVAL_DIR = DATA_DIR / "eval"
CROP_DIR = DATA_DIR / "card_crops"
