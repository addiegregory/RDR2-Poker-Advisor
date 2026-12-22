"""
Fetch the open-licensed fonts that the synthetic cards are drawn with.

    python -m rdr2_advisor.ml.fonts

fonts.json pins one Google Fonts commit and splits the font families into
train, val and test. No family appears in two splits, so a val or test score
always measures reading a typeface the model has never seen. The files land in
data/fonts, which git ignores: they can always be downloaded again.
"""
import json
import sys
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen

from rdr2_advisor.paths import DATA_DIR


MANIFEST_PATH = Path(__file__).parent / "fonts.json"
FONT_DIR = DATA_DIR / "fonts"
SPLITS = ("train", "val", "test")


def load_manifest(path=MANIFEST_PATH):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def local_path(font, folder=FONT_DIR):
    return Path(folder) / Path(font).name


def font_paths(split, folder=FONT_DIR):
    """Return the downloaded font files for one split."""
    paths = [local_path(font, folder) for font in load_manifest()[split]]
    missing = [path.name for path in paths if not path.exists()]

    if missing:
        raise FileNotFoundError(
            f"{len(missing)} fonts are missing. Run: python -m rdr2_advisor.ml.fonts"
        )

    return paths


def download(folder=FONT_DIR):
    """Download every font that is not already on disk. Returns how many were new."""
    manifest = load_manifest()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    new = 0

    for split in (*SPLITS, "symbols"):
        for font in manifest[split]:
            target = local_path(font, folder)

            if target.exists():
                continue

            url = f"{manifest['source']}/{manifest['commit']}/{quote(font)}"

            with urlopen(url, timeout=60) as response:
                data = response.read()

            target.write_bytes(data)
            new += 1

    return new


def main():
    try:
        new = download()
    except OSError as error:
        sys.exit(f"Could not download the fonts: {error}")

    print(f"Fonts ready in {FONT_DIR} ({new} downloaded)")


if __name__ == "__main__":
    main()
