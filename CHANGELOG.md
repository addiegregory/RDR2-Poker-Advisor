# Changelog

Notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.2.0]

### Added
- CNN card reader for all 52 cards, trained only on synthetic cards, with temperature scaling, a risk-controlled abstention threshold, conformal shortlists, and ONNX and int8 exports.
- Benchmark of the CNN against the template matcher, and a check across training seeds.
- `engine/fast_equity.py`: vectorized Monte Carlo equity with error bars, plus exact heads-up equity from the flop on.
- Neural equity model distilled from the simulator.
- Correction logging, so cards fixed by the user become training data.
- Run tracking (JSON, and MLflow when installed), a DVC pipeline and a model card.

### Changed
- Restructured into an installable package, `rdr2_advisor`, with `engine` and `vision` subpackages, a `scripts/` folder for developer tools and a `data/` folder for labels and screenshots.
- `pyproject.toml` replaces `requirements.txt`. Install with `pip install -e ".[dev]"`.
- The command-line advisor runs with `rdr2-advisor` or `python -m rdr2_advisor` (replaces `python main.py`).
- Tests run with pytest and are grouped into `tests/engine` and `tests/vision`. CI also runs the recognizer evaluation.
- Both readers share the check for face-down and missing cards.

## [1.1.0]

### Added
- Screen capture, saved screen regions, rank and suit glyph recognition that abstains instead of guessing, an evaluation tool with dev and test splits, a synthetic stress test and a template saver.
- CI on Windows and an MIT license.

## [1.0.0]

### Added
- Interactive command-line advisor: hand evaluation, Monte Carlo equity, pot odds and recommendations.
