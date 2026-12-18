# Changelog

Notable changes to this project. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed
- Restructured into an installable package, `rdr2_advisor`, with `engine` and `vision` subpackages, a `scripts/` folder for developer tools and a `data/` folder for labels and screenshots.
- `pyproject.toml` replaces `requirements.txt`. Install with `pip install -e ".[dev]"`.
- The command-line advisor runs with `rdr2-advisor` or `python -m rdr2_advisor` (replaces `python main.py`).
- Tests run with pytest and are grouped into `tests/engine` and `tests/vision`. CI also runs the recognizer evaluation.

## [1.1.0]

### Added
- Screen capture, saved screen regions, rank and suit glyph recognition that abstains instead of guessing, an evaluation tool with dev and test splits, a synthetic stress test and a template saver.
- CI on Windows and an MIT license.

## [1.0.0]

### Added
- Interactive command-line advisor: hand evaluation, Monte Carlo equity, pot odds and recommendations.
