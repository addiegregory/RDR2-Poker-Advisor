# Poker Vision & Decision Engine

[![Tests](https://github.com/addiegregory/RDR2-Poker-Advisor/actions/workflows/tests.yml/badge.svg)](https://github.com/addiegregory/RDR2-Poker-Advisor/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776ab)
[![Release](https://img.shields.io/github/v/release/addiegregory/RDR2-Poker-Advisor)](https://github.com/addiegregory/RDR2-Poker-Advisor/releases)
[![License: MIT](https://img.shields.io/badge/license-MIT-2ea44f)](LICENSE)

**Poker decision support for *Red Dead Redemption 2*: a neural network that reads the cards after training only on synthetic ones, and a Monte Carlo equity engine that recommends an action. When the reader isn't sure, it asks instead of guessing.**

The card reader and the advisor work on their own today. The planned desktop app connects them.

<p align="center">
  <img src="docs/images/synthetic-to-real.png" alt="Top row: seven synthetic training cards with varied typefaces, colors and blur. Bottom row: seven real game cards, each read correctly by the network with at least 98 percent confidence." width="760">
</p>

## Highlights

- **A CNN trained without a single real card.** A PyTorch network learned from 420,000 drawn cards and then read all seven different real cards available correctly, including two from the player's own hand in another card design.
- **Confidence you can act on.** Temperature scaling, a risk-controlled abstention threshold and conformal shortlists decide when to answer and when to ask. The [model card](docs/model-card.md) reports where those guarantees hold and where they fall short.
- **A template-matching baseline that abstains.** It reads the community cards from the game's HUD and returns a card only when both its rank and its suit match clearly. Anything unclear comes back as "unknown", so the app asks rather than advising on a wrong card. In 14,400 synthetic damaged-card trials it made 0 confident errors.
- **A Monte Carlo equity engine, now about 380 times faster.** It simulates unknown opponent hands and board cards against 1 to 5 opponents, then weighs your equity against the pot odds. The vectorized version matches the original evaluator and the known count of every five-card hand.
- **A neural equity model.** Distilled from three million simulated situations, it is within 0.66 percentage points on average and answers in under 0.1 ms.
- **Evaluation built in.** One command scores the reader on labeled screenshots, with separate dev and held-out splits and a seeded stress test. CI runs it on every push, so a confident misread fails the build.
- **Tested and packaged.** 166 tests, run on Windows on every push (two that need PyTorch are skipped there). The project installs as a Python package with a command-line entry point.

## Status

| Version | What it does | State |
|---|---|---|
| v1.0.0 | Command-line advisor: type in the cards and bets, get a recommendation | Released |
| v1.1.0 | Card reader for the community cards, plus the evaluation tool | Released |
| v1.2 | CNN card reader with calibrated confidence, faster simulation with error bars, neural equity model | Released |
| v2.0 | Desktop panel: press a hotkey, check the scanned cards, click Analyze | Planned |

The full plan lives in the [milestones](https://github.com/addiegregory/RDR2-Poker-Advisor/milestones).

## How It Works

```mermaid
flowchart LR
    S[Screenshot] --> C[Crop saved regions]
    C --> L[Five slots]
    L --> B{Blue card back?}
    B -- yes --> N[Not dealt]
    B -- no --> M[Rank and suit ink masks]
    M --> T{Both match clearly?}
    T -- yes --> K[Card]
    T -- no --> U["Unknown: ask the user"]
    K -.-> E
    U -.-> E
    I[Cards and bets typed in] --> E[Monte Carlo equity]
    E --> P[Pot odds and recommendation]
```

Solid arrows work today. The dashed arrows are the v2.0 desktop panel, which will feed the scanned cards into the advisor.

### Reading the cards with templates

<p align="center">
  <img src="docs/images/card-reader.png" alt="The card reader on a real screenshot: the community row is cropped, split into five slots, the rank and suit of each card are cut out as ink masks, and four cards plus one face-down card are read." width="720">
</p>

1. **Capture.** Grab one screenshot of the monitor, with RDR2 in borderless windowed mode.
2. **Crop.** Cut out the community-card row using boxes saved as fractions of the screen size, so they are not tied to hard-coded pixels.
3. **Split.** Divide the row into five slots and resize each to a standard size.
4. **Extract.** Cut out the rank and the suit as ink masks (anything dark or clearly red on the cream card). Red or black is read from the ink color.
5. **Match.** Compare each mask with known templates, allowing a pixel or two of misalignment. A card is accepted only when both the rank and the suit score high and clearly beat the runner-up. A blue back means the card is not dealt yet. Everything else is "unknown".

### Reading the cards with a neural network

The template matcher needs a picture of every rank and suit first, and only 5 ranks and 2 suits have been captured so far. The CNN covers all 52 cards by learning from drawings instead:

1. **Draw.** Put a rank from one of 76 open-licensed typeface families above a suit symbol, on cream paper, where the game puts them. Vary the color, wear, blur, noise and alignment.
2. **Train.** One small network with a rank head and a suit head, on 30,000 new cards per epoch.
3. **Calibrate.** On typefaces it never trained on, fit the temperatures, pick the abstention threshold and build the shortlist rule.
4. **Export.** ONNX for the app, plus an int8 version that is 4 times smaller and 2 times faster.

It returns the same result type as the template matcher, so either one can sit behind the desktop panel. When someone corrects a card, `ml/corrections.py` saves the crop as new training data.

<p align="center">
  <img src="docs/images/card-reader-results.png" alt="Left: with mild damage the template matcher reads 84 percent of real cards and the CNN reads 100 percent; with harsh damage 4 percent against 66 percent, with one CNN error in 2,000. Right: answering 94 percent of cards in unseen typefaces keeps wrong answers at 0.26 percent." width="760">
</p>

### Why match symbols instead of whole cards

<p align="center">
  <img src="docs/images/whole-card-vs-symbols.png" alt="Two similarity grids for the five known cards. Whole-card matching scores different cards 0.82 to 0.96 alike; rank-symbol matching scores them 0.12 to 0.77." width="720">
</p>

Most of a card is blank paper, so whole-card templates scored different cards 0.82 to 0.96 alike. With scores that close, an unseen card could pass for a known one. Comparing just the rank symbols spreads different cards out to 0.12 to 0.77, which leaves a clear margin for saying "unknown". It also means 17 templates (13 ranks and 4 suits) cover the whole deck instead of 52.

### Computing the advice

- **Equity.** The engine removes the known cards from a deck, deals random hands to each opponent and fills in the missing board cards, then finds everyone's best five-card hand. It repeats this 5,000 times by default, splitting ties, to estimate your share of the pot.
- **Pot odds.** The equity you need to call is the call amount divided by the pot plus the call.
- **Recommendation.** Fold when your equity is below what you need; call when it is above; raise at 70% equity or more (65% when checking is free); call all-in when the call covers your whole stack. These thresholds are heuristics, and the planned v2.1 simulator will test them.

## Results

**Same damaged copies of the real cards, both readers** (2,000 per level, seed 0)

| | Read correctly | Asked | Wrong |
|---|---|---|---|
| Templates, mild damage | 1,689 | 311 | 0 |
| CNN, mild damage | 2,000 | 0 | 0 |
| Templates, harsh damage | 76 | 1,924 | 0 |
| CNN, harsh damage | 1,317 | 682 | 1 |

The templates were cut from these same cards, which gives them a head start. The CNN had never seen them.

**Other results**

| Measurement | Result |
|---|---|
| CNN on 20,000 synthetic cards in unseen typefaces | 97.5% top guess; 0.26% wrong when it answers (94.3% of cards) |
| CNN on real hole-card corners | 8 of 8 views (2 different cards) |
| CNN trained three times with different seeds | All three read every real card view (13 of 13) |
| Neural equity model | 0.66 points average error; same recommendation as a 20,000-deal simulation 98.5% of the time |
| Held-out hands | Coming once new hands are captured |
| Tests | 166 |

The real-card evidence is seven different cards from one hand, so it shows that the approach transfers but does not measure accuracy across the deck. The stress test is synthetic damage, not real gameplay. Reproduce the numbers with:

```bash
py -m pip install -e ".[dev,ml]"
py -m rdr2_advisor.ml.fonts               # download the typefaces once
py -m rdr2_advisor.ml.benchmark_cards     # both readers side by side
py -m rdr2_advisor.vision.evaluate --stress 400
```

## Quick Start

Requires Windows and Python 3.12 or newer.

```bash
py -m venv .venv
.venv\Scripts\activate
py -m pip install -e ".[dev,onnx]"
rdr2-advisor
```

If the `rdr2-advisor` command isn't found, `py -m rdr2_advisor` does the same thing.

Enter cards as the rank followed by the suit's first letter, such as `AS`, `KH`, `10C` or `QD`. A session looks like this:

```text
Enter your two cards: AS KH
Enter community cards (leave blank pre-flop, or enter 3, 4, or 5): QS JC 4D
Enter the number of active opponents (1-5): 2
Enter the current pot: $0.24
Enter the amount required to call: $0.04
Enter your remaining money at the table: $2.32
Number of simulations [press Enter for 5000]:

Current hand: High Card
Win probability: 43.8%
Tie probability: 1.9%
Estimated equity: 44.8%
Required equity: 14.3%

Recommendation: Call
Confidence: Moderate
Reason: Your estimated equity is greater than the equity required to call.
```

Other commands:

```bash
py -m pytest                                          # run the tests
py -m rdr2_advisor.vision.capture --list              # list your monitors
py -m rdr2_advisor.vision.capture --delay 5 shot.png  # screenshot the game after 5 seconds
py -m rdr2_advisor.ml.reader shot.png                 # read the board with the CNN
py -m rdr2_advisor.vision.save_template shot.png 3 9H # teach the reader a new card from slot 3
```

## Project Structure

```text
rdr2_advisor/     the installable package
  engine/         cards, hand evaluation, Monte Carlo equity and advice
  vision/         screen capture, saved regions, template reading and evaluation
  ml/             synthetic data, CNN and equity training, calibration, ONNX inference
  cli.py          the command-line advisor
reports/          measured results for the CNN, the equity model and their speed
scripts/          developer tools: cropping, template building, seed checks and figures
data/             labels.csv, test screenshots and evaluation crops
tests/            engine/, vision/ and ml/ tests
docs/             model card and figures
dvc.yaml          the training pipeline: dvc repro
```

## Limitations

- The CNN covers the whole deck, but only seven different real cards have been available to test it.
- The template matcher knows 5 ranks (6, 7, 8, 10 and Q) and 2 suits (♦ and ♠) and asks about the rest.
- Your own two cards are typed in. The CNN can read them once their corners are located, and that locator isn't built yet.
- Screen regions are verified at 3840×1620 only.
- Opponents are modeled as random hands; their betting, position and style are not used yet.
- The reader and the advisor run separately until the v2.0 desktop panel connects them.

## Responsible Use

The tool only takes screenshots. It does not read game memory, inject code, or send any input to the game.

This is an independent educational project, not affiliated with or endorsed by Rockstar Games or Take-Two Interactive. The game images in this repository are a few screenshots used for testing.

## License

[MIT](LICENSE)
