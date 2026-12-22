# Model card

Two small networks ship with the project. Both run on a CPU through ONNX Runtime, without PyTorch. Every number below comes from a file in [`reports/`](../reports).

## Card reader

| | |
|---|---|
| Task | Read one community-card slot: 13-way rank and 4-way suit |
| Input | A 116×74 color crop of a normalized slot |
| Design | Four convolution blocks, one shared layer, two output heads; 704,769 parameters |
| Files | `card_reader.onnx` (2.8 MB), `card_reader_int8.onnx` (0.7 MB), `card_reader.json` (calibration settings) |
| Training data | 420,000 synthetic cards, drawn fresh each epoch from 76 open-licensed typeface families |
| Real cards used for training | None |

### How it was tested

The 108 typeface families are split into train (76), val (16) and test (16), and no family is in two splits. Val chose the best epoch and set the calibration. Test was only used for scoring.

The real cards are a separate test. The typefaces were picked to include slab and Western styles after looking at the game's cards, but no game pixels were used for training, calibration or model selection.

| Test | Result |
|---|---|
| 20,000 synthetic cards, unseen typefaces, top guess | 97.5% right |
| Same cards, after abstaining | 94.3% answered, 0.26% of the answers wrong |
| Labeled screenshots, 20 slots (5 different cards, plus card backs) | 20 right |
| Hole-card corners, 8 views (2 different cards, hand-marked positions) | 8 right |
| Real cards, mild damage, 2,000 copies | 2,000 right |
| Real cards, harsh damage, 2,000 copies | 1,317 right, 682 asked, 1 wrong |
| Calibration error, before and after temperature scaling | 1.26% and 0.90% |

Three training runs with different seeds agree (top guess, no abstaining, `reports/seeds.json`):

| | Seed 0 (shipped) | Seed 1 | Seed 2 |
|---|---|---|---|
| Unseen typefaces, 10,000 cards | 97.5% | 97.6% | 97.3% |
| Real cards, 5 board cards and 8 hole-card views | 13 of 13 | 13 of 13 | 13 of 13 |
| Real board cards, mild damage, 1,000 copies | 100% | 100% | 100% |
| Real board cards, harsh damage, 1,000 copies | 96.9% | 96.5% | 96.6% |

### When it answers and when it asks

The reader names a card only when its calibrated confidence is at least 0.945 and the suit agrees with the ink color, which is measured without the network. The threshold is the lowest one at which the error rate on the calibration cards is below 0.2% with 95% confidence.

When it asks, it offers a shortlist from split conformal prediction. The target was for 90% of shortlists to hold the right card. On unseen typefaces 75% did, at an average length of 1.5 cards, compared with 60% for the top guess alone.

### Known weaknesses

- **Few real cards.** All the real evidence is seven different cards from one hand at one resolution. It shows the approach transfers; it does not measure accuracy across the deck.
- **The guarantees weaken on new typefaces.** The error rate (0.26% against a 0.2% target) and the shortlists (75% against 90%) both miss their targets on the test typefaces. Conformal guarantees assume the new data looks like the calibration data, and a new typeface breaks that.
- **Unusual lettering.** Accuracy falls to about 85% on the two hardest test typefaces, Ewert and Squada One. The most common mix-up is a 4 read as a Q.
- **It can be fooled by covered cards.** The one wrong answer was a damaged Q♦ read as 6♦.
- **Hole cards need a locator.** The corner positions used in the test were marked by hand.

## Equity model

| | |
|---|---|
| Task | Predict equity against 1 to 5 random hands, from the cards alone |
| Design | One small network reads each suit and the results are added, so renaming the suits cannot change the answer; 359,425 parameters |
| File | `equity.onnx` (1.4 MB) |
| Training data | 3,000,000 random situations, each labeled with 40 simulated deals |

Tested on 4,000 new situations with 20,000 deals each:

| Method | Average error | Same recommendation as the reference |
|---|---|---|
| Simulation, 500 deals | 1.24 points | 97.4% |
| Simulation, 1,000 deals | 0.88 points | 98.3% |
| **Network** | **0.66 points** | **98.5%** |
| Simulation, 5,000 deals | 0.39 points | 99.3% |

Simulation errors are computed from each situation's measured spread. The recommendation uses a random call between 5% and 100% of the pot.

### Known weaknesses

- The largest error was 14.5 points, so the simulator stays the source of truth for the final advice.
- Errors grow as the board fills: 0.28 points before the flop and 0.96 on the river.
- It assumes opponents hold random cards, like the simulator that taught it.

## Speed

One CPU thread on a two-core cloud machine.

| Step | Time |
|---|---|
| Read a full five-card board, ONNX | 2.2 ms |
| Read a full five-card board, int8 | 1.1 ms (same card as PyTorch on 99.98% of 4,000 cards) |
| Equity, original simulator, 5,000 deals | 652 ms |
| Equity, fast simulator, 5,000 deals | 1.7 ms |
| Equity, network | 0.06 ms |

## Intended use

Decision support while playing *Red Dead Redemption 2* against the game's own opponents, and as a machine learning study project. It is not built for real-money or online poker.

## Reproducing it

```bash
py -m pip install -e ".[dev,ml]" dvc
dvc repro
```

This downloads the typefaces, trains and exports both models, and rewrites the reports. Training took about 14 minutes for the card reader and 11 for the equity model on two CPU cores. Every step is seeded, but small differences between machines and library versions are normal.
