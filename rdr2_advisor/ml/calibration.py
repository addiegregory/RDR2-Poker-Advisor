"""
Turn raw network scores into confidence you can act on.

    temperature scaling    one number per head that makes "90% sure" mean right
                           about 90% of the time
    risk-coverage curve    how often the reader is wrong as it answers more cards
    abstention threshold   the lowest confidence worth answering at, chosen so the
                           error rate among answers stays under a target
    conformal shortlist    a small set of cards that contains the true one with a
                           chosen probability, for the "which card is this?" prompt

Everything here is plain NumPy so the app can use it without PyTorch.
"""
import math

import numpy as np

from rdr2_advisor.vision.glyphs import RANKS, SUITS


CARD_CODES = tuple(rank + suit for rank in RANKS for suit in SUITS)


def softmax(logits, temperature=1.0):
    scaled = np.asarray(logits, dtype=np.float64) / temperature
    scaled = scaled - scaled.max(axis=-1, keepdims=True)
    powers = np.exp(scaled)

    return powers / powers.sum(axis=-1, keepdims=True)


def negative_log_likelihood(logits, labels, temperature=1.0):
    probabilities = softmax(logits, temperature)
    chosen = probabilities[np.arange(len(labels)), labels]

    return float(-np.log(np.maximum(chosen, 1e-12)).mean())


def fit_temperature(logits, labels, low=0.2, high=10.0, rounds=60):
    """Find the temperature with the lowest loss (golden-section search on its log)."""
    ratio = (math.sqrt(5) - 1) / 2
    a, b = math.log(low), math.log(high)

    def loss(log_temperature):
        return negative_log_likelihood(logits, labels, math.exp(log_temperature))

    c, d = b - ratio * (b - a), a + ratio * (b - a)
    loss_c, loss_d = loss(c), loss(d)

    for _ in range(rounds):
        if loss_c < loss_d:
            b, d, loss_d = d, c, loss_c
            c = b - ratio * (b - a)
            loss_c = loss(c)
        else:
            a, c, loss_c = c, d, loss_d
            d = a + ratio * (b - a)
            loss_d = loss(d)

    return math.exp((a + b) / 2)


def card_probabilities(rank_logits, suit_logits, rank_temperature=1.0, suit_temperature=1.0):
    """Combine the two heads into one probability for each of the 52 cards."""
    ranks = softmax(rank_logits, rank_temperature)
    suits = softmax(suit_logits, suit_temperature)

    return (ranks[:, :, None] * suits[:, None, :]).reshape(len(ranks), -1)


def card_indexes(ranks, suits):
    """Position of each card in CARD_CODES, given rank and suit indexes."""
    return np.asarray(ranks) * len(SUITS) + np.asarray(suits)


def reliability(confidence, correct, bins=15):
    """Return (mean confidence, accuracy, count) for each non-empty confidence bin."""
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=float)
    slots = np.minimum((confidence * bins).astype(int), bins - 1)

    return [
        (float(confidence[slots == i].mean()), float(correct[slots == i].mean()), int((slots == i).sum()))
        for i in range(bins) if (slots == i).any()
    ]


def expected_calibration_error(confidence, correct, bins=15):
    """Average gap between how sure the model is and how often it is right."""
    table = reliability(confidence, correct, bins)
    total = sum(count for _, _, count in table)

    return sum(abs(sure - right) * count for sure, right, count in table) / total


def risk_coverage(confidence, correct):
    """Return (coverage, risk) arrays, answering the most confident cards first."""
    order = np.argsort(-np.asarray(confidence), kind="stable")
    wrong = 1 - np.asarray(correct, dtype=float)[order]
    answered = np.arange(1, len(wrong) + 1)

    return answered / len(wrong), np.cumsum(wrong) / answered


def error_upper_bound(errors, answered, delta=0.05):
    """Clopper-Pearson bound: the true error rate is below this with 1 - delta confidence."""
    if answered == 0 or errors >= answered:
        return 1.0

    def chance_of_so_few(rate):
        logs = [
            math.lgamma(answered + 1) - math.lgamma(k + 1) - math.lgamma(answered - k + 1)
            + k * math.log(rate) + (answered - k) * math.log1p(-rate)
            for k in range(errors + 1)
        ]
        top = max(logs)

        return math.exp(top) * sum(math.exp(value - top) for value in logs)

    low, high = errors / answered, 1.0

    for _ in range(60):
        middle = (low + high) / 2

        if chance_of_so_few(middle) > delta:
            low = middle
        else:
            high = middle

    return high


# Tried from strict to loose. The list is fixed in advance on purpose: stopping at
# the first failure then keeps the overall chance of a bad pick at delta.
THRESHOLDS = tuple(round(value, 3) for value in np.arange(0.99, 0.495, -0.005))


def choose_threshold(confidence, correct, max_risk, delta=0.05, thresholds=THRESHOLDS):
    """
    Lowest confidence at which the error rate among answers is provably small.

    Returns None when even the strictest threshold cannot meet the target. The
    guarantee holds for cards like the calibration set, not for every capture.
    """
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=bool)
    chosen = None

    for threshold in thresholds:
        answered = confidence >= threshold
        errors = int((answered & ~correct).sum())

        if error_upper_bound(errors, int(answered.sum()), delta) > max_risk:
            break

        chosen = float(threshold)

    return chosen


def conformal_cutoff(probabilities, labels, miss_rate):
    """
    Split conformal prediction: the probability a card needs to make the shortlist.

    Shortlists built with this cutoff miss the true card at most `miss_rate` of
    the time on cards exchangeable with the calibration set. Passing only the cards
    the reader was unsure about makes the promise about those cards.
    """
    scores = np.sort(1 - probabilities[np.arange(len(labels)), labels])
    position = math.ceil((len(scores) + 1) * (1 - miss_rate))

    if position > len(scores):
        return 0.0

    return float(1 - scores[position - 1])


def shortlist(probabilities, cutoff, limit=None):
    """Card codes at or above the cutoff, likeliest first. Always has the top card."""
    order = np.argsort(-probabilities, kind="stable")
    count = max(1, int((probabilities >= cutoff).sum()))

    if limit is not None:
        count = min(count, limit)

    return [CARD_CODES[i] for i in order[:count]]


def coverage_and_size(probabilities, labels, cutoff):
    """Share of shortlists holding the true card, and their average length."""
    inside = probabilities >= cutoff
    inside[np.arange(len(labels)), probabilities.argmax(axis=1)] = True

    return float(inside[np.arange(len(labels)), labels].mean()), float(inside.sum(axis=1).mean())
