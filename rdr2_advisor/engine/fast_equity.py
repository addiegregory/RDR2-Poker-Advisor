"""
Fast Monte Carlo equity with NumPy, checked against the original engine.

The original simulator deals one hand at a time with Card objects. This one deals
thousands at once: a card is a number from 0 to 51, a hand is a 52-bit mask, and
small lookup tables replace the loop over every five-card combination.

    simulate_equity   same answer format as ProbabilitySimulator, plus an error bar
    exact_equity      the true number against one opponent, by trying every deal
"""
from itertools import combinations

import numpy as np

from rdr2_advisor.engine.card import Card
from rdr2_advisor.engine.card_parser import validate_unique_cards


DECK_SIZE = 52
RANK_BITS = 13
CHUNK = 20_000              # deals per batch, small enough to stay in the CPU cache


def card_number(card):
    """Card object -> 0 to 51 (suit * 13 + rank, twos first)."""
    return Card.VALID_SUITS.index(card.suit) * RANK_BITS + Card.VALID_RANKS.index(card.rank)


def build_tables():
    """Precompute facts about all 8,192 possible sets of ranks."""
    size = 1 << RANK_BITS
    count = np.zeros(size, np.int64)
    straight = np.zeros(size, np.int64)
    top = {k: np.zeros(size, np.int64) for k in (1, 2, 3, 5)}

    for mask in range(size):
        values = [rank + 2 for rank in range(RANK_BITS - 1, -1, -1) if mask >> rank & 1]
        count[mask] = len(values)

        # An ace also counts as 1 in an A-2-3-4-5 straight.
        present = set(values) | ({1} if 14 in values else set())
        straight[mask] = max(
            (high for high in range(5, 15) if all(high - step in present for step in range(5))),
            default=0
        )

        for k, table in top.items():
            packed = 0

            for value in values[:k]:
                packed = packed << 4 | value

            table[mask] = packed

    return count, straight, top


COUNT, STRAIGHT, TOP = build_tables()
CARD_BITS = np.left_shift(np.int64(1), np.arange(DECK_SIZE))


def hand_masks(cards):
    """Card numbers (..., n) -> one 52-bit mask per hand."""
    return CARD_BITS[cards].sum(axis=-1)


def score_masks(hands):
    """
    Score 5 to 7 card hands given as 52-bit masks. A higher score wins.

    The score packs the same tuple HandEvaluator returns: the hand type, then the
    ranks that break ties, four bits each.
    """
    low = (1 << RANK_BITS) - 1
    a, b, c, d = (hands >> RANK_BITS * suit & low for suit in range(4))
    present = a | b | c | d
    ab, cd = a & b, c & d
    two = ab | cd | (a | b) & (c | d)
    three = ab & (c | d) | cd & (a | b)
    four = ab & cd

    flush = np.zeros_like(present)

    for suit in (a, b, c, d):
        flush = np.where(COUNT[suit] >= 5, suit, flush)

    def without(mask, value):
        """Remove one rank (given as its value, 0 for none) from a mask."""
        return mask & ~(np.left_shift(np.int64(1), value) >> 2)

    def pack(kind, ranks):
        return kind << 20 | ranks

    pair = TOP[1][two]
    second = TOP[1][without(two, pair)]
    triple = TOP[1][three]
    paired_with = TOP[1][without(two, triple)]
    quad = TOP[1][four]
    straight, straight_flush = STRAIGHT[present], STRAIGHT[flush]

    # Weakest first, so a stronger hand type overwrites a weaker one.
    score = pack(0, TOP[5][present])
    score = np.where(two > 0, pack(1, pair << 12 | TOP[3][without(present, pair)]), score)
    score = np.where(
        second > 0,
        pack(2, pair << 8 | second << 4 | TOP[1][without(without(present, pair), second)]),
        score
    )
    score = np.where(three > 0, pack(3, triple << 8 | TOP[2][without(present, triple)]), score)
    score = np.where(straight > 0, pack(4, straight), score)
    score = np.where(flush > 0, pack(5, TOP[5][flush]), score)
    score = np.where((three > 0) & (paired_with > 0), pack(6, triple << 4 | paired_with), score)
    score = np.where(four > 0, pack(7, quad << 4 | TOP[1][without(present, quad)]), score)

    return np.where(straight_flush > 0, pack(8, straight_flush), score)


def score_to_tuple(score):
    """Unpack a score into the tuple HandEvaluator uses, for checking one against the other."""
    kind, ranks = int(score) >> 20, int(score) & 0xFFFFF
    values = [ranks >> shift & 15 for shift in range(16, -4, -4)]

    return kind, *(value for value in values if value)


def deal(decks, fixed, count, rng):
    """Shuffle just the next `count` positions of each deck, leaving the first `fixed` alone."""
    rows = np.arange(len(decks))

    for position in range(fixed, fixed + count):
        other = position + (rng.random(len(decks)) * (DECK_SIZE - position)).astype(np.int64)
        picked = decks[rows, other]
        decks[rows, other] = decks[:, position]
        decks[:, position] = picked

    return decks


def play_out(decks, board_count, num_opponents, rng):
    """
    Finish each deal at random and return the player's share of every pot.

    Each deck starts with the player's two cards and the board so far.
    """
    known = 2 + board_count
    missing = 5 - board_count
    deal(decks, known, missing + 2 * num_opponents, rng)
    board = hand_masks(decks[:, 2:7])
    player = score_masks(board | hand_masks(decks[:, :2]))
    winners = np.ones(len(decks), np.int64)
    alive = np.ones(len(decks), bool)

    for seat in range(num_opponents):
        first = 7 + 2 * seat
        opponent = score_masks(board | hand_masks(decks[:, first:first + 2]))
        alive &= opponent <= player
        winners += opponent == player

    return np.where(alive, 1 / winners, 0.0)


def ordered_deck(known):
    """A full deck with the known cards moved to the front."""
    rest = np.setdiff1d(np.arange(DECK_SIZE), known)

    return np.concatenate([np.asarray(known, np.int64), rest])


def check_request(player_cards, community_cards, num_opponents):
    if len(player_cards) != 2:
        raise ValueError("Exactly two player cards are required")

    if len(community_cards) not in (0, 3, 4, 5):
        raise ValueError("Community cards must contain 0, 3, 4, or 5 cards")

    if num_opponents < 1 or num_opponents > 5:
        raise ValueError("The number of opponents must be between 1 and 5")

    validate_unique_cards(player_cards + community_cards)


def simulate_equity(player_cards, community_cards, num_opponents, simulations=100_000, seed=None):
    """Estimate equity against random hands. Same keys as ProbabilitySimulator, plus an error bar."""
    check_request(player_cards, community_cards, num_opponents)

    if simulations <= 0:
        raise ValueError("The number of simulations must be positive")

    rng = np.random.default_rng(seed)
    deck = ordered_deck([card_number(card) for card in player_cards + community_cards])
    shares = np.concatenate([
        play_out(
            np.tile(deck, (min(CHUNK, simulations - start), 1)),
            len(community_cards), num_opponents, rng
        )
        for start in range(0, simulations, CHUNK)
    ])
    wins = int((shares == 1).sum())
    losses = int((shares == 0).sum())
    ties = simulations - wins - losses

    return {
        "wins": wins,
        "ties": ties,
        "losses": losses,
        "win_probability": wins / simulations,
        "tie_probability": ties / simulations,
        "loss_probability": losses / simulations,
        "equity": float(shares.mean()),
        "standard_error": float(shares.std() / np.sqrt(simulations)),
        "simulations": simulations
    }


def exact_equity(player_cards, community_cards):
    """True equity against one random hand, by trying every remaining deal (flop onwards)."""
    check_request(player_cards, community_cards, 1)

    if not community_cards:
        raise ValueError("Exact equity needs at least the flop; use simulate_equity before it")

    known = [card_number(card) for card in player_cards + community_cards]
    rest = ordered_deck(known)[len(known):]
    player, board = hand_masks(np.array(known[:2])), hand_masks(np.array(known[2:]))
    holdings = hand_masks(np.array(list(combinations(rest, 2))))
    total = count = 0

    for runout in combinations(rest, 5 - len(community_cards)):
        dealt = CARD_BITS[list(runout)].sum() if runout else np.int64(0)
        opponents = holdings[holdings & dealt == 0]
        full = board | dealt
        ours, theirs = score_masks(np.array([full | player]))[0], score_masks(full | opponents)
        total += (theirs < ours).sum() + (theirs == ours).sum() / 2
        count += len(opponents)

    return float(total / count)
