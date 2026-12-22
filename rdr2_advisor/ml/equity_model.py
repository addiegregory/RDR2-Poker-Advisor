"""
A small network that predicts Monte Carlo equity in one forward pass.

Poker does not care which suit is which: swapping every heart with every spade
changes nothing. Instead of hoping the network learns that, the design guarantees
it. The same small network reads each suit's cards on its own, and the four
results are added together, so any reordering of the suits gives the same answer.
"""
import torch
from torch import nn


RANK_COUNT = 13
SUIT_COUNT = 4
MAX_OPPONENTS = 5
STREETS = (0, 3, 4, 5)      # community cards showing


class EquityNet(nn.Module):
    """Takes hole cards and board as 4x13 grids plus the number of opponents; returns a logit."""

    def __init__(self, suit_width=96, width=384):
        super().__init__()
        self.suit = nn.Sequential(
            nn.Linear(2 * RANK_COUNT, suit_width), nn.ReLU(),
            nn.Linear(suit_width, suit_width), nn.ReLU()
        )
        self.head = nn.Sequential(
            nn.Linear(suit_width + 2 * RANK_COUNT + 6 + MAX_OPPONENTS, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, width), nn.ReLU(),
            nn.Linear(width, 1)
        )

    def forward(self, hole, board, opponents):
        """hole and board: (N, 4, 13) of 0 and 1. opponents: (N, 5) one-hot."""
        suits = self.suit(torch.cat([hole, board], dim=2)).sum(dim=1)
        ranks = torch.cat([hole.sum(dim=1), board.sum(dim=1)], dim=1)
        dealt = board.sum(dim=(1, 2))
        street = torch.stack([(dealt == count).float() for count in range(6)], dim=1)

        return self.head(torch.cat([suits, ranks, street, opponents], dim=1)).squeeze(1)
