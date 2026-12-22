"""
The CNN card reader: one small network, two answers (rank and suit).

Splitting the 52 cards into a 13-way rank head and a 4-way suit head means the
network learns each rank from every suit and the other way round, so it needs
far fewer examples than a 52-way classifier.
"""
import numpy as np
import torch
from torch import nn

from rdr2_advisor.vision.glyphs import RANKS, SUITS


# The part of a normalized slot that holds the rank and the suit.
INPUT_BOX = (16, 132, 14, 88)       # first row, last row + 1, first column, last column + 1


def crop_input(slots):
    """Cut the network's input window out of normalized slots (..., H, W, 3)."""
    top, bottom, left, right = INPUT_BOX

    return slots[..., top:bottom, left:right, :]


def to_input(slots):
    """Turn normalized BGR uint8 slots (N, H, W, 3) into a float array (N, 3, h, w)."""
    pixels = crop_input(np.asarray(slots)).astype(np.float32) / 127.5 - 1

    return np.ascontiguousarray(pixels.transpose(0, 3, 1, 2))


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False),
        nn.BatchNorm2d(outputs),
        nn.ReLU(inplace=True)
    )


class CardNet(nn.Module):
    """Four convolution blocks, then a rank head and a suit head."""

    def __init__(self, channels=(16, 32, 64, 96), dropout=0.2):
        super().__init__()
        sizes = (3, *channels)
        self.features = nn.Sequential(*(block(a, b) for a, b in zip(sizes, sizes[1:])))
        self.shared = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(channels[-1] * 8 * 5, 128),
            nn.ReLU(inplace=True)
        )
        self.rank = nn.Linear(128, len(RANKS))
        self.suit = nn.Linear(128, len(SUITS))

    def forward(self, images):
        shared = self.shared(self.features(images))

        return self.rank(shared), self.suit(shared)


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters())


@torch.no_grad()
def predict_logits(model, slots, batch=512):
    """Return (rank logits, suit logits) as NumPy arrays for normalized slots."""
    model.eval()
    ranks, suits = [], []

    for start in range(0, len(slots), batch):
        rank, suit = model(torch.from_numpy(to_input(slots[start:start + batch])))
        ranks.append(rank.numpy())
        suits.append(suit.numpy())

    return np.concatenate(ranks), np.concatenate(suits)
