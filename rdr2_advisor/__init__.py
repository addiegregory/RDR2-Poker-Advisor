"""RDR2 Poker Advisor: reads an RDR2 poker table and recommends an action.

    engine   cards, hand evaluation, Monte Carlo equity, pot odds and advice
    vision   screen capture, card recognition and evaluation
"""
from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("rdr2-poker-advisor")
except PackageNotFoundError:  # running from a source checkout without installing
    __version__ = "unknown"
