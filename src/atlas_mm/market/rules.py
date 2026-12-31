"""Simple policies to compare with, as arrays over the states of `exact`."""

from __future__ import annotations

import numpy as np

from .exact import ASK, BID, BOTH, NOTHING, Model


def quotes(bid: np.ndarray, ask: np.ndarray) -> np.ndarray:
    return np.where(bid & ask, BOTH, np.where(bid, BID, np.where(ask, ASK, NOTHING))).astype(
        np.int8
    )


def always(model: Model) -> np.ndarray:
    """Both orders, whatever happens, up to the limit on the units held."""
    return np.full(model.shape, BOTH, np.int8)


def inventory(model: Model, limit: int) -> np.ndarray:
    """The formula of Avellaneda and Stoikov (2008) where the gap is one tick.

    The formula moves both prices down in proportion to the units held, and up for units owed. On a
    grid with a gap of one tick a price is either the best one or too far to trade, so what is left
    of the formula is the number of units at which it stops buying, and the same for selling.
    """
    held = model.held[None, :, None, None]
    return np.broadcast_to(quotes(held < limit, held > -limit), model.shape)


def queues(model: Model, limit: int, thin: int) -> np.ndarray:
    """The same, but no new units from a queue of `thin` lots or fewer, nor after a large trade.

    An order that would bring the units held closer to zero is always kept.
    """
    held = model.held[None, :, None, None]
    deep = model.queue + 1 > thin
    quiet = np.arange(2)[:, None, None, None] == 0
    bid = (held < 0) | ((held < limit) & deep[None, None, :, None] & quiet)
    ask = (held > 0) | ((held > -limit) & deep[None, None, None, :])
    return np.broadcast_to(quotes(bid, ask), model.shape)
