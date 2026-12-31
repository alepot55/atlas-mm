"""The rates of the market, counted on recorded days.

The state is the pair of queues at the best bid and at the best ask, in lots of `unit` coins,
rounded up and capped at `size`. The gap between the best prices is always one tick. A queue can
grow, shrink by a cancellation, shrink by a trade, or run out. When it runs out either the price
moves and both queues start again, or the same price is offered again.

This is the queue-reactive model of Huang, Lehalle and Rosenbaum (2015): the rates of a queue
depend on both queues. Two things were added because without them the model promised a profit that
the recorded days did not give:

- After a trade of a lot or more the rates are different for a time, `WINDOW` seconds on average. On
  the recorded days most trades of three lots or more are followed by a move within that time. The
  time is drawn from an exponential, here as in the model: only then do rates counted this way give
  back the share of large trades that a move follows.
- A new best queue is one or two lots, and about ten lots a moment later. After a move the queues
  start again from what is there `WINDOW` seconds later, and a move in between is part of the first.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
from numba import njit

from .data import Day

WINDOW = 0.100
CALM, HIT, FACING = range(3)  # no large trade just now, one on this queue, one on the other


@dataclass
class Counts:
    """What happened to a queue of q lots facing one of o lots. Bid and ask are counted together."""

    seconds: np.ndarray  # [mode, q, o]
    add: np.ndarray  # [mode, q, o, lots]
    cancel: np.ndarray  # [mode, q, o, lots], the queue survives
    trade: np.ndarray  # [mode, q, o, lots], less than a lot, the queue survives
    large: np.ndarray  # [mode, q, o, lots], a lot or more, the queue survives
    move: np.ndarray  # [mode, q, o]: the queue runs out and the price moves
    refill: np.ndarray  # [mode, q, o, new q]: it runs out and the same price is offered again
    restart: np.ndarray  # [new queue on the side that ran out, new queue on the other side]
    jump: np.ndarray  # [ticks + 2], in the direction of the move, from -2 to 5

    @classmethod
    def empty(cls, n: int) -> Counts:
        pair, sized = (3, n, n), (3, n, n, n)
        shapes = (pair, sized, sized, sized, sized, pair, sized, (n, n), (8,))
        return cls(*map(np.zeros, shapes))

    def __iadd__(self, other: Counts) -> Counts:
        for f in fields(self):
            getattr(self, f.name)[...] += getattr(other, f.name)
        return self


@njit(cache=True)
def lots(quantity, unit, n):
    """The number of a queue: 0 for one lot or less, n - 1 for n lots or more."""
    return min(max(int(np.ceil(quantity / unit)), 1), n) - 1


@njit(cache=True)
def _split(out, size, top):
    """Count a size that falls between two whole numbers of lots partly on each: same mean."""
    low = int(size)
    part = size - low
    out[min(low, top)] += 1 - part
    out[min(low + 1, top)] += part


@njit(cache=True)
def _count(t, bid, ask, qb, qa, sold, bought, unit, n, window, seconds, add, cancel, trade, large,
           move, refill, restart, jump):  # fmt: skip
    np.random.seed(0)
    last = -1
    ran_bid = ran_ask = False
    sold_now = bought_now = 0.0
    hit, until = -1, 0.0  # the side of the last large trade, and how long it counts
    moved, since, origin = 0, 0.0, 0  # the move that is settling: its direction, start and price
    for i in range(len(t)):
        single = ask[i] - bid[i] == 1
        if moved != 0:
            if not single or (i + 1 < len(t) and t[i + 1] <= since + window):
                continue
            x, y = lots(qb[i], unit, n), lots(qa[i], unit, n)
            restart[(y, x) if moved > 0 else (x, y)] += 1
            jump[min(max((bid[i] - origin) * moved, -2), 5) + 2] += 1
            moved, last, hit = 0, i, -1
            ran_bid = ran_ask = False
            sold_now = bought_now = 0.0
            continue
        if last >= 0:
            sold_now += sold[i]
            bought_now += bought[i]
            ran_bid |= bid[i] < bid[last]
            ran_ask |= ask[i] > ask[last]
        if not single:
            continue
        if last >= 0:
            b, a = lots(qb[last], unit, n), lots(qa[last], unit, n)
            if t[i] - t[last] < 60:
                early = max(min(until, t[i]) - t[last], 0.0) if hit >= 0 else 0.0
                late = t[i] - t[last] - early
                seconds[CALM, b, a] += late
                seconds[CALM, a, b] += late
                if hit >= 0:
                    seconds[HIT if hit == 0 else FACING, b, a] += early
                    seconds[HIT if hit == 1 else FACING, a, b] += early
            if hit >= 0 and t[i] > until:
                hit = -1
            mode_b = CALM if hit < 0 else (HIT if hit == 0 else FACING)
            mode_a = CALM if hit < 0 else (HIT if hit == 1 else FACING)
            if bid[i] != bid[last]:
                moved, since, origin = (1 if bid[i] > bid[last] else -1), t[i], bid[last]
                if moved > 0:
                    move[mode_a, a, b] += 1
                else:
                    move[mode_b, b, a] += 1
                if i + 1 < len(t) and t[i + 1] > since + window:  # nothing else to wait for
                    x, y = lots(qb[i], unit, n), lots(qa[i], unit, n)
                    restart[(y, x) if moved > 0 else (x, y)] += 1
                    jump[min(max((bid[i] - origin) * moved, -2), 5) + 2] += 1
                    moved, last, hit = 0, i, -1
                    ran_bid = ran_ask = False
                    sold_now = bought_now = 0.0
                continue
            for side in range(2):
                if side == 0:
                    m, q, o, new, ran = mode_b, b, a, lots(qb[i], unit, n), ran_bid
                    change, traded = qb[i] - qb[last], sold_now
                else:
                    m, q, o, new, ran = mode_a, a, b, lots(qa[i], unit, n), ran_ask
                    change, traded = qa[i] - qa[last], bought_now
                if ran:
                    refill[m, q, o, new] += 1
                elif traded > 0:
                    _split((large if traded >= unit else trade)[m, q, o], traded / unit, q)
                if traded >= unit:
                    hit, until = side, t[i] + np.random.exponential(window)
                rest = 0.0 if ran else (change + traded) / unit
                if rest > 1e-9:
                    _split(add[m, q, o], rest, n - 1)
                elif rest < -1e-9:
                    _split(cancel[m, q, o], -rest, q)
        last = i
        ran_bid = ran_ask = False
        sold_now = bought_now = 0.0


def count_day(day: Day, unit: float, n: int, window: float = WINDOW) -> Counts:
    c = Counts.empty(n)
    _count(
        day.time, day.bid, day.ask, day.bid_qty, day.ask_qty, day.sold, day.bought, unit, n,
        window, *(getattr(c, f.name) for f in fields(c)),
    )  # fmt: skip
    return c


@dataclass
class Kernel:
    """Rates per second, for queues q and o from 0 (one lot) to size - 1."""

    unit: float
    add: np.ndarray
    cancel: np.ndarray
    trade: np.ndarray
    large: np.ndarray
    move: np.ndarray
    refill: np.ndarray
    restart: np.ndarray  # probabilities
    jump: np.ndarray  # probabilities of -2 to 5 ticks
    window: float = WINDOW  # 0 is the plain queue-reactive model, without the two additions

    @property
    def mean_jump(self) -> float:
        return float(self.jump @ np.arange(-2, 6))

    @property
    def size(self) -> int:
        return self.move.shape[1]

    @classmethod
    def from_counts(cls, c: Counts, unit: float, window: float = WINDOW) -> Kernel:
        """Rates of a pair of queues, pulled to the rate of the queue alone as if seen for ten
        seconds, or for half a second after a large trade: pairs that were hardly ever seen get the
        rate of their queue. Give the `window` the counts were made with."""
        if window == 0:
            c = replace(c, trade=c.trade + c.large, large=np.zeros_like(c.large))
        weight = np.array((10.0, 0.5, 0.5))[:, None, None]
        alone = np.maximum(c.seconds.sum(2), 1e-9)

        def rate(x):
            wide = (...,) + (None,) * (x.ndim - 3)
            pooled = x.sum(2) / alone[wide]
            return (x + weight[wide] * pooled[:, :, None]) / (c.seconds + weight)[wide]

        add, cancel = rate(c.add), rate(c.cancel)
        add[..., 0] = cancel[..., 0] = 0  # nothing changes
        return cls(
            unit, add, cancel, rate(c.trade), rate(c.large), rate(c.move), rate(c.refill),
            c.restart / c.restart.sum(), c.jump / c.jump.sum(),
            window,
        )  # fmt: skip

    def save(self, path: Path) -> None:
        arrays = {f.name: np.float32(getattr(self, f.name)) for f in fields(self)}
        np.savez_compressed(path, **arrays)

    @classmethod
    def load(cls, path: Path | None = None) -> Kernel:
        with np.load(path or Path(__file__).with_name("dogeusdt.npz")) as z:
            arrays = {k: z[k].astype(float) for k in z.files}
        for k in ("restart", "jump"):
            arrays[k] /= arrays[k].sum()
        return cls(**{k: float(v) if v.ndim == 0 else v for k, v in arrays.items()})
