"""Draw a day from the model, in the format of a recorded one."""

from __future__ import annotations

import numpy as np
from numba import njit

from .data import Day
from .kernel import CALM, FACING, HIT, Kernel


@njit(cache=True)
def _pick(cumulative, u):
    return min(int(np.searchsorted(cumulative, u, side="right")), len(cumulative) - 1)


@njit(cache=True)
def _simulate(seed, seconds, n, window, total, share, add, cancel, trade, large, refill, restart,
              jump, size):  # fmt: skip
    np.random.seed(seed)
    t = np.zeros(size)
    bid = np.zeros(size, np.int64)
    q = np.zeros((size, 2), np.int64)
    traded = np.zeros((size, 2))
    x = _pick(restart, np.random.random())
    q[0] = x // n, x % n
    now, hit, until = 0.0, -1, 0.0
    i = 1
    while i < size:
        q[i], bid[i] = q[i - 1], bid[i - 1]
        b, a = q[i, 0], q[i, 1]
        mode_b = CALM if hit < 0 else (HIT if hit == 0 else FACING)
        mode_a = CALM if hit < 0 else (HIT if hit == 1 else FACING)
        rate = total[mode_b, b, a] + total[mode_a, a, b]
        wait = np.random.exponential(1 / rate)
        if hit >= 0 and now + wait > until:
            now, hit = until, -1
            continue
        now += wait
        if now > seconds:
            break
        side = 0 if np.random.random() * rate < total[mode_b, b, a] else 1
        m, own, other = (mode_b, b, a) if side == 0 else (mode_a, a, b)
        what = _pick(share[m, own, other], np.random.random())
        u = np.random.random()
        t[i] = now
        if what == 0:
            q[i, side] = min(own + _pick(add[m, own, other], u), n - 1)
        elif what == 1:
            q[i, side] = own - _pick(cancel[m, own, other], u)
        elif what == 2 or what == 3:
            v = _pick((trade if what == 2 else large)[m, own, other], u)
            q[i, side] = own - v
            traded[i, side] = max(v, 0.01)  # a trade of any size fills the first in line
            if what == 3:
                traded[i, side] = max(v, 1)
                hit, until = side, now + np.random.exponential(window)
        elif what == 4:
            ticks = _pick(jump, np.random.random()) - 2
            bid[i] += ticks if side == 1 else -ticks
            x = _pick(restart, u)
            q[i, side], q[i, 1 - side] = x // n, x % n
            if ticks == 0:  # it went and came back: to the order in the queue it is a move
                traded[i, side] = 1e9
            hit = -1
            now += window
            if i + 1 < size:  # an update with nothing new, when the queues have settled
                i += 1
                t[i], bid[i], q[i] = now, bid[i - 1], q[i - 1]
        else:
            q[i, side] = _pick(refill[m, own, other], u)
            traded[i, side] = 1e9
        i += 1
    return t[:i], bid[:i], q[:i], traded[:i]


def simulate(kernel: Kernel, seconds: float, seed: int = 0) -> Day:
    k = kernel
    parts = [k.add.sum(3), k.cancel.sum(3), k.trade.sum(3), k.large.sum(3), k.move, k.refill.sum(3)]
    parts = np.stack(parts, 3)
    total = parts.sum(3)

    def cumulative(x):
        c = np.cumsum(x, -1)
        return c / np.maximum(c[..., -1:], 1e-300)

    t, bid, q, traded = _simulate(
        seed, seconds, k.size, k.window, total, cumulative(parts), cumulative(k.add),
        cumulative(k.cancel), cumulative(k.trade), cumulative(k.large), cumulative(k.refill),
        cumulative(k.restart.ravel()), cumulative(k.jump), int(seconds * 40) + 100_000,
    )  # fmt: skip
    size = (q + 1) * k.unit
    sold, bought = traded[:, 0] * k.unit, traded[:, 1] * k.unit
    return Day(t, bid, bid + 1, size[:, 0].astype(float), size[:, 1].astype(float), sold, bought)
