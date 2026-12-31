"""Run a policy on a recorded day, not on the model.

The order of the market maker is too small to change what the others do. It waits behind the real
quantity that was in the queue when it arrived. Trades use up what is in front of it, and
cancellations take from the front and from the back in proportion. It is filled when a trade goes
past what is in front, and always when the price moves through it. Choices take effect after
`latency` seconds. An order that arrives when the price has changed is not placed, and an order
that is no longer at the best price is withdrawn. For `window` seconds after a move the market maker
stays out, as in the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from .data import Day
from .exact import Model
from .kernel import lots


@njit(cache=True)
def _replay(t, bid, ask, qb, qa, sold, bought, unit, n, start, policy, latency, window, top, maker,
            taker, every, out):  # fmt: skip
    held, cash, trades, taken = 0, 0.0, 0, 0
    front_b = front_a = -1.0  # quantity before the order, below 0 if there is none
    m = len(t)
    want = np.zeros(m, np.int8)
    next_choice = 0
    last = 0
    slot = 0
    area = 0.0
    hit, until, settled = -1, 0.0, 0.0
    swap = np.array([0, 2, 1, 3, 5, 4])
    for i in range(m):
        # the choices that have had time to arrive act on the book as it was just before
        while next_choice < i and t[next_choice] + latency < t[i]:
            j = next_choice
            next_choice += 1
            if want[j] < 0 or bid[j] != bid[last] or ask[j] != ask[last]:
                continue
            w = want[j]
            if w == 4 or w == 5:
                if w == 4 and held > 0:
                    held -= 1
                    cash += bid[last] - taker
                    taken += 1
                elif w == 5 and held < 0:
                    held += 1
                    cash -= ask[last] + taker
                    taken += 1
                continue
            on_b, on_a = w in (1, 3) and held < top, w in (2, 3) and held > -top
            if not on_b:
                front_b = -1.0
            elif front_b < 0:
                front_b = qb[last]
            if not on_a:
                front_a = -1.0
            elif front_a < 0:
                front_a = qa[last]
        if i > 0:
            area += held * held * (t[i] - t[i - 1])
            # the bid
            if front_b >= 0:
                if bid[i] < bid[i - 1]:
                    held, cash, trades, front_b = (
                        held + 1,
                        cash - bid[i - 1] - maker,
                        trades + 1,
                        -1.0,
                    )
                elif bid[i] > bid[i - 1]:
                    front_b = -1.0
                elif sold[i] > front_b:
                    held, cash, trades, front_b = held + 1, cash - bid[i] - maker, trades + 1, -1.0
                else:
                    front_b -= sold[i]
                    left = qb[i - 1] - sold[i]
                    if qb[i] < left:
                        front_b *= qb[i] / left
            if front_a >= 0:
                if ask[i] > ask[i - 1]:
                    held, cash, trades, front_a = (
                        held - 1,
                        cash + ask[i - 1] - maker,
                        trades + 1,
                        -1.0,
                    )
                elif ask[i] < ask[i - 1]:
                    front_a = -1.0
                elif bought[i] > front_a:
                    held, cash, trades, front_a = held - 1, cash + ask[i] - maker, trades + 1, -1.0
                else:
                    front_a -= bought[i]
                    left = qa[i - 1] - bought[i]
                    if qa[i] < left:
                        front_a *= qa[i] / left
        last = i
        want[i] = -1
        if i > 0 and bid[i] != bid[i - 1]:
            settled, hit = t[i] + window, -1
        if sold[i] >= unit:
            hit, until = 0, t[i] + window
        if bought[i] >= unit:
            hit, until = 1, t[i] + window
        if t[i] < settled:
            want[i] = 0
        elif ask[i] - bid[i] == 1:
            b, a = lots(qb[i], unit, n), lots(qa[i], unit, n)
            pb = 0 if front_b < 0 else 1 + min(int(np.ceil(front_b / unit)), b + 1)
            pa = 0 if front_a < 0 else 1 + min(int(np.ceil(front_a / unit)), a + 1)
            x, y = start[b] + pb, start[a] + pa
            if hit == 1 and t[i] < until:
                want[i] = swap[policy[1, top - held, y, x]]
            else:
                want[i] = policy[int(hit == 0 and t[i] < until), held + top, x, y]
        while slot < len(out) and t[i] >= t[0] + slot * every:
            out[slot, 0] = cash + held * (bid[i] + ask[i]) / 2
            out[slot, 1] = held
            slot += 1
    out[slot:, 0] = cash + held * (bid[m - 1] + ask[m - 1]) / 2
    out[slot:, 1] = held
    return trades, taken, area / (t[m - 1] - t[0])


@dataclass
class Replay:
    profit: np.ndarray  # ticks, marked at the mid price, every `every` seconds
    held: np.ndarray
    trades: int
    taken: int
    held_squared: float
    seconds: float


def replay(day: Day, model: Model, policy: np.ndarray, latency: float | None = None,
           every: float = 60.0) -> Replay:  # fmt: skip
    r = model.rules
    seconds = float(day.time[-1] - day.time[0])
    out = np.zeros((int(seconds // every) + 2, 2))
    trades, taken, area = _replay(
        day.time, day.bid, day.ask, day.bid_qty, day.ask_qty, day.sold, day.bought,
        model.kernel.unit, model.kernel.size, model.start,
        np.asarray(policy, np.int8).reshape(model.shape),
        r.latency if latency is None else latency, model.kernel.window,
        r.max_held, r.maker_fee, r.taker_fee, every, out,
    )  # fmt: skip
    return Replay(out[:, 0], out[:, 1], trades, taken, area, seconds)
