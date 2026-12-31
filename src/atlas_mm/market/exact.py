"""The best a market maker can do in the market of `kernel`, computed and not learned.

The market maker keeps at most one small order at the best bid and one at the best ask, and knows
how many lots stand in front of each. Its state is

    whether a large trade came just now
    units held
    bid queue, lots before its bid (or no bid)
    ask queue, lots before its ask (or none)

At any time it chooses what it wants to have: a bid or not, an ask or not, or to trade now one unit
that it holds against the best price. The choice takes effect after a random delay of mean
`latency`, during which the market goes on. A new order goes to the back of its queue.

It earns half a tick for each trade at its own price, the change in the mid price on what it holds,
minus fees, minus `risk` x units held^2 per second. `solve` finds the choices with the highest
average per second, by policy iteration. `evaluate` gives that average for any other choices. Both
are linear systems over all the states: no simulation and no sampling error.

A session ends at random, once every `SESSION` seconds on average, and the next one starts with no
units and no orders. Without this a policy that stops trading while it holds units has no average.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from .kernel import CALM, FACING, HIT, Kernel

SESSION = 3600.0

# what the market maker wants: bid, ask, or trade now
NOTHING, BID, ASK, BOTH, SELL_NOW, BUY_NOW = range(6)


@dataclass(frozen=True)
class Rules:
    """What it costs and what is allowed. Ticks and seconds."""

    latency: float = 0.010
    risk: float = 0.001
    maker_fee: float = 0.0
    taker_fee: float = 1.0
    max_held: int = 10


@dataclass
class Result:
    """Averages per second of a policy."""

    score: float  # profit minus risk
    profit: float
    trades: float
    held_squared: float
    residual: float
    values: np.ndarray = field(repr=False)


class Model:
    """The market with one market maker in it, as arrays over the states [mode, held, bid, ask].

    `bid` and `ask` number the pairs (queue, place): with a queue of L lots, place 0 is no order
    and place p is an order with p - 1 lots in front of it, up to L. Mode 0 is a calm market, mode
    1 comes after a large trade at the bid. After a large trade at the ask the state is the mirror
    of one in mode 1: bid and ask swapped, units held with the opposite sign.
    """

    def __init__(self, kernel: Kernel, rules: Rules = Rules()) -> None:
        self.kernel, self.rules = kernel, rules
        self.window = max(kernel.window, 1e-4)
        n = kernel.size
        self.start = np.cumsum([0] + [q + 3 for q in range(n)])  # queue q has q + 1 lots
        self.sides = int(self.start[-1])
        self.queue = np.repeat(np.arange(n), np.diff(self.start))
        self.place = np.arange(self.sides) - self.start[self.queue]
        self.held = np.arange(-rules.max_held, rules.max_held + 1)
        self.shape = (2, len(self.held), self.sides, self.sides)
        self.size = int(np.prod(self.shape))
        self._side_matrices()
        self._targets()
        self._rates()

    def _side_matrices(self) -> None:
        """The events of one queue: [mode, other queue, from, to], by what happens to the order.

        `keep`: it is still there, or there was none. `fill`: it is filled. The second pair is for
        large trades, after which the mode changes.
        """
        k, n, to = self.kernel, self.kernel.size, self.start
        shape = (3, n, self.sides, self.sides)
        keep, fill, keep_large, fill_large = (np.zeros(shape) for _ in range(4))
        for s in range(self.sides):
            q, p = self.queue[s], self.place[s]
            lots, ahead = q + 1, p - 1
            for v in range(1, n):
                keep[:, :, s, to[min(q + v, n - 1)] + p] += k.add[:, q, :, v]
            for v in range(1, lots):
                left, rate = to[q - v], k.cancel[:, q, :, v]
                if p == 0:
                    keep[:, :, s, left] += rate
                    continue
                # each lot of the queue is as likely to go, and part of a lot is still in front
                now = max(ahead * (lots - v) / lots, min(ahead, 1))
                low = int(now + 1e-9)
                part = max(now - low, 0.0)
                keep[:, :, s, left + 1 + low] += (1 - part) * rate
                if part > 1e-9:
                    keep[:, :, s, left + 2 + low] += part * rate
            for rates, kept, filled in (
                (k.trade, keep, fill), (k.large, keep_large, fill_large),
            ):  # fmt: skip
                for v in range(lots):
                    left, rate = to[q - v], rates[:, q, :, v]
                    if p == 0:
                        kept[:, :, s, left] += rate
                    elif v > ahead or ahead == 0:
                        filled[:, :, s, left] += rate
                    else:
                        kept[:, :, s, left + p - v] += rate
            (keep if p == 0 else fill)[:, :, s, to[:-1]] += k.refill[:, q]
        self.keep, self.fill, self.keep_large, self.fill_large = keep, fill, keep_large, fill_large
        self.fills = (fill + fill_large).sum(3)  # [mode, other queue, from]
        self.move = k.move[:, self.queue].transpose(0, 2, 1)  # the same
        self.leave = (keep + keep_large).sum(3) + self.fills + self.move

    def _targets(self) -> None:
        """Where each choice leads, as an index in the flat array of the states."""
        none = self.start[self.queue]
        join = np.where(self.place > 0, np.arange(self.sides), none + self.queue + 2)
        flat = np.arange(self.size).reshape(self.shape)
        m, h, b, a = np.ogrid[:2, : self.shape[1], : self.sides, : self.sides]
        top, zero = self.shape[1] - 1, self.shape[1] // 2
        bid_on = np.where(h < top, join[b], none[b])
        ask_on = np.where(h > 0, join[a], none[a])
        self.target = np.stack([
            np.broadcast_to(flat[m, h, none[b], none[a]], self.shape),
            np.broadcast_to(flat[m, h, bid_on, none[a]], self.shape),
            np.broadcast_to(flat[m, h, none[b], ask_on], self.shape),
            np.broadcast_to(flat[m, h, bid_on, ask_on], self.shape),
            flat[m, np.where(h > zero, h - 1, h), b, a],
            flat[m, np.where(h < zero, h + 1, h), b, a],
        ]).reshape(6, -1).astype(np.int32)  # fmt: skip
        self.now_cost = 0.5 + self.rules.taker_fee
        self.ref = int(flat[0, zero, 0, 0])

    def _rates(self) -> None:
        """What each state earns and how fast the market leaves it."""
        qb, qa = self.queue[:, None], self.queue[None, :]
        i, j = np.arange(self.sides)[:, None], np.arange(self.sides)[None, :]
        held = self.held[:, None, None].astype(float)
        has_bid, has_ask = (self.place > 0)[:, None], (self.place > 0)[None, :]
        self.profit, self.fill_rate, self.leave_rate = (np.empty(self.shape) for _ in range(3))
        for mode, (mb, ma) in enumerate(((CALM, CALM), (HIT, FACING))):
            down, up = self.move[mb][qa, i], self.move[ma][qb, j]
            fills = self.fills[mb][qa, i] + self.fills[ma][qb, j] + down * has_bid + up * has_ask
            drift = self.kernel.mean_jump * (up * (held - has_ask) - down * (held + has_bid))
            self.profit[mode] = fills * (0.5 - self.rules.maker_fee) + drift
            self.fill_rate[mode] = fills
            self.leave_rate[mode] = self.leave[mb][qa, i] + self.leave[ma][qb, j]
        self.leave_rate[1] += 1 / self.window
        self.leave_rate += 1 / SESSION
        self.held_squared = np.broadcast_to(held**2, self.shape)

    @staticmethod
    def mirror(v: np.ndarray) -> np.ndarray:
        """The same states seen from the other side of the market."""
        return v[::-1].transpose(0, 2, 1)

    def flow(self, v: np.ndarray) -> np.ndarray:
        """Sum over the events of the market of rate x value of the state they lead to."""
        more = lambda x: np.concatenate([x[1:], x[-1:]])  # noqa: E731, one unit more
        less = lambda x: np.concatenate([x[:1], x[:-1]])  # noqa: E731
        struck, mirrored = v[1], self.mirror(v[1])
        out = np.zeros_like(v)
        has, none = self.place > 0, self.start[:-1]
        i = np.arange(self.sides)
        after = v[0][:, none][:, :, none]  # [held, bid queue, ask queue], no orders
        fell = np.einsum("hxy,xy->h", after, self.kernel.restart)
        rose = np.einsum("hyx,xy->h", after, self.kernel.restart)
        fell = np.where(has, more(fell)[:, None], fell[:, None])[:, :, None]
        rose = np.where(has, less(rose)[:, None], rose[:, None])[:, None, :]
        for mode, (mb, ma) in enumerate(((CALM, CALM), (HIT, FACING))):
            same, o = v[mode], out[mode]
            for q in range(self.kernel.size):
                s = slice(self.start[q], self.start[q + 1])
                o[:, :, s] += self.keep[mb, q] @ same[:, :, s]
                o[:, :, s] += self.fill[mb, q] @ more(same[:, :, s])
                o[:, :, s] += self.keep_large[mb, q] @ struck[:, :, s]
                o[:, :, s] += self.fill_large[mb, q] @ more(struck[:, :, s])
                o[:, s, :] += same[:, s, :] @ self.keep[ma, q].T
                o[:, s, :] += less(same[:, s, :]) @ self.fill[ma, q].T
                o[:, s, :] += mirrored[:, s, :] @ self.keep_large[ma, q].T
                o[:, s, :] += less(mirrored[:, s, :]) @ self.fill_large[ma, q].T
            o += self.move[mb][self.queue[None, :], i[:, None]] * fell
            o += self.move[ma][self.queue[:, None], i[None, :]] * rose
        out[1] += v[0] / self.window
        return out

    def _solve(self, policy, reward, guess, tol):
        """Find v and the average g with  leave v - flow(v) - act (v[target] - v) + g = reward.

        v is measured from the state in which a session starts, so the end of one adds nothing."""
        act, ref = 1 / self.rules.latency, self.ref
        target = self.target[policy, np.arange(self.size)]
        moving = np.flatnonzero(target != np.arange(self.size))
        where = target[moving]
        leave = self.leave_rate.ravel().copy()
        leave[moving] += act

        def apply(x):
            g, v = x[ref], x.copy()
            v[ref] = 0
            out = leave * v - self.flow(v.reshape(self.shape)).ravel() + g
            out[moving] -= act * v[where]
            return out / leave

        done = []
        op = LinearOperator((self.size, self.size), apply, dtype=float)
        x, _ = gmres(op, reward / leave, x0=guess, rtol=tol, atol=0, restart=50, maxiter=40,
                     callback=done.append, callback_type="pr_norm")  # fmt: skip
        gap = float(np.abs(apply(x) - reward / leave).max())
        self.iterations = len(done)
        return float(x[ref]), x, gap

    def evaluate(self, policy: np.ndarray, guess=None, tol: float = 1e-7, parts=True) -> Result:
        """The averages of a policy: an array of choices, one for each state."""
        policy = np.asarray(policy).reshape(-1)
        moves = self.target[policy, np.arange(self.size)] != np.arange(self.size)
        takes = ((policy >= SELL_NOW) & moves) / self.rules.latency
        profit = self.profit.ravel() - takes * self.now_cost
        held_squared = self.held_squared.ravel()
        reward = profit - self.rules.risk * held_squared
        score, values, gap = self._solve(policy, reward, guess, tol)
        if not parts:
            return Result(score, np.nan, np.nan, np.nan, gap, values)
        trades = self._solve(policy, self.fill_rate.ravel() + takes, None, tol)[0]
        held = self._solve(policy, held_squared, None, tol)[0]
        return Result(score, score + self.rules.risk * held, trades, held, gap, values)

    def improve(self, values: np.ndarray, policy: np.ndarray) -> np.ndarray:
        v = values.copy()
        v[self.ref] = 0
        size = np.arange(self.size)
        best = v[self.target[policy, size]] - self.now_cost * (
            (policy >= SELL_NOW) & (self.target[policy, size] != size)
        )
        new = policy.copy()
        for choice in range(6):
            to = self.target[choice]
            here = v[to] - (self.now_cost * (to != size) if choice >= SELL_NOW else 0.0)
            better = here > best + 1e-9
            new[better] = choice
            best = np.where(better, here, best)
        return new

    def solve(self, policy=None, rounds: int = 30, tol: float = 1e-7, log=None):
        """The best policy and its averages."""
        policy = np.full(self.size, BOTH, np.int8) if policy is None else policy.reshape(-1)
        guess, last = None, -np.inf
        for k in range(rounds):
            r = self.evaluate(policy, guess, tol, parts=False)
            new = self.improve(r.values, policy)
            if log:
                log(f"round {k}: {r.score:.6f} per second, {np.sum(new != policy):,} changes, "
                    f"{self.iterations} iterations")  # fmt: skip
            if (new == policy).all() or r.score - last < 1e-7 * abs(r.score):
                break
            policy, guess, last = new, r.values, r.score
        return policy.reshape(self.shape), self.evaluate(policy, r.values, tol)

    def with_rules(self, **changes) -> Model:
        return Model(self.kernel, replace(self.rules, **changes))
