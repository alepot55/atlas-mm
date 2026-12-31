"""The market maker of `exact`, one event at a time: many markets at once, or one for Gymnasium.

The rules are those of `exact`, state by state, so a policy learned here can be scored there
without playing it. A step is one event: an order of the others, a choice that takes effect, the
end of the moment after a large trade, or the end of the session.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np
from numba import njit, prange

from .exact import SESSION, Model
from .kernel import CALM, FACING, HIT

MODE, HELD, BID_QUEUE, BID_PLACE, ASK_QUEUE, ASK_PLACE = range(6)


@njit(cache=True)
def _pick(cumulative, u):
    return min(int(np.searchsorted(cumulative, u, side="right")), len(cumulative) - 1)


@njit(cache=True)
def _start(s, restart, n):
    x = _pick(restart, np.random.random())
    s[MODE], s[HELD], s[BID_PLACE], s[ASK_PLACE] = 0, 0, 0, 0
    if np.random.random() < 0.5:
        s[BID_QUEUE], s[ASK_QUEUE] = x // n, x % n
    else:
        s[BID_QUEUE], s[ASK_QUEUE] = x % n, x // n


@njit(cache=True)
def _step(s, choice, n, total, share, add, cancel, trade, large, refill, restart, jump, latency,
          risk, maker, taker, top, window):  # fmt: skip
    """Play one event. Returns the profit, the risk, and the seconds that passed."""
    held, b, pb, a, pa = s[HELD], s[BID_QUEUE], s[BID_PLACE], s[ASK_QUEUE], s[ASK_PLACE]
    # what the choice would change
    new_b, new_a, new_held = pb, pa, held
    if choice < 4:
        new_b = (pb if pb > 0 else b + 2) if choice in (1, 3) and held < top else 0
        new_a = (pa if pa > 0 else a + 2) if choice in (2, 3) and held > -top else 0
    elif choice == 4 and held > 0:
        new_held = held - 1
    elif choice == 5 and held < 0:
        new_held = held + 1
    act = 1 / latency if (new_b != pb or new_a != pa or new_held != held) else 0.0
    mode_b = CALM if s[MODE] == 0 else (HIT if s[MODE] == 1 else FACING)
    mode_a = CALM if s[MODE] == 0 else (HIT if s[MODE] == 2 else FACING)
    fade = 1 / window if s[MODE] else 0.0
    of_bid, of_ask = total[mode_b, b, a], total[mode_a, a, b]
    rate = of_bid + of_ask + act + fade + 1 / SESSION
    wait = np.random.exponential(1 / rate)
    cost = risk * held * held * wait
    u = np.random.random() * rate
    if u < act:
        s[BID_PLACE], s[ASK_PLACE], s[HELD] = new_b, new_a, new_held
        return (-0.5 - taker if new_held != held else 0.0), cost, wait
    u -= act
    if u < fade:
        s[MODE] = 0
        return 0.0, cost, wait
    u -= fade
    if u >= of_bid + of_ask:
        _start(s, restart, n)
        return 0.0, cost, wait
    side = 0 if u < of_bid else 1
    m, q, o, p = (mode_b, b, a, pb) if side == 0 else (mode_a, a, b, pa)
    sign = 1 if side == 0 else -1
    queue, place = (BID_QUEUE, BID_PLACE) if side == 0 else (ASK_QUEUE, ASK_PLACE)
    what = _pick(share[m, q, o], np.random.random())
    u = np.random.random()
    lots, ahead = q + 1, p - 1
    if what == 0:
        s[queue] = min(q + _pick(add[m, q, o], u), n - 1)
        return 0.0, cost, wait
    if what == 1:
        v = _pick(cancel[m, q, o], u)
        s[queue] = q - v
        if p > 0:
            now = max(ahead * (lots - v) / lots, min(ahead, 1))
            low = int(now + 1e-9)
            s[place] = 1 + low + (np.random.random() < now - low - 1e-9)
        return 0.0, cost, wait
    if what == 2 or what == 3:
        v = _pick((trade if what == 2 else large)[m, q, o], u)
        s[queue] = q - v
        if what == 3:
            s[MODE] = side + 1
        if p == 0:
            return 0.0, cost, wait
        if v > ahead or ahead == 0:
            s[place] = 0
            s[HELD] += sign
            return 0.5 - maker, cost, wait
        s[place] = p - v
        return 0.0, cost, wait
    earned = 0.0
    if p > 0:
        s[place] = 0
        s[HELD] += sign
        earned = 0.5 - maker
    if what == 5:
        s[queue] = _pick(refill[m, q, o], u)
        return earned, cost, wait
    ticks = _pick(jump, np.random.random()) - 2
    earned -= sign * ticks * s[HELD]
    x = _pick(restart, u)
    other = ASK_QUEUE if side == 0 else BID_QUEUE
    s[queue], s[other] = x // n, x % n
    s[MODE], s[BID_PLACE], s[ASK_PLACE] = 0, 0, 0
    return earned, cost, wait


@njit(parallel=True, cache=True)
def _steps(states, choices, out, args):
    chunks = 64
    count = len(states)
    for c in prange(chunks):
        for k in range(c * count // chunks, (c + 1) * count // chunks):
            choice = choices[k]
            out[k] = _step(states[k], choice, *args)


@njit(parallel=True, cache=True)
def _play(states, start, policy, steps, args):
    """Play a policy, an array over the states of `exact`. Totals of each market."""
    totals = np.zeros((len(states), 5))
    top = args[-2]
    swap = np.array([0, 2, 1, 3, 5, 4])
    for k in prange(len(states)):
        s = states[k]
        for _ in range(steps):
            x, y = start[s[BID_QUEUE]] + s[BID_PLACE], start[s[ASK_QUEUE]] + s[ASK_PLACE]
            if s[MODE] == 2:
                choice = swap[policy[1, top - s[HELD], y, x]]
            else:
                choice = policy[s[MODE], s[HELD] + top, x, y]
            held = s[HELD]
            profit, cost, wait = _step(s, choice, *args)
            totals[k, 0] += profit
            totals[k, 1] += cost
            totals[k, 2] += wait
            totals[k, 3] += held * held * wait
            totals[k, 4] += abs(s[HELD] - held) == 1
    return totals


@njit(parallel=True)
def _seed(seed):
    for i in prange(256):
        np.random.seed(seed + i)


class Markets:
    """`count` independent markets that advance together."""

    def __init__(self, model: Model, count: int, seed: int = 0) -> None:
        k, r = model.kernel, model.rules
        parts = [k.add.sum(3), k.cancel.sum(3), k.trade.sum(3), k.large.sum(3), k.move,
                 k.refill.sum(3)]  # fmt: skip
        parts = np.stack(parts, 3)

        def cumulative(x):
            c = np.cumsum(x, -1)
            return np.ascontiguousarray(c / np.maximum(c[..., -1:], 1e-300))

        self.model = model
        self.args = (
            k.size, parts.sum(3), cumulative(parts), cumulative(k.add), cumulative(k.cancel),
            cumulative(k.trade), cumulative(k.large), cumulative(k.refill),
            cumulative(k.restart.ravel()), cumulative(k.jump), r.latency, r.risk, r.maker_fee,
            r.taker_fee, r.max_held, model.window,
        )  # fmt: skip
        _seed(seed)
        self.states = np.zeros((count, 6), np.int64)
        self.states[:, [BID_QUEUE, ASK_QUEUE]] = k.size // 2
        self.out = np.zeros((count, 3))

    def step(self, choices: np.ndarray) -> np.ndarray:
        """Advance every market by one event: [profit, risk, seconds] of each."""
        _steps(self.states, choices, self.out, self.args)
        return self.out

    def play(self, policy: np.ndarray, steps: int) -> dict[str, float]:
        policy = np.asarray(policy, np.int8).reshape(self.model.shape)
        t = _play(self.states, self.model.start, policy, steps, self.args)
        seconds = t[:, 2].sum()
        each = (t[:, 0] - t[:, 1]) / t[:, 2]
        return {
            "score": (t[:, 0].sum() - t[:, 1].sum()) / seconds,
            "error": float(each.std() / np.sqrt(len(each))),
            "profit": t[:, 0].sum() / seconds,
            "trades": t[:, 4].sum() / seconds,
            "held_squared": t[:, 3].sum() / seconds,
        }


def features(model: Model) -> np.ndarray:
    """What a learned policy sees in each state of `exact`: [state, feature], from -1 to 1."""
    n, top = model.kernel.size, model.rules.max_held
    lots, place = (model.queue + 1) / n, model.place
    has = (place > 0).astype(float)
    ahead = np.where(place > 0, (place - 1) / n, 0.0)
    side = np.stack([lots, has, ahead, 1 / (model.queue + 1.0), has / np.maximum(place, 1)], 1)
    shape = model.shape
    out = np.empty((*shape, 13), np.float32)
    out[..., 0] = np.arange(2)[:, None, None, None]
    out[..., 1] = (model.held / top)[None, :, None, None]
    out[..., 2:7] = side[None, None, :, None]
    out[..., 7:12] = side[None, None, None, :]
    out[..., 12] = (lots[:, None] - lots[None, :]) / (lots[:, None] + lots[None, :])
    return out.reshape(model.size, 13)


def index(model: Model, states: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The number of each state in `exact`, and whether it is seen from the other side."""
    s = states
    bid = model.start[s[:, BID_QUEUE]] + s[:, BID_PLACE]
    ask = model.start[s[:, ASK_QUEUE]] + s[:, ASK_PLACE]
    other = s[:, MODE] == 2
    held = np.where(other, -s[:, HELD], s[:, HELD]) + model.rules.max_held
    x, y = np.where(other, ask, bid), np.where(other, bid, ask)
    _, h, b, a = model.shape
    return (((s[:, MODE] > 0) * h + held) * b + x) * a + y, other


SWAP = np.array([0, 2, 1, 3, 5, 4])


class MarketMakingEnv(gym.Env):
    """One market for Gymnasium. The reward is profit minus risk, in ticks.

    A step lasts a random time, in `info["seconds"]`. The six actions are the choices of `exact`.
    An episode is cut after `steps` events and never ends by itself.
    """

    metadata = {"render_modes": []}

    def __init__(self, model: Model, steps: int = 5000) -> None:
        self.model, self.steps = model, steps
        self.table = features(model)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, (13,), np.float32)
        self.action_space = gym.spaces.Discrete(6)

    def _look(self):
        i, other = index(self.model, self.markets.states)
        self.other = bool(other[0])
        return self.table[i[0]].copy()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.markets = Markets(self.model, 1, int(self.np_random.integers(2**31)))
        self.done = 0
        return self._look(), {}

    def step(self, action):
        choice = SWAP[action] if self.other else action
        profit, risk, seconds = self.markets.step(np.array([choice]))[0]
        self.done += 1
        info = {"seconds": seconds, "profit": profit, "held": int(self.markets.states[0, HELD])}
        return self._look(), float(profit - risk), False, self.done >= self.steps, info
