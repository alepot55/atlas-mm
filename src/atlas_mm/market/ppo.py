"""PPO (Schulman et al., 2017) on many markets at once, scored exactly.

The policy sees the features of `env.features` and picks one of the six choices. Seconds, not
steps, set the discount, because events do not come at a regular pace. The trained policy is read
out as an array over all the states, and `exact.Model.evaluate` gives its average.

The first policy nearly always wants both orders, and training teaches it when not to. A policy that
starts by choosing at random withdraws every order long before its turn, and learns not to trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from .env import SWAP, Markets, features, index
from .exact import BOTH, Model


@dataclass(frozen=True)
class Settings:
    markets: int = 4096
    steps: int = 128
    updates: int = 120
    epochs: int = 3
    batch: int = 8192
    width: int = 64
    rate: float = 3e-3
    clip: float = 0.2
    entropy: float = 0.01  # falls to none by the end, like the rate
    horizon: float = 20.0  # seconds
    trace: float = 0.9  # lambda of the advantages
    both: float = 2.0  # how much the first policy prefers to have both orders
    bonus: float = 0.3  # ticks added to each trade at first, down to none at 60% of the training
    known: bool = True  # reward each state with what it earns on average, not with what happened


class Network(nn.Module):
    def __init__(self, inputs: int, width: int, both: float = 0.0, choices: int = 6) -> None:
        super().__init__()

        def body(outputs, gain):
            layers = [nn.Linear(inputs, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh(),
                      nn.Linear(width, outputs)]  # fmt: skip
            for i in (0, 2, 4):
                nn.init.orthogonal_(layers[i].weight, gain if i == 4 else 2**0.5)
                nn.init.zeros_(layers[i].bias)
            return nn.Sequential(*layers)

        self.policy, self.value = body(choices, 0.01), body(1, 1.0)
        with torch.no_grad():
            self.policy[-1].bias[BOTH] = both


def policy_table(network: Network, model: Model) -> np.ndarray:
    """The preferred choice of the network in every state."""
    with torch.no_grad():
        seen = torch.from_numpy(features(model))
        best = [network.policy(x).argmax(1).numpy() for x in seen.split(1 << 16)]
    return np.concatenate(best).astype(np.int8)


def train(model: Model, seed: int = 0, settings: Settings = Settings(), log=None) -> Network:
    s = settings
    torch.manual_seed(seed)
    table = torch.from_numpy(features(model))
    earns = (model.profit - model.rules.risk * model.held_squared).ravel()
    fills = model.fill_rate.ravel()
    cost_now = model.now_cost
    network = Network(table.shape[1], s.width, s.both)
    adam = torch.optim.Adam(network.parameters(), s.rate, eps=1e-5)
    markets = Markets(model, s.markets, seed)
    seen = np.zeros((s.steps + 1, s.markets), np.int64)
    choices, logs = (
        torch.zeros((s.steps, s.markets), dtype=torch.long),
        torch.zeros(s.steps, s.markets),
    )
    rewards, waits = (
        np.zeros((s.steps, s.markets), np.float32),
        np.zeros((s.steps, s.markets), np.float32),
    )
    seen[0], other = index(model, markets.states)
    for update in range(s.updates):
        for group in adam.param_groups:
            group["lr"] = s.rate * (1 - update / s.updates)
        spread = s.entropy * (1 - update / s.updates)
        extra = s.bonus * max(0.0, 1 - update / (0.6 * s.updates))
        for t in range(s.steps):
            with torch.no_grad():
                p = torch.log_softmax(network.policy(table[seen[t]]), 1)
                noise = -torch.log(-torch.log(torch.rand_like(p).clamp(1e-9, 1 - 1e-7)))
                choice = (p + noise).argmax(1)
            choices[t], logs[t] = choice, p.gather(1, choice[:, None])[:, 0]
            real, held = choice.numpy(), markets.states[:, 1].copy()
            out = markets.step(np.where(other, SWAP[real], real))
            took = out[:, 0] == -cost_now
            waits[t] = out[:, 2]
            if s.known:
                rate = earns[seen[t]] + extra * fills[seen[t]]
                rewards[t] = rate * out[:, 2] - cost_now * took
            else:
                filled = (markets.states[:, 1] != held) & ~took
                rewards[t] = out[:, 0] - out[:, 1] + extra * filled
            seen[t + 1], other = index(model, markets.states)
        with torch.no_grad():
            value = network.value(table[torch.from_numpy(seen)].reshape(-1, table.shape[1]))
            value = value.reshape(s.steps + 1, s.markets).numpy()
        keep = np.exp(-waits / s.horizon)
        gain, last = np.zeros_like(rewards), np.zeros(s.markets, np.float32)
        for t in reversed(range(s.steps)):
            last = rewards[t] + keep[t] * value[t + 1] - value[t] + keep[t] * s.trace * last
            gain[t] = last
        target = torch.from_numpy(gain + value[:-1]).reshape(-1)
        gain = torch.from_numpy(gain).reshape(-1)
        where = torch.from_numpy(seen[:-1]).reshape(-1)
        chosen, before = choices.reshape(-1), logs.reshape(-1)
        for _ in range(s.epochs):
            for pick in torch.randperm(len(where)).split(s.batch):
                x, g = table[where[pick]], gain[pick]
                p = torch.log_softmax(network.policy(x), 1)
                ratio = (p.gather(1, chosen[pick][:, None])[:, 0] - before[pick]).exp()
                g = (g - g.mean()) / (g.std() + 1e-8)
                gained = torch.min(ratio * g, ratio.clamp(1 - s.clip, 1 + s.clip) * g).mean()
                entropy = -(p.exp() * p).sum(1).mean()
                error = (network.value(x)[:, 0] - target[pick]).square().mean()
                adam.zero_grad()
                (error * 0.5 - gained - spread * entropy).backward()
                nn.utils.clip_grad_norm_(network.parameters(), 0.5)
                adam.step()
        if log and (update + 1) % 20 == 0:
            log(update + 1, network)
    return network


def copy(model: Model, policy: np.ndarray, seed: int = 0, steps: int = 5000) -> Network:
    """The same network, taught to repeat a policy on the states that the policy visits.

    It tells whether the network can hold a good policy, apart from whether PPO finds one.
    """
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    policy = np.asarray(policy).reshape(-1)
    markets = Markets(model, 4096, seed)
    markets.play(policy, 4000)
    seen = []
    for _ in range(1500):  # one choice in fifty is random, to see what is around as well
        now, other = index(model, markets.states)
        seen.append(now)
        choice = policy[now].astype(np.int64)
        chance = rng.random(len(choice)) < 0.02
        choice[chance] = rng.integers(0, 6, chance.sum())
        markets.step(np.where(other, SWAP[choice], choice))
    where = torch.from_numpy(np.concatenate(seen))
    table, right = torch.from_numpy(features(model)), torch.from_numpy(policy.astype(np.int64))
    network = Network(table.shape[1], Settings().width)
    adam = torch.optim.Adam(network.policy.parameters(), 3e-3)
    for step in range(steps):
        for group in adam.param_groups:
            group["lr"] = 3e-3 * (1 - step / steps)
        pick = where[torch.randint(len(where), (4096,))]
        error = nn.functional.cross_entropy(network.policy(table[pick]), right[pick])
        adam.zero_grad()
        error.backward()
        adam.step()
    return network
