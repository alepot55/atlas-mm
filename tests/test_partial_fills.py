"""An order of the agent that waits in the book can be filled in parts.

Every part has to be counted, and what is left has to be cancelled at the next step. The same two
tests run on the simulation script and on the training environment, with a book and an order flow
written by hand.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from atlas_mm.agents.base import AgentState, MarketMakingAgent, Quote
from atlas_mm.engine.matching import MatchingEngine
from atlas_mm.engine.orders import OrderType, Side
from atlas_mm.simulation.environment import EnvConfig, MarketMakingEnv
from atlas_mm.simulation.flow_generator import OrderEvent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_simulation  # noqa: E402

TWO_PARTS = [[(Side.ASK, 2), (Side.ASK, 3)], []]
PART_THEN_MORE = [[(Side.ASK, 2)], [(Side.ASK, 5)]]
WARM_UP = 100  # calls run_agent_simulation makes before the first step


class Script:
    """Order flow that sends, at each step, the market orders of a list."""

    def __init__(self, steps, skip=0):
        self.steps = [[]] * skip + steps

    def generate_orders(self, mid_price, tick_size, dt):
        return [OrderEvent(side, None, n, OrderType.MARKET) for side, n in self.steps.pop(0)]


class Lowering(MarketMakingAgent):
    """Buys 5 at 99.99, then 5 at 99.98, and so on. Never sells."""

    def reset(self):
        super().reset()
        self.trades = []

    def quote(self, state: AgentState) -> Quote:
        bid = self.snap_to_tick(99.99 - 0.01 * state.step)
        return Quote(bid, bid + 0.05, bid_quantity=5, ask_quantity=0)

    def on_fill(self, side, price, quantity):
        super().on_fill(side, price, quantity)
        self.trades.append((price, quantity))


def run_script(monkeypatch, steps):
    monkeypatch.setattr(run_simulation, "FlowGenerator", lambda _: Script(steps, WARM_UP))
    for trader in ("NoiseTrader", "MomentumTrader"):
        monkeypatch.setattr(
            getattr(run_simulation, trader), "act", lambda self, mid_price, tick_size, dt: []
        )
    agent = Lowering("lowering", max_inventory=50)
    return agent, run_simulation.run_agent_simulation(agent, n_steps=len(steps), seed=1)


def run_env(steps):
    """Bids 1 tick below the price, then 2 ticks below it. The asks are never reached."""
    env = MarketMakingEnv(EnvConfig(n_steps=10, seed=1))
    env.reset()
    env.engine = MatchingEngine()
    env.flow_gen = Script(steps)
    env._bg_agents = []
    held = []
    for spread_level, _ in enumerate(steps):
        env.step(np.array([spread_level, 2]))
        held.append(env._inventory)
    return env, held


class TestSimulationScript:
    def test_order_filled_in_two_parts_counts_both(self, monkeypatch):
        agent, run = run_script(monkeypatch, TWO_PARTS)
        assert agent.trades == [(99.99, 2), (99.99, 3)]
        assert run["n_fills"] == 2
        assert list(run["inventory_series"]) == [0, 5, 5]

    def test_order_filled_in_part_is_cancelled_at_the_next_step(self, monkeypatch):
        agent, run = run_script(monkeypatch, PART_THEN_MORE)
        # the 3 left at 99.99 are gone, so the second seller meets the new order at 99.98
        assert agent.trades == [(99.99, 2), (99.98, 5)]
        assert list(run["inventory_series"]) == [0, 2, 7]


class TestTrainingEnvironment:
    def test_order_filled_in_two_parts_counts_both(self):
        env, held = run_env(TWO_PARTS)
        assert held == [5, 5]
        assert env._cash == pytest.approx(-5 * 99.99)

    def test_order_filled_in_part_is_cancelled_at_the_next_step(self):
        env, held = run_env(PART_THEN_MORE)
        assert held == [2, 7]
        assert env._cash == pytest.approx(-2 * 99.99 - 5 * 99.98)
