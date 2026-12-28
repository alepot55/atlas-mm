"""The runs of the README give the numbers of the README."""

import importlib.util
from pathlib import Path

import pytest

from atlas_mm.agents.avellaneda_stoikov import ASConfig, AvellanedaStoikovAgent
from atlas_mm.agents.base import MarketMakingAgent, Quote
from atlas_mm.agents.rl_agent import RLConfig, RLMarketMaker

ROOT = Path(__file__).parent.parent
spec = importlib.util.spec_from_file_location("run_simulation", ROOT / "scripts/run_simulation.py")
run_simulation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_simulation)


def run(agent, seed=42):
    result = run_simulation.run_agent_simulation(agent, n_steps=5000, seed=seed)
    return round(result["pnl_series"][-1], 2), result["n_fills"], result["inventory_series"]


def ppo():
    config = RLConfig(n_spread_levels=5, n_skew_levels=5, base_quantity=5)
    return RLMarketMaker(config, max_inventory=50)


class TwoCents(MarketMakingAgent):
    """The example of the README."""

    def quote(self, state):
        bid = self.snap_to_tick(state.mid_price - 0.02)
        ask = self.snap_to_tick(state.mid_price + 0.02)
        buy = 5 if self.inventory < self.max_inventory else 0
        sell = 5 if self.inventory > -self.max_inventory else 0
        return Quote(bid, ask, bid_quantity=buy, ask_quantity=sell)


def test_formula():
    config = ASConfig(gamma=50.0, kappa=50.0, order_quantity=5)
    profit, trades, held = run(AvellanedaStoikovAgent(config, max_inventory=50))
    assert (profit, trades, held[-1]) == (-1.51, 370, -51)
    assert round(held.std(), 2) == 7.27


def test_random_prices():
    profit, trades, _ = run(ppo())
    assert (profit, trades) == (-5.70, 688)


def test_ppo():
    pytest.importorskip("stable_baselines3")
    agent = ppo()
    agent.load_model(str(ROOT / "models/ppo_mm.zip"))
    profit, trades, _ = run(agent)
    assert (profit, trades) == (-37.67, 2488)


def test_two_cents():
    profit, trades, held = run(TwoCents("two-cents", max_inventory=50))
    assert (profit, trades, held[-1]) == (2.08, 15, -50)
