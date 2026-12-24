"""PPO reads the same six numbers in the simulation script as in the training environment."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from atlas_mm.agents.rl_agent import RLConfig, RLMarketMaker
from atlas_mm.simulation.environment import EnvConfig, MarketMakingEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_simulation import run_agent_simulation  # noqa: E402


class Recorder:
    """Stands in for the trained model: buys up to the limit, then sells, and keeps what it saw."""

    def __init__(self):
        self.seen = []

    def predict(self, obs, deterministic=True):
        self.seen.append(obs)
        return np.array([len(self.seen) % 3, 4 if obs[3] > 0.5 else 0]), None


def test_ppo_sees_in_the_simulation_what_it_saw_in_training():
    steps, seed = 400, 7
    agent = RLMarketMaker(RLConfig(), max_inventory=50)
    agent._model = Recorder()
    run = run_agent_simulation(agent, n_steps=steps, seed=seed)

    env = MarketMakingEnv(EnvConfig(n_steps=steps, seed=seed))
    env.reset()
    for _ in range(50):  # the script warms its book up with 100 calls, the environment with 50
        for ev in env.flow_gen.generate_orders(100.0, 0.01, dt=0.1):
            env.engine.process_order(ev.side, ev.price, ev.quantity, ev.agent_id, ev.order_type)
    model, obs, held = Recorder(), env._get_obs(), [0]
    for _ in range(steps):
        obs, *_, info = env.step(model.predict(obs)[0])
        held.append(info["inventory"])

    assert run["n_fills"] > 0
    np.testing.assert_array_equal(np.array(agent._model.seen), np.array(model.seen))
    assert list(run["inventory_series"]) == held
