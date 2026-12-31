import numpy as np
import pytest

torch = pytest.importorskip("torch")

from atlas_mm.market import rules  # noqa: E402
from atlas_mm.market.ppo import Settings, copy, policy_table, train  # noqa: E402


def test_learns_to_beat_always_quoting(small):
    model = small.with_rules(maker_fee=0.3)
    s = Settings(markets=256, steps=64, updates=30, batch=2048, bonus=0.0)
    learned = model.evaluate(policy_table(train(model, 0, s), model)).score
    assert model.evaluate(rules.always(model)).score < learned <= model.solve()[1].score + 1e-7


def test_the_network_can_hold_a_policy(small):
    policy, best = small.solve()
    learned = small.evaluate(policy_table(copy(small, policy, steps=300), small)).score
    nothing = small.evaluate(np.zeros(small.shape, np.int8)).score
    assert learned > nothing + 0.8 * (best.score - nothing)
