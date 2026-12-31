"""The exact solution, the simulation and the replay of a day have to say the same thing."""

from dataclasses import fields, replace

import numpy as np
import pytest

from atlas_mm.market import rules
from atlas_mm.market.data import Day
from atlas_mm.market.env import MarketMakingEnv, Markets
from atlas_mm.market.exact import BOTH, NOTHING, Model, Rules
from atlas_mm.market.kernel import CALM, HIT, Counts, Kernel, count_day
from atlas_mm.market.replay import replay
from atlas_mm.market.simulate import simulate


def test_rates_in_and_out_balance(small):
    np.testing.assert_allclose(small.flow(np.ones(small.shape)) + 1 / 3600, small.leave_rate)


def test_doing_nothing_earns_nothing(small):
    r = small.evaluate(np.full(small.size, NOTHING))
    assert abs(r.score) < 1e-9 and abs(r.trades) < 1e-9


@pytest.mark.parametrize("name", ["always", "inventory", "best"])
def test_exact_average_is_the_simulated_one(small, name):
    policy = {
        "always": lambda: rules.always(small),
        "inventory": lambda: rules.inventory(small, 1),
        "best": lambda: small.solve()[0],
    }[name]()
    exact = small.evaluate(policy)
    markets = Markets(small, 2000, seed=1)
    markets.play(policy, 500)
    played = markets.play(policy, 5000)
    assert exact.residual < 1e-5
    assert abs(played["score"] - exact.score) < 4 * played["error"]
    assert played["trades"] == pytest.approx(exact.trades, rel=0.02)
    assert played["held_squared"] == pytest.approx(exact.held_squared, rel=0.03)


def test_nothing_beats_the_best_policy(small):
    policy, best = small.solve()
    others = [rules.always(small), rules.inventory(small, 1), rules.queues(small, 2, 2)]
    r = np.random.default_rng(0)
    for _ in range(5):  # the best policy with one state in ten changed at random
        changed = policy.copy()
        at = r.random(policy.shape) < 0.1
        changed[at] = r.integers(0, 6, at.sum())
        others.append(changed)
    for other in others:
        assert small.evaluate(other).score <= best.score + 1e-7


def test_a_slower_market_maker_earns_less(small):
    scores = [small.with_rules(latency=x).solve()[1].score for x in (0.01, 0.1, 1.0)]
    assert scores[0] > scores[1] > scores[2]


def day(rows):
    """time, bid, bid quantity, ask quantity, sold, bought. The gap is one tick."""
    t, bid, qb, qa, sold, bought = np.array(rows, float).T
    return Day(t, bid.astype(np.int64), bid.astype(np.int64) + 1, qb, qa, sold, bought)


def test_replay_waits_for_its_turn():
    model = Model(Kernel.load(), Rules(max_held=1, maker_fee=0, latency=0.0))
    policy = np.full(model.shape, BOTH, np.int8)
    u = model.kernel.unit
    quiet = [(0, 100, 5 * u, 5 * u, 0, 0), (1, 100, 5 * u, 5 * u, 0, 0)]
    # 5 lots are in front: a sale of 3 does not reach the order, one of 3 more does
    first = quiet + [(2, 100, 2 * u, 5 * u, 3 * u, 0)]
    assert replay(day(first), model, policy).trades == 0
    r = replay(day(first + [(3, 100, 1 * u, 5 * u, 3 * u, 0)]), model, policy)
    assert (r.trades, r.held[-1], r.profit[-1]) == (1, 1, 0.5)
    # the price falls through the order: it is filled, and loses half a tick
    r = replay(day(quiet + [(2, 99, 5 * u, 5 * u, 0, 0)]), model, policy)
    assert (r.trades, r.held[-1], r.profit[-1]) == (1, 1, -0.5)


def test_replay_is_late_by_the_latency():
    model = Model(Kernel.load(), Rules(max_held=1, maker_fee=0))
    policy = np.full(model.shape, BOTH, np.int8)
    u = model.kernel.unit
    rows = [(0, 100, u, 5 * u, 0, 0), (0.02, 100, u, 5 * u, 2 * u, 0)]
    assert replay(day(rows), model, policy, latency=0.01).trades == 1
    assert replay(day(rows), model, policy, latency=0.03).trades == 0


def test_counts_what_is_in_a_day():
    rows = [
        (0, 100, 5, 5, 0, 0),
        (1, 100, 7, 5, 0, 0),  # 2 added to the bid
        (3, 100, 4, 5, 3, 0),  # 3 sold
        (4, 99, 6, 2, 0, 0),  # the bid runs out
        (9, 99, 6, 1, 0, 0),  # 1 cancelled at the ask
    ]
    c = count_day(day(rows), unit=1.0, n=8)
    assert c.add[CALM, 4, 4, 2] == 1 and c.add.sum() == 1
    assert c.large[CALM, 6, 4, 3] == 1 and c.large.sum() == 1 and c.trade.sum() == 0
    assert c.move[:, 3, 4].sum() == 1 and c.move.sum() == 1
    assert c.restart[5, 1] == 1
    assert c.cancel[CALM, 1, 5, 1] == 1 and c.cancel.sum() == 1
    assert c.seconds.sum() == pytest.approx(2 * 9)  # each second counts for both queues
    assert 0 < c.seconds[HIT, 3, 4] <= 1


def test_the_model_counted_on_its_own_days_comes_back():
    """Draw days from known rates and count them: the rates are the same.

    Without the prices that go and come back at once, which count as no move, and without the moment
    after a large trade, which a day does not show and the count draws again.
    """
    k = Kernel.load()
    k = replace(k, trade=k.trade + k.large, large=np.zeros_like(k.large), window=0.0)
    k.jump[2] = 0
    k.jump[:] = k.jump / k.jump.sum()
    c = Counts.empty(k.size)
    for seed in range(3):
        c += count_day(simulate(k, 86400, seed), k.unit, k.size, window=0.0)
    again = Kernel.from_counts(c, k.unit, window=0.0)
    weight = c.seconds[CALM].copy()
    weight[-1] = 0  # nothing shows when a full queue grows
    for name in ("move", "trade", "add", "cancel"):
        a, b = getattr(k, name)[CALM], getattr(again, name)[CALM]
        a, b = (x.sum(-1) if x.ndim == 3 else x for x in (a, b))
        assert (b * weight).sum() == pytest.approx((a * weight).sum(), rel=0.03), name
        assert (np.abs(a - b) * weight).sum() < 0.15 * (a * weight).sum(), name
    assert again.mean_jump == pytest.approx(k.mean_jump, rel=0.03)


def test_the_shipped_kernel_survives_a_round_trip(tmp_path):
    k = Kernel.load()
    k.save(tmp_path / "k.npz")
    again = Kernel.load(tmp_path / "k.npz")
    for f in fields(k):
        np.testing.assert_allclose(getattr(again, f.name), getattr(k, f.name), rtol=1e-6)


def test_gymnasium_accepts_the_environment(small):
    from gymnasium.utils.env_checker import check_env

    env = MarketMakingEnv(small, steps=50)
    check_env(env, skip_render_check=True)
    env.reset(seed=1)
    done = False
    while not done:
        *_, done, info = env.step(env.action_space.sample())
        assert abs(info["held"]) <= small.rules.max_held and info["seconds"] > 0
