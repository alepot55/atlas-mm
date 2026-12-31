"""The exchange on examples a person can follow, and against the rules on long random runs."""

import random

import pytest

from atlas_mm.exchange import BUY, SELL, Exchange, Fill
from atlas_mm.proof import Rules


def test_empty():
    x = Exchange()
    assert (x.best_bid, x.best_ask, x.waiting()) == (None, None, [])
    assert x.submit(BUY, None, 5) == (0, [])
    assert x.waiting() == []


def test_the_example_of_the_readme():
    x = Exchange()
    first, _ = x.submit(SELL, 10_002, 5)
    second, _ = x.submit(SELL, 10_001, 5)
    x.submit(BUY, 9_999, 5)
    buyer, fills = x.submit(BUY, None, 8)
    assert fills == [Fill(second, buyer, 10_001, 5), Fill(first, buyer, 10_002, 3)]
    assert x.cancel(first)
    assert x.depth(BUY) == [(9_999, 5)]
    assert x.depth(SELL) == []


def test_oldest_first_at_one_price_and_a_part_keeps_its_place():
    x = Exchange()
    a, b = x.submit(BUY, 100, 5)[0], x.submit(BUY, 100, 5)[0]
    assert [f.maker for f in x.submit(SELL, 100, 3)[1]] == [a]
    assert [(f.maker, f.quantity) for f in x.submit(SELL, 100, 4)[1]] == [(a, 2), (b, 2)]
    assert x.depth(BUY) == [(100, 3)]


def test_what_is_left_of_a_priced_order_waits():
    x = Exchange()
    x.submit(SELL, 100, 2)
    x.submit(BUY, 101, 5)
    assert (x.best_bid, x.best_ask) == (101, None)


def test_a_cancelled_order_is_skipped_and_cannot_be_cancelled_twice():
    x = Exchange()
    a, b = x.submit(SELL, 100, 1)[0], x.submit(SELL, 100, 1)[0]
    assert x.cancel(a) and not x.cancel(a) and not x.cancel(99)
    assert x.submit(BUY, 100, 1)[1][0].maker == b
    assert x.best_ask is None and not x.cancel(b)


@pytest.mark.parametrize("side, quantity", [(2, 1), (BUY, 0), (SELL, -1)])
def test_refuses_what_makes_no_sense(side, quantity):
    with pytest.raises(ValueError):
        Exchange().submit(side, 100, quantity)


@pytest.mark.parametrize("seed", range(5))
def test_long_random_runs_follow_the_rules(seed):
    r = random.Random(seed)
    real, rules = Exchange(), Rules()
    for i in range(3000):
        if r.random() < 0.4 and i:
            id = r.randrange(i)
            assert real.cancel(id) == rules.cancel(id)
        else:
            side, price = r.randrange(2), None if r.random() < 0.1 else r.randrange(90, 111)
            quantity = r.randrange(1, 20)
            a, b = real.submit(side, price, quantity), rules.submit(side, price, quantity)
            assert a[0] == b[0] and [tuple(f) for f in a[1]] == b[1]
        rules.next = real._next
        assert [list(o) for o in real.waiting()] == rules.orders
        for side in (BUY, SELL):
            levels = {}
            for _, s, price, left in rules.orders:
                if s == side:
                    levels[price] = levels.get(price, 0) + left
            assert real.depth(side, 100) == sorted(levels.items(), reverse=side == BUY)
