"""The proof holds for the exchange, and finds the fault in exchanges that have one."""

import pytest

from atlas_mm import proof
from atlas_mm.exchange import SELL, Exchange


@pytest.mark.parametrize("n, sequences", [(1, 4), (2, 20), (3, 112)])
def test_holds(n, sequences):
    result = proof.prove(n, workers=1)
    assert result.holds, result.counterexample
    assert result.sequences == sequences


class LastFirst(Exchange):
    """At one price the newest order trades first."""

    def _rest(self, id, side, price, quantity):
        super()._rest(id, side, price, quantity)
        self._orders[id].level.queue.rotate(1)


class WorstFirst(Exchange):
    """New prices go to the wrong place."""

    @staticmethod
    def _place(levels, rank):
        at = 0
        while at < len(levels) and levels[at].rank >= rank:
            at += 1
        return at


class Crossed(Exchange):
    """An order that could trade waits instead, if the prices are equal."""

    def submit(self, side, price, quantity):
        if price is not None and side == SELL and self.best_bid is not None:
            if price == self.best_bid:
                self._next += 1
                self._rest(self._next - 1, side, price, quantity)
                return self._next - 1, []
        return super().submit(side, price, quantity)


class KeepsCancelled(Exchange):
    """A cancelled order is still there."""

    def cancel(self, id):
        return id in self._orders


class RareFault(Exchange):
    """Wrong for one price and one quantity only. A test with chosen numbers would not see it."""

    def submit(self, side, price, quantity):
        if price is not None and price == 731 and quantity == 4099:
            quantity = quantity - 1
        return super().submit(side, price, quantity)


@pytest.mark.parametrize("broken", [LastFirst, WorstFirst, Crossed, KeepsCancelled, RareFault])
def test_finds_the_fault(broken):
    result = proof.prove(3, broken, workers=1)
    assert not result.holds
    assert result.counterexample


def test_the_fault_is_told_with_its_numbers():
    assert "4099 at 731" in proof.prove(1, RareFault, workers=1).counterexample
