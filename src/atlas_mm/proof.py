"""Prove that `exchange.py` follows the rules, for every price and every quantity.

The code of the exchange is run as it is. Prices and quantities are not numbers but unknowns of the
solver Z3. When the code compares two of them, both answers are followed if both are possible, each
with what it says about the unknowns. At the end of every path Z3 looks for prices and quantities
that lead there and break a rule. If there are none on any path, the rules hold for all of them.

What is fixed is the kind and the number of the messages. `prove(n)` takes every sequence of n
messages: buy or sell, with a price or without, or the cancellation of any earlier order.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import product

import z3

from .exchange import BUY, SELL, Exchange


class _Paths:
    """Runs a function again and again until every possible combination of answers is seen."""

    def __init__(self, *known) -> None:
        self.solver = z3.Solver()
        self.solver.add(*known)
        self.answers: list[tuple] = []  # condition, answer, is the other answer still to try
        self.at = 0

    def _possible(self, condition) -> bool:
        return self.solver.check(condition) == z3.sat

    def _take(self, condition, answer: bool, more: bool) -> None:
        self.answers.append((condition, answer, more))
        self.solver.push()
        self.solver.add(condition if answer else z3.Not(condition))

    def ask(self, condition) -> bool:
        condition = z3.simplify(condition)
        if z3.is_true(condition) or z3.is_false(condition):
            return z3.is_true(condition)
        if self.at == len(self.answers):
            yes = self._possible(condition)
            self._take(condition, yes, yes and self._possible(z3.Not(condition)))
        self.at += 1
        return self.answers[self.at - 1][1]

    def run(self, body: Callable[[], None]) -> int:
        """The number of paths."""
        for count in range(1, 1 << 62):
            self.at = 0
            body()
            while self.answers and not self.answers[-1][2]:
                self.answers.pop()
                self.solver.pop()
            if not self.answers:
                return count
            condition = self.answers.pop()[0]
            self.solver.pop()
            self._take(condition, False, False)
        raise AssertionError


class _Unknown:
    """A whole number that is not known. A comparison is a question to the paths."""

    __slots__ = ("term", "paths")
    __hash__ = None  # type: ignore[assignment]

    def __init__(self, term, paths: _Paths) -> None:
        self.term, self.paths = term, paths

    def _ask(self, condition) -> bool:
        return self.paths.ask(condition)

    def __lt__(self, other):
        return self._ask(self.term < _term(other))

    def __le__(self, other):
        return self._ask(self.term <= _term(other))

    def __gt__(self, other):
        return self._ask(self.term > _term(other))

    def __ge__(self, other):
        return self._ask(self.term >= _term(other))

    def __eq__(self, other):
        return self._ask(self.term == _term(other))

    def __add__(self, other):
        return _Unknown(self.term + _term(other), self.paths)

    def __sub__(self, other):
        return _Unknown(self.term - _term(other), self.paths)

    def __neg__(self):
        return _Unknown(-self.term, self.paths)

    __radd__ = __add__


def _term(x):
    return x.term if isinstance(x, _Unknown) else x


class Rules:
    """What an exchange has to do, in the plainest way: look at every waiting order each time.

    An order that arrives trades with the waiting order that has the best price, and among those
    with the one that came first, at its price, until it is finished or the price is not good
    enough. What is left waits, if it has a price.
    """

    def __init__(self) -> None:
        self.orders: list[list] = []  # id, side, price, left, in the order of arrival
        self.next = 0

    def submit(self, side, price, quantity):
        taker, fills = self.next, []
        self.next += 1
        while quantity > 0:
            best = None
            for order in self.orders:
                if order[1] == side:
                    continue
                if best is None or (order[2] < best[2] if side == BUY else order[2] > best[2]):
                    best = order
            if best is None:
                break
            if price is not None and (price < best[2] if side == BUY else price > best[2]):
                break
            traded = quantity if quantity < best[3] else best[3]
            fills.append((best[0], taker, best[2], traded))
            quantity, best[3] = quantity - traded, best[3] - traded
            if best[3] == 0:
                self.orders.remove(best)
        if price is not None and quantity > 0:
            self.orders.append([taker, side, price, quantity])
        return taker, fills

    def cancel(self, id):
        for order in self.orders:
            if order[0] == id:
                self.orders.remove(order)
                return True
        return False


@dataclass
class Proof:
    holds: bool
    sequences: int
    paths: int
    counterexample: str | None = None


def sequences(n: int) -> Iterator[tuple]:
    """Every sequence of n messages: (side, has a price) or the number of an order to cancel."""

    def extend(done: tuple, orders: int):
        if len(done) == n:
            yield done
            return
        for side, priced in product((BUY, SELL), (True, False)):
            yield from extend((*done, (side, priced)), orders + 1)
        for id in range(orders):
            if not any(type(m) is int and m == id for m in done):
                yield from extend((*done, id), orders)

    return extend((), 0)


class _BrokenError(Exception):
    pass


def check(messages: tuple, exchange: Callable[[], Exchange] = Exchange) -> Proof:
    """Compare the exchange with the rules on one sequence, for all prices and quantities."""
    prices = [z3.Int(f"price_{i}") for i in range(len(messages))]
    quantities = [z3.Int(f"quantity_{i}") for i in range(len(messages))]
    paths = _Paths(*(x > 0 for x in prices + quantities))

    def must(condition, what: str) -> None:
        if isinstance(condition, bool):
            wrong = None if condition else z3.BoolVal(True)
        else:
            wrong = z3.Not(condition)
        if wrong is not None and paths._possible(wrong):
            paths.solver.check(wrong)
            values = paths.solver.model()
            told = []
            for m, p, q in zip(messages, prices, quantities):
                if isinstance(m, int):
                    told.append(f"cancel {m}")
                else:
                    number = lambda x: values.eval(x, model_completion=True)  # noqa: E731
                    at = number(p) if m[1] else "any price"
                    told.append(f"{'sell' if m[0] else 'buy'} {number(q)} at {at}")
            raise _BrokenError(f"{what}: {', '.join(told)}")

    def same(a, b, what):
        must(len(a) == len(b), what)
        for x, y in zip(a, b):
            for u, v in zip(x, y):
                if isinstance(u, _Unknown) or isinstance(v, _Unknown):
                    must(_term(u) == _term(v), what)
                else:
                    must(u == v, what)

    def body():
        real, rules = exchange(), Rules()
        for i, message in enumerate(messages):
            if isinstance(message, int):
                must(real.cancel(message) == rules.cancel(message), "cancellation")
                continue
            side, priced = message
            price = _Unknown(prices[i], paths) if priced else None
            quantity = _Unknown(quantities[i], paths)
            a, b = real.submit(side, price, quantity), rules.submit(side, price, quantity)
            must(a[0] == b[0], "number of the order")
            same(a[1], b[1], "trades")
        same(sorted(real.waiting(), key=lambda o: o[0]), rules.orders, "orders left")
        bid, ask = real.best_bid, real.best_ask
        for best, side in ((bid, BUY), (ask, SELL)):
            all_prices = [o[2] for o in rules.orders if o[1] == side]
            must((best is None) == (not all_prices), "best price")
            for p in all_prices:
                must(
                    _term(best) >= _term(p) if side == BUY else _term(best) <= _term(p),
                    "best price",
                )
        if bid is not None and ask is not None:
            must(_term(bid) < _term(ask), "best bid below best ask")

    try:
        return Proof(True, 1, paths.run(body))
    except _BrokenError as broken:
        return Proof(False, 1, 0, str(broken))


def prove(n: int, exchange: Callable[[], Exchange] = Exchange, workers: int | None = None) -> Proof:
    """Check every sequence of n messages. Shorter ones are the beginnings of these."""
    total = Proof(True, 0, 0)
    todo = list(sequences(n))
    if workers == 1:
        results = (check(m, exchange) for m in todo)
    else:
        from concurrent.futures import ProcessPoolExecutor
        from functools import partial

        with ProcessPoolExecutor(workers) as pool:
            results = list(pool.map(partial(check, exchange=exchange), todo, chunksize=8))
    for r in results:
        total.sequences += 1
        total.paths += r.paths
        if not r.holds:
            return Proof(False, total.sequences, total.paths, r.counterexample)
    return total
