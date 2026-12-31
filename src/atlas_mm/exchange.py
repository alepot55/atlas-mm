"""The matching of an exchange: the best price first, and at one price the oldest order first.

Prices are whole ticks and quantities whole units. `proof.py` runs this file as it is, with
unknown prices and quantities, so it only compares and subtracts them.
"""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

BUY, SELL = 0, 1


class Fill(NamedTuple):
    maker: int  # the order that was waiting
    taker: int  # the order that arrived
    price: int
    quantity: int


class _Order:
    __slots__ = ("id", "side", "level", "left")

    def __init__(self, id, side, level, left):
        self.id, self.side, self.level, self.left = id, side, level, left


class _Level:
    """The orders at one price, oldest first. A cancelled order stays in the queue with no
    quantity until its turn comes."""

    __slots__ = ("rank", "price", "queue", "alive")

    def __init__(self, rank, price):
        self.rank, self.price, self.queue, self.alive = rank, price, deque(), 0


class Exchange:
    """One order book. `submit` and `cancel` are all that changes it."""

    def __init__(self) -> None:
        # the levels of each side, the best one last. A higher rank is a better price:
        # the price for those who buy, minus the price for those who sell
        self._sides: tuple[list[_Level], list[_Level]] = ([], [])
        self._orders: dict[int, _Order] = {}
        self._next = 0

    def submit(self, side: int, price: int | None, quantity: int) -> tuple[int, list[Fill]]:
        """Send an order. With no price it takes any, and what is left of it is dropped."""
        if side not in (BUY, SELL):
            raise ValueError("side is BUY or SELL")
        if quantity <= 0:
            raise ValueError("quantity must be positive")
        taker = self._next
        self._next += 1
        fills: list[Fill] = []
        levels = self._sides[1 - side]
        while levels:
            level = levels[-1]
            if price is not None and (price < level.price if side == BUY else level.price < price):
                break
            queue = level.queue
            while queue:
                order = queue[0]
                if order.left is None:  # cancelled
                    queue.popleft()
                    continue
                if quantity < order.left:
                    order.left -= quantity
                    fills.append(Fill(order.id, taker, level.price, quantity))
                    return taker, fills
                fills.append(Fill(order.id, taker, level.price, order.left))
                quantity -= order.left
                queue.popleft()
                level.alive -= 1
                del self._orders[order.id]
                if quantity == 0:
                    break
            if level.alive == 0:
                levels.pop()
            if quantity == 0:
                return taker, fills
        if price is not None:
            self._rest(taker, side, price, quantity)
        return taker, fills

    def cancel(self, id: int) -> bool:
        """Withdraw an order. False if it is not waiting."""
        order = self._orders.pop(id, None)
        if order is None:
            return False
        order.left = None
        level = order.level
        level.alive -= 1
        if level.alive == 0:
            levels = self._sides[order.side]
            levels.pop(self._place(levels, level.rank) - 1)
        return True

    def _rest(self, id, side, price, quantity) -> None:
        rank = price if side == BUY else -price
        levels = self._sides[side]
        at = self._place(levels, rank)
        if at > 0 and levels[at - 1].rank == rank:
            level = levels[at - 1]
        else:
            level = _Level(rank, price)
            levels.insert(at, level)
        order = self._orders[id] = _Order(id, side, level, quantity)
        level.queue.append(order)
        level.alive += 1

    @staticmethod
    def _place(levels, rank) -> int:
        """How many levels have this rank or a lower one. Most orders are near the best price, so
        the search starts there."""
        at = len(levels)
        while at > 0 and rank < levels[at - 1].rank:
            at -= 1
        return at

    @property
    def best_bid(self) -> int | None:
        return self._sides[BUY][-1].price if self._sides[BUY] else None

    @property
    def best_ask(self) -> int | None:
        return self._sides[SELL][-1].price if self._sides[SELL] else None

    def depth(self, side: int, levels: int = 5) -> list[tuple[int, int]]:
        """Price and total quantity of the best levels, the best one first."""
        best = self._sides[side][: -levels - 1 : -1]
        return [(x.price, sum(o.left for o in x.queue if o.left is not None)) for x in best]

    def waiting(self) -> list[tuple[int, int, int, int]]:
        """Every waiting order, in the order of arrival: id, side, price, quantity left."""
        return [(o.id, o.side, o.level.price, o.left) for o in self._orders.values()]
