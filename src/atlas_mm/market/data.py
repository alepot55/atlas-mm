"""Download and read the public archive of Binance: best prices and trades of one day.

The archive is https://data.binance.vision. The daily files of best prices stop on 30 March 2024.
"""

from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ARCHIVE = "https://data.binance.vision/data/futures/um/daily"
TICKS = {"DOGEUSDT": 1e-5, "XRPUSDT": 1e-4, "ADAUSDT": 1e-4}


@dataclass
class Day:
    """One day of best prices, with the volume traded between one update and the next.

    Prices are in ticks, times in seconds, quantities in units of the coin. `sold[i]` hit the bid
    and `bought[i]` hit the ask after update i - 1 and up to update i.
    """

    time: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_qty: np.ndarray
    ask_qty: np.ndarray
    sold: np.ndarray
    bought: np.ndarray


def fetch(symbol: str, kind: str, date: str, folder: Path) -> Path:
    name = f"{symbol}-{kind}-{date}.zip"
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{ARCHIVE}/{kind}/{symbol}/{name}", timeout=120) as answer:
            body = answer.read()
        part = path.with_suffix(".part")
        part.write_bytes(body)
        part.rename(path)
    return path


def _table(path: Path):
    import polars as pl

    with zipfile.ZipFile(path) as z:
        return pl.read_csv(io.BytesIO(z.read(z.namelist()[0])))


def load_day(symbol: str, date: str, folder: Path) -> Day:
    """Read a day and give each trade to the update of the book that shows it.

    That is the first update stamped at the time of the trade or later, among the next four, in
    which the queue falls by exactly the traded quantity. If there is none, the first of them.
    """
    book = _table(fetch(symbol, "bookTicker", date, folder)).sort("update_id")
    trades = _table(fetch(symbol, "aggTrades", date, folder)).sort("agg_trade_id")
    tick = TICKS[symbol]
    when = book["transaction_time"].to_numpy()
    bid = np.rint(book["best_bid_price"].to_numpy() / tick).astype(np.int64)
    ask = np.rint(book["best_ask_price"].to_numpy() / tick).astype(np.int64)
    bid_qty = book["best_bid_qty"].to_numpy().astype(float)
    ask_qty = book["best_ask_qty"].to_numpy().astype(float)
    sold, bought = np.zeros(len(when)), np.zeros(len(when))

    at = np.searchsorted(when, trades["transact_time"].to_numpy())
    price = np.rint(trades["price"].to_numpy() / tick).astype(np.int64)
    qty = trades["quantity"].to_numpy().astype(float)
    sells = trades["is_buyer_maker"].to_numpy()
    for side, prices, queue, out in ((sells, bid, bid_qty, sold), (~sells, ask, ask_qty, bought)):
        i, p, v = at[side], price[side], qty[side]
        keep = (i > 0) & (i < len(when) - 4)
        i, p, v = i[keep], p[keep], v[keep]
        best = i.copy()
        found = np.zeros(len(i), bool)
        for ahead in range(4):
            j = i + ahead
            match = (prices[j] == p) & (prices[j - 1] == p)
            match &= np.abs(queue[j - 1] - queue[j] - v) < 1e-6 * np.maximum(v, 1)
            best[match & ~found] = j[match & ~found]
            found |= match
        np.add.at(out, best, v)
    return Day(when / 1e3, bid, ask, bid_qty, ask_qty, sold, bought)
