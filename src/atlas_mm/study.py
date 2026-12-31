"""Every number of the README. Each command writes a file in `results/`.

python -m atlas_mm.study calibrate   count the rates on ten recorded days
python -m atlas_mm.study fees        the best policy for each fee
python -m atlas_mm.study latency     the best policy for each delay
python -m atlas_mm.study rules       simple policies, scored in the model
python -m atlas_mm.study learn       train PPO five times and score it
python -m atlas_mm.study copy        teach the same network the best policy and score it
python -m atlas_mm.study days        play the policies on recorded days
python -m atlas_mm.study daily       measure the market again every day, and play the next day
python -m atlas_mm.study plain       the same without the two additions to the model
python -m atlas_mm.study speed       orders and events per second on this machine
python -m atlas_mm.study prove       check the exchange with Z3
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .market import rules
from .market.data import load_day
from .market.exact import Model, Result, Rules
from .market.kernel import WINDOW, Counts, Kernel, count_day
from .market.replay import replay

SYMBOL, UNIT, SIZE = "DOGEUSDT", 50_000, 16
FEE = -0.3  # ticks. A rebate of half a basis point: one tick was 1.67 of them
BASE = Rules(latency=0.010, risk=0.001, maker_fee=FEE, taker_fee=1.0, max_held=3)
RESULTS = Path("results")
SHIPPED = Path(__file__).parent / "market" / "dogeusdt.npz"


def dates(first: str, count: int) -> list[str]:
    return [(date.fromisoformat(first) + timedelta(i)).isoformat() for i in range(count)]


COUNTED = dates("2023-10-09", 10)
SEEN = dates("2023-10-19", 5)  # looked at while the model was being built, never counted
FRESH = dates("2023-11-01", 30)  # opened once, for the policy measured again every day
UNSEEN = dates("2023-10-01", 8) + dates("2023-10-24", 8)  # opened once, at the end


def write(name: str, value) -> None:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"{name}.json").write_text(json.dumps(value, indent=1) + "\n")


def told(r: Result) -> dict:
    names = ("score", "profit", "trades", "held_squared")
    return {k: float(f"{getattr(r, k):.6g}") for k in names}


def calibrate(folder: Path, window: float = WINDOW) -> Kernel:
    total = Counts.empty(SIZE)
    with ThreadPoolExecutor(3) as pool:
        for c in pool.map(
            lambda d: count_day(load_day(SYMBOL, d, folder), UNIT, SIZE, window), COUNTED
        ):
            total += c
    return Kernel.from_counts(total, UNIT, window)


def best(kernel: Kernel, r: Rules, first=None, log=print) -> tuple[np.ndarray, Result]:
    return Model(kernel, r).solve(first, tol=1e-6, log=log)


def sweep(name: str, changes: Iterable[dict], workers: int = 4) -> None:
    """Solve for each change of the rules, starting from the best policy of BASE."""
    from concurrent.futures import ProcessPoolExecutor

    first = np.load(RESULTS / "best.npz")["policy"]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_one, [(c, first) for c in changes]))
    write(name, rows)


def _one(job):
    from dataclasses import replace

    change, first = job
    policy, r = best(Kernel.load(), replace(BASE, **change), first, log=None)
    row = {**change, **told(r)}
    print(row, flush=True)
    return row


def learn(seeds: Iterable[int], workers: int = 4) -> None:
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(workers) as pool:
        rows, tables = zip(*pool.map(_learn, seeds))
    write("learn", rows)
    np.savez_compressed(RESULTS / "learned.npz", policies=np.stack(tables))


def _learn(seed: int):
    import numba
    import torch

    from .market.ppo import policy_table, train

    torch.set_num_threads(1)
    numba.set_num_threads(1)
    model = Model(Kernel.load(), BASE)
    start = time.time()
    table = policy_table(train(model, seed), model)
    row = {"seed": seed, "minutes": round((time.time() - start) / 60, 1)}
    row |= told(model.evaluate(table, tol=1e-6))
    print(row, flush=True)
    return row, table


def teach() -> None:
    from .market.ppo import copy, policy_table

    model = Model(Kernel.load(), BASE)
    table = policy_table(copy(model, np.load(RESULTS / "best.npz")["policy"]), model)
    row = told(model.evaluate(table, tol=1e-6))
    write("copy", row)
    print(row)


def score_rules(workers: int = 4) -> None:
    from concurrent.futures import ProcessPoolExecutor

    names = ["always"]
    for limit in (1, 2, 3):
        names.append(f"inventory {limit}")
        names += [f"queues {limit} {thin}" for thin in (4, 6, 8, 10, 12, 14)]
    with ProcessPoolExecutor(workers) as pool:
        rows = dict(zip(names, pool.map(_score, names)))
    write("rules", rows)


def _score(name: str) -> dict:
    kind, *numbers = name.split()
    model = Model(Kernel.load(), BASE)
    row = told(model.evaluate(getattr(rules, kind)(model, *map(int, numbers)), tol=1e-6))
    print(name, row, flush=True)
    return row


def policies(model: Model) -> dict[str, np.ndarray]:
    scored = json.loads((RESULTS / "rules.json").read_text())

    def top(kind: str) -> list[int]:
        name = max((k for k in scored if k.startswith(kind)), key=lambda k: scored[k]["score"])
        return [int(x) for x in name.split()[1:]]

    out = {"best": np.load(RESULTS / "best.npz")["policy"], "always": rules.always(model)}
    out["inventory"] = rules.inventory(model, *top("inventory"))
    out["queues"] = rules.queues(model, *top("queues"))
    if (RESULTS / "learned.npz").exists():
        for i, table in enumerate(np.load(RESULTS / "learned.npz")["policies"]):
            out[f"ppo {i}"] = table
    return out


def days(folder: Path) -> None:
    model = Model(Kernel.load(), BASE)
    played = policies(model)
    rows = []

    def one(day):
        d = load_day(SYMBOL, day, folder)
        found = []
        for name, table in played.items():
            for latency in (0.0, 0.01, 0.03) if name == "best" else (0.01,):
                r = replay(d, model, table, latency)
                found.append({
                    "day": day, "policy": name, "latency": latency,
                    "profit": round(float(r.profit[-1]), 2), "trades": r.trades,
                    "taken": r.taken, "held_squared": round(r.held_squared, 3),
                    "seconds": round(r.seconds), "moves": int((np.diff(d.bid) != 0).sum()),
                })  # fmt: skip
        return found

    with ThreadPoolExecutor(3) as pool:
        for found in pool.map(one, COUNTED + SEEN + UNSEEN):
            rows += found
    write("days", rows)


def counts(day: str, folder: Path) -> Counts:
    """The counts of a day, kept in a file because they are asked for several times."""
    path = folder / f"counts-{SYMBOL}-{day}.npz"
    if path.exists():
        with np.load(path) as z:
            return Counts(**{k: z[k].astype(float) for k in z.files})
    c = count_day(load_day(SYMBOL, day, folder), UNIT, SIZE)
    np.savez_compressed(path, **vars(c))
    return c


def walk(days_: list[str], before: int, folder: Path, name: str, workers: int = 4) -> None:
    """Every day, measure the market on the `before` days that came just before, and play that."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    # polars stops for ever in a process that is a copy of one where it has already run
    with ProcessPoolExecutor(workers, get_context("spawn")) as pool:
        rows = list(pool.map(_walk, [(d, before, folder) for d in days_]))
    write(name, rows)


def _walk(job) -> dict:
    day, before, folder = job
    total = Counts.empty(SIZE)
    for i in range(1, before + 1):
        total += counts((date.fromisoformat(day) - timedelta(i)).isoformat(), folder)
    model = Model(Kernel.from_counts(total, UNIT), BASE)
    fixed = np.load(RESULTS / "best.npz")["policy"]
    table, r = model.solve(fixed, tol=1e-6)
    d = load_day(SYMBOL, day, folder)
    row = {"day": day, "before": before, "promised": told(r)["profit"]}
    for kind, policy in (("daily", table), ("fixed", fixed), ("formula", rules.inventory(model, 1)),
                         ("always", rules.always(model))):  # fmt: skip
        x = replay(d, model, policy)
        row[kind] = {"profit": round(float(x.profit[-1]), 2), "trades": x.trades,
                     "held_squared": round(x.held_squared, 3)}  # fmt: skip
    row |= {"seconds": round(x.seconds), "moves": int((np.diff(d.bid) != 0).sum())}
    print(row, flush=True)
    return row


def plain(folder: Path) -> None:
    """What the plain queue-reactive model promises, and what the recorded days give for it."""
    kernel = calibrate(folder, 0.0)
    model = Model(kernel, BASE)
    first = np.load(RESULTS / "best.npz")["policy"]
    table, r = model.solve(first, tol=1e-6, log=print)
    rows = []
    for day in COUNTED:
        x = replay(load_day(SYMBOL, day, folder), model, table)
        rows.append({"day": day, "profit": round(float(x.profit[-1]), 2), "trades": x.trades,
                     "seconds": round(x.seconds)})  # fmt: skip
    write("plain", {"model": told(r), "days": rows})
    print(told(r), sum(x["profit"] for x in rows) / sum(x["seconds"] for x in rows))


def speed() -> None:
    from .exchange import BUY, SELL, Exchange
    from .market.env import Markets

    rng = np.random.default_rng(0)
    count = 300_000
    side = rng.integers(0, 2, count).tolist()
    away = rng.geometric(0.3, count).tolist()
    size = rng.integers(1, 10, count).tolist()
    kind = rng.random(count).tolist()
    exchange, middle = Exchange(), 10_000
    start = time.perf_counter()
    for i in range(count):  # 45 percent new orders, 45 cancellations, 10 orders at any price
        if kind[i] < 0.45:
            exchange.submit(
                side[i], middle - away[i] if side[i] == BUY else middle + away[i], size[i]
            )
        elif kind[i] < 0.9:
            exchange.cancel(i // 2 - away[i])
        else:
            exchange.submit(SELL if side[i] else BUY, None, size[i])
    orders = count / (time.perf_counter() - start)
    model = Model(Kernel.load(), BASE)
    markets = Markets(model, 4096)
    table = np.load(RESULTS / "best.npz")["policy"]
    markets.play(table, 100)
    start = time.perf_counter()
    played = markets.play(table, 20_000)
    events = 4096 * 20_000 / (time.perf_counter() - start)
    row = {
        "orders_per_second": round(orders),
        "events_per_second": round(events),
        "cores": os.cpu_count(),
        "simulated_score": played["score"],
        "error": played["error"],
    }
    write("speed", row)
    print(row)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("what")
    parser.add_argument(
        "--data", type=Path, default=Path("data"), help="folder of the recorded days"
    )
    parser.add_argument("--messages", type=int, default=4, help="length of the sequences to prove")
    args = parser.parse_args()
    if args.what == "calibrate":
        calibrate(args.data).save(SHIPPED)
    elif args.what == "fees":
        if not (RESULTS / "best.npz").exists():
            RESULTS.mkdir(exist_ok=True)
            table, r = best(Kernel.load(), BASE)
            np.savez_compressed(RESULTS / "best.npz", policy=table)
        sweep("fees", [{"maker_fee": f} for f in (-0.6, -0.5, -0.4, -0.3, -0.25, -0.2, -0.15, 0.0)])
    elif args.what == "latency":
        sweep("latency", [{"latency": x} for x in (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)])
    elif args.what == "rules":
        score_rules()
    elif args.what == "learn":
        learn(range(5))
    elif args.what == "copy":
        teach()
    elif args.what == "days":
        days(args.data)
    elif args.what == "daily":
        walk(dates("2023-10-02", 30), 1, args.data, "daily-october")
        walk(FRESH, 1, args.data, "daily-november")
    elif args.what == "plain":
        plain(args.data)
    elif args.what == "speed":
        speed()
    elif args.what == "prove":
        from .proof import prove

        start = time.time()
        r = prove(args.messages)
        row = {"messages": args.messages, "holds": r.holds, "sequences": r.sequences,
               "paths": r.paths, "seconds": round(time.time() - start)}  # fmt: skip
        write("proof", row)
        print(row, r.counterexample or "")
    else:
        parser.error("unknown command")


if __name__ == "__main__":
    main()
