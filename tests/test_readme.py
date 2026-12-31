"""The tables of the README are the files in `results/`, and nothing else."""

import json
from pathlib import Path

ROOT = Path(__file__).parents[1]
README = (ROOT / "README.md").read_text()


def result(name):
    return json.loads((ROOT / "results" / f"{name}.json").read_text())


def hour(x):
    """Ticks per second, told as ticks per hour."""
    text = f"{x * 3600:+.1f}"
    return "0.0" if text in ("+0.0", "-0.0") else text


def has(*cells):
    row = "| " + " | ".join(cells) + " |"
    assert row in README, row


def test_policies():
    from atlas_mm.study import BASE

    fees = {r["maker_fee"]: r for r in result("fees")}
    scored = result("rules")
    learned = result("learn")
    simple = max((k for k in scored if k.startswith("queues")), key=lambda k: scored[k]["score"])
    formula = max((k for k in scored if k.startswith("inv")), key=lambda k: scored[k]["score"])
    rows = [("Best possible", fees[BASE.maker_fee]), ("Formula", scored[formula]),
            ("Formula, not in short queues", scored[simple]),
            ("Always both orders", scored["always"])]  # fmt: skip
    rows += [(f"PPO, seed {r['seed']}", r) for r in learned]
    for name, r in rows:
        has(name, hour(r["score"]), hour(r["profit"]), f"{r['trades'] * 3600:.0f}")


def test_fees_and_latency():
    for r in result("fees"):
        has(f"{abs(r['maker_fee']):g}", hour(r["score"]), f"{r['trades'] * 3600:.0f}")
    for r in result("latency"):
        has(f"{r['latency'] * 1000:g}", hour(r["score"]), f"{r['trades'] * 3600:.0f}")


def test_days():
    from atlas_mm.study import COUNTED, UNSEEN

    months = [result("daily-october"), result("daily-november")]
    names = {"daily": "Best, measured every day", "fixed": "Best, measured once",
             "formula": "Formula", "always": "Always both orders"}  # fmt: skip
    for key, name in names.items():
        cells = []
        for rows in months:
            cells.append(
                hour(sum(r[key]["profit"] for r in rows) / sum(r["seconds"] for r in rows))
            )
        ahead = sum(r[key]["profit"] > 0 for rows in months for r in rows)
        has(name, *cells, f"{ahead} of {sum(map(len, months))}")
    best = [r for r in result("days") if r["policy"] == "best" and r["latency"] == 0.01]
    for days, text in ((COUNTED, "it made {} ticks per hour"), (UNSEEN, "of October it made {}:")):
        of = [r for r in best if r["day"] in days]
        assert len(of) == len(days)
        assert (
            text.format(hour(sum(r["profit"] for r in of) / sum(r["seconds"] for r in of)))
            in README
        )
    before, after = UNSEEN[:8], UNSEEN[8:]
    assert sum(r["profit"] > 0 for r in best if r["day"] in before) == 7
    assert sum(r["profit"] > 0 for r in best if r["day"] in after) == 0


def test_proof():
    r = result("proof")
    assert r["holds"]
    assert f"{r['sequences']:,} sequences" in README
    assert f"{r['paths']:,} paths" in README
