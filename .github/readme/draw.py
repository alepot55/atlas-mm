#!/usr/bin/env python3
"""Replay the three runs of the README, print their numbers and draw the two figures.

    pip install -e ".[rl]" fonttools brotli
    python .github/readme/draw.py Archivo-Variable.woff2
    python .github/readme/draw.py Archivo-Variable.woff2 0 1 2    # other seeds: numbers, no figures

A README cannot load a font, so the text is set as outlines of Archivo (SIL Open Font License,
https://github.com/Omnibus-Type/Archivo). Each figure comes in light and dark, for a wide and for
a narrow column.
"""
import collections
import pathlib
import sys

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from run_simulation import run_agent_simulation  # noqa: E402

from atlas_mm.agents.avellaneda_stoikov import ASConfig, AvellanedaStoikovAgent  # noqa: E402
from atlas_mm.agents.rl_agent import RLConfig, RLMarketMaker  # noqa: E402
from atlas_mm.engine.matching import MatchingEngine  # noqa: E402
from atlas_mm.engine.orders import Side  # noqa: E402
from atlas_mm.simulation.price_process import GarchConfig, GarchProcess  # noqa: E402

STEPS = 5000
THEMES = {
    "light": dict(ink="#000000", mute="#59636e", line="#d1d5da", rest="#949494"),
    "dark": dict(ink="#f0f6fc", mute="#9198a1", line="#30363d", rest="#7d8590"),
}


# ---- the runs, with the settings of scripts/run_simulation.py ----

at_once = collections.Counter()  # trades an agent makes the moment its own order arrives
cost = collections.Counter()  # what those trades cost against the market price of their step
market = []  # the price at each step of the run
process = MatchingEngine.process_order


def counted(engine, side, price, quantity, agent_id, order_type):
    order_id, fills = process(engine, side, price, quantity, agent_id, order_type)
    at_once[agent_id] += len(fills)
    for fill in fills:
        worse = fill.price - market[int(engine.time)]
        cost[agent_id] += fill.quantity * (worse if side == Side.BID else -worse)
    return order_id, fills


def replay(seed=42):
    at_once.clear()
    cost.clear()
    market[:] = GarchProcess(GarchConfig(seed=seed)).generate(STEPS)
    MatchingEngine.process_order = counted
    formula = AvellanedaStoikovAgent(ASConfig(gamma=50.0, kappa=50.0), "formula", max_inventory=50)
    ppo = RLMarketMaker(RLConfig(), "ppo", max_inventory=50)
    ppo.load_model(str(REPO / "models/ppo_mm.zip"))
    chance = RLMarketMaker(RLConfig(), "random", max_inventory=50)  # no model: it quotes at random
    runs = {}
    for agent in (formula, ppo, chance):
        name = agent.agent_id
        run = runs[name] = run_agent_simulation(agent, n_steps=STEPS, seed=seed)
        held, profit = run["inventory_series"], run["pnl_series"]
        print(
            f"{name}: profit {profit[-1]:.2f}, {run['n_fills']} trades, {at_once[name]} at once "
            f"for {cost[name]:.2f}, "
            f"gap {run['spread_series'].mean():.4f}, "
            f"units held: std {held.std():.2f}, 5 or fewer in {np.mean(abs(held[1:]) <= 5):.1%}, "
            f"penalty per step {np.mean(0.01 * held[1:] ** 2.0):.2f}, "
            f"profit moves by {np.mean(abs(np.diff(profit))):.3f}"
        )
    return runs


# ---- the drawing ----


class Face:
    def __init__(self, weight):
        self.font = instantiateVariableFont(TTFont(sys.argv[1]), dict(wght=weight, wdth=88))
        self.cmap, self.glyphs = self.font.getBestCmap(), self.font.getGlyphSet()
        self.upm = self.font["head"].unitsPerEm

    def width(self, s, size):
        return sum(self.glyphs[self.cmap[ord(c)]].width for c in s) * size / self.upm

    def set(self, s, x, y, size, fill, align=0.0):
        """one line of text; align 0 starts at x, 0.5 is centred on it, 1 ends at it"""
        k = size / self.upm
        x -= align * self.width(s, size)
        pen = SVGPathPen(self.glyphs, ntos=lambda v: f"{v:.1f}".rstrip("0").rstrip("."))
        for c in s:
            glyph = self.glyphs[self.cmap[ord(c)]]
            glyph.draw(TransformPen(pen, (k, 0, 0, -k, x, y)))
            x += glyph.width * k
        return f'<path fill="{fill}" d="{pen.getCommands()}"/>'


def stroke(d, colour, width, extra=""):
    return f'<path fill="none" stroke="{colour}" stroke-width="{width}"{extra} d="{d}"/>'


def steps(values, x, y):
    """a line that is level between two trades"""
    d = f"M{x(0):.1f} {y(values[0]):.1f}"
    for i in np.flatnonzero(np.diff(values)) + 1:
        d += f"H{x(i):.1f}V{y(values[i]):.1f}"
    return d + f"H{x(len(values) - 1):.1f}"


def curve(values, x, y, every=25):
    points = [f"{x(i):.1f} {y(values[i]):.1f}" for i in range(0, len(values), every)]
    return "M" + "L".join(points)


def frame(c, narrow, title, top_value, low_value, ticks, height, right):
    """the title, the levels and the two ends of the run; returns the two scales as well"""
    size = 18 if narrow else 16
    w, left = (400, 40) if narrow else (846, 40)
    top = size + 14
    x = lambda i: left + i / STEPS * (w - left - right)  # noqa: E731
    y = lambda v: top + (top_value - v) / (top_value - low_value) * height  # noqa: E731
    out = BOLD.set(title, 0, size * 0.8, size, c["ink"])
    for v in ticks:
        out += stroke(f"M{left} {y(v):.1f}H{x(STEPS):.1f}", c["line"], 1)
        out += SANS.set(str(v), left - 8, y(v) + size * 0.33, size - 1, c["mute"], 1)
    foot = top + height + size + 4
    out += SANS.set("Step 0", left, foot, size - 1, c["mute"])
    out += SANS.set("5,000", x(STEPS), foot, size - 1, c["mute"], 1)
    return w, foot, size, x, y, out


def held(c, narrow):
    """units held by the formula and by PPO at every step of the same run"""
    w, foot, size, x, y, out = frame(
        c, narrow, "Units held", 12, -54, (10, 0, -25, -50), 250 if narrow else 280, 2
    )
    out += stroke(steps(RUNS["ppo"]["inventory_series"], x, y), c["rest"], 1.8)
    out += stroke(steps(RUNS["formula"]["inventory_series"], x, y), c["ink"], 2.6)
    key = [("formula", "The formula", c["ink"], 2.6), ("ppo", "PPO", c["rest"], 1.8)]
    if narrow:
        foot += 10
    at = 0 if narrow else 846
    for name, label, colour, width in key if narrow else reversed(key):
        label = f"{label}, {RUNS[name]['n_fills']:,} trades"
        full = 34 + SANS.width(label, size)
        if narrow:
            foot += size * 1.4
            out += stroke(f"M0 {foot - size * 0.33:.1f}h26", colour, width)
            out += SANS.set(label, 34, foot, size, c["ink"])
        else:
            at -= full
            out += stroke(f"M{at:.1f} {size * 0.47:.1f}h26", colour, width)
            out += SANS.set(label, at + 34, size * 0.8, size, c["ink"])
            at -= 28
    return w, foot + 6, out


def profit(c, narrow):
    """profit of the two, and of an agent that quotes at random"""
    w, foot, size, x, y, out = frame(
        c, narrow, "Profit", 1, -40, (0, -20, -40), 250 if narrow else 280, 124 if narrow else 150
    )
    lines = [
        ("ppo", "PPO", c["rest"], 2.6, ""),
        ("random", "Random", c["ink"], 1.5, ' stroke-dasharray="2 3"'),
        ("formula", "Formula", c["ink"], 2.6, ""),
    ]
    for name, label, colour, width, extra in lines:
        values = RUNS[name]["pnl_series"]
        out += stroke(curve(values, x, y), colour, width, extra)
        end = y(values[-1]) + size * 0.33
        out += SANS.set(label, x(STEPS) + (6 if narrow else 12), end, size, c["ink"])
        out += BOLD.set(f"{values[-1]:.2f}", w, end, size, c["ink"], 1)
    return w, foot + 6, out


if __name__ == "__main__":
    for seed in map(int, sys.argv[2:]):
        print(f"seed {seed}")
        replay(seed)
    if sys.argv[2:]:
        sys.exit()
    SANS, BOLD = Face(500), Face(600)
    RUNS = replay()
    for draw in (held, profit):
        for theme, colours in THEMES.items():
            for size in ("wide", "narrow"):
                w, h, body = draw(colours, size == "narrow")
                (HERE / f"{draw.__name__}-{size}-{theme}.svg").write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h:.0f}" '
                    f'width="{w}" height="{h:.0f}">{body}</svg>\n'
                )
