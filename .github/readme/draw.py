#!/usr/bin/env python3
"""Draw the two figures of the README from the files in `results/`.

    pip install -e . fonttools brotli
    python .github/readme/draw.py Archivo-Variable.woff2

A README cannot load a font, so the text is set as outlines of Archivo (SIL Open Font License,
https://github.com/Omnibus-Type/Archivo). Each figure comes in light and dark, for a wide and for
a narrow column.
"""

import json
import sys
from pathlib import Path

import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

from atlas_mm.market.exact import ASK, BID, BOTH, Model
from atlas_mm.market.kernel import Kernel
from atlas_mm.study import BASE

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parents[1] / "results"
THEMES = {
    "light": dict(ink="#000000", mute="#59636e", line="#d1d5da", rest="#949494"),
    "dark": dict(ink="#f0f6fc", mute="#9198a1", line="#30363d", rest="#7d8590"),
}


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


def days(c, narrow):
    """profit added up from 2 October to 30 November, one point at the end of each day"""
    size = 18 if narrow else 16
    w, left, right = (400, 66, 0) if narrow else (846, 70, 250)
    top, height = size + 18, 250 if narrow else 280
    rows = [r for m in ("october", "november")
            for r in json.loads((RESULTS / f"daily-{m}.json").read_text())]  # fmt: skip
    names = [
        ("daily", "Measured every day", c["ink"], 2.6),
        ("fixed", "Measured once", c["rest"], 2.6),
    ]
    sums = {k: np.cumsum([0.0] + [r[k]["profit"] for r in rows]) for k, *_ in names}
    low = min(s.min() for s in sums.values())
    high = max(s.max() for s in sums.values())
    step = next(s for s in (2000, 5000, 10000, 20000) if (high - low) / s <= 6)
    low, high = np.floor(low / step) * step, high * 1.3
    n = len(rows)
    x = lambda i: left + i / n * (w - left - right)  # noqa: E731
    y = lambda v: top + (high - v) / (high - low) * height  # noqa: E731
    out = BOLD.set("Profit of the best policy, in ticks", 0, size * 0.8, size, c["ink"])
    for v in np.arange(low, 1, step):
        out += stroke(f"M{left} {y(v):.1f}H{x(n):.1f}", c["mute"] if v == 0 else c["line"], 1)
        out += SANS.set(f"{v:,.0f}", left - 8, y(v) + size * 0.33, size - 2, c["mute"], 1)
    foot = top + height + size + 4
    out += SANS.set("2 Oct", left, foot, size - 1, c["mute"])
    out += SANS.set("1 Nov", x(30), foot, size - 1, c["mute"], 0.5)
    out += SANS.set("30 Nov 2023", x(n), foot, size - 1, c["mute"], 1)
    for name, label, colour, width in names:
        s = sums[name]
        line = "M" + "L".join(f"{x(i):.1f} {y(v):.1f}" for i, v in enumerate(s))
        out += stroke(line, colour, width)
        if narrow:
            foot += size * 1.5
            out += stroke(f"M0 {foot - size * 0.33:.1f}h26", colour, width)
        at = foot if narrow else y(s[-1]) + size * 0.33
        out += SANS.set(label, 34 if narrow else x(n) + 12, at, size, c["ink"])
        out += BOLD.set(f"{s[-1]:+,.0f}", w, at, size, c["ink"], 1)
    return w, foot + 6, out


def choices(c, narrow):
    """what the best policy wants with no units and no orders, for every pair of queues"""
    size = 18 if narrow else 16
    model = Model(Kernel.load(), BASE)
    policy = np.load(RESULTS / "best.npz")["policy"].reshape(model.shape)
    n = model.kernel.size
    want = policy[0, BASE.max_held][np.ix_(model.start[:n], model.start[:n])]
    w = 400 if narrow else 846
    left, top = 44, size + 18
    cell = (w - left) / n if narrow else 22
    out = BOLD.set("Which orders the best policy wants", 0, size * 0.8, size, c["ink"])
    r = cell / 2 - 1.5
    for b in range(n):
        for a in range(n):
            x, y = left + a * cell + 1.5, top + (n - 1 - b) * cell + 1.5
            out += mark(want[b, a], x, y, 2 * r, c)
    for v in (1, 8, 16):
        out += SANS.set(str(v), left - 8, top + (n - v + 0.5) * cell + size * 0.33, size - 2,
                        c["mute"], 1)  # fmt: skip
        out += SANS.set(str(v), left + (v - 0.5) * cell, top + n * cell + size, size - 2,
                        c["mute"], 0.5)  # fmt: skip
    foot = top + n * cell + size * 2.3
    out += SANS.set("Lots waiting to sell (across), to buy (up)", left, foot, size - 1, c["mute"])
    key = [(BOTH, "Buy and sell"), (BID, "Buy only"), (ASK, "Sell only"), (0, "No order")]
    x, y = (0, foot + size * 1.7) if narrow else (left + n * cell + 48, top + size)
    for i, (what, label) in enumerate(key):
        kx, ky = (x + 200 * (i % 2), y + size * 1.7 * (i // 2)) if narrow else (x, y + i * 32)
        out += mark(what, kx, ky - size * 0.8, size, c)
        out += SANS.set(label, kx + size + 10, ky, size, c["ink"])
    return w, (y + size * 1.7 + 8 if narrow else foot + 6), out


def mark(what, x, y, side, c):
    """a full square for both, the lower half to buy, the upper half to sell, an outline for none"""
    out = f'<rect x="{x + 0.5:.1f}" y="{y + 0.5:.1f}" width="{side - 1:.1f}" '
    out += f'height="{side - 1:.1f}" fill="none" stroke="{c["line"]}"/>'
    if what in (BID, ASK, BOTH):
        top = y + (side / 2 if what == BID else 0)
        tall = side if what == BOTH else side / 2
        colour = c["ink"] if what == BOTH else c["rest"]
        out += f'<rect x="{x:.1f}" y="{top:.1f}" width="{side:.1f}" height="{tall:.1f}" '
        out += f'fill="{colour}"/>'
    return out


if __name__ == "__main__":
    SANS, BOLD = Face(500), Face(600)
    for draw in (days, choices):
        for theme, colours in THEMES.items():
            for size in ("wide", "narrow"):
                w, h, body = draw(colours, size == "narrow")
                (HERE / f"{draw.__name__}-{size}-{theme}.svg").write_text(
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h:.0f}" '
                    f'width="{w}" height="{h:.0f}">{body}</svg>\n'
                )
