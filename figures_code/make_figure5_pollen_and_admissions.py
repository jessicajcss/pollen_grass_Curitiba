"""Figure 5 · Monthly Poaceae pollen and hospital admissions of Curitiba residents over the same twelve months
(August 2023 to July 2024), on separate axes. (a) Monthly mean airborne Poaceae concentration (Hirst sampler, Centro Politecnico);
(b) asthma admissions (ICD-10 J45 or J46) per 100,000 residents with exact Poisson 95% intervals of each monthly count;
(c, d) the same two series in polar view. The comparison is descriptive.
Usage: python make_figure5_pollen_and_admissions.py <out_dir>
"""
import os, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pollen_glyphs as art                                   # drawing primitives and the two monthly series
from pollen_glyphs import (months, h2324, health, health_n, lo, hi, grain_polar, draw_grain, tint, hexa,
                              C_SEPIA, C_BLUE, C_ORANGE, C_VIOLET, C_INK, C_MUTED, C_GLASS, C_GLASS_EDGE, C_FROST, MM, OUT)

# ---------------------------------------------------------------- typography (pt) at 237 mm width ----------
FS_TICK, FS_LAB, FS_TITLE, FS_LETTER, FS_KEY, FS_SMALL = 7.5, 8.0, 7.5, 10.0, 6.8, 6.8
C_GRID, C_SPINE = "#e6e5e1", "#9c9b97"
U_DEP = "grains cm$^{-2}$ per 24 h"
U_CONC = "grains m$^{-3}$"
X = np.arange(12)

def arg_max_months(v):
    """Indices of the maximum (several if tied)."""
    m = np.max(v); return [int(i) for i in np.where(np.isclose(v, m))[0]]

# ---------------------------------------------------------------- helpers ----------------------------------
class Page:
    """Millimetre coordinates on a figure (origin top-left) -> figure fractions."""
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w * MM, h * MM))
    def axes(self, x, top, w, h, **kw):
        return self.fig.add_axes([x / self.w, 1 - (top + h) / self.h, w / self.w, h / self.h], **kw)
    def text(self, x, top, s, **kw):
        return self.fig.text(x / self.w, 1 - top / self.h, s, **kw)
    def fx(self, x): return x / self.w
    def fy(self, top): return 1 - top / self.h

def style_axes(ax, ylim, yticks, ylabel, xlabels=True):
    ax.set_xlim(-0.6, 11.6); ax.set_ylim(*ylim)
    ax.set_yticks(yticks); ax.set_xticks(X)
    ax.set_xticklabels(months if xlabels else [""] * 12, fontsize=FS_TICK, color=C_INK)
    ax.tick_params(axis="y", labelsize=FS_TICK, colors=C_MUTED, length=2.5, width=0.5)
    ax.tick_params(axis="x", length=0, pad=3)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color(C_SPINE); ax.spines[s].set_linewidth(0.6)
    ax.grid(axis="y", color=C_GRID, lw=0.6, zorder=0); ax.set_axisbelow(True)
    ax.set_ylabel(ylabel, fontsize=FS_LAB, color=C_INK, labelpad=5)

def annulus(ax, x, y, color, open_=False, ms=11):
    """Pore + annulus (month of maximum) or open annulus (equal maximum) on a lollipop head."""
    if open_:
        ax.plot([x], [y], marker="o", ms=ms, mfc="white", mec=color, mew=1.1, ls="none", zorder=6)
        ax.plot([x], [y], marker="o", ms=ms * 0.36, mfc="white", mec=color, mew=0.8, ls="none", zorder=7)
    else:
        ax.plot([x], [y], marker="o", ms=ms, mfc="white", mec=color, mew=2.0, ls="none", zorder=6)
        ax.plot([x], [y], marker="o", ms=ms * 0.36, mfc=color, mec="none", ls="none", zorder=7)

def lollipops(ax, vals, color, dx=0.0, err=None, stem_ls="solid", lw=1.6, ms=5.2, mark_max=True):
    """Stem + dot per month; optional whiskers; the maximum gets the annulus (open annuli for ties)."""
    for x, v in zip(X, vals):
        ax.plot([x + dx, x + dx], [0, v], color=hexa(color, 0.85), lw=lw, ls=stem_ls, solid_capstyle="butt", zorder=2)
    if err is not None:
        ax.errorbar(X + dx, vals, yerr=err, fmt="none", ecolor="#3a3a38", elinewidth=0.7, capsize=2.2, capthick=0.6, zorder=3)
    ax.plot(X + dx, vals, "o", ms=ms, mfc=color, mec="white", mew=0.6, ls="none", zorder=4)
    if mark_max:
        mx = arg_max_months(vals)
        for i in mx: annulus(ax, X[i] + dx, vals[i], color, open_=len(mx) > 1)

def panel_title(pg, x, top, letter, text):
    pg.text(x, top, letter, fontsize=FS_LETTER, fontweight="bold", color=C_INK, ha="left", va="baseline")
    pg.text(x + 5.2, top, text, fontsize=FS_TITLE, color=C_INK, ha="left", va="baseline")

def key_flow(ax, entries, width, y_top, pitch=4.4, x0=1.0, gap=4.0):
    """Lay out (glyph, text) entries left-to-right in mm, wrapping to a new row when the width is exceeded.
    Every text is measured on the canvas, so nothing can overrun the page. Returns the number of rows used."""
    fig = ax.figure; fig.canvas.draw(); ren = fig.canvas.get_renderer()
    def width_of(text):
        t = ax.text(0, -50, text, fontsize=FS_KEY); bb = t.get_window_extent(ren).transformed(ax.transData.inverted()); t.remove(); return bb.width
    x, y = x0, y_top
    for glyph, text in entries:
        gw = glyph.width if glyph is not None else 0.0
        tw = width_of(text)
        if x > x0 and x + gw + (1.6 if glyph else 0) + tw > width - 1.0:    # wrap
            x, y = x0, y - pitch
        if glyph is not None:
            glyph.draw(ax, x, y); x += gw + 1.6
        ax.text(x, y, text, fontsize=FS_KEY, color=C_INK, ha="left", va="center")
        x += tw + gap
    return int(round((y_top - y) / pitch)) + 1

class Glyph:
    def __init__(self, width, fn): self.width, self.draw = width, fn
def g_lolli(color):
    def f(ax, x, y):
        ax.plot([x + 1, x + 1], [y - 2.0, y + 0.8], color=hexa(color, 0.85), lw=1.6, solid_capstyle="butt")
        ax.plot([x + 1], [y + 0.8], "o", ms=5.2, mfc=color, mec="white", mew=0.6)
    return Glyph(2.4, f)
def g_whisker(color):
    def f(ax, x, y):
        ax.plot([x + 1, x + 1], [y - 2.1, y + 2.1], color="#3a3a38", lw=0.7)
        for yy in (y - 2.1, y + 2.1): ax.plot([x + 0.3, x + 1.7], [yy, yy], color="#3a3a38", lw=0.6)
        ax.plot([x + 1], [y], "o", ms=4.6, mfc=color, mec="white", mew=0.5)
    return Glyph(2.4, f)
def g_pore(color, open_=False):
    return Glyph(3.8, lambda ax, x, y: annulus(ax, x + 1.9, y, color, open_=open_, ms=11))
def g_halo(color):
    return Glyph(4.6, lambda ax, x, y: draw_grain(ax, x + 2.3, y, 1.5, color, pore=False, style="airborne", halo=(1.2, 1.95), lw=1.0))
def g_settled():
    def f(ax, x, y):
        ax.add_patch(FancyBboxPatch((x, y - 2.3), 5.6, 4.6, boxstyle="round,pad=0,rounding_size=0.3", facecolor=C_GLASS, edgecolor=C_GLASS_EDGE, lw=0.5, zorder=1))
        draw_grain(ax, x + 2.8, y, 1.6, C_SEPIA, pore=False, style="settled", lw=1.0, zorder=3)
    return Glyph(5.8, f)
def g_airborne(colors):
    def f(ax, x, y):
        for k, c in enumerate(colors): draw_grain(ax, x + 1.7 + 3.8 * k, y, 1.6, c, pore=False, style="airborne", lw=1.0)
    return Glyph(3.4 + 3.8 * (len(colors) - 1), f)
def g_nonpollen(color):
    return Glyph(3.6, lambda ax, x, y: ax.add_patch(Circle((x + 1.8, y), 1.6, facecolor=tint(color, 0.08), edgecolor=color, lw=0.8, ls=(0, (2, 2)))))
def g_polar(color):
    def f(ax, x, y):
        ax.add_patch(Circle((x + 2.1, y), 2.0, facecolor=tint(color, 0.08), edgecolor=color, lw=1.0))
        for k in range(12):
            a = math.radians(90 - 30 * k); r = 1.9 * (0.25 + 0.6 * ((k * 5) % 7) / 6)
            ax.plot([x + 2.1, x + 2.1 + r * math.cos(a)], [y, y + r * math.sin(a)], color=hexa(color, 0.85), lw=1.1, solid_capstyle="butt")
    return Glyph(4.4, f)

def key_axes(pg, height):
    kax = pg.axes(0, pg.h - height, pg.w, height); kax.set_xlim(0, pg.w); kax.set_ylim(0, height); kax.set_aspect("equal"); kax.set_axis_off()
    kax.plot([0, pg.w], [height - 0.3, height - 0.3], color=C_GRID, lw=0.6)
    return kax

def save(pg, name):
    for ext in ("png", "pdf", "svg"):
        pg.fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=600 if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    pg.fig.savefig(os.path.join(OUT, f"{name}_preview130.png"), dpi=125, bbox_inches="tight", pad_inches=0.02)   # ≈130 % zoom on a 96-dpi screen
    plt.close(pg.fig); print("saved", name)


def build_figure5():
    W, H = 237.0, 131.0
    pg = Page(W, H)
    XL, XR = 25.0, 158.0
    top_a, h_a = 7.0, 42.0
    ax_a = pg.axes(XL, top_a, XR - XL, h_a)
    style_axes(ax_a, (0, 11.2), [0, 2, 4, 6, 8, 10], "Poaceae pollen\n(" + U_CONC + ")", xlabels=False)
    lollipops(ax_a, h2324, C_ORANGE, err=([h2324 - lo, hi - h2324] if art.SHOW_COUNTING_INTERVALS else None))
    for x, v, hh in zip(X, h2324, (hi if art.SHOW_COUNTING_INTERVALS else h2324)):
        ax_a.text(x, hh + (0.25 if art.SHOW_COUNTING_INTERVALS else 0.75 if v == h2324.max() else 0.35), f"{v:g}", fontsize=FS_SMALL, color=C_MUTED, ha="center", va="bottom")
    panel_title(pg, XL - 20, top_a - 2.0, "a", "Poaceae pollen, 2023–2024 · Hirst-type volumetric sampler, Centro Politécnico (UFPR) rooftop · airborne concentration")
    top_b, h_b = 65.0, 42.0
    ax_b = pg.axes(XL, top_b, XR - XL, h_b)
    POP = 1773718.0                                                             # IBGE 2022 Census (manuscript Table 1)
    from scipy import stats as _st
    h_lo = np.array([(_st.chi2.ppf(0.025, 2 * n) / 2 if n > 0 else 0.0) for n in health_n]) / POP * 1e5
    h_hi = np.array([_st.chi2.ppf(0.975, 2 * (n + 1)) / 2 for n in health_n]) / POP * 1e5
    style_axes(ax_b, (0, 6.3), [0, 1, 2, 3, 4, 5], "Hospital admissions\n(per 100,000 residents per month)", xlabels=True)
    lollipops(ax_b, health, C_VIOLET, stem_ls=(0, (2, 1.5)), err=[health - h_lo, h_hi - health])
    for x, v, hh, n_ in zip(X, health, h_hi, health_n):
        ax_b.text(x, hh + 0.12, f"n = {n_}", fontsize=FS_SMALL, color=C_MUTED, ha="center", va="bottom")
    ax_b.text(11.5, 6.0, "Aug–Dec 2023, Jan–Jul 2024 · n = admissions in the month (Σ 597)", fontsize=FS_SMALL, color=C_MUTED, ha="right", va="center")
    panel_title(pg, XL - 20, top_b - 2.0, "b", "SUS hospital admissions (SIH/SUS), Curitiba residents · principal diagnosis J45 asthma (589) or J46 status asthmaticus (8) · not pollen")
    # ---- polar views at the right -----------------------------------------------------------------------
    D = 38.0; cxp = 200.0
    cy_a = top_a + h_a / 2 + 2.0
    grain_polar(pg.fig, [pg.fx(cxp - D / 2), pg.fy(cy_a + D / 2), D / W, D / H], h2324, C_ORANGE, 11, [0, 3, 6, 9],
                pore_month=int(np.argmax(h2324)), err=([h2324 - lo, hi - h2324] if art.SHOW_COUNTING_INTERVALS else None), style="airborne", month_labels=True, fs=1.3, ms=1.1, ring_label_deg=150)
    cy_b = top_b + h_b / 2 + 2.0
    grain_polar(pg.fig, [pg.fx(cxp - D / 2), pg.fy(cy_b + D / 2), D / W, D / H], health, C_VIOLET, 5.2, [0, 1, 2, 3, 4],
                pore_month=int(np.argmax(health)), err=[health - h_lo, h_hi - health], style="nonpollen", month_labels=True, fs=1.3, ms=1.1, ring_label_deg=150)
    panel_title(pg, 172.0, top_a - 2.0, "c", "polar view of (a)")
    panel_title(pg, 172.0, top_b - 2.0, "d", "polar view of (b)")
    # ---- key (auto-wrapped) ------------------------------------------------------------------------------
    kax = key_axes(pg, 15.0)
    n = key_flow(kax, [(g_lolli(C_ORANGE), "monthly value"),
                       (g_whisker(C_VIOLET), "whisker (b): exact Poisson 95 % interval of the monthly admission count"),
                       (g_pore(C_ORANGE), "pore + annulus: month of maximum (September in a, April in b)"),
                       (g_airborne([C_ORANGE]), "airborne Poaceae grain = concentration, " + U_CONC),
                       (g_nonpollen(C_VIOLET), "dashed stems, dashed outline, no exine = not pollen (SIH/SUS admissions)"),
                       (g_polar(C_ORANGE), "polar views: the same twelve values from the centre, January at the top, clockwise; white rings = scale guides · separate axes; descriptive comparison only")],
                 W, 12.4)
    assert n <= 3, f"key needs {n} rows; shorten the entries"
    save(pg, "Figure5_pollen_vs_admissions")

if __name__ == "__main__":
    import re as _re
    OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results", "figures")
    os.makedirs(OUT, exist_ok=True)
    art.OUT = OUT; globals()["OUT"] = OUT
    build_figure5()
    dst = os.path.join(OUT, "Figure5_pollen_vs_admissions")
    p = dst + ".svg"; t = open(p, encoding="utf-8").read()
    t = _re.sub(r"font-family:\s*'?[^;']*'?;", "font-family: Arial, Liberation Sans, Helvetica, sans-serif;", t); t = _re.sub(r'font-family="[^"]*"', 'font-family="Arial, Liberation Sans, Helvetica, sans-serif"', t)
    open(p, "w", encoding="utf-8").write(t); print("Figure 5 written to", OUT)
