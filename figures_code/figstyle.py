# -*- coding: utf-8 -*-
"""Shared visual style of every figure of the manuscript and the Supplement.
Colours: Centro Politecnico (Hirst site) blue and Hospital de Clinicas (Durham site) orange; one colour per campaign pollen year.
Type: Arial (Liberation Sans as fallback), no text below 7 pt at final size; widths in millimetres (MM).
save() writes each figure as PNG (300 dpi), PDF and SVG with editable text.
"""
import sys, re, pathlib, math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

FONT = "Arial"                      # PARAMETER: "Arial" (journal) or "Inter" (report look)
FONT_STACK = {"Arial": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "Inter": ["Inter", "Arial", "Liberation Sans", "DejaVu Sans"]}
SVG_FAMILY = {"Arial": "Arial, Liberation Sans, Helvetica, sans-serif", "Inter": "Inter, Arial, Liberation Sans, sans-serif"}
C = {"UFPR": "#2a78d6", "HC": "#e4652c", "ink": "#1d221f", "mute": "#66706a", "grid": "#e4e9e3", "band": "#dfe7de", "warm": "#d4574f", "cool": "#3b7fd6",
     "rain": "#2a8a8a", "dry": "#c98a2b", "pollen": "#e6dfd4", "pollen_dark": "#b9a98f", "green": "#3a8f4e", "grey": "#9aa09c", "light": "#eef0ec",
     "1981/82": "#8a6a3d", "2017/18": "#2a78d6", "2018/19": "#7fb0e8", "2023/24": "#e4652c", "BG_REPORT": "#f5f7f3", "window": "#f3b94a"}
SITE_NAME = {"UFPR": "Centro Politécnico (UFPR)", "HC": "Hospital de Clínicas"}
SITE_SHORT = {"UFPR": "UFPR", "HC": "HC"}
MM = 1 / 25.4
W1, W15, W2 = 90 * MM, 140 * MM, 190 * MM
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PY_MON = MON[6:] + MON[:6]
PY_START = [0, 31, 62, 92, 123, 153, 184, 215, 243, 274, 304, 335, 365]
def py_mid(i): return (PY_START[i] + PY_START[i + 1]) / 2

def setup(font=None):
    global FONT
    if font: FONT = font
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": FONT_STACK[FONT], "font.size": 7.5, "axes.linewidth": 0.5, "axes.edgecolor": "#b7bdb8",
                         "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.color": "#b7bdb8", "ytick.color": "#b7bdb8", "xtick.labelcolor": C["mute"], "ytick.labelcolor": C["mute"],
                         "xtick.labelsize": 6.6, "ytick.labelsize": 6.6, "axes.labelsize": 7, "axes.labelcolor": C["ink"], "legend.fontsize": 6.6, "legend.frameon": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none", "image.composite_image": False, "figure.facecolor": "white", "axes.facecolor": "white", "mathtext.default": "regular"})
    import logging; logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
setup()

def clean(ax, grid="y", spines=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"): ax.spines[s].set_visible(s in spines)
    ax.tick_params(length=2.5)
    if grid: ax.grid(axis=grid, color=C["grid"], lw=0.5, zorder=0)
    ax.set_axisbelow(True)
def panel_title(ax, letter, text, x=0.0, dy=1.06, size=7.6):
    """report-style panel head: bold letter and a plain title on one line"""
    ax.text(x, dy, f"{letter}  ", transform=ax.transAxes, fontsize=size + 1.2, fontweight="bold", va="bottom", ha="left", color=C["ink"])
    if text: ax.annotate(text, xy=(x, dy), xycoords="axes fraction", xytext=(size * 1.55, 0), textcoords="offset points", fontsize=size, va="bottom", ha="left", color=C["ink"])
def note(fig_or_ax, x, y, text, size=6.3, color=None, ha="left", va="top", **kw):
    tr = fig_or_ax.transFigure if hasattr(fig_or_ax, "transFigure") else fig_or_ax.transAxes
    (fig_or_ax.text if hasattr(fig_or_ax, "transFigure") else fig_or_ax.text)(x, y, text, transform=tr, fontsize=size, color=color or C["mute"], ha=ha, va=va, linespacing=1.3, **kw)
def band(ax, x0, x1, color=None, zorder=0, alpha=1.0):
    ax.axvspan(x0, x1, color=color or C["band"], lw=0, zorder=zorder, alpha=alpha)
def py_axis(ax, every=1, size=6.4):
    ax.set_xlim(0, 365); ax.set_xticks([py_mid(i) for i in range(12)])
    ax.set_xticklabels([m if i % every == 0 else "" for i, m in enumerate(PY_MON)], fontsize=size)
    ax.set_xticks(PY_START, minor=True); ax.tick_params(axis="x", which="major", length=0, pad=2); ax.tick_params(axis="x", which="minor", length=2.5)
def end_labels(ax, items, fmt, gap_frac=0.075, dx=0.8, size=6.4):
    """direct labels at the right end of lines (items: (x, y, colour)); labels that would collide are nudged apart"""
    lo, hi = ax.get_ylim(); gap = (hi - lo) * gap_frac
    items = sorted(items, key=lambda t: t[1]); ys = [y for _, y, _ in items]
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] < gap: ys[k] = ys[k - 1] + gap
    for (x, y, col), yy in zip(items, ys): ax.text(x + dx, yy, fmt(y), color=col, fontsize=size, va="center", ha="left")
def ordinal(n): return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"

def save(fig, out_dir, name, formats=("png", "pdf", "svg"), dpi=400, preview=True):
    out_dir = pathlib.Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    from matplotlib.image import AxesImage
    for ext in formats:
        if ext != "png":  # vector files: map rasters embedded at their native resolution, not resampled to the save dpi;
            for im in fig.findobj(AxesImage):   # the PNG, written first, is unchanged
                if im.get_interpolation() == "nearest": im.set_interpolation("none")
        p = out_dir / f"{name}.{ext}"; fig.savefig(p, dpi=dpi if ext == "png" else None, facecolor="white")
        if ext == "svg":   # name the font stack so that a machine with Arial uses it; keep text editable
            s = p.read_text(encoding="utf-8"); s = re.sub(r"font-family:\s*'?[^;']*'?;", f"font-family: {SVG_FAMILY[FONT]};", s)
            s = re.sub(r'font-family="[^"]*"', f'font-family="{SVG_FAMILY[FONT]}"', s); p.write_text(s, encoding="utf-8")
    if preview: fig.savefig(out_dir / f"_preview130_{name}.png", dpi=125, facecolor="white")   # about 130% zoom on a 96 dpi screen
    plt.close(fig); print("saved", name)
