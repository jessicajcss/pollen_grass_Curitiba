"""Drawing primitives for Figure 5: pollen-grain glyphs (a monoporate Poaceae grain with its pore and annulus marking the month
of maximum), polar profiles and colour constants. The module also reads the two monthly series drawn in Figure 5:
data/pollen/poaceae_hirst_2023_2024_monthly_means.csv and data/health/asthma_admissions_curitiba_monthly_2023_2024.csv.
Exact Poisson intervals of the pollen means (Garwood, 1936) are computed but not drawn, because the valid days per month are
not yet tabulated (SHOW_COUNTING_INTERVALS = False).
"""
import csv, os, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Circle, Ellipse
from scipy import stats

# ---------------------------------------------------------------- 0. paths, style, constants --------
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_POLLEN = os.path.join(ROOT, "data", "pollen", "poaceae_hirst_2023_2024_monthly_means.csv")
DATA_HEALTH = os.path.join(ROOT, "data", "health", "asthma_admissions_curitiba_monthly_2023_2024.csv")
POPULATION = 1_773_718                                         # Curitiba, 2022 Census (IBGE)
OUT = HERE
rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "figure.facecolor": "white", "savefig.facecolor": "white",
    "pdf.fonttype": 42, "svg.fonttype": "none",             # text stays text in PDF and SVG
})
MM = 1 / 25.4
C_SEPIA, C_BLUE, C_ORANGE, C_VIOLET = "#6b5a48", "#2a78d6", "#eb6834", "#6250d6"   # 1981-82 / 2018 / 2023-24 / health
C_INK, C_MUTED, C_LINE = "#0b0b0b", "#52514e", "#b8b7b2"
C_GLASS, C_GLASS_EDGE, C_FROST = "#eaf1f5", "#9fb3bf", "#d6dfe4"
CF = 672 / (10.368 * 14.4)                                   # Eq. (1): 4.501 grains m-3 per grain counted
SHOW_COUNTING_INTERVALS = False
rng = np.random.default_rng(7)                               # reproducible exine texture
SITE_DURHAM = "Hospital de Clínicas (UFPR)\n16th-floor terrace, city centre"
SITE_HIRST = "Centro Politécnico (UFPR)\nAdministration Building rooftop, 25 m"
U_DEP, U_CONC, U_HEALTH = "grains cm$^{-2}$ per 24 h", "grains m$^{-3}$", "admissions per 100,000 residents"


# ---------------------------------------------------------------- 1. data ----------------------------
_pol = {int(r["month"]): float(r["mean_grains_m3"]) for r in csv.DictReader(open(DATA_POLLEN, encoding="utf-8"))}
_adm = {int(r["year_month"][5:7]): int(r["admissions_J45_J46"]) for r in csv.DictReader(open(DATA_HEALTH, encoding="utf-8"))}
months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
h2324 = np.array([_pol[m] for m in range(1, 13)])                      # monthly mean Poaceae, Hirst 2023-2024 (grains m-3)
health_n = np.array([_adm[m] for m in range(1, 13)])                   # asthma admissions (J45 + J46), Curitiba residents
health = np.round(1e5 * health_n / POPULATION, 3)                      # per 100,000 residents (2022 Census)
ndays = np.array([31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])     # days of January-July 2024 and August-December 2023

def poisson_ci(mean, days, cf=CF):
    """Exact (Garwood) 95 % interval of a monthly mean from the implied grain count N = mean*days/cf."""
    N = mean * days / cf
    lo = stats.chi2.ppf(0.025, 2 * N) / 2 if N > 0 else 0.0
    hi = stats.chi2.ppf(0.975, 2 * (N + 1)) / 2
    return lo * cf / days, hi * cf / days
lo, hi = np.array([poisson_ci(m, d) for m, d in zip(h2324, ndays)]).T

def hexa(c, a):
    return matplotlib.colors.to_rgba(c, a)

def tint(c, a):
    """Opaque colour = `c` at opacity `a` over white (nothing behind a grain shows through)."""
    r, g, b = matplotlib.colors.to_rgb(c)
    return (1 - (1 - r) * a, 1 - (1 - g) * a, 1 - (1 - b) * a)



# ---------------------------------------------------------------- 2. drawing primitives --------------
def grain_polar(fig, rect, values, color, rmax, rticks, pore_month, err=None, tie_month=None, style="airborne",
                title=None, subtitle=None, unit=None, month_labels=True, fs=1.0, ms=1.0, ring_label_deg=165, ring_labels=True):
    """One grain in polar view. style: 'airborne' | 'settled' | 'nonpollen'. Returns the polar axes.
    fs / ms scale every font / marker size (1.0 = the 183-mm art figures; use ~1.3 for 237-mm manuscript figures).
    month_labels: True (all twelve), False (none) or a list of month indices to label (e.g. [0, 3, 6, 9] for icons)."""
    ax = fig.add_axes(rect, projection="polar")
    ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)           # January at the top, clockwise
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    ax.set_ylim(0, rmax)
    ax.set_facecolor(tint(color, 0.10 if style == "settled" else 0.07))   # cytoplasm (opaque)
    if style == "airborne":                                                  # exine: stipple + suspension ring
        th = rng.uniform(0, 2 * np.pi, 900); rr = rmax * (0.90 + 0.085 * rng.beta(2, 1, 900))
        ax.scatter(th, rr, s=1.1, color=hexa(color, 0.55), lw=0, zorder=1)
        th = rng.uniform(0, 2 * np.pi, 350); rr = rmax * np.sqrt(rng.uniform(0, 0.80, 350))
        ax.scatter(th, rr, s=0.6, color=hexa(color, 0.22), lw=0, zorder=1)
        ax.spines["polar"].set_color(color); ax.spines["polar"].set_linewidth(2.2)
        ax.plot(np.linspace(0, 2 * np.pi, 400), np.full(400, rmax * 1.065), color=hexa(color, 0.5), lw=0.6, ls=(0, (1, 3)), clip_on=False, zorder=0)
    elif style == "settled":                                                 # exine: sepia ink hatching
        th = rng.uniform(0, 2 * np.pi, 420); r0 = rmax * rng.uniform(0.89, 0.93, 420)
        for t, a in zip(th, r0):
            ax.plot([t, t], [a, a + rmax * 0.055], color=hexa(color, 0.55), lw=0.45, zorder=1)
        th = rng.uniform(0, 2 * np.pi, 160); r0 = rmax * np.sqrt(rng.uniform(0.02, 0.70, 160))
        for t, a in zip(th, r0):
            ax.plot([t, t], [a, a + rmax * 0.03], color=hexa(color, 0.25), lw=0.4, zorder=1)
        ax.spines["polar"].set_color(color); ax.spines["polar"].set_linewidth(1.6); ax.spines["polar"].set_linestyle((0, (6, 1.5)))
    else:                                                                    # not pollen
        ax.spines["polar"].set_color(color); ax.spines["polar"].set_linewidth(1.0); ax.spines["polar"].set_linestyle((0, (2, 2)))
    ax.bar(theta, values, width=2 * np.pi / 12 * 0.82, bottom=0, color=hexa(color, 0.85), edgecolor="white", linewidth=0.4, zorder=3)
    if err is not None:
        ax.errorbar(theta, values, yerr=err, fmt="none", ecolor="#3a3a38", elinewidth=0.5, capsize=1.1, capthick=0.45, zorder=4)
    ax.set_rgrids(rticks, labels=[""] * len(rticks)); ax.set_thetagrids([])
    ax.grid(color="white", lw=0.8, alpha=0.9, zorder=2)
    for rt in (rticks[1:] if ring_labels else []):
        ax.text(np.deg2rad(ring_label_deg), rt, f"{rt:g}", fontsize=5 * fs, color=C_MUTED, ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
    if month_labels is not False:
        which = range(12) if month_labels is True else list(month_labels)
        for i in which:
            t, m = theta[i], months[i]
            far = 1.30 if (i == pore_month or i == tie_month) else 1.17
            ax.text(t, rmax * far, m, fontsize=5.6 * fs, color=C_MUTED, ha="center", va="center")
    tp = theta[pore_month]                                                   # the pore: annulus + dot
    ax.plot([tp], [rmax], marker="o", ms=10 * ms, mfc="white", mec=color, mew=2.0 * ms, clip_on=False, zorder=6)
    ax.plot([tp], [rmax], marker="o", ms=3.2 * ms, mfc=color, mec="none", clip_on=False, zorder=7)
    if tie_month is not None:                                                # equal maximum: open annulus
        ax.plot([theta[tie_month]], [rmax], marker="o", ms=10 * ms, mfc="white", mec=color, mew=1.2 * ms, ls="none", clip_on=False, zorder=6)
        ax.plot([theta[tie_month]], [rmax], marker="o", ms=3.2 * ms, mfc="white", mec=color, mew=0.8 * ms, clip_on=False, zorder=7)
    ax.tick_params(labelleft=False, labelbottom=False)
    if title: ax.set_title(title, fontsize=7.5 * fs, fontweight="bold", color=C_INK, pad=14)
    if unit: ax.text(0.5, -0.155, unit, transform=ax.transAxes, fontsize=5.4 * fs, color=C_MUTED, ha="center", va="top")
    if subtitle: ax.text(0.5, -0.26, subtitle, transform=ax.transAxes, fontsize=5.3 * fs, color=C_MUTED, ha="center", va="top", linespacing=1.3)
    return ax

def draw_grain(ax, x, y, r, color, pore=True, style="airborne", halo=None, alpha_fill=0.16, lw=1.3, zorder=3, pore_scale=1.0):
    """One grain in Cartesian coordinates."""
    if r <= 0: return
    if style == "settled":
        ax.add_patch(Ellipse((x + 0.03 * r / 0.47, y - 0.05 * r / 0.47), 2.1 * r, 1.6 * r, facecolor="#000000", alpha=0.10, edgecolor="none", zorder=zorder - 1))
        ax.add_patch(Circle((x, y), r, facecolor=tint(color, alpha_fill), edgecolor=color, lw=lw * 0.85, ls="solid" if r < 0.2 else (0, (6, 1)), zorder=zorder))
        n = int(140 * r * r / 0.25)
        th = rng.uniform(0, 2 * np.pi, n); r0 = r * rng.uniform(0.84, 0.88, n)
        for t, a in zip(th, r0):
            ax.plot([x + a * np.cos(t), x + (a + 0.09 * r) * np.cos(t)], [y + a * np.sin(t), y + (a + 0.09 * r) * np.sin(t)],
                    color=hexa(color, 0.5), lw=0.35, zorder=zorder + 1)
    else:
        ax.add_patch(Circle((x, y), r, facecolor=hexa(color, alpha_fill), edgecolor=color, lw=lw, zorder=zorder))
        if style == "airborne" and r > 0.06:
            n = int(260 * r * r / 0.25)
            th = rng.uniform(0, 2 * np.pi, n); rr = r * (0.86 + 0.11 * rng.beta(2, 1, n))
            ax.scatter(x + rr * np.cos(th), y + rr * np.sin(th), s=0.9, color=hexa(color, 0.6), lw=0, zorder=zorder + 1)
            n2 = int(90 * r * r / 0.25)
            th = rng.uniform(0, 2 * np.pi, n2); rr = r * np.sqrt(rng.uniform(0, 0.75, n2))
            ax.scatter(x + rr * np.cos(th), y + rr * np.sin(th), s=0.5, color=hexa(color, 0.25), lw=0, zorder=zorder + 1)
    if pore and r > 0.05:
        pr = max(0.045, 0.16 * r) * pore_scale
        ax.add_patch(Circle((x, y + r), pr, facecolor="white", edgecolor=color, lw=1.0, zorder=zorder + 2))
        ax.add_patch(Circle((x, y + r), pr * 0.38, facecolor=color, edgecolor="none", zorder=zorder + 3))
    if halo is not None:
        lo_r, hi_r = halo
        ax.add_patch(Circle((x, y), hi_r, facecolor="none", edgecolor=color, lw=0.6, ls=(0, (2, 1.5)), zorder=zorder - 1))
        ax.add_patch(Circle((x, y), lo_r, facecolor="none", edgecolor=color, lw=0.5, ls=(0, (1, 1.5)), zorder=zorder - 1))
