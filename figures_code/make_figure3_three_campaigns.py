"""Figure 3 · Poaceae pollen in Curitiba in three monitoring campaigns and the greenness calendar of the surrounding grass.
(A) 1981-1982 Durham deposition, two values per month read from a published figure; (B) 2018 Hirst monthly means read from a published
figure, with the reported daily maxima; (C) 2023-2024 Hirst monthly means; (D) median and interquartile range of MODIS EVI of the
grass-dominated pixels within 10 km of the Hirst site, 2000/01-2023/24, with the median dates of green-up (15% of the amplitude),
75% of the maximum, 75% of the amplitude, peak, senescence and dormancy.
Usage: python make_figure3_three_campaigns.py <figure_data.json> <out_dir>
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import json, sys, csv, sys, pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent.parent / "figures"; OUT.mkdir(parents=True, exist_ok=True)
FIGDATA = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent.parent / "data" / "phase1_fig_data.json"
sys.path.insert(0, str(HERE.parents[1] / "notebooks")); import figstyle as FS

# ---------------------------------------------------------------- data ----
durham_semi = [33, 26, 11, 31, 38, 16, 12, 3, 1, 2, 9, 0, 0, 0, 0, 0, 2, 5, 0, 9, 29, 114, 37, 29]  # Jan1 ... Dec2
h18 = [6, 10, 8, 5, 1, 1, 1, 5, 6, 4, 3, 1]            # monthly means read from Camargo 2019 Fig. 20
h24 = [5.0, 4.4, 6.1, 2.8, 1.9, 2.4, 2.2, 6.0, 7.8, 5.1, 4.6, 2.5]  # monthly means from the 2023-24 CSV
# daily maxima reported for 2018 (Camargo 2019): 27 in Aug and Sep; 23 in Feb, Mar, Apr and Oct
h18_reported_daily_max = {1: 23, 2: 23, 3: 23, 7: 27, 8: 27, 9: 23}   # 0-based month index
h18_facts = ["222 sampled days", "120 days with no grain on the traverse", "21 days above 10 grains m$^{-3}$",
             "6 days above 20 grains m$^{-3}$", "daily maxima 27 (Aug, Sep) and 23 (Feb, Mar, Apr, Oct)"]

D = json.load(open(FIGDATA))
clim = D["evi"]["UFPR|buf_10km"]["clim"]
med = D["phen_median"]["UFPR|buf_10km"]
med_hc = D["phen_median"]["HC|buf_10km"]

# cross-check against fig_data.json pollen block
assert D["pollen"]["durham_semi"] == durham_semi
assert D["pollen"]["h18"] == h18 and D["pollen"]["h24"] == h24

# ------------------------------------------------------------ calendar ----
MSTART = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]  # non-leap day-of-year of the 1st
MLEN = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MON = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
def mid(m): return MSTART[m] + MLEN[m] / 2
def pyd_to_doy(p):  # pyd 0 = 1 Jul -> doy 182
    return (p + 182 - 1) % 365 + 1
def doy_label(doy):
    m = max(i for i in range(12) if MSTART[i] <= doy)
    return f"{doy - MSTART[m] + 1} {MON[m]}"

# ------------------------------------------------------------- style ----
C = {"A": "#8a6a3d", "B": "#2f6fb3", "C": "#d9731c", "D": "#3a8f4e", "band": "#f5e9d8", "ink": "#222", "mute": "#777"}
FS.setup(); plt.rcParams.update({"font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.color": "#999", "ytick.color": "#999", "xtick.labelcolor": "#444", "ytick.labelcolor": "#444", "axes.edgecolor": "#999", "pdf.fonttype": 42, "svg.fonttype": "none"})

W_MM, H_MM = 190, 230
fig = plt.figure(figsize=(W_MM / 25.4, H_MM / 25.4))
gs = fig.add_gridspec(4, 1, left=0.085, right=0.985, top=0.955, bottom=0.04, hspace=0.86,
                      height_ratios=[1.0, 1.0, 1.0, 1.15])
axA, axB, axC, axD = [fig.add_subplot(gs[i]) for i in range(4)]

def frame(ax, letter, title, ylabel, ymax, years):
    ax.set_xlim(1, 366)
    ax.set_ylim(0, ymax)
    ax.set_xticks([mid(m) for m in range(12)]); ax.set_xticklabels(MON)
    ax.set_xticks(MSTART + [366], minor=True)
    ax.tick_params(axis="x", which="major", length=0, pad=2)
    ax.tick_params(axis="x", which="minor", length=3, color="#999")
    ax.tick_params(axis="y", length=3, color="#999", labelcolor="#444")
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999"); ax.spines["bottom"].set_color("#999")
    ax.grid(axis="y", color="#eee", lw=0.5); ax.set_axisbelow(True)
    # August–September band (the claim of the paper) on every panel
    ax.add_patch(Rectangle((MSTART[7], 0), MSTART[9] - MSTART[7], ymax, fc=C["band"], ec="none", zorder=0))
    ax.set_ylabel(ylabel, fontsize=7.6, color="#333", labelpad=3)
    ax.text(-0.075, 1.20, letter, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top", ha="left", color=C["ink"])
    ax.text(0.0, 1.20, title, transform=ax.transAxes, fontsize=8.2, va="top", ha="left", color=C["ink"])
    # year strip (calendar axis: Jan–Jul belong to the later year of a campaign, Aug–Dec to the earlier one)
    for (x0, x1, lab) in years:
        ax.annotate("", xy=(x0, 1.02), xytext=(x1, 1.02), xycoords=("data", "axes fraction"),
                    arrowprops=dict(arrowstyle="-", color="#aaa", lw=0.6, shrinkA=0, shrinkB=0))
        ax.text((x0 + x1) / 2, 1.035, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=7, color="#666")

def bars(ax, xs, vals, width, color, zero_marker=True):
    for x, v in zip(xs, vals):
        if v > 0:
            ax.add_patch(FancyBboxPatch((x - width / 2, 0), width, v, boxstyle="round,pad=0,rounding_size=0.8",
                                        fc=color, ec="none", zorder=3, mutation_aspect=1))
        elif zero_marker:
            ax.plot(x, 0, marker="o", ms=3.2, mfc="white", mec=color, mew=0.8, zorder=4, clip_on=False)

def annulus(ax, x, y, color):
    """the pore with its annulus: the marker of the monthly maximum (as in r3)"""
    ax.plot(x, y, marker="o", ms=9, mfc="none", mec=color, mew=1.0, zorder=5, clip_on=False)
    ax.plot(x, y, marker="o", ms=3.4, mfc=color, mec="none", zorder=6, clip_on=False)

# ---------------------------------------------------------------- A ----
frame(axA, "A", "1981–1982 · Durham gravimetric sampler, Hospital de Clínicas terrace (city centre) · deposition",
      "Deposition\n(grains cm$^{-2}$)", 130,
      [(MSTART[0], MSTART[7] - 1, "1982"), (MSTART[7], 366, "1981")])
xs = [MSTART[k // 2] + (7.5 if k % 2 == 0 else 22.5) for k in range(24)]
bars(axA, xs, durham_semi, 11, C["A"])
annulus(axA, xs[21], 114, C["A"])
axA.text(xs[21] - 8, 118, "114\nreported value\n(second half of Nov)", ha="right", va="top", fontsize=7, color=C["A"], linespacing=1.1)
axA.text(mid(6), 9, "open circles: zero in the source figure\n(second half of Jun to Aug; first half of Oct)", ha="center", va="bottom", fontsize=7, color=C["mute"], linespacing=1.1)
axA.text(MSTART[8] + 1, 108, "Aug–Sep", fontsize=7, color="#9a7b55", va="top")
axA.set_yticks([0, 50, 100])

# ---------------------------------------------------------------- B ----
frame(axB, "B", "2018 · Hirst-type volumetric sampler, Centro Politécnico rooftop (UFPR) · monthly means (Camargo 2019)",
      "Concentration\n(grains m$^{-3}$)", 30, [(MSTART[0], 366, "2018")])
bars(axB, [mid(m) for m in range(12)], h18, 20, C["B"])
for m, v in h18_reported_daily_max.items():
    axB.plot(mid(m), v, marker="_", ms=7, mec=C["B"], mew=1.0, zorder=5)
    axB.plot([mid(m), mid(m)], [h18[m], v], color=C["B"], lw=0.5, ls=(0, (1.5, 1.5)), zorder=2)
axB.text(mid(8) + 12, 27, "reported daily maximum", fontsize=7, color=C["B"], va="center")
axB.set_yticks([0, 10, 20, 30])
# documented facts strip
strip = ("2018 daily series as reported by Camargo (2019); the daily sheet is requested\n"
         "222 sampled days   ·   120 days with no grain on the examined traverse   ·   21 days > 10 and 6 days > 20 grains m$^{-3}$\n"
         "daily maxima 27 grains m$^{-3}$ (Aug, Sep) and 23 (Feb, Mar, Apr, Oct)")
axB.text(0.5, -0.20, strip, transform=axB.transAxes, ha="center", va="top", fontsize=7, color="#444", linespacing=1.35,
         bbox=dict(boxstyle="round,pad=0.4,rounding_size=0.6", fc="#f7f9fc", ec="#c9d6e8", lw=0.5))

# ---------------------------------------------------------------- C ----
frame(axC, "C", "August 2023 – July 2024 · same Hirst-type sampler and site · monthly mean of the daily concentrations",
      "Concentration\n(grains m$^{-3}$)", 10,
      [(MSTART[0], MSTART[7] - 1, "2024"), (MSTART[7], 366, "2023")])
bars(axC, [mid(m) for m in range(12)], h24, 20, C["C"])
annulus(axC, mid(8), 7.8, C["C"])
for m in (7, 8):
    axC.text(mid(m), h24[m] + 0.9 + (0.5 if m == 8 else 0), f"{h24[m]:.1f}", ha="center", va="bottom", fontsize=7, color=C["C"])
axC.text(mid(2), 6.1 + 0.35, "6.1", ha="center", va="bottom", fontsize=7, color=C["C"])
axC.set_yticks([0, 5, 10])
axC.text(MSTART[0] + 4, 9.7, "one central traverse per daily sample (1.54 % of the tape; 1 grain counted = 4.501 grains m$^{-3}$)\nno interval drawn until the raw counts and valid days are tabulated (Table S3)", ha="left", va="top", fontsize=7, color=C["mute"], linespacing=1.2)

# ---------------------------------------------------------------- D ----
frame(axD, "D", "Greenness calendar of the mapped grass within 10 km of the Hirst site · MOD13Q1 EVI, 2001–2024",
      "EVI\n(median, IQR)", 0.56, [(MSTART[0], 366, "24 pollen years, 2000/01–2023/24")])
pts = sorted(((pyd_to_doy(r["pyd"]), r["median"], r["q25"], r["q75"]) for r in clim), key=lambda t: t[0])
# duplicate the first point at the end so the band closes across the year boundary
pts2 = pts + [(pts[0][0] + 365, pts[0][1], pts[0][2], pts[0][3])]
x = np.array([p[0] for p in pts2]); m_ = np.array([p[1] for p in pts2]); lo = np.array([p[2] for p in pts2]); hi = np.array([p[3] for p in pts2])
# plot twice (shifted by -365) so both ends reach the frame
for sh in (0, -365):
    axD.fill_between(x + sh, lo, hi, color=C["D"], alpha=0.18, lw=0, zorder=2)
    axD.plot(x + sh, m_, color=C["D"], lw=1.4, zorder=3)
axD.plot([pyd_to_doy(r["pyd"]) for r in clim], [r["median"] for r in clim], ls="none", marker="o", ms=1.8, color=C["D"], zorder=4)
axD.set_ylim(0.2, 0.56); axD.set_yticks([0.2, 0.3, 0.4, 0.5])
# phenology medians (24-year medians of the smoothed curves)
marks = [("greenup_15", "green-up\n(15 %)"), ("onset_75pct_Khwarahm", "75 % of\namplitude"), ("peak", "peak"),
         ("senescence_90", "senescence\n(last 90 %)"), ("dormancy_15", "dormancy\n(last 15 %)")]
for key, lab in marks:
    doy = pyd_to_doy(med[key])
    axD.plot([doy, doy], [0.2, 0.515], color="#2b6b3a", lw=0.6, ls=(0, (2, 2)), zorder=2)
    axD.text(doy, 0.525, f"{lab}\n{doy_label(doy)}", ha="center", va="bottom", fontsize=7, color="#2b6b3a", linespacing=1.05)
# the date at 75 % of the maximum (rule of Khwarahm et al., 2017), drawn lower so its label clears the green-up label
doy = pyd_to_doy(med["k75max"])
axD.plot([doy, doy], [0.2, 0.36], color="#2b6b3a", lw=0.6, ls=(0, (1, 1.5)), zorder=2)
axD.text(doy + 3, 0.222, f"75 % of\nmaximum\n{doy_label(doy)}", ha="left", va="bottom", fontsize=7, color="#2b6b3a", linespacing=1.05, zorder=5)
axD.set_ylim(0.2, 0.62)
# months of maximum of panels A–C, placed on the greenness curve
tops = [(mid(10) + 7, "A", "Nov 1981 (deposition max.)"), (mid(1), "B", "Feb 2018 (monthly-mean max.)"), (mid(8), "C", "Sep 2023 (monthly-mean max.)")]
for xx, k, lab in tops:
    axD.plot(xx, 0.215, marker="^", ms=5.5, mfc=C[k], mec="white", mew=0.5, zorder=6, clip_on=False)
axD.text(mid(10) + 7, 0.245, "A", ha="center", fontsize=7, color=C["A"], fontweight="bold")
axD.text(mid(1), 0.245, "B", ha="center", fontsize=7, color=C["B"], fontweight="bold")
axD.text(mid(8), 0.245, "C", ha="center", fontsize=7, color=C["C"], fontweight="bold")
axD.text(MSTART[2] + 2, 0.228, "▲ month of maximum in A, B and C", ha="left", va="bottom", fontsize=7, color=C["mute"])

FS.save(fig, OUT, "Figure3_three_campaigns_calendar", preview=True)
print("written", sorted(p.name for p in OUT.iterdir()))
print("phenology medians (UFPR 10 km):", {k: doy_label(pyd_to_doy(med[k])) for k, _ in marks})
print("phenology medians (HC 10 km):  ", {k: doy_label(pyd_to_doy(med_hc[k])) for k, _ in marks})
