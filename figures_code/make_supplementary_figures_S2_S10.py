# -*- coding: utf-8 -*-
"""Supplementary Figures S2-S10, drawn from figure_data.json and the near-field tables.
S2 Spearman correlations of the 2018 daily pollen with weather (coefficients of Camargo, 2019); S3 greenness of the campaign years;
S4 greenness cycles 2000/01-2023/24 and MCD12Q2; S5 Sentinel-2 greenness of the campaign years; S6 weather and climate of the campaign
pollen years with the Relative Oceanic Nino Index (RONI); S7 ERA5-Land against the INMET stations; S8 GIMMS NDVI of 1981/82;
S9 air quality (SISAM, TROPOMI); S10 Sentinel-2 near field of the Hirst sampler.
The near-field tables are read from the folder named in the environment variable NEARFIELD_DIR.
Usage: python make_supplementary_figures_S2_S10.py <figure_data.json> <out_dir> [S2|S3|...|S10|all] [roni_1980_2025.csv]
"""
import sys, os, json, pathlib, datetime
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
import matplotlib.transforms as mtransforms
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                                  # figstyle.py sits beside this script
import figstyle as F
from figstyle import C, MM, MON, PY_MON, PY_START, py_mid

DATA = pathlib.Path(sys.argv[1]); OUT = pathlib.Path(sys.argv[2])
D = json.load(open(DATA, encoding="utf-8")); F.setup()
import csv
RONI = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else HERE.parent / "data" / "figures" / "roni_1980_2025.csv"
D["enso"] = [{"year": int(r["year"]), "period": int(r["period"]), "value": float(r["value"])} for r in csv.DictReader(open(RONI, encoding="utf-8"))]
ENSO_LABEL, ENSO_TITLE, S6_NAME = "RONI (°C)", "Relative Oceanic Niño Index, 1980–2025", "FigureS6_weather_climate"
plt.rcParams.update({"font.size": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7, "legend.fontsize": 7, "axes.titlesize": 7.5})
W = 180 * MM
SITE = {"UFPR": "Centro Politécnico", "HC": "Hospital de Clínicas"}
AMBER = C["window"]; WIN_ALPHA = 0.28
WINDOWS = ((PY_START[1], PY_START[3]), (PY_START[7], PY_START[10]))   # Aug–Sep, Feb–Apr on the July–June axis

def windows(ax):
    for a, b in WINDOWS: ax.axvspan(a, b, color=AMBER, alpha=WIN_ALPHA, lw=0, zorder=0)
def win_patch(label="pollen windows (Aug–Sep, Feb–Apr)"): return Patch(fc=AMBER, alpha=WIN_ALPHA, ec="none", label=label)
def letter(fig, ax, l, title, dy_mm=3.2, x=None):
    b = ax.get_position(); H = fig.get_size_inches()[1] / MM
    x0 = b.x0 if x is None else x; y = b.y1 + dy_mm / H
    fig.text(x0, y, l, fontsize=8.5, fontweight="bold", color=C["ink"], va="bottom", ha="left")
    if title: fig.text(x0 + 3.6 / (W / MM), y, title, fontsize=7.5, color=C["ink"], va="bottom", ha="left")
def legend_blocks(fig, blocks, y, x0s, **kw):
    """legend strip of titled blocks, one per category: blocks = [(title, handles, columns)], x0s = left edge of each block and
    y = top of the strip, both as fractions of the figure"""
    base = dict(loc="upper left", frameon=False, alignment="left", borderaxespad=0, handlelength=1.6, columnspacing=1.4, fontsize=7, title_fontsize=7)
    base.update(kw)
    for (title, handles, ncol), x0 in zip(blocks, x0s):
        lg = fig.legend(handles=handles, title=title, ncol=ncol, bbox_to_anchor=(x0, y), **base); lg.get_title().set_fontweight("bold")
def subtitle(ax, text, color=None): ax.set_title(text, fontsize=7, loc="left", pad=3, color=color or C["ink"])
def save(fig, name): F.save(fig, OUT, name)
def py_axis_initials(ax):
    """July–June axis with one-letter month labels, for narrow panels"""
    F.py_axis(ax, size=7); ax.set_xticklabels([m[0] for m in PY_MON])
def dl(pyd): return (datetime.date(2001, 7, 1) + datetime.timedelta(days=int(round(pyd)))).strftime("%-d %b")

# ================================================================== S3, drawing 1: pixel floor and the campaign years
def fig_S3a():
    H = 240; fig = plt.figure(figsize=(W, H * MM))
    # (a) pixels per ring. Rings 1.3 units apart and the two sites 0.5 apart, so that no bar, value or label touches another;
    # the floor label sits inside the panel, above the first ring
    ax = fig.add_axes([0.13, 1 - 56 / H, 0.80, 44 / H]); F.clean(ax, grid="x", spines=("bottom",))
    rows = [r for r in D["pixel_counts"] if r["mask"] == "grass"]
    order = [("buf_1km", "1 km"), ("buf_2km", "2 km"), ("buf_5km", "5 km"), ("buf_10km", "10 km"), ("ann_10_25km", "10–25 km")]
    k = 0; ticks = []; STEP = 1.3
    for ring, lab in order:
        if not any(x["ring"] == ring for x in rows): continue
        for off, site in ((-0.25, "UFPR"), (0.25, "HC")):
            r = next((x for x in rows if x["site"] == site and x["ring"] == ring), None)
            if r is None: continue
            v = max(r["n_pix_median"], 0.5)
            ax.barh(k * STEP + off, v, color=C[site], alpha=1.0 if r["usable"] else 0.35, height=0.38, zorder=3)
            ax.text(v * 1.18, k * STEP + off, f"{r['n_pix_median']:,.0f}", va="center", fontsize=7, color=C[site])
        ticks.append((k * STEP, lab)); k += 1
    ax.set_xscale("log"); ax.set_xlim(0.5, 30000); ax.axvline(10, color=C["ink"], lw=0.7, ls=(0, (3, 2)), zorder=4)
    ax.set_ylim((k - 1) * STEP + 0.6, -1.25)
    ax.text(10 * 1.1, -0.92, "10-pixel floor", fontsize=7, color=C["ink"], va="center")
    ax.set_yticks([t for t, _ in ticks]); ax.set_yticklabels([l for _, l in ticks]); ax.tick_params(axis="y", length=0)
    ax.set_xticks([1, 10, 100, 1000, 10000]); ax.set_xticklabels(["1", "10", "100", "1,000", "10,000"])
    ax.set_xlabel("median valid grass pixels per 16-day composite (MOD13Q1, 250 m)")
    ax.legend(handles=[Patch(fc=C["UFPR"], label=SITE["UFPR"]), Patch(fc=C["HC"], label=SITE["HC"]), Patch(fc=C["grey"], alpha=0.35, label="below the floor (not used)")],
              loc="lower right", bbox_to_anchor=(1.0, 1.04), ncol=3, frameon=False, handlelength=1.2, columnspacing=1.4)
    letter(fig, ax, "a", "Grass pixels per ring", x=0.035)
    # (b) campaign pollen years against the climatology, with the pollen record underneath
    panels = [("UFPR", "2017/18", "h18", (6, 12)), ("UFPR", "2018/19", "h18", (0, 6)), ("UFPR", "2023/24", "h24", (1, 12)), ("HC", "1981/82", "durham", None)]
    x0s = (0.085, 0.575); pw = 0.395; top = 1 - 80 / H; ph_e, ph_p, gap_row = 44 / H, 15 / H, 14 / H
    axes_e = []
    for n, (site, py, pol, keep) in enumerate(panels):
        col, row = n % 2, n // 2
        ye = top - ph_e - row * (ph_e + ph_p + 2 / H + gap_row); yp = ye - 2 / H - ph_p
        ax = fig.add_axes([x0s[col], ye, pw, ph_e]); axp = fig.add_axes([x0s[col], yp, pw, ph_p], sharex=ax); F.clean(ax); F.clean(axp)
        windows(ax); windows(axp); axes_e.append(ax)
        e = D["evi"][f"{site}|buf_10km"]; clim = e["clim"]; x = [q["pyd"] for q in clim]
        ax.fill_between(x, [q["q25"] for q in clim], [q["q75"] for q in clim], color="#e3e7e3", lw=0, zorder=1)
        ax.plot(x, [q["median"] for q in clim], color=C["grey"], lw=1.1, zorder=2)
        camp = [q for q in e["camp"] if q["py"] == py]
        if camp:
            ax.plot([q["pyd"] for q in camp], [q["evi"] for q in camp], color=C[py], lw=1.3, marker="o", ms=2.4, zorder=4)
            cyc = sorted([p for p in D["phenology"] if p["site"] == site and p["ring"] == "buf_10km" and p["py"] == py], key=lambda p: p["cycle_start_pyd"])
            for ci, p in enumerate(cyc):
                yy = 0.635 - 0.04 * ci
                if p.get("onset_75pct_Khwarahm_pyd") is not None: ax.plot(p["onset_75pct_Khwarahm_pyd"], yy, marker="|", ms=7, mew=1.3, color=C["green"], ls="none", zorder=5)
                if p.get("peak_pyd") is not None: ax.plot(p["peak_pyd"], yy, marker="o", ms=3.6, color=C["ink"], ls="none", zorder=5)
                if p.get("senescence_90_pyd") is not None: ax.plot(p["senescence_90_pyd"], yy, marker="|", ms=7, mew=1.3, color=C["warm"], ls="none", zorder=5)
        else:
            ax.text(0.5, 0.88, "no 250 m record before 2000", transform=ax.transAxes, ha="center", fontsize=7, color=C["mute"])
        ax.set_ylim(0.18, 0.66); ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6]); F.py_axis(ax, size=7); ax.tick_params(axis="x", labelbottom=False)
        if col == 0: ax.set_ylabel("EVI")
        subtitle(ax, f"{SITE[site]} · {py}", C[py])
        if pol == "durham":
            vals = D["pollen"]["durham_semi"]; xs, ys = [], []
            for i in list(range(12, 24)) + list(range(0, 12)):
                m = i // 2; pm = (m - 6) % 12; xs.append(PY_START[pm] + (7 if i % 2 == 0 else 22)); ys.append(vals[i])
            axp.bar(xs, ys, width=11, color=C["pollen_dark"], zorder=3); axp.set_ylim(0, 130); axp.set_yticks([0, 100]); axp.set_ylabel("grains\ncm$^{-2}$", labelpad=2)
        else:
            vals = D["pollen"][pol]; xs, ys = [], []
            for m in range(12):
                pm = (m - 6) % 12
                if keep[0] <= pm < keep[1]: xs.append(py_mid(pm)); ys.append(vals[m])
            axp.bar(xs, ys, width=22, color=C["pollen_dark"], zorder=3); axp.set_ylabel("grains\nm$^{-3}$", labelpad=2)
            ymax = 12 if py != "2023/24" else 9; axp.set_ylim(0, ymax); axp.set_yticks([0, 5, 10] if ymax == 12 else [0, 4, 8])
            for lo, hi in ((0, keep[0]), (keep[1], 12)):
                if hi > lo:
                    axp.add_patch(Rectangle((PY_START[lo], 0), PY_START[hi] - PY_START[lo], 1, transform=axp.get_xaxis_transform(), fc="#f1f2f0", ec="none", zorder=1))
                    if PY_START[hi] - PY_START[lo] >= 120: axp.text((PY_START[lo] + PY_START[hi]) / 2, 0.5, "not sampled", transform=axp.get_xaxis_transform(), ha="center", va="center", fontsize=7, color=C["mute"])
        F.py_axis(axp, size=7)
    letter(fig, axes_e[0], "b", "Greenness of the grass within 10 km in the campaign pollen years, with the pollen record", dy_mm=9.0, x=0.035)
    legend_blocks(fig, [
        ("EVI of the grass pixels", [Patch(fc="#e3e7e3", label="2001–2024 interquartile range"), Line2D([], [], color=C["grey"], lw=1.1, label="2001–2024 median"),
                                     Line2D([], [], color=C["ink"], lw=1.3, marker="o", ms=2.4, label="campaign pollen year")], 1),
        ("Dates of the campaign pollen year", [Line2D([], [], color=C["green"], marker="|", ms=7, mew=1.3, ls="none", label="75% of amplitude"),
                                               Line2D([], [], color=C["ink"], marker="o", ms=3.6, ls="none", label="peak"),
                                               Line2D([], [], color=C["warm"], marker="|", ms=7, mew=1.3, ls="none", label="senescence (last 90%)")], 1),
        ("Pollen", [Patch(fc=C["pollen_dark"], label="pollen record (bars)"), win_patch()], 1)],
        y=1 - 224 / H, x0s=(0.04, 0.37, 0.68))
    save(fig, "FigureS3_greenness_campaign_years")

# ================================================================== S3, drawing 2: every detected cycle and the MCD12Q2 cross-check
def fig_S3b():
    H = 232; fig = plt.figure(figsize=(W, H * MM))
    pys = sorted(set(p["py"] for p in D["phenology"] if p["ring"] == "buf_10km")); camp_py = {"2017/18", "2018/19", "2023/24"}
    for j, site in enumerate(("UFPR", "HC")):
        ax = fig.add_axes([0.10 + j * 0.45, 1 - 128 / H, 0.40, 112 / H]); F.clean(ax, grid=None); windows(ax)
        for i, py in enumerate(pys):
            cyc = sorted([p for p in D["phenology"] if p["site"] == site and p["ring"] == "buf_10km" and p["py"] == py], key=lambda p: p["cycle_start_pyd"])
            for ci, p in enumerate(cyc):
                ax.plot([p["greenup_15_pyd"], p["dormancy_15_pyd"]], [i, i], color=C[site], alpha=1.0 if ci == 0 else 0.4, lw=3.4 if ci == 0 else 2.6, solid_capstyle="butt", zorder=2)
                ax.plot(p["onset_75pct_Khwarahm_pyd"], i, marker="|", ms=6.5, color="white", mew=1.3, ls="none", zorder=4)
                ax.plot(p["peak_pyd"], i, marker="o", ms=3.0, color=C["ink"], ls="none", zorder=5)
                ax.plot(p["senescence_90_pyd"], i, marker="|", ms=6.5, color=C["ink"], mew=1.3, ls="none", zorder=4)
        ax.set_yticks(range(len(pys))); ax.set_yticklabels(pys if j == 0 else [""] * len(pys)); ax.invert_yaxis(); ax.set_ylim(len(pys) - 0.4, -0.6); ax.tick_params(axis="y", length=0)
        for lab in ax.get_yticklabels():
            if lab.get_text() in camp_py: lab.set_fontweight("bold"); lab.set_color(C["ink"])
        F.py_axis(ax, size=7); subtitle(ax, SITE[site], C[site])
        if j == 0: letter(fig, ax, "a", "Greenness cycles of the grass within 10 km, 2000/01–2023/24", dy_mm=8.5, x=0.035)
    fig.legend(handles=[Line2D([], [], color=C["grey"], lw=3.4, label="first cycle (green-up 15% to dormancy 15%)"), Line2D([], [], color=C["grey"], alpha=0.4, lw=2.6, label="later cycle (after a summer dip)"),
                        Line2D([], [], color=C["grey"], marker="|", ms=6.5, mew=1.3, ls="none", label="75% of amplitude (white tick)"), Line2D([], [], color=C["ink"], marker="o", ms=3.0, ls="none", label="peak"),
                        Line2D([], [], color=C["ink"], marker="|", ms=6.5, mew=1.3, ls="none", label="senescence (last 90%)"), win_patch()],
               loc="upper left", bbox_to_anchor=(0.03, 1 - 133 / H), ncol=3, frameon=False, handlelength=1.8, columnspacing=1.6)
    keys = [("Dormancy_1_doy", "dormancy", C["1981/82"]), ("Senescence_1_doy", "senescence", C["warm"]), ("Peak_1_doy", "peak", C["ink"]), ("MidGreenup_1_doy", "mid green-up", "#7cc17f"), ("Greenup_1_doy", "green-up", C["green"])]
    def doy_to_pyd(doy): return (doy - 182) % 365
    for j, site in enumerate(("UFPR", "HC")):
        ax = fig.add_axes([0.10 + j * 0.45, 1 - 220 / H, 0.34, 62 / H]); F.clean(ax)
        rows = [r for r in D["mcd12q2"] if r["site"] == site and r["ring"] == "buf_10km" and r["sufficient_pixels"]]
        for key, lab, col in keys:
            pts = [(r["year"], doy_to_pyd(r[key])) for r in rows if r.get(key) is not None]
            if key == "Dormancy_1_doy": pts = [(x, y + 365 if y <= 120 else y) for x, y in pts]   # dormancy in early July of the next year: drawn above June, not dropped
            ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", ms=2.4, lw=0 if key == "Dormancy_1_doy" else 1.0, color=col, zorder=3)
            ax.text(2025.0, np.median([p[1] for p in pts[-5:]]), lab, fontsize=7, color=col, va="center")
        for yr in (2018, 2024): F.band(ax, yr - 0.5, yr + 0.5)
        ax.set_ylim(31, 396); ax.set_yticks([py_mid(i) for i in range(1, 12)] + [365 + py_mid(0)]); ax.set_yticklabels(PY_MON[1:] + ["Jul"] if j == 0 else [""] * 12); ax.set_yticks(PY_START[1:] + [396], minor=True)
        ax.set_xlim(2000.3, 2024.7); ax.set_xticks([2001, 2006, 2011, 2016, 2021, 2024])
        subtitle(ax, f"{SITE[site]}, MCD12Q2 v061", C[site])
        if j == 0: letter(fig, ax, "b", "Cross-check: MCD12Q2 transition dates, grass within 10 km", dy_mm=8.5, x=0.035)
    save(fig, "FigureS4_cycles_MCD12Q2")

# ================================================================== S4: Sentinel-2 around the samplers in the Hirst pollen years
def fig_S4():
    H = 112; fig = plt.figure(figsize=(W, H * MM))
    specs = [("hirst_2018", 2017, "2017/18 · Level-1C"), ("hirst_2018", 2018, "2018/19 · Level-1C"), ("hirst_2023_24", 2023, "2023/24 · Level-2A")]
    axes = {}
    for i, site in enumerate(("UFPR", "HC")):
        for j, (camp, y0, lab) in enumerate(specs):
            ax = fig.add_axes([0.085 + j * 0.305, 1 - (14 + 40 + i * 47) / H, 0.275, 40 / H]); F.clean(ax); windows(ax); axes[(i, j)] = ax
            rows = [r for r in D["s2_monthly"] if r["campaign"] == camp and r["n_dates"] >= 2 and r["site"] == site]
            for mask, ls, mfc, lab2 in (("grass", "-", C[site], "grass within 5 km"), ("allland_1km", (0, (3, 2)), "white", "all land within 1 km")):
                xs, ys = [], []
                for pm in range(12):
                    ym = y0 * 12 + 6 + pm; d = f"{ym // 12:04d}-{ym % 12 + 1:02d}"
                    v = next((r["evi_median"] for r in rows if r["mask"] == mask and r["date"][:7] == d), None)
                    xs.append(py_mid(pm)); ys.append(np.nan if v is None else v)
                ax.plot(xs, ys, color=C[site], ls=ls, lw=1.1, marker="o", ms=3.0, mfc=mfc, mec=C[site], mew=0.9, zorder=3)
            py_axis_initials(ax); ax.set_ylim(0.05, 0.75); ax.set_yticks([0.1, 0.3, 0.5, 0.7])
            if j: ax.tick_params(labelleft=False)
            else: ax.set_ylabel(f"{SITE[site]}\nmonthly median EVI")
            if i == 0: subtitle(ax, lab)
            else: subtitle(ax, "")
    fig.legend(handles=[Line2D([], [], color=C["mute"], lw=1.1, marker="o", ms=3.0, label="grass-class pixels within 5 km"), Line2D([], [], color=C["mute"], lw=1.1, ls=(0, (3, 2)), marker="o", ms=3.0, mfc="white", label="all land within 1 km"), win_patch()],
               loc="lower left", bbox_to_anchor=(0.075, 0.0), ncol=3, frameon=False, handlelength=2.0, columnspacing=1.8)
    save(fig, "FigureS5_sentinel2_campaigns")

# ================================================================== S5: weather and climate of the campaign pollen years
def fig_S5():
    H = 238; fig = plt.figure(figsize=(W, H * MM)); PYS = ["1981/82", "2017/18", "2018/19", "2023/24"]
    def axmm(x, top_mm, w, h_mm): return fig.add_axes([x, 1 - (top_mm + h_mm) / H, w, h_mm / H])
    # (a) monthly anomalies: four rows, temperature left and rainfall right
    for i, py in enumerate(PYS):
        site = "HC" if py == "1981/82" else "UFPR"
        rows = sorted([r for r in D["era5_campaign_months"] if r["pollen_year"] == py and r["site"] == site], key=lambda r: r["date"])
        inm = {r["date"]: r for r in D["inmet_campaign_months"] if r["pollen_year"] == py}
        for c, (key, ikey, ylab, lim, pos, neg) in enumerate((("temperature_2m_anom", "t2m_anom", "°C", 3.2, C["warm"], C["cool"]), ("precip_mm_anom", "precip_mm_anom", "mm", 320, C["rain"], C["dry"]))):
            ax = axmm(0.09 + c * 0.48, 15 + i * 29, 0.40, 17); F.clean(ax); x = np.arange(12); v = np.array([r[key] for r in rows], dtype=float)
            ax.bar(x, v, color=[pos if val > 0 else neg for val in v], width=0.7, zorder=3)
            if c == 0: ax.plot(x, [r["temperature_2m_anom_1961_1990"] for r in rows], marker="_", ms=7, mew=1.2, ls="none", color=C["ink"], zorder=4)
            if inm:
                vi = [inm[r["date"]][ikey] if r["date"] in inm and inm[r["date"]][ikey] is not None else np.nan for r in rows]
                ax.plot(x, [min(val, lim * 0.95) if not np.isnan(val) else val for val in vi], marker="o", ms=2.8, ls="none", color=C["ink"], zorder=5)
            ax.axhline(0, color=C["grey"], lw=0.6); ax.set_ylim(-lim, lim); ax.set_yticks([-lim * 5 / 8, 0, lim * 5 / 8] if c else [-2, 0, 2])
            ax.set_xticks(x); ax.set_xticklabels(PY_MON); ax.set_ylabel(ylab, labelpad=1)
            subtitle(ax, f"{py} · {'temperature' if c == 0 else 'rainfall'}", C[py])
            if i == 0 and c == 0: letter(fig, ax, "a", "Monthly anomalies against 1991–2020 (ERA5-Land)", dy_mm=7.5, x=0.02)
    fig.legend(handles=[Patch(fc=C["warm"], label="warmer"), Patch(fc=C["cool"], label="cooler"), Patch(fc=C["rain"], label="wetter"), Patch(fc=C["dry"], label="drier"),
                        Line2D([], [], marker="_", ms=7, mew=1.2, ls="none", color=C["ink"], label="against 1961–1990"), Line2D([], [], marker="o", ms=2.8, ls="none", color=C["ink"], label="station A807, against 2003–2024")],
               loc="upper left", bbox_to_anchor=(0.02, 1 - 125 / H), ncol=6, frameon=False, handlelength=1.3, columnspacing=1.3)
    # (b) thermal time: three strips stacked in the left half
    for k, (key, lab) in enumerate((("gdd_to_09-01", "to 1 September"), ("gdd_to_10-01", "to 1 October"), ("gdd_to_11-01", "to 1 November"))):
        ax = axmm(0.09, 149 + k * 17, 0.36, 6); F.clean(ax, grid=None, spines=("bottom",))
        ref = [r for r in D["gdd"] if r["site"] == "UFPR" and 1991 <= r["year"] <= 2024]; vals = [r[key] for r in ref]
        ax.plot(vals, np.zeros(len(vals)), ls="none", marker="o", ms=3.2, color=C["grey"], alpha=0.5, zorder=2)
        for yr in (2017, 2018, 2023):
            r = next(r for r in ref if r["year"] == yr); ax.plot(r[key], 0, marker="o", ms=5, color=C[f"{yr}/{str(yr + 1)[2:]}"], mec="white", mew=0.5, zorder=4)
        r81 = next((r for r in D["gdd"] if r["site"] == "HC" and r["year"] == 1981), None)
        if r81: ax.plot(r81[key], 0, marker="o", ms=5, color="white", mec=C["1981/82"], mew=1.3, zorder=4)
        ax.set_yticks([]); ax.set_ylim(-1, 1); lo = min(vals + ([r81[key]] if r81 else [])); hi = max(vals); ax.set_xlim(lo - (hi - lo) * 0.06, hi + (hi - lo) * 0.06)
        subtitle(ax, lab)
        if k == 2: ax.set_xlabel("°C·day above 5 °C", labelpad=2)
        if k == 0: letter(fig, ax, "b", "Thermal time from 1 July, 1991–2024", dy_mm=8.0, x=0.02)
    # (c) seasonal rainfall ranks, right half
    ax = axmm(0.62, 149, 0.25, 44); F.clean(ax, grid=None, spines=())
    windows_r = [("JJA_preseason", "Jun–Aug"), ("SON_spring", "Sep–Nov"), ("DJF_summer", "Dec–Feb"), ("MAM_autumn", "Mar–May"), ("annual", "Jul–Jun")]
    rows = [dict(r) for r in D["chirps"] if r["site"] == "UFPR"]
    jja = {r["pollen_year"]: r["JJA_y0_mm"] for r in D["chirps_jja_y0"] if r["site"] == "UFPR"}  # June–August BEFORE the season
    rows = [{**r, "JJA_preseason": jja[r["pollen_year"]]} for r in rows if r["pollen_year"] in jja]
    for wi, (key, lab) in enumerate(windows_r):
        allv = sorted(r[key] for r in rows); lo, hi = allv[0], allv[-1]; y = len(windows_r) - 1 - wi
        ax.plot([0, 1], [y, y], color=C["grid"], lw=1.0, zorder=1)
        step = 100 if hi - lo < 700 else 250          # tick marks at round values: every 100 mm for a season, every 250 mm for the pollen year
        for tv in np.arange(np.ceil(lo / step) * step, hi + 1e-9, step):
            xt = (tv - lo) / (hi - lo)
            ax.plot([xt, xt], [y - 0.14, y + 0.14], color=C["mute"], lw=0.6, zorder=1.5)
            ax.text(xt, y - 0.21, f"{tv:.0f}", fontsize=5.6, color=C["mute"], ha="center", va="top")
        for r in rows: ax.plot((r[key] - lo) / (hi - lo), y, marker="o", ms=3.0, color=C["grey"], alpha=0.45, ls="none", zorder=2)
        for py in PYS:
            r = next(r for r in rows if r["pollen_year"] == py); ax.plot((r[key] - lo) / (hi - lo), y, marker="o", ms=5, color=C[py] if py != "1981/82" else "white", mec=C[py], mew=1.2, ls="none", zorder=4)
        ax.text(-0.05, y, lab, fontsize=7, color=C["ink"], ha="right", va="center"); ax.text(1.04, y, f"{lo:.0f}–{hi:.0f} mm", fontsize=7, color=C["mute"], ha="left", va="center")
    ax.text(0, -1.05, "driest", fontsize=7, color=C["mute"], ha="left"); ax.text(1, -1.05, "wettest", fontsize=7, color=C["mute"], ha="right")
    ax.text(0.5, -1.05, "ticks in mm", fontsize=6.3, color=C["mute"], ha="center")
    ax.set_xlim(-0.03, 1.03); ax.set_ylim(-1.3, len(windows_r) - 0.5); ax.set_xticks([]); ax.set_yticks([])
    letter(fig, ax, "c", "Rainfall of the 43 pollen years, 1981/82–2023/24 (CHIRPS)", dy_mm=8.0, x=0.50)
    fig.legend(handles=[Line2D([], [], marker="o", ms=5, ls="none", color="white", mec=C["1981/82"], mew=1.2, label="1981/82 (Hospital de Clínicas)")] +
                       [Line2D([], [], marker="o", ms=5, ls="none", color=C[p], label=p) for p in ("2017/18", "2018/19", "2023/24")] + [Line2D([], [], marker="o", ms=3.2, ls="none", color=C["grey"], alpha=0.5, label="other years")],
               loc="upper left", bbox_to_anchor=(0.02, 1 - 198 / H), ncol=5, frameon=False, handlelength=1.0, columnspacing=1.6,
               title="Pollen years (July–June) in panels b and c", alignment="left", title_fontsize=7).get_title().set_fontweight("bold")
    # (d) RONI
    ax = axmm(0.09, 217, 0.87, 13); F.clean(ax)
    oni = D["enso"]; t = np.array([r["year"] + (r["period"] - 0.5) / 12 for r in oni]); v = np.array([r["value"] for r in oni])
    ax.fill_between(t, -0.5, 0.5, color=C["light"], lw=0, zorder=0); ax.plot(t, v, color=C["ink"], lw=0.8, zorder=3)
    ax.fill_between(t, 0.5, np.maximum(v, 0.5), color=C["warm"], alpha=0.4, lw=0, zorder=2); ax.fill_between(t, -0.5, np.minimum(v, -0.5), color=C["cool"], alpha=0.4, lw=0, zorder=2)
    for py, (a, b) in (("1981/82", (1981.5, 1982.5)), ("2017/18", (2017.5, 2018.5)), ("2018/19", (2018.5, 2019.5)), ("2023/24", (2023.5, 2024.5))): F.band(ax, a, b, zorder=1)
    ax.set_xlim(1980, 2026); ax.set_ylim(-2.5, 2.8); ax.set_yticks([-2, 0, 2]); ax.set_ylabel(ENSO_LABEL, labelpad=1)
    letter(fig, ax, "d", ENSO_TITLE, dy_mm=3.0, x=0.02)
    save(fig, S6_NAME)

# ================================================================== S6 (drawn as Figure S7): ERA5-Land against the stations; days above 30 °C
def fig_S6():
    """Figure S7. Rows 1-2: ERA5-Land minus station by calendar month, every year of the record (grey), the
    mean of the record (black) and each sampled period (colour). Row 3: the same differences as calendar-year means over the whole
    record. Row 4: days above 30 °C per pollen year at both stations. Data: s7_bias and hot_days of patch_fig_data_r25.py."""
    B = D["s7_bias"]; HD = D["hot_days"]
    H = 232; fig = plt.figure(figsize=(W, H * MM))
    def axmm(x, top_mm, w, h_mm): return fig.add_axes([x, 1 - (top_mm + h_mm) / H, w, h_mm / H])
    VAR = (("tmin", "minimum"), ("tmean", "mean"), ("tmax", "maximum"))
    YL = {"tmin": (-1.6, 2.6, [-1, 0, 1, 2]), "tmean": (-2.2, 0.8, [-2, -1, 0]), "tmax": (-4.1, -0.2, [-4, -3, -2, -1])}
    PER = {"durham_1981_82": (C["1981/82"], "Durham, Aug 1981–Jul 1982", (1981 + 7 / 12, 1982 + 7 / 12)),
           "hirst_2018": (C["2017/18"], "Hirst, Jan–Dec 2018", (2018.0, 2019.0)),
           "hirst_2023_24": (C["2023/24"], "Hirst, Aug 2023–Jul 2024", (2023 + 7 / 12, 2024 + 7 / 12))}
    STN = {"A807": "A807, Centro Politécnico cell, 2003–2024", "83842": "83842, Hospital de Clínicas cell, 1980–2021"}
    x0s = (0.085, 0.395, 0.705); pw = 0.265; xs = np.arange(1, 13); ltr = iter("abcdefghij")
    def nan(v): return np.nan if v is None else v
    # rows 1-2: by calendar month
    for row, (st, top) in enumerate((("A807", 22), ("83842", 79))):
        rec = B[st]; mon = {q["date"]: q for q in rec["monthly"]}; yrs = sorted({int(k[:4]) for k in mon})
        for j, (v, vlab) in enumerate(VAR):
            ax = axmm(x0s[j], top, pw, 40); F.clean(ax)
            for y in yrs:
                ax.plot(xs, [nan(mon.get(f"{y}-{m:02d}", {}).get(v)) for m in range(1, 13)], color=C["grey"], lw=0.4, alpha=0.6, zorder=1)
            ax.axhline(0, color=C["mute"], lw=0.6, zorder=2)
            ax.plot(xs, [nan(a) for a in rec["clim"][v]["mean"]], color=C["ink"], lw=1.5, zorder=3)
            for p, q in rec["periods"].items():
                ax.plot(xs, [nan(a) for a in q[v]["by_calendar_month"]], color=PER[p][0], lw=1.1, marker="o", ms=2.6, zorder=4)
            lo, hi, tk = YL[v]; ax.set_ylim(lo, hi); ax.set_yticks(tk); ax.set_xlim(0.5, 12.5); ax.set_xticks(xs); ax.set_xticklabels([m[0] for m in MON])
            if j == 0: ax.set_ylabel(f"ERA5-Land minus {st} (°C)")
            letter(fig, ax, next(ltr), f"{st} · daily {vlab}", dy_mm=2.6)
    # row 3: calendar-year means over the whole record
    dec = {(b["period"], b["variable"]): b["bias_all"] for b in D["era5_vs_83842"] if b["era_cell"] == "HC"}
    for j, (v, vlab) in enumerate(VAR):
        ax = axmm(x0s[j], 137, pw, 34); F.clean(ax)
        for p, (col, lab, (a, b)) in PER.items(): F.band(ax, a, b, zorder=0)
        for st, mk in (("83842", "o"), ("A807", "s")):
            ann = {q["year"]: q["mean"] for q in B[st]["annual"][v]}; y0, y1 = B[st]["years"]; yy = np.arange(y0, y1 + 1)
            vals = [nan(ann.get(int(y))) for y in yy]
            if st == "83842":
                ax.plot(yy + 0.5, vals, color=C["ink"], lw=0.9, marker=mk, ms=2.4, zorder=3)
            else:
                ax.plot(yy + 0.5, vals, color=C["ink"], lw=0, marker=mk, ms=3.4, mfc="white", mew=0.8, zorder=4)
        for per, (a, b) in (("1980–1990", (1980, 1991)), ("2003–2020", (2003, 2021))):
            ax.plot([a, b], [dec[(per, v)]] * 2, color=C["ink"], lw=1.0, ls=(0, (2.5, 1.5)), zorder=2)
        ax.axhline(0, color=C["mute"], lw=0.6, zorder=1)
        lo, hi, tk = {"tmin": (-0.8, 1.3, [-0.5, 0, 0.5, 1]), "tmean": (-1.2, 0.3, [-1, -0.5, 0]), "tmax": (-3.0, -1.0, [-3, -2.5, -2, -1.5, -1])}[v]
        ax.set_ylim(lo, hi); ax.set_yticks(tk); ax.set_xlim(1979.5, 2025); ax.set_xticks([1980, 1990, 2000, 2010, 2020])
        if j == 0: ax.set_ylabel("ERA5-Land minus station,\ncalendar-year mean (°C)")
        letter(fig, ax, next(ltr), f"Daily {vlab}, calendar-year means", dy_mm=2.6)
    # one legend for rows 1-3
    fig.legend(handles=[Line2D([], [], color=C["grey"], lw=0.6, label="each year of the record (rows 1–2)"),
                        Line2D([], [], color=C["ink"], lw=1.5, label="mean of the record (rows 1–2)"),
                        *[Line2D([], [], color=PER[p][0], lw=1.1, marker="o", ms=2.6, label=PER[p][1]) for p in PER],
                        Line2D([], [], color=C["ink"], lw=0.9, marker="o", ms=2.4, label="83842, years with 12 valid months"),
                        Line2D([], [], color=C["ink"], lw=0, marker="s", ms=3.4, mfc="white", mew=0.8, label="A807, years with 12 valid months"),
                        Line2D([], [], color=C["ink"], lw=1.0, ls=(0, (2.5, 1.5)), label="83842, means of 1980–1990 and 2003–2020"),
                        Patch(fc=C["band"], label="sampled periods (row 3)")],
               loc="upper left", bbox_to_anchor=(0.075, 1 - 1.5 / H), ncol=3, frameon=False, handlelength=2.0, columnspacing=1.6)
    # row 4: days above 30 °C per pollen year, both stations
    ax = axmm(0.085, 189, 0.885, 34); F.clean(ax)
    CAMP = {1981: C["1981/82"], 2017: C["2017/18"], 2018: C["2018/19"], 2023: C["2023/24"]}
    # value labels of the sampled pollen years, placed by hand so that no label touches a line, a marker or another label
    LBL = {("83842", 1981): (0, -3.0, "center", "top"), ("83842", 2017): (-0.3, -2.5, "right", "top"), ("A807", 2017): (0.3, -2.5, "left", "top"),
           ("83842", 2018): (-0.3, 2.0, "right", "bottom"), ("A807", 2018): (0, 2.6, "center", "bottom"), ("A807", 2023): (0, 2.6, "center", "bottom")}
    for st, mk, ls, rng, dx in (("83842", "o", "-", (1980, 2020), -0.2), ("A807", "s", (0, (2.5, 1.5)), (2003, 2023), 0.2)):
        rr = [r for r in HD[st] if rng[0] <= r["py"] <= rng[1]]
        px = np.array([r["py"] for r in rr]) + dx; py_ = [nan(r["days_gt_30C"]) for r in rr]
        ax.plot(px, py_, color=C["ink"] if st == "83842" else C["mute"], lw=0.8, ls=ls, zorder=2)
        for r, x in zip(rr, px):
            if r["days_gt_30C"] is None: continue
            col = CAMP.get(r["py"], C["ink"] if st == "83842" else C["mute"]); big = r["py"] in CAMP
            ax.plot(x, r["days_gt_30C"], marker=mk, ms=4.6 if big else 2.8, color=col, mfc=col if r["complete"] else "white", mew=0.9, ls="none", zorder=4 if big else 3)
            if (st, r["py"]) in LBL:
                ox, oy, ha, va = LBL[(st, r["py"])]; ax.text(x + ox, r["days_gt_30C"] + oy, f"{r['days_gt_30C']}", ha=ha, va=va, fontsize=7, color=col)
    ax.set_xlim(1979.3, 2024.0); ax.set_ylim(-6, 80); ax.set_yticks([0, 20, 40, 60, 80])
    tks = list(range(1980, 2024, 5)); ax.set_xticks(tks); ax.set_xticklabels([f"{y}/{str(y + 1)[-2:]}" for y in tks])
    ax.set_ylabel("days above 30 °C")
    ax.legend(handles=[Line2D([], [], color=C["ink"], lw=0.8, marker="o", ms=2.8, label="83842 (1980/81–2020/21)"),
                       Line2D([], [], color=C["mute"], lw=0.8, ls=(0, (2.5, 1.5)), marker="s", ms=2.8, label="A807 (2003/04–2023/24)"),
                       Line2D([], [], color=C["ink"], lw=0, marker="o", ms=2.8, mfc="white", mew=0.9, label="a month with fewer than 25 valid days")],
              loc="upper left", frameon=False, ncol=1, handlelength=2.0)
    letter(fig, ax, next(ltr), "Days above 30 °C per pollen year (July–June), stations 83842 and A807", dy_mm=2.6)
    save(fig, "FigureS7_era5land_vs_stations")

# ================================================================== S7: GIMMS 1981/82
def fig_S7():
    H = 108; fig = plt.figure(figsize=(W, H * MM))
    def axmm(x, top_mm, w, h_mm): return fig.add_axes([x, 1 - (top_mm + h_mm) / H, w, h_mm / H])
    ax = axmm(0.10, 12, 0.87, 44); axp = axmm(0.10, 62, 0.87, 18, ); F.clean(ax); F.clean(axp); windows(ax); windows(axp)
    clim = sorted(D["gimms"]["clim"], key=lambda q: q["pyd"]); seg = sorted(D["gimms"]["seg"], key=lambda q: q["pyd"]); x = [q["pyd"] for q in clim]
    ax.fill_between(x, [q["q25"] for q in clim], [q["q75"] for q in clim], color="#e3e7e3", lw=0, zorder=1); ax.plot(x, [q["median"] for q in clim], color=C["grey"], lw=1.1, zorder=2)
    ax.plot([q["pyd"] for q in seg], [q["ndvi"] for q in seg], color=C["1981/82"], lw=1.4, marker="o", ms=2.8, zorder=4)
    for q in seg:
        if q["ndvi"] > q["q75"]: ax.plot(q["pyd"], q["ndvi"] + 0.014, marker="v", ms=4, color=C["1981/82"], ls="none", zorder=5)
        if q["ndvi"] < q["q25"]: ax.plot(q["pyd"], q["ndvi"] - 0.014, marker="^", ms=4, color=C["1981/82"], ls="none", zorder=5)
    F.py_axis(ax, size=7); ax.tick_params(axis="x", labelbottom=False); ax.set_ylim(0.4, 0.75); ax.set_ylabel("NDVI")
    vals = D["pollen"]["durham_semi"]; xs, ys = [], []
    for i in list(range(12, 24)) + list(range(0, 12)):
        m = i // 2; pm = (m - 6) % 12; xs.append(PY_START[pm] + (7 if i % 2 == 0 else 22)); ys.append(vals[i])
    axp.bar(xs, ys, width=11, color=C["pollen_dark"], zorder=3); axp.set_ylim(0, 130); axp.set_yticks([0, 50, 100]); axp.set_ylabel("grains\ncm$^{-2}$", labelpad=2); F.py_axis(axp, size=7)
    letter(fig, ax, "", "GIMMS NDVI3g within 10 km of the Hospital de Clínicas, 1981/82 against 1982–2013", dy_mm=4.0, x=0.02)
    legend_blocks(fig, [
        ("NDVI climatology", [Patch(fc="#e3e7e3", label="1982–2013 interquartile range"), Line2D([], [], color=C["grey"], lw=1.1, label="1982–2013 median")], 1),
        ("Pollen year 1981/82", [Line2D([], [], color=C["1981/82"], lw=1.4, marker="o", ms=2.8, label="NDVI of 1981/82"),
                                 Line2D([], [], color=C["1981/82"], marker="v", ms=4, ls="none", label="outside the interquartile range")], 1),
        ("Pollen", [Patch(fc=C["pollen_dark"], label="Durham deposition"), win_patch()], 1)],
        y=1 - 89 / H, x0s=(0.10, 0.40, 0.68), handlelength=1.3)
    save(fig, "FigureS8_gimms_1981_82")

# ================================================================== S8: air-quality context
def fig_S8():
    H = 190; fig = plt.figure(figsize=(W, H * MM))
    def axmm(x, top_mm, w, h_mm): return fig.add_axes([x, 1 - (top_mm + h_mm) / H, w, h_mm / H])
    rean = [r for r in D["sisam_monthly"] if r["product"] == "reanalise_daily"]; bulk = [r for r in D["sisam_monthly"] if r["product"] == "bulk_6h"]
    def tnum(d): return int(d[:4]) + (int(d[5:7]) - 0.5) / 12
    def gapped(rr):
        xs, ys = [], []; prev = None
        for r in rr:
            m = int(r["date"][:4]) * 12 + int(r["date"][5:7])
            if prev is not None and m - prev > 1: xs.append(np.nan); ys.append(np.nan)
            xs.append(tnum(r["date"])); ys.append(r["mean"] if r["mean"] is not None else np.nan); prev = m
        return xs, ys
    wins = ((2017.5, 2018.5), (2018.5, 2019.5), (2023.5, 2024.5))
    # units: the municipal export gives PM2.5, O3 and NO2 in µg m-3 (CO in ppm); the bulk files give the gases in ppb,
    # converted here at 25 °C and 1013.25 hPa (molar volume 24.45 L): O3 48.00/24.45 = 1.963, NO2 46.01/24.45 = 1.882 µg m-3 per ppb
    FACT = {"pm25_ugm3": 1.0, "o3_ppb": 48.00 / 24.45, "no2_ppb": 46.01 / 24.45}
    for i, (var, bvar, lab) in enumerate((("pm2_5_reanalise", "pm25_ugm3", "PM$_{2.5}$ (µg m$^{-3}$)"), ("o3_reanalise", "o3_ppb", "O$_3$ (µg m$^{-3}$)"), ("no2_reanalise", "no2_ppb", "NO$_2$ (µg m$^{-3}$)"))):
        ax = axmm(0.10, 20 + i * 31, 0.87, 26); F.clean(ax)
        rr = sorted([r for r in rean if r["variable"] == var], key=lambda r: r["date"]); ax.plot(*gapped(rr), color=C["ink"], lw=0.8, zorder=3)
        ax.plot([tnum(r["date"]) for r in rr], [r["clim_mean"] for r in rr], color=C["grey"], lw=0.8, zorder=2)
        bb = sorted([r for r in bulk if r["variable"] == bvar], key=lambda r: r["date"]); xb, yb = gapped(bb)
        ax.plot(xb, [y * FACT[bvar] for y in yb], color=C["cool"], lw=0.7, ls=(0, (2, 1.5)), zorder=2)
        for a, b in wins: F.band(ax, a, b)
        ax.set_xlim(2003, 2026); ax.set_ylabel(lab)
        if i < 2: ax.tick_params(labelbottom=False)
        if i == 0: letter(fig, ax, "a", "SISAM reanalysis for Curitiba, monthly means", dy_mm=11.0, x=0.02)
    fig.legend(handles=[Line2D([], [], color=C["ink"], lw=0.8, label="municipal daily export, 2010–2025"), Line2D([], [], color=C["grey"], lw=0.8, label="its month-by-month mean"),
                        Line2D([], [], color=C["cool"], lw=0.7, ls=(0, (2, 1.5)), label="six-hourly files, 2000–2019"), Patch(fc=C["band"], label="Hirst pollen years")],
               loc="upper left", bbox_to_anchor=(0.08, 1 - 10 / H), ncol=4, frameon=False, handlelength=1.8, columnspacing=1.4)
    ax = axmm(0.10, 140, 0.87, 38); F.clean(ax)
    for site in ("UFPR", "HC"):
        for ring, ls, lab2 in (("buf_1km", "-", "1 km"), ("buf_5km", (0, (3, 2)), "5 km")):
            rr = D["s5p"][f"{site}|{ring}"]; ax.plot([tnum(r["date"]) for r in rr], [r["no2"] * 1e6 for r in rr], color=C[site], ls=ls, lw=1.0, label=f"{SITE[site]}, {lab2}")
    for a, b in wins[1:]: F.band(ax, a, b)
    ax.set_xlim(2018.4, 2025); ax.set_ylabel("NO$_2$ column\n(µmol m$^{-2}$)")
    # support of each monthly mean: ticks above the time axis mark the months in which the 1 km buffer of a site held fewer than
    # 10 valid Level-3 images per grid cell (upper row Centro Politécnico, lower row Hospital de Clínicas)
    lo, hi = ax.get_ylim(); ax.set_ylim(lo - 0.16 * (hi - lo), hi)
    tr = mtransforms.blended_transform_factory(ax.transData, ax.transAxes)
    for j, site in enumerate(("HC", "UFPR")):
        low = [tnum(r["date"]) for r in D["s5p"][f"{site}|buf_1km"] if r.get("valid_images_per_cell") is not None and r["valid_images_per_cell"] < 10]
        ax.vlines(low, 0.012 + j * 0.05, 0.05 + j * 0.05, transform=tr, color=C[site], lw=1.0, zorder=4)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.01), fontsize=7, ncol=4, frameon=False, handlelength=1.8, columnspacing=1.4)
    letter(fig, ax, "b", "TROPOMI tropospheric NO$_2$ column, monthly means, 2018–2024", dy_mm=8.5, x=0.02)
    save(fig, "FigureS9_air_quality")

# ================================================================== S9: near field against the 5–10 km grass (Sentinel-2, 10 m)
def fig_S9():
    import pandas as pd
    DER = pathlib.Path(os.environ.get("NEARFIELD_DIR", HERE.parent / "data" / "earth_engine_outputs" / "near_field"))
    mon = pd.read_csv(DER / "s2_nearfield_monthly.csv"); ph = pd.read_csv(DER / "s2_nearfield_phase.csv"); cnt = pd.read_csv(DER / "s2_nearfield_pixel_counts.csv").set_index("pollen_year")
    PYS = ["2017/18", "2018/19", "2023/24"]; SRC = dict(zip(cnt.index, cnt["source"])); LEVEL = {"L1C": "Level-1C", "L2A": "Level-2A"}
    CL = ["far_5_10km_grass", "near_1km_lowveg", "near_2km_lowveg", "near_2km_turflike", "near_2km_seasonal"]
    COL = {"far_5_10km_grass": C["mute"], "near_1km_lowveg": C["UFPR"], "near_2km_lowveg": C["2018/19"], "near_2km_turflike": C["green"], "near_2km_seasonal": C["HC"]}
    LS = {"far_5_10km_grass": "-", "near_1km_lowveg": "-", "near_2km_lowveg": "-", "near_2km_turflike": "--", "near_2km_seasonal": ":"}
    LAB = {"far_5_10km_grass": "grass-dominated land, 5–10 km", "near_1km_lowveg": "low vegetation, 1 km", "near_2km_lowveg": "low vegetation, 2 km",
           "near_2km_turflike": "2 km, low amplitude", "near_2km_seasonal": "2 km, seasonal"}
    SHORT = {"far_5_10km_grass": "grass 5–10 km", "near_1km_lowveg": "low veg. 1 km", "near_2km_lowveg": "low veg. 2 km", "near_2km_turflike": "2 km low amplitude", "near_2km_seasonal": "2 km seasonal"}
    def months_of(py): y0 = int(py[:4]); return [f"{(y0 * 12 + 6 + k) // 12:04d}-{(y0 * 12 + 6 + k) % 12 + 1:02d}" for k in range(12)]
    H = 180; fig = plt.figure(figsize=(W, H * MM))
    def axmm(x, top_mm, w, h_mm): return fig.add_axes([x, 1 - (top_mm + h_mm) / H, w, h_mm / H])
    for j, py in enumerate(PYS):
        ax = axmm(0.085 + j * 0.31, 11, 0.27, 50); F.clean(ax); windows(ax); mths = months_of(py); sub = mon[mon.pollen_year == py]
        for k in CL:
            ss = sub[sub["class"] == k].set_index("month"); xs = np.array([py_mid(i) for i in range(12)])
            ys = np.array([ss["evi_median"].get(m, np.nan) for m in mths]); nd = np.array([ss["n_dates"].get(m, 0) for m in mths])
            ax.plot(xs, np.where(nd >= 2, ys, np.nan), color=COL[k], ls=LS[k], lw=1.1, marker="o", ms=2.8, zorder=3)
            one = nd == 1
            if one.any(): ax.plot(xs[one], ys[one], marker="o", ms=2.8, mfc="white", mec=COL[k], mew=0.8, ls="none", zorder=3)
            r = ph[(ph.pollen_year == py) & (ph["class"] == k)]
            if len(r) and isinstance(r.iloc[0]["greenup_month_midpoint"], str) and r.iloc[0]["greenup_month_midpoint"] in mths:
                i = mths.index(r.iloc[0]["greenup_month_midpoint"]); ax.plot(xs[i], ys[i], marker="^", ms=6, color=COL[k], mec=C["ink"], mew=0.4, ls="none", zorder=5)
        py_axis_initials(ax); ax.set_ylim(0.2, 0.62); ax.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
        if j: ax.tick_params(labelleft=False)
        else: ax.set_ylabel("monthly median EVI")
        letter(fig, ax, "abc"[j], f"{py} · {LEVEL[SRC[py]]}", dy_mm=3.0)
    handles = [Line2D([], [], color=COL[k], ls=LS[k], lw=1.1, marker="o", ms=2.8, label=LAB[k]) for k in CL]
    handles += [Line2D([], [], marker="o", ms=2.8, mfc="white", mec=C["ink"], mew=0.8, ls="none", label="single usable date (not used)"),
                Line2D([], [], marker="^", ms=6, color="white", mec=C["ink"], mew=0.5, ls="none", label="green-up month"), win_patch()]
    legend_blocks(fig, [("Regional reference", handles[:1], 1), ("Near field of the Hirst sampler", handles[1:5], 2),
                        ("Symbols and shading", [handles[6], handles[5], handles[7]], 1)],
                  y=1 - 68 / H, x0s=(0.075, 0.335, 0.70), handlelength=2.0, columnspacing=1.8)
    # (d) phase of each series
    def crossing_gap(py, k):
        """True when a month inside the crossing interval (last usable month below the midpoint, first usable month above) is missing"""
        mths = months_of(py); r = ph[(ph.pollen_year == py) & (ph["class"] == k)]
        if not len(r) or not isinstance(r.iloc[0]["greenup_month_midpoint"], str): return False
        r = r.iloc[0]; ok = set(mon[(mon.pollen_year == py) & (mon["class"] == k) & (mon.usable)].month)
        i = mths.index(r["greenup_month_midpoint"]); prev = [m for m in mths[:i] if m in ok and m >= r["month_min"]]
        return bool(prev) and i - mths.index(prev[-1]) > 1
    ax = axmm(0.205, 98, 0.55, 74); F.clean(ax, grid=None); windows(ax)
    rows = []
    for py in PYS:
        rows.append(("group", py)); rows += [(py, k) for k in CL]
    ny = len(rows); ax.set_ylim(-0.6, ny - 0.4); ax.invert_yaxis(); labels = []
    for yi, (py, k) in enumerate(rows):
        if py == "group":
            labels.append(""); ax.text(-0.27, yi, f"{k} · {LEVEL[SRC[k]]}", fontsize=7, color=C["ink"], va="center", ha="left", fontweight="bold", clip_on=False, transform=ax.get_yaxis_transform())
            if yi: ax.axhline(yi - 0.5, color=C["grid"], lw=0.6, zorder=1)
            continue
        mths = months_of(py); r = ph[(ph.pollen_year == py) & (ph["class"] == k)]; labels.append(f"{SHORT[k]} ({int(cnt.loc[py, k]):,} px)")
        if not len(r): continue
        r = r.iloc[0]; col = COL[k]; x0 = py_mid(mths.index(r["month_min"])); x1 = py_mid(mths.index(r["month_max"]))
        ax.plot([x0, x1], [yi, yi], color=col, lw=1.0, zorder=2, ls=LS[k]); ax.plot(x0, yi, marker="|", ms=7, mew=1.2, color=col, ls="none", zorder=4)
        ax.plot(x1, yi, marker="o", ms=3.4, color=col, ls="none", zorder=4)
        if isinstance(r["greenup_month_midpoint"], str): ax.plot(py_mid(mths.index(r["greenup_month_midpoint"])), yi, marker="^", ms=5.6, color=col, mec=C["ink"], mew=0.4, ls="none", zorder=5)
        sh = r["greenup_shift_months_vs_far"]
        ax.text(372, yi, f"{r['amplitude']:.2f}", fontsize=7, color=C["mute"], va="center", ha="left", clip_on=False)
        star = "*" if crossing_gap(py, k) else ""
        ax.text(426, yi, ("reference" + star) if k.startswith("far") else ("" if pd.isna(sh) else ((f"{int(sh):+d} month" if int(sh) else "same month") + star)), fontsize=7, color=C["mute"], va="center", ha="left", clip_on=False)
    ax.text(372, -0.9, "amplitude", fontsize=7, color=C["ink"], va="bottom", ha="left", clip_on=False); ax.text(426, -0.9, "green-up vs\n5–10 km", fontsize=7, color=C["ink"], va="bottom", ha="left", clip_on=False, linespacing=1.2)
    ax.set_yticks(range(ny)); ax.set_yticklabels(labels, fontsize=7)
    for t, (py, k) in zip(ax.get_yticklabels(), rows):
        if py != "group": t.set_color(COL[k])
    py_axis_initials(ax); ax.set_xticklabels(PY_MON); ax.set_xlim(0, 365); ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    letter(fig, ax, "d", "Phase of each series: minimum (bar), green-up month (triangle), maximum (dot)", dy_mm=8.0, x=0.02)
    fig.text(0.205, 1 - 176.5 / H, "* a month inside the crossing interval had fewer than two usable dates, so the green-up month may be one month earlier",
             fontsize=6.5, color=C["mute"], ha="left", va="top")
    save(fig, "FigureS10_sentinel2_nearfield")

# ================================================================== S2: Spearman coefficients of the 2018 campaign (redrawn)
def fig_S2():
    """Coefficients as printed in the cells of the original panel (two decimals); the original colour bar ran from -0.446 to 0.376."""
    VARS = ["Maximum temperature", "Mean temperature", "Minimum temperature", "Precipitation", "Solar radiation", "Relative humidity", "Wind speed", "Wind direction"]
    TOT = [0.19, 0.11, -0.04, -0.27, 0.37, -0.44, 0.16, 0.00]; POA = [0.31, 0.35, 0.35, 0.08, 0.22, -0.11, 0.05, 0.07]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [C["cool"], "#f4f4f2", C["warm"]])
    H = 84; Wf = 100 * MM; fig = plt.figure(figsize=(Wf, H * MM))
    ax = fig.add_axes([0.36, 0.10, 0.34, 0.80]); M = np.array([TOT, POA]).T
    im = ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=0.5, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(2):
            v = M[i, j]; ax.text(j, i, f"{v:+.2f}".replace("+0.00", "0.00").replace("-", "−"), ha="center", va="center", fontsize=7, color="white" if abs(v) > 0.33 else C["ink"])
    ax.set_xticks([0, 1]); ax.set_xticklabels(["total pollen", "Poaceae"]); ax.xaxis.tick_top(); ax.set_yticks(range(len(VARS))); ax.set_yticklabels(VARS)
    ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]
    ax.set_xticks(np.arange(-0.5, 2, 1), minor=True); ax.set_yticks(np.arange(-0.5, len(VARS), 1), minor=True); ax.grid(which="minor", color="white", lw=1.5); ax.tick_params(which="minor", length=0)
    cax = fig.add_axes([0.76, 0.25, 0.03, 0.50]); cb = fig.colorbar(im, cax=cax, ticks=[-0.5, -0.25, 0, 0.25, 0.5]); cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["−0.50", "−0.25", "0", "0.25", "0.50"]); cb.ax.tick_params(length=2); cb.set_label("Spearman ρ", fontsize=7)
    plt.rcParams["figure.figsize"]; F.save(fig, OUT, "FigureS2_spearman_2018")

if __name__ == "__main__":
    which = sys.argv[3] if len(sys.argv) > 3 else "all"
    for name, fn in (("S2", fig_S2), ("S3", fig_S3a), ("S4", fig_S3b), ("S5", fig_S4), ("S6", fig_S5), ("S7", fig_S6), ("S8", fig_S7), ("S9", fig_S8), ("S10", fig_S9)):
        if which in ("all", name): fn(); print("saved", name)
