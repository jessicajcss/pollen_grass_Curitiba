# -*- coding: utf-8 -*-
"""Figure 4 · Land-cover change around the samplers and in the municipality, MapBiomas Collection 11, 1985-2024.
(a) yearly share of grass-dominated classes and of urban area in every ring around each sampler; (b) the eight largest class transitions
within 5 km between 1985 and 2024; (c) municipal land cover in 1985, 1995, 2005, 2015 and 2024.
Usage: python make_figure4_landscape_change.py <figure_data.json> <raster_dir> <table_s1_groups_all_years.csv> <out_dir>
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import sys, json, pathlib, math
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle as F
import maplib as M
from raster_io import read_tif

figdata, raster_dir, groups_csv, out = [pathlib.Path(a) for a in sys.argv[1:5]]
D = json.load(open(figdata, encoding="utf-8")); g = pd.read_csv(groups_csv).set_index("year"); C = F.C
boundary = M.read_geojson(raster_dir / "curitiba_boundary_ibge.geojson")
F.setup()
W_MM, H_MM = 190, 196
fig = plt.figure(figsize=(W_MM * F.MM, H_MM * F.MM))
def axmm(x, y, w, h): return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
def title(ax, letter, text, dy_mm=1.6, size=7.8):
    b = ax.get_position(); fig.text(b.x0, b.y1 + dy_mm / H_MM, f"({letter}) {text}", fontsize=size, fontweight="bold", color=M.INK, va="bottom")

# (a) six rings -----------------------------------------------------------------------------------------------------------
rings = [("buf_1km", "1 km"), ("buf_2km", "2 km"), ("buf_5km", "5 km"), ("buf_10km", "10 km"), ("buf_25km", "25 km"), ("ann_10_25km", "10–25 km annulus")]
x0, wp, gap = 12, 26.5, 3.0
for j, (ring, lab) in enumerate(rings):
    ax = axmm(x0 + j * (wp + gap), 8, wp, 36); F.clean(ax); ends = []
    for site in ("UFPR", "HC"):
        s_ = D["lc"][f"{site}|{ring}"]; x = np.array(s_["year"]); yg = np.array(s_["herb"]) * 100; yu = np.array(s_["urban"]) * 100
        ax.plot(x, yg, color=C[site], lw=1.3, zorder=3); ax.plot(x, yu, color=C[site], lw=1.0, ls=(0, (3, 1.6)), zorder=3)
        ends.append((x[-1], yg[-1], C[site]))
    F.band(ax, 2017.5, 2018.5); F.band(ax, 2023.5, 2024.5)
    ax.set_xlim(1985, 2034); ax.set_xticks([1990, 2010]); ax.set_xticklabels(["1990", "2010"], fontsize=5.8); ax.set_ylim(0, 102); ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_yticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"] if j == 0 else ["", "", "", "", ""], fontsize=5.8)
    F.end_labels(ax, ends, lambda v: f"{v:.1f}", dx=0.8, gap_frac=0.08, size=5.6)
    ax.set_title(lab, fontsize=6.8, loc="left", pad=2.5, color=M.INK)
title(fig.axes[0], "a", "Grass-dominated classes (solid) and urban area (dashed) in the analysis rings, 1985–2024", dy_mm=5)

# (b) transitions ---------------------------------------------------------------------------------------------------------
for j, site in enumerate(("UFPR", "HC")):
    ax = axmm(38 + j * 95, 60, 54, 36); F.clean(ax, grid="x", spines=("bottom",))
    top = D["transitions"][site]["top"][:8]; labels = [f"{t['from']} → {t['to']}" for t in top][::-1]; vals = [t["area_ha"] for t in top][::-1]
    y = np.arange(len(vals)); ax.barh(y, vals, color=C[site], height=0.72, zorder=3)
    for yy, v in zip(y, vals): ax.text(v + 3, yy, f"{v:.0f} ha", va="center", fontsize=5.8, color=M.INK)
    ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=5.8, color=M.MUTE); ax.set_xlim(0, 330); ax.set_xticks([0, 100, 200, 300]); ax.tick_params(axis="y", length=0, labelsize=5.8); ax.tick_params(axis="x", labelsize=5.8)
    ax.set_title(f"{F.SITE_NAME[site]}: {D['transitions'][site]['changed_ha']:.0f} of {D['transitions'][site]['total_ha']:,.0f} ha changed", fontsize=6.4, loc="left", pad=2.5, color=C[site])
    ax.set_xlabel("hectares, 1985 → 2024", fontsize=6)
title(fig.axes[6], "b", "The eight largest class transitions within 5 km of each sampler", dy_mm=5.5)

# (c) municipal land cover at 10-year steps ---------------------------------------------------------------------------------
WANT = [1985, 1995, 2005, 2015, 2024]
have = sorted(int(p.stem.split("_")[3]) for p in raster_dir.glob("mapbiomas_c11_curitiba_*_ibge.tif"))
years = [y if y in have else min(have, key=lambda h: abs(h - y)) for y in WANT]
provisional = years != WANT
lat_c = -25.49; codes_all = set(); Y3 = 112; wmap = 30.0; gapm = 4.0
for j, yr in enumerate(years):
    ax = axmm(12 + j * (wmap + gapm), Y3, wmap, 52)
    arr, ext = read_tif(raster_dir / f"mapbiomas_c11_curitiba_{yr}_ibge.tif"); img, cmap, norm, codes = M.class_image(arr, M.MB_CLASSES); codes_all |= set(codes)
    ax.set_facecolor("white"); ax.imshow(img, extent=ext, cmap=cmap, norm=norm, interpolation="nearest", origin="upper", zorder=2)
    M.draw_geojson_boundary(ax, boundary, color=M.INK, lw=0.6, zorder=4)
    M.geo_axes(ax, ext, lat_c, step=0.1, labelsize=5.4, grid=False)
    if j: ax.set_yticklabels([])
    u = g.loc[yr, "Urban Area"] / 1000; f_ = g.loc[yr, "Farming"] / 1000; fo = g.loc[yr, "Forest"] / 1000
    ax.set_title(f"{yr}" + (" (nearest to " + str(WANT[j]) + ")" if yr != WANT[j] else ""), fontsize=7.2, loc="left", pad=2.5, color=M.INK, fontweight="bold")
    ax.text(0.0, -0.12, f"urban {u:.1f}\nfarming {f_:.1f}\nforest {fo:.1f} thousand ha", transform=ax.transAxes, fontsize=5.6, color=M.MUTE, va="top", linespacing=1.25)
    if j == len(years) - 1: M.scale_bar_outside(ax, lat_c, 10, fontsize=5.4, y=-0.30)
M.north_arrow_outside(fig.axes[12], x=1.10, y=0.92, fontsize=6.5)
title(fig.axes[8], "c", "Municipal land cover at 10-year steps (MapBiomas Collection 11, IBGE boundary)" + (" · nearest years available" if provisional else ""), dy_mm=5)
order = [c for c in M.MB_CLASSES if c in codes_all]
handles = [Patch(fc=M.MB_CLASSES[c][1], ec="#999", lw=0.3, label=M.MB_CLASSES[c][0]) for c in order] + [Line2D([], [], color=C["UFPR"], lw=1.4, label=F.SITE_NAME["UFPR"]), Line2D([], [], color=C["HC"], lw=1.4, label=F.SITE_NAME["HC"]), Patch(fc=C["band"], label="Hirst campaign layers (2018, 2024)")]
fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.06, 0.004), ncol=5, fontsize=6, frameon=False, handlelength=1.4, columnspacing=1.4, labelspacing=0.5)
F.save(fig, out, "Figure4_landscape_change")
json.dump({"years_drawn": years, "years_wanted": WANT, "provisional": provisional, "rasters": str(raster_dir), "font": F.FONT}, open(out / "Figure4_landscape_change_params.json", "w"), indent=1)
print("saved", out / "Figure4_landscape_change.png", "| years", years, "| nearest years available" if provisional else "| all years found")
