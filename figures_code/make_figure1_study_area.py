# -*- coding: utf-8 -*-
"""Figure 1 · Study area.
(a) South America, Brazil and Parana; (b) Parana and Curitiba; (c) land use and land cover of Curitiba in 2024 at 10 m (MapBiomas Collection 4,
Sentinel-2) with the share of each class; (d, e) land cover within 5 km of the Hirst and of the Durham sampler at 10 m (ESA WorldCover 2021);
(f) urban, farming, forest and water area of the municipality every year 1985-2024 (MapBiomas Collection 11); (g, h) monthly temperature and
rainfall of the campaign pollen years at the Centro Politecnico against the 1991-2020 means.
Inputs: Natural Earth outlines, the IBGE municipal mesh of Parana, the exported rasters, the municipal class tables, the monthly table of
station 83842 and figure_data.json.
Usage: python make_figure1_study_area.py <natural_earth_dir> <ibge_mesh_dir> <raster_dir> <table_s1_areas_by_code.csv>
       <table_s1_groups_all_years.csv> <inmet_83842_monthly_1980_2021.csv> <figure_data.json> <out_dir>
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import sys, json, struct, pathlib, math
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent)); sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "notebooks"))
import figstyle as F
import maplib as M
from raster_io import read_tif, km_per_deg
from sites_and_stations import SITES, STATIONS

ne_dir, mesh_dir, raster_dir, bycode_csv, groups_csv, monthly_csv, figdata, out = [pathlib.Path(a) for a in sys.argv[1:9]]
C = F.C; F.setup()
SITE_COL = {"UFPR": C["UFPR"], "HC": C["HC"]}; SITE_MK = {"UFPR": "^", "HC": "s"}
SITE_LAB = {"UFPR": "Hirst sampler\n(Centro Politécnico)", "HC": "Durham sampler\n(Hospital de Clínicas)"}
HIGHLIGHT = "#b03a2e"

# ---------------------------------------------------------------- shapefile reader (pure Python), as in the first version
def read_shp_polygons(path):
    b = pathlib.Path(path).read_bytes(); assert struct.unpack(">i", b[:4])[0] == 9994
    pos, shapes = 100, []
    while pos < len(b):
        num, clen = struct.unpack(">ii", b[pos:pos + 8]); rec = b[pos + 8:pos + 8 + clen * 2]; pos += 8 + clen * 2
        if struct.unpack("<i", rec[:4])[0] in (5, 15, 25):
            nparts, npts = struct.unpack("<ii", rec[36:44]); parts = struct.unpack("<%di" % nparts, rec[44:44 + 4 * nparts]); o = 44 + 4 * nparts
            pts = struct.unpack("<%dd" % (2 * npts), rec[o:o + 16 * npts]); xy = list(zip(pts[0::2], pts[1::2]))
            shapes.append([xy[parts[i]:(parts[i + 1] if i + 1 < nparts else npts)] for i in range(nparts)])
        else: shapes.append(None)
    return shapes
def read_dbf(path):
    b = pathlib.Path(path).read_bytes(); nrec = struct.unpack("<I", b[4:8])[0]; hlen, rlen = struct.unpack("<HH", b[8:12]); fields = []; p = 32
    while b[p] != 0x0D:
        fields.append((b[p:p + 11].split(b"\x00")[0].decode("latin-1"), chr(b[p + 11]), b[p + 16])); p += 32
    recs = []; p = hlen
    for _ in range(nrec):
        r = b[p:p + rlen]; p += rlen; q = 1; d = {}
        for name, ftype, flen in fields: d[name] = r[q:q + flen].decode("utf-8", "replace").strip(); q += flen
        recs.append(d)
    return recs

# ---------------------------------------------------------------- data
countries = M.read_geojson(ne_dir / "ne_50m_countries_south_america.geojson"); states = M.read_geojson(ne_dir / "ne_10m_states_brazil.geojson")
shapes = read_shp_polygons(mesh_dir / "PR_Municipios_2024.shp"); recs = read_dbf(mesh_dir / "PR_Municipios_2024.dbf")
i_cur = next(i for i, r in enumerate(recs) if r["NM_MUN"].upper() == "CURITIBA")
boundary = M.read_geojson(raster_dir / "curitiba_boundary_ibge.geojson")
arr_mun, ext_mun = read_tif(raster_dir / "mapbiomas_c11_curitiba_2024_ibge.tif"); arr_box, ext_box = read_tif(raster_dir / "mapbiomas_c11_sitebox_2024.tif")
bycode = pd.read_csv(bycode_csv); g = pd.read_csv(groups_csv).set_index("year"); mon = pd.read_csv(monthly_csv); D = json.load(open(figdata, encoding="utf-8"))
b24 = bycode[(bycode.year == 2024) & (bycode.code != 27)]; tot = b24.area_ha_geodesic.sum(); SHARE = {int(r.code): 100 * r.area_ha_geodesic / tot for r in b24.itertuples()}
WC = {k: raster_dir / f"worldcover_v200_2021_{k}_5km.tif" for k in SITES}; HAVE_WC = all(p.exists() for p in WC.values())
def _find10(name):   # the section 5 files may sit in the raster folder or in its mapbiomas_10m subfolder
    for d in (raster_dir, raster_dir / "mapbiomas_10m"):
        if (d / name).exists(): return d / name
    return raster_dir / name
MB10 = {"mun": _find10("mapbiomas_10m_c4_2024_curitiba_ibge.tif"), "box": _find10("mapbiomas_10m_c4_2024_fig1c_box.tif"), "areas": _find10("mapbiomas_10m_c4_2024_curitiba_areas.csv")}
HAVE_MB10 = all(p.exists() for p in MB10.values())
if HAVE_MB10:   # (c) at 10 m: map, muted surroundings and class shares from the same product
    c_mun, c_ext_mun = read_tif(MB10["mun"]); c_box, c_ext_box = read_tif(MB10["box"])
    a10 = pd.read_csv(MB10["areas"]); a10 = a10[a10.code != 0]; C_TOTAL = a10.area_ha.sum(); SHARE_C = {int(r.code): 100 * r.area_ha / C_TOTAL for r in a10.itertuples()}
    C_LAYER = "MapBiomas Sentinel Collection 4 2024, 10 m"; C_TITLE = "Classes of (c), MapBiomas 10 m, Collection 4\n(% of the municipal area, 2024)"
else:
    c_mun, c_ext_mun, c_box, c_ext_box, SHARE_C, C_TOTAL = arr_mun, ext_mun, arr_box, ext_box, SHARE, tot
    C_LAYER = "MapBiomas Collection 11 2024, 30 m"; C_TITLE = "Classes of (c), MapBiomas Collection 11\n(% of the municipal area, 2024)"

# ---------------------------------------------------------------- layout (mm from the top-left corner)
# (a) and (b) are 44 mm wide; their heights follow the map aspect, and the rows below follow them
A_W = 44.0
A_H = A_W * (13 - (-56)) / ((-34) - (-82)) / math.cos(math.radians(-22))
_px = np.concatenate([np.array(r)[:, 0] for sh in shapes if sh for r in sh]); _py = np.concatenate([np.array(r)[:, 1] for sh in shapes if sh for r in sh])
B_H = A_W * ((_py.max() - _py.min()) + 0.5) / ((_px.max() - _px.min()) + 0.5) / math.cos(math.radians(-24.6))
A_Y = 7.0; B_Y = A_Y + A_H + 6.0
Y2 = round(B_Y + B_H + 12.0)            # row of (d, e, f): below the scale bar of (b)
DISC = 50.0; Y3 = Y2 + DISC + 12.0; CLIM_H = 31.0
LEG_H = 13.0  # a legend strip of three titled blocks under (g, h)
W_MM, H_MM = 190, round(Y3 + CLIM_H + 8.0 + LEG_H + 3.0)
fig = plt.figure(figsize=(W_MM * F.MM, H_MM * F.MM))
def axmm(x, y, w, h): return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
def title(ax, letter, text, dy_mm=1.6, size=7.8):
    b = ax.get_position(); fig.text(b.x0, b.y1 + dy_mm / H_MM, f"({letter}) {text}", fontsize=size, fontweight="bold", color=M.INK, va="bottom")

# (a) South America -----------------------------------------------------------------------------------------------------
ax = axmm(6, A_Y, A_W, A_H); ax.set_facecolor(M.BG_SEA)
M.add_features(ax, countries, "#d9d9d9", "white", 0.4, zorder=1)
M.add_features(ax, countries, "#b9bdb9", "white", 0.4, zorder=2, pick=lambda p: p["ADMIN"] == "Brazil")
M.add_features(ax, states, "none", "white", 0.3, zorder=3)
M.add_features(ax, states, HIGHLIGHT, "#5a1d17", 0.5, zorder=4, pick=lambda p: p["name"] == "Paraná")
ax.set_xlim(-82, -34); ax.set_ylim(-56, 13); ax.set_aspect(1 / math.cos(math.radians(-22)))
ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color("#777")
ax.text(-53.5, -10.5, "BRAZIL", fontsize=6.6, color="#4d524d", ha="center", va="center")
ax.text(-78, -52, "South America", fontsize=6.2, color=M.MUTE, ha="left", va="bottom")
ax.annotate("Paraná", xy=(-50.3, -24.2), xytext=(-45.5, -28.5), fontsize=6.2, color=HIGHLIGHT, ha="left", va="top", fontweight="bold",
            arrowprops=dict(arrowstyle="-", color=HIGHLIGHT, lw=0.5, shrinkA=0, shrinkB=0))
ax.plot(SITES["UFPR"]["lon"], SITES["UFPR"]["lat"], marker="o", ms=2.6, color=M.INK, ls="none", zorder=6)
title(ax, "a", "Location")

# (b) Paraná and Curitiba -----------------------------------------------------------------------------------------------
ax = axmm(6, B_Y, A_W, B_H); ax.set_facecolor(M.BG_SEA)
M.add_features(ax, states, "#ececea", "white", 0.3, zorder=1)
polys = [np.array(r) for s in shapes if s for r in s]
ax.add_collection(PolyCollection(polys, facecolors="#dcdfdb", edgecolors="white", linewidths=0.2, zorder=2))
ax.add_collection(PolyCollection([np.array(r) for r in shapes[i_cur]], facecolors=HIGHLIGHT, edgecolors="#5a1d17", linewidths=0.5, zorder=4))
allx = np.concatenate([p[:, 0] for p in polys]); ally = np.concatenate([p[:, 1] for p in polys])
ax.set_xlim(allx.min() - 0.25, allx.max() + 0.25); ax.set_ylim(ally.min() - 0.25, ally.max() + 0.25); ax.set_aspect(1 / math.cos(math.radians(-24.6)))
cx = np.mean([p[0] for p in shapes[i_cur][0]]); cy = np.mean([p[1] for p in shapes[i_cur][0]])
ax.annotate("Curitiba", (cx, cy), xytext=(0.985, 0.13), textcoords="axes fraction", fontsize=6.6, color=M.INK, ha="right", va="center", fontweight="bold", zorder=6,
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85), arrowprops=dict(arrowstyle="-", color=M.INK, lw=0.5, shrinkA=0, shrinkB=2, relpos=(0.35, 1.0)))
ax.text(0.03, 0.96, "Paraná", transform=ax.transAxes, fontsize=6.6, color=M.MUTE, va="top")
ax.text(0.60, 0.97, "SP", transform=ax.transAxes, fontsize=6, color="#8a8f8a", va="top"); ax.text(0.40, 0.05, "SC", transform=ax.transAxes, fontsize=6, color="#8a8f8a", va="bottom")
ax.text(0.98, 0.40, "Atlantic\nOcean", transform=ax.transAxes, fontsize=5.8, color="#5b7fa6", va="center", ha="right", style="italic", linespacing=1.2)
M.geo_axes(ax, (allx.min() - 0.25, allx.max() + 0.25, ally.min() - 0.25, ally.max() + 0.25), -24.6, step=2, labelsize=5.8)
M.scale_bar_outside(ax, -24.6, 200, fontsize=5.6, y=-0.12); title(ax, "b", "Paraná and Curitiba")

# (c) land cover 2024 of the municipality -------------------------------------------------------------------------------
m = 0.028; bbox = (c_ext_mun[0] - m, c_ext_mun[1] + m, c_ext_mun[2] - m, c_ext_mun[3] + m); lat_c = (c_ext_mun[2] + c_ext_mun[3]) / 2
ax = axmm(60, 8, 70, 96)
sub, e = M.crop(c_box, c_ext_box, bbox); img, cmap, norm, codes_box = M.class_image(sub, M.MB_CLASSES)
ax.imshow(img, extent=e, cmap=cmap, norm=norm, interpolation="nearest", origin="upper", alpha=0.32, zorder=1)
img2, cmap2, norm2, codes = M.class_image(c_mun, M.MB_CLASSES)
ax.imshow(img2, extent=c_ext_mun, cmap=cmap2, norm=norm2, interpolation="nearest", origin="upper", zorder=2)
M.draw_geojson_boundary(ax, boundary, color=M.INK, lw=0.9, zorder=4)
st = STATIONS["83842"]   # the station of the site; the comparator stations are on Supplementary Figure S1
ax.plot(st["lon"], st["lat"], marker="o", ms=4.6, color=M.INK, mfc="white", mew=0.9, ls="none", zorder=6)
for key, s in SITES.items():  # markers only; the legend column names them
    ax.plot(s["lon"], s["lat"], marker=SITE_MK[key], ms=7, color=SITE_COL[key], mec="k", mew=0.5, ls="none", zorder=7)
M.geo_axes(ax, bbox, lat_c, step=0.1, labelsize=6)
M.scale_bar_outside(ax, lat_c, 10, fontsize=5.8, y=-0.045); M.north_arrow_outside(ax, x=1.05, y=0.925, fontsize=6.5)
title(ax, "c", "Land use and land cover of Curitiba, 2024")
order = [c for c in sorted(codes, key=lambda c: -SHARE_C.get(c, 0))]
symbols = [Line2D([], [], marker="^", color=SITE_COL["UFPR"], mec="k", mew=0.5, ls="none", ms=6, label="Hirst sampler, 2018 and 2023–24"),
           Line2D([], [], marker="s", color=SITE_COL["HC"], mec="k", mew=0.5, ls="none", ms=6, label="Durham sampler, 1981–82"),
           Line2D([], [], marker="o", color=M.INK, mfc="white", ls="none", ms=4.5, label="INMET station 83842 / A807"),
           Line2D([], [], color=M.INK, lw=0.9, label="Municipal boundary (IBGE 2024)"),
           Patch(fc="#d9d9d9", ec="none", label="Outside the municipality (muted)"),
           Line2D([], [], color=M.INK, lw=0.6, ls=(0, (3, 2)), label="1 and 2 km radii (near-field analysis)")]

# (d, e) the 5 km radius around each sampler ---------------------------------------------------------------------------
wc_codes_all = []
for i, key in enumerate(("UFPR", "HC")):
    s = SITES[key]; bb = M.disc_bbox(s["lon"], s["lat"], 5.15); ax = axmm(13 + i * 63, Y2, DISC, DISC)
    if HAVE_WC:
        a, e = read_tif(WC[key]); a, e = M.crop(a, e, bb); a = M.mask_outside_disc(a, e, s["lon"], s["lat"], 5.0, fill=0)
        img, cmap, norm, cds = M.class_image(a, M.WC_CLASSES); wc_codes_all += cds; src = "ESA WorldCover 2021, 10 m"
    else:
        a, e = M.crop(arr_box, ext_box, bb); a = M.mask_outside_disc(a, e, s["lon"], s["lat"], 5.0, fill=0)
        img, cmap, norm, cds = M.class_image(a, M.MB_CLASSES); src = "MapBiomas 2024, 30 m"
    ax.set_facecolor(M.NODATA_COLOR); ax.imshow(img, extent=e, cmap=cmap, norm=norm, interpolation="nearest", origin="upper", zorder=2)
    M.draw_geojson_boundary(ax, boundary, color=M.INK, lw=0.7, zorder=4)
    for r in (1, 2): M.ring(ax, s["lon"], s["lat"], r, ec=M.INK, lw=0.6, ls=(0, (3, 2)), zorder=5)
    lat_km, lon_km = km_per_deg(s["lat"])
    for r in (1, 2): ax.text(s["lon"] + r / lon_km * 0.72, s["lat"] + r / lat_km * 0.72, f"{r} km", fontsize=5.2, color=M.INK, ha="left", va="bottom", zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
    ax.plot(s["lon"], s["lat"], marker=SITE_MK[key], ms=7.5, color=SITE_COL[key], mec="k", mew=0.5, ls="none", zorder=7)
    M.geo_axes(ax, bb, s["lat"], step=0.05, labelsize=5.6)
    M.scale_bar_outside(ax, s["lat"], 2, fontsize=5.4, y=-0.085)
    title(ax, "de"[i], f"{'Hirst' if key == 'UFPR' else 'Durham'} sampler, 5 km radius, {2021 if HAVE_WC else 2024}", size=7.0)  # year of the layer in the title
    if not HAVE_WC: ax.text(0.02, 0.02, f"{src}; the 10 m WorldCover\nlayer was not found", transform=ax.transAxes, fontsize=5.2, color=M.MUTE, va="bottom", linespacing=1.2, zorder=8)
# legend column of the first row: three blocks set apart (classes of c; symbols; classes of d and e)
axl = axmm(140, 8, 49, 96)
blocks = [(C_TITLE, M.class_handles(M.MB_CLASSES, order, SHARE_C)), ("Symbols", symbols)]
if HAVE_WC: blocks.append(("Classes of (d, e), ESA WorldCover 2021 (10 m)", M.class_handles(M.WC_CLASSES, [c for c in M.WC_CLASSES if c in set(wc_codes_all)])))
M.stacked_legends(axl, blocks, gap_mm=3.0)
# (f) municipal land cover 1985–2024 ------------------------------------------------------------------------------------
ax = axmm(139, Y2, 46, DISC); F.clean(ax)
series = [("Urban Area", "urban area", M.MB_CLASSES[24][1]), ("Farming", "farming", "#c9a227"), ("Forest", "forest", M.MB_CLASSES[3][1]), ("Water", "water", M.MB_CLASSES[33][1])]
ends = []
for col, lab, colr in series:
    y = g[col].values / 1000; x = g.index.values; ax.plot(x, y, color=colr, lw=1.3, zorder=3); ends.append((x[-1], y[-1], colr))
F.band(ax, 2017.5, 2018.5); F.band(ax, 2023.5, 2024.5)   # campaign layers, the same pale green as Figure 4a and the Supplement
ax.set_xlim(1985, 2032); ax.set_xticks([1985, 1995, 2005, 2015, 2024]); ax.set_ylim(0, 36); ax.tick_params(labelsize=6)
F.end_labels(ax, ends, lambda v: f"{v:.1f}", dx=0.6, gap_frac=0.07, size=6)
ax.text(1999, g.loc[1999, "Urban Area"] / 1000 + 0.9, "urban area", color=M.MB_CLASSES[24][1], fontsize=6, ha="center", va="bottom")
ax.text(1994, g.loc[1994, "Farming"] / 1000 + 0.8, "farming", color="#c9a227", fontsize=6, ha="center", va="bottom")
ax.text(2013, g.loc[2013, "Forest"] / 1000 + 0.7, "forest", color=M.MB_CLASSES[3][1], fontsize=6, ha="center", va="bottom")
ax.text(1994, g.loc[1994, "Water"] / 1000 + 0.6, "water", color=M.MB_CLASSES[33][1], fontsize=6, ha="center", va="bottom")
ax.set_ylabel("thousand hectares", fontsize=6.4)
title(ax, "f", "Municipal land cover, 1985–2024", size=7.0)

# (g, h) climate of the site --------------------------------------------------------------------------------------------
clim = mon.groupby("month").first()[["tmean_clim", "tmax_clim", "tmin_clim", "prec_mm_clim"]]
cl = clim.reset_index().set_index("month").reindex(list(range(7, 13)) + list(range(1, 7)))
PY = {"1981/82": 1981, "2017/18": 2017, "2018/19": 2018}
def station_year(y0):
    sel = mon[((mon.year == y0) & (mon.month >= 7)) | ((mon.year == y0 + 1) & (mon.month <= 6))].copy(); sel["k"] = [(mm - 7) % 12 for mm in sel.month]; return sel.sort_values("k")
a807 = pd.DataFrame(D["inmet_campaign_months"]); a807 = a807[a807.pollen_year == "2023/24"].copy(); a807["k"] = range(len(a807))
xs = np.arange(12)
ax = axmm(12, Y3, 80, CLIM_H); F.clean(ax)
ax.fill_between(xs, cl.tmin_clim, cl.tmax_clim, color="#e9ece8", lw=0, zorder=1, label="1991–2020: mean daily minimum to mean daily maximum")
ax.plot(xs, cl.tmean_clim, color=M.INK, lw=1.7, zorder=2, label="1991–2020 monthly mean")
for py, y0 in PY.items():
    d = station_year(y0); ax.plot(d.k, d.tmean, color=C[py], lw=1.1, marker="o", ms=2.3, zorder=4, label=py)
ax.plot(a807.k, a807.t2m, color=C["2023/24"], lw=1.1, marker="o", ms=2.3, zorder=4, label="2023/24")
ax.set_xticks(xs); ax.set_xticklabels(F.PY_MON, fontsize=6); ax.set_ylabel("mean air temperature (°C)", fontsize=6.4); ax.set_ylim(8, 28); ax.tick_params(axis="y", labelsize=6)
F.band(ax, 0.5, 2.5, color=C["window"], zorder=1.5, alpha=0.45); title(ax, "g", "Air temperature at the site", size=7.0)
hd, lb = ax.get_legend_handles_labels()
ax = axmm(108, Y3, 80, CLIM_H); F.clean(ax)
ax.bar(xs, cl.prec_mm_clim, color="#dfe3de", width=0.74, zorder=2, label="1991–2020 monthly mean")
for py, y0 in PY.items():
    d = station_year(y0); ax.plot(d.k, d.prec_mm, color=C[py], lw=1.0, marker="o", ms=2.3, zorder=4)
ax.plot(a807.k, a807.precip_mm, color=C["2023/24"], lw=1.0, marker="o", ms=2.3, zorder=4)
ax.set_xticks(xs); ax.set_xticklabels(F.PY_MON, fontsize=6); ax.set_ylabel("precipitation (mm)", fontsize=6.4); ax.set_ylim(0, 450); ax.set_yticks([0, 100, 200, 300, 400]); ax.tick_params(axis="y", labelsize=6)
F.band(ax, 0.5, 2.5, color=C["window"], zorder=1.5, alpha=0.45); title(ax, "h", "Precipitation at the site", size=7.0)
hd2, lb2 = ax.get_legend_handles_labels()
# legend of (g, h): three titled blocks, the reference period, the campaign pollen years and the shading
axg = axmm(12, Y3 + CLIM_H + 8.0, 176, LEG_H); axg.axis("off")
ref_h = [Line2D([], [], color=M.INK, lw=1.7), Patch(fc="#e9ece8", ec="none"), Patch(fc="#dfe3de", ec="none")]
ref_l = ["monthly mean temperature (g)", "mean daily minimum to mean daily maximum (g)", "monthly precipitation (h)"]
yr_h = [Line2D([], [], color=C[k], lw=1.1, marker="o", ms=2.3) for k in ("1981/82", "2017/18", "2018/19", "2023/24")]
yr_l = ["1981/82, station 83842", "2017/18, station 83842", "2018/19, station 83842", "2023/24, station A807"]
kw = dict(loc="upper left", fontsize=6, title_fontsize=6.4, frameon=False, handlelength=1.8, borderaxespad=0, alignment="left")
lg1 = axg.legend(ref_h, ref_l, title="1991–2020 means, station 83842", bbox_to_anchor=(0.0, 1.0), **kw); axg.add_artist(lg1)
lg2 = axg.legend(yr_h, yr_l, title="Campaign pollen years", ncol=2, columnspacing=1.4, bbox_to_anchor=(0.395, 1.0), **kw); axg.add_artist(lg2)
axg.legend([Patch(fc=C["window"], alpha=0.45, ec="none")], ["August–September:\n2018 daily maxima and\nlargest 2023–24 mean"], title="Shading", bbox_to_anchor=(0.775, 1.0), **kw)
for lg in axg.get_children():
    if hasattr(lg, "get_title") and hasattr(lg, "_legend_box"): lg.get_title().set_fontweight("bold")
F.save(fig, out, "Figure1_study_area")
json.dump({"sources": {"natural_earth": str(ne_dir), "mesh": str(mesh_dir), "rasters": str(raster_dir), "by_code": str(bycode_csv), "groups": str(groups_csv), "station": str(monthly_csv), "figdata": str(figdata)},
           "zoom_layer": "ESA WorldCover v200 2021, 10 m" if HAVE_WC else "MapBiomas Collection 11 2024, 30 m (WorldCover export not yet in the raster folder)", "c_layer": C_LAYER, "c_total_ha": round(float(C_TOTAL), 1), "shares_c_percent": {M.MB_CLASSES[c][0]: round(v, 2) for c, v in SHARE_C.items() if c in M.MB_CLASSES}, "shares_2024_percent_c11": {M.MB_CLASSES[c][0]: round(v, 2) for c, v in SHARE.items()}, "page_mm": [W_MM, H_MM], "font": F.FONT},
          open(out / "Figure1_study_area_params.json", "w"), indent=1)
print("saved", out / "Figure1_study_area.png", "| zoom layer:", "WorldCover 10 m" if HAVE_WC else "MapBiomas 30 m (WorldCover layer not found)", "| (c):", C_LAYER, "| page", W_MM, "x", H_MM, "mm")
