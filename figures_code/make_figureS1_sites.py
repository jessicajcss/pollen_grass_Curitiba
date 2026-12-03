# -*- coding: utf-8 -*-
"""Supplementary Figure S1 · Sampling sites, INMET stations, analysis rings and the vegetation around each sampler.
(a) samplers, stations and the 5, 10 and 25 km rings on the 2024 MapBiomas land cover of a 60 km x 60 km window;
(b-d) NDVI within 2 km of each sampler in August of its campaign: Landsat 2 MSS (4 August 1981, 60 m) and Sentinel-2 Level-1C
(8 August 2018 and 17 August 2023, 10 m), top-of-atmosphere reflectance at the native pixel size.
Usage: python make_figureS1_sites.py <raster_dir> <august_images_dir> <out_dir>
"""
import sys, json, math, pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.colors import Normalize
HERE = pathlib.Path(__file__).resolve().parent
for p in [HERE] + list(HERE.parents):
    for q in (p, p / "notebooks"):
        if (q / "maplib.py").exists(): sys.path.insert(0, str(q)); break
    else: continue
    break
import figstyle as F
import maplib as M
from raster_io import read_tif, km_per_deg
from sites_and_stations import SITES, STATIONS

raster_dir, period_dir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
PANELS = {"b": ("HC",   "mss_HC_19810804_237078_toa_60m.tif", 4, 5, "Durham sampler · 4 Aug 1981"),
          "c": ("UFPR", "s2_UFPR_20180808_toa_10m.tif",       4, 6, "Hirst sampler · 8 Aug 2018"),
          "d": ("UFPR", "s2_UFPR_20230817_toa_10m.tif",       4, 6, "Hirst sampler · 17 Aug 2023")}   # file, NDVI band, mask band (0-based), title
NORM = {"mss": (0.0, 0.30), "s2": (0.0, 0.60)}       # NDVI colour ranges: one for MSS, one shared by the two Sentinel-2 panels

def read_bands(path):
    """(bands, rows, cols) float array, affine (a, b, c, d, e, f) of the UTM grid, EPSG code; rasterio when available, tifffile otherwise"""
    try:
        import rasterio
        with rasterio.open(path) as r: return r.read().astype(float), tuple(r.transform)[:6], r.crs.to_epsg()
    except ImportError:
        import tifffile
        with tifffile.TiffFile(path) as t:
            a = t.asarray().astype(float); m = t.pages[0].geotiff_tags["ModelTransformation"]; gk = t.pages[0].tags["GeoKeyDirectoryTag"].value
        return np.moveaxis(a, -1, 0), (m[0][0], m[0][1], m[0][3], m[1][0], m[1][1], m[1][3]), int(gk[-1])

def utm_to_lonlat(E, N, zone=22, south=True):
    """inverse transverse Mercator on WGS 84 (Snyder 1987, USGS Professional Paper 1395, eqs. 8-12 to 8-25); checked against PROJ to 1e-9 degree"""
    a = 6378137.0; f = 1 / 298.257223563; e2 = f * (2 - f); ep2 = e2 / (1 - e2); k0 = 0.9996
    x = np.asarray(E, float) - 500000.0; y = np.asarray(N, float) - (10000000.0 if south else 0.0)
    mu = (y / k0) / (a * (1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256)); e1 = (1 - math.sqrt(1 - e2)) / (1 + math.sqrt(1 - e2))
    phi1 = (mu + (3 * e1 / 2 - 27 * e1 ** 3 / 32) * np.sin(2 * mu) + (21 * e1 ** 2 / 16 - 55 * e1 ** 4 / 32) * np.sin(4 * mu)
            + (151 * e1 ** 3 / 96) * np.sin(6 * mu) + (1097 * e1 ** 4 / 512) * np.sin(8 * mu))
    s, c, t = np.sin(phi1), np.cos(phi1), np.tan(phi1)
    C1 = ep2 * c ** 2; T1 = t ** 2; N1 = a / np.sqrt(1 - e2 * s ** 2); R1 = a * (1 - e2) / (1 - e2 * s ** 2) ** 1.5; D = x / (N1 * k0)
    lat = phi1 - (N1 * t / R1) * (D ** 2 / 2 - (5 + 3 * T1 + 10 * C1 - 4 * C1 ** 2 - 9 * ep2) * D ** 4 / 24
                                  + (61 + 90 * T1 + 298 * C1 + 45 * T1 ** 2 - 252 * ep2 - 3 * C1 ** 2) * D ** 6 / 720)
    lon = math.radians(-183 + 6 * zone) + (D - (1 + 2 * T1 + C1) * D ** 3 / 6 + (5 - 2 * C1 + 28 * T1 - 3 * C1 ** 2 + 8 * ep2 + 24 * T1 ** 2) * D ** 5 / 120) / c
    return np.degrees(lon), np.degrees(lat)

C = F.C; F.setup()
plt.rcParams.update({"font.size": 7, "legend.fontsize": 7, "legend.title_fontsize": 7})
boundary = M.read_geojson(raster_dir / "curitiba_boundary_ibge.geojson"); arr_box, ext_box = read_tif(raster_dir / "mapbiomas_c11_sitebox_2024.tif")
SITE_COL = {"UFPR": C["UFPR"], "HC": C["HC"]}; SITE_MK = {"UFPR": "^", "HC": "s"}
A_X, A_Y, A_W = 13, 9, 92             # (a), mm from the top-left corner of the page
P_W, P_X = 44, (12, 67, 122)          # (b)-(d)
Y2 = A_Y + A_W + 19
W_MM, H_MM = 166, Y2 + P_W + 15        # 166 mm: the text width of the first section of the Supplement (3 cm and 2 cm margins on US Letter)
fig = plt.figure(figsize=(W_MM * F.MM, H_MM * F.MM))
def axmm(x, y, w, h): return fig.add_axes([x / W_MM, 1 - (y + h) / H_MM, w / W_MM, h / H_MM])
def letter(ax, l, text, dy_mm=2.0):
    b = ax.get_position(); y = b.y1 + dy_mm / H_MM
    fig.text(b.x0 - 9 / W_MM, y, l, fontsize=8.5, fontweight="bold", color=M.INK, va="bottom")
    fig.text(b.x0 - 5.4 / W_MM, y, text, fontsize=7.5, color=M.INK, va="bottom")

# (a) the 60 km window
lat_c = np.mean([s["lat"] for s in SITES.values()])
ax = axmm(A_X, A_Y, A_W, A_W)
img, cmap, norm, codes = M.class_image(arr_box, M.MB_CLASSES)
ax.imshow(img, extent=ext_box, cmap=cmap, norm=norm, interpolation="nearest", origin="upper", alpha=0.35, zorder=1)
M.draw_geojson_boundary(ax, boundary, color=M.INK, lw=0.9, zorder=4)
for key, s in SITES.items():
    for r in (5, 10, 25): M.ring(ax, s["lon"], s["lat"], r, ec=SITE_COL[key], lw=0.8, zorder=3)
s = SITES["UFPR"]; lat_km, lon_km = km_per_deg(s["lat"])
for r in (5, 10, 25):
    ax.annotate(f"{r} km", (s["lon"] - r / lon_km * 0.7071, s["lat"] - r / lat_km * 0.7071), fontsize=7, color=SITE_COL["UFPR"], ha="center", va="center", zorder=6,
                bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
for key, s in SITES.items(): ax.plot(s["lon"], s["lat"], marker=SITE_MK[key], ms=7, color=SITE_COL[key], mec="k", mew=0.5, ls="none", zorder=7)
for code, st in STATIONS.items():
    ax.plot(st["lon"], st["lat"], marker="o", ms=4.6, color=M.INK, mfc="white", mew=1.0, ls="none", zorder=9)
    ax.annotate(st["label"].replace("INMET ", ""), (st["lon"], st["lat"]), xytext=st.get("offset", (5, 4)), textcoords="offset points", fontsize=7, zorder=10,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
M.geo_axes(ax, ext_box, lat_c, step=0.2, labelsize=7)
M.scale_bar_outside(ax, lat_c, 10, fontsize=7, y=-0.075); M.north_arrow_outside(ax, x=1.045, y=0.93)
letter(ax, "a", "Samplers, INMET stations and analysis rings, 60 km window")

# (b)-(d) NDVI within 2 km, true pixel footprints
MASK = "#9c9c9c"; CMAP = plt.get_cmap("YlGn").copy(); CMAP.set_bad(MASK)
stats = {}
for l, (site, fname, kb, km_, title) in PANELS.items():
    bands, tr, epsg = read_bands(period_dir / fname); assert epsg == 32722, (fname, epsg)
    ndvi = bands[kb]; ok = bands[km_] > 0.5; ndvi = np.where(ok & np.isfinite(ndvi), ndvi, np.nan)
    a_, b_, c_, d_, e_, f_ = tr; h, w = ndvi.shape
    E = c_ + a_ * np.arange(w + 1); N = f_ + e_ * np.arange(h + 1); EE, NN = np.meshgrid(E, N); LON, LAT = utm_to_lonlat(EE, NN)
    s = SITES[site]; bb = M.disc_bbox(s["lon"], s["lat"], 2.15)
    ax = axmm(P_X["bcd".index(l)], Y2, P_W, P_W); ax.set_facecolor("#ffffff")
    kind = "mss" if fname.startswith("mss") else "s2"
    pm = ax.pcolormesh(LON, LAT, ndvi, cmap=CMAP, norm=Normalize(*NORM[kind]), shading="flat", rasterized=True, zorder=2)
    for r in (1, 2): M.ring(ax, s["lon"], s["lat"], r, ec=M.INK, lw=0.7, ls=(0, (3, 2)), zorder=5)
    ax.plot(s["lon"], s["lat"], marker=SITE_MK[site], ms=6, color=SITE_COL[site], mec="k", mew=0.5, ls="none", zorder=7)
    M.geo_axes(ax, bb, s["lat"], step=0.02, labelsize=7); M.scale_bar_outside(ax, s["lat"], 2, fontsize=7, y=-0.12, right=False)
    letter(ax, l, title)
    # statistics inside the 2 km circle (pixel centres), for the legend and the log
    LONc, LATc = utm_to_lonlat(*np.meshgrid(c_ + a_ * (np.arange(w) + 0.5), f_ + e_ * (np.arange(h) + 0.5)))
    la_km, lo_km = km_per_deg(s["lat"]); dist = np.hypot((LONc - s["lon"]) * lo_km, (LATc - s["lat"]) * la_km)
    v = ndvi[dist <= 2.0]
    stats[l] = {"file": fname, "pixels_2km": int(v.size), "masked_frac_2km": round(float(np.isnan(v).mean()), 4),
                "ndvi_median_2km": round(float(np.nanmedian(v)), 3), "ndvi_p10_p90_2km": [round(float(np.nanpercentile(v, 10)), 3), round(float(np.nanpercentile(v, 90)), 3)]}
    if l == "b": pm_mss = pm
    if l == "c": pm_s2 = pm

# legends beside (a): symbols, then the two NDVI scales
LK = dict(frameon=False, handlelength=1.6, labelspacing=0.45, borderaxespad=0, fontsize=7, title_fontsize=7.5, alignment="left", loc="upper left")
X_LEG = (A_X + A_W + 8) / W_MM
sym = [Line2D([], [], marker="^", color=SITE_COL["UFPR"], mec="k", mew=0.5, ls="none", ms=6, label="Hirst sampler (Centro Politécnico),\n2018 and 2023–24"),
       Line2D([], [], marker="s", color=SITE_COL["HC"], mec="k", mew=0.5, ls="none", ms=6, label="Durham sampler (Hospital de\nClínicas), 1981–82"),
       Line2D([], [], marker="o", color=M.INK, mfc="white", mew=1.0, ls="none", ms=4.6, label="INMET station"),
       Line2D([], [], color=M.INK, lw=0.9, label="municipal boundary\n(IBGE 2024)"),
       Line2D([], [], color=C["UFPR"], lw=0.8, label="5, 10, 25 km rings, Hirst"), Line2D([], [], color=C["HC"], lw=0.8, label="5, 10, 25 km rings, Durham"),
       Line2D([], [], color=M.INK, lw=0.7, ls=(0, (3, 2)), label="1 and 2 km radii (b–d)"),
       Patch(fc="#d9d9d9", ec="none", label="land cover, MapBiomas\n2024 (a)"),
       Patch(fc=MASK, ec="none", label="cloud or no data (b–d)")]
fig.legend(handles=sym, bbox_to_anchor=(X_LEG, 1 - (A_Y + 1) / H_MM), title="Symbols", **LK)
for k, (pm, ttl, y_mm) in enumerate(((pm_mss, "(b) NDVI, Landsat 2 MSS, 60 m", A_Y + 66), (pm_s2, "(c, d) NDVI, Sentinel-2, 10 m", A_Y + 84))):
    fig.text(X_LEG, 1 - y_mm / H_MM, ttl, fontsize=7.5, color=M.INK, va="bottom")
    cax = fig.add_axes([X_LEG, 1 - (y_mm + 4.5) / H_MM, 40 / W_MM, 2.6 / H_MM])
    cb = fig.colorbar(pm, cax=cax, orientation="horizontal"); cb.outline.set_linewidth(0.4); cb.ax.tick_params(labelsize=7, length=2, pad=1.5)
    lo, hi = pm.norm.vmin, pm.norm.vmax; cb.set_ticks(np.round(np.linspace(lo, hi, 4), 2))
F.save(fig, out, "FigureS1_sites_stations_rings")
json.dump({"rasters": str(raster_dir), "period_images": str(period_dir), "page_mm": [W_MM, H_MM], "ndvi_ranges": NORM, "panels": stats},
          open(out / "FigureS1_sites_stations_rings_params.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(stats, indent=1)); print("saved", out / "FigureS1_sites_stations_rings.png", "| page", W_MM, "x", H_MM, "mm")
