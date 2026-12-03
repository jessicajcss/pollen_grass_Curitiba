# -*- coding: utf-8 -*-
"""Cartographic helpers for Figures 1 and 4 and Supplementary Figure S1: class legends with areas, geographic axes,
rings around the samplers, scale bars and north arrows. Rasters are north-up GeoTIFFs in geographic coordinates (WGS 84).
"""
import sys as _sys, pathlib as _pl; _sys.path.insert(0, str(_pl.Path(__file__).resolve().parent))
import math, json, pathlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.legend import Legend
from matplotlib.patches import Ellipse, Patch, Rectangle
from matplotlib.collections import PolyCollection
from raster_io import read_tif, km_per_deg

# MapBiomas Collection 11 legend: code -> (English class name, colour). The colours are the hex codes of the MapBiomas legend
# (check them against the legend of the collection you use). They are a display choice and change no number.
MB_CLASSES = {3: ("Forest formation", "#1f8d49"), 4: ("Savanna formation", "#7dc975"), 5: ("Mangrove", "#04381d"), 6: ("Floodable forest", "#026975"), 49: ("Wooded sandbank vegetation", "#02d659"),
              9: ("Forest plantation", "#7a5900"), 11: ("Wetland", "#519799"), 12: ("Grassland", "#d6bc74"), 32: ("Hypersaline tidal flat", "#fc8114"), 29: ("Rocky outcrop", "#ffaa5f"),
              50: ("Herbaceous sandbank vegetation", "#ad5100"), 13: ("Other non-forest formations", "#d89f5c"), 15: ("Pasture", "#edde8e"), 21: ("Mosaic of uses", "#ffefc3"),
              39: ("Soybean", "#f5b3c8"), 20: ("Sugar cane", "#db7093"), 40: ("Rice", "#c71585"), 62: ("Cotton", "#ff69b4"), 41: ("Other temporary crops", "#f54ca9"),
              46: ("Coffee", "#d68fe2"), 47: ("Citrus", "#9932cc"), 35: ("Palm oil", "#9065d0"), 48: ("Other perennial crops", "#e6ccff"), 23: ("Beach, dune and sand spot", "#ffa07a"),
              19: ("Temporary crop", "#c27ba0"), 18: ("Agriculture", "#e974ed"), 36: ("Perennial crop", "#d082de"),
              24: ("Urban area", "#d4271e"), 30: ("Mining", "#9c0027"), 25: ("Other non-vegetated areas", "#db4d4f"), 33: ("Water", "#2532e4"), 31: ("Aquaculture", "#091077"), 27: ("Not observed", "#ffffff")}
# ESA WorldCover v200 legend (product user manual): code -> (name, colour)
WC_CLASSES = {10: ("Tree cover", "#006400"), 20: ("Shrubland", "#ffbb22"), 30: ("Grassland", "#ffff4c"), 40: ("Cropland", "#f096ff"), 50: ("Built-up", "#fa0000"),
              60: ("Bare / sparse vegetation", "#b4b4b4"), 70: ("Snow and ice", "#f0f0f0"), 80: ("Permanent water bodies", "#0064c8"), 90: ("Herbaceous wetland", "#0096a0"),
              95: ("Mangroves", "#00cf75"), 100: ("Moss and lichen", "#fae6a0")}
NODATA_COLOR = "#f1f1ef"          # outside the clipped area
BG_LAND = "#ececea"; BG_SEA = "#dfe9f3"; INK = "#1d221f"; MUTE = "#66706a"

def class_image(arr, classes, nodata=0, transparent=True):
    """integer raster of class codes -> (index image, ListedColormap, BoundaryNorm, [codes drawn]); pixels of code 0 (no data) are
    masked and drawn transparent (transparent=True) or in NODATA_COLOR"""
    codes = [c for c in classes if (arr == c).any()]
    lut = np.full(int(max(arr.max(), max(codes, default=0))) + 1, -1, dtype=np.int16)
    for i, c in enumerate(codes): lut[c] = i
    idx = lut[arr.astype(np.int64)]
    cmap = ListedColormap([classes[c][1] for c in codes] or ["#ffffff"]); cmap.set_under(NODATA_COLOR); cmap.set_bad((0, 0, 0, 0) if transparent else NODATA_COLOR)
    norm = BoundaryNorm(np.arange(-0.5, len(codes) + 0.5, 1), cmap.N)
    out = np.ma.masked_where(idx < 0, idx)
    return out, cmap, norm, codes

def crop(arr, ext, bbox):
    """sub-array of a north-up raster inside bbox = (lon_min, lon_max, lat_min, lat_max); returns (sub, ext_sub)"""
    H, W = arr.shape; dx = (ext[1] - ext[0]) / W; dy = (ext[3] - ext[2]) / H
    c0 = max(0, int((bbox[0] - ext[0]) / dx)); c1 = min(W, int(math.ceil((bbox[1] - ext[0]) / dx)))
    r0 = max(0, int((ext[3] - bbox[3]) / dy)); r1 = min(H, int(math.ceil((ext[3] - bbox[2]) / dy)))
    sub = arr[r0:r1, c0:c1]; e = (ext[0] + c0 * dx, ext[0] + c1 * dx, ext[3] - r1 * dy, ext[3] - r0 * dy)
    return sub, e

def disc_bbox(lon, lat, r_km):
    lat_km, lon_km = km_per_deg(lat); return (lon - r_km / lon_km, lon + r_km / lon_km, lat - r_km / lat_km, lat + r_km / lat_km)

def mask_outside_disc(arr, ext, lon, lat, r_km, fill=0):
    """set to `fill` the pixels farther than r_km from (lon, lat)"""
    H, W = arr.shape; lat_km, lon_km = km_per_deg(lat)
    xs = ext[0] + (np.arange(W) + 0.5) * (ext[1] - ext[0]) / W; ys = ext[3] - (np.arange(H) + 0.5) * (ext[3] - ext[2]) / H
    X, Y = np.meshgrid(xs, ys); d = np.sqrt(((X - lon) * lon_km) ** 2 + ((Y - lat) * lat_km) ** 2)
    out = arr.copy(); out[d > r_km] = fill; return out

def geo_axes(ax, ext, lat_c, step=None, labelsize=6.2, grid=True, nmax=5, lat_rotation=90):
    """degree axes without a minus sign (° S / ° W), dotted graticule, aspect 1/cos(lat); the latitude labels on the left side are
    rotated by `lat_rotation` degrees counterclockwise (90 makes them read along the frame)"""
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect(1 / math.cos(math.radians(lat_c)))
    span = max(ext[1] - ext[0], ext[3] - ext[2])
    if step is None:
        for s in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10):
            if span / s <= nmax: step = s; break
    xt = np.arange(math.ceil(ext[0] / step) * step, ext[1] + 1e-9, step); yt = np.arange(math.ceil(ext[2] / step) * step, ext[3] + 1e-9, step)
    dec = 0 if step >= 1 else (1 if step >= 0.1 else 2)
    if lat_rotation:   # a rotated label runs along the frame: drop latitudes so close to the bottom or top edge that their text would cross it
        yt = yt[(yt - ext[2] >= 0.07 * (ext[3] - ext[2])) & (ext[3] - yt >= 0.07 * (ext[3] - ext[2]))]
    ax.set_xticks(xt); ax.set_yticks(yt)
    ax.set_xticklabels([f"{abs(v):.{dec}f}° {'W' if v < 0 else 'E'}" for v in xt], fontsize=labelsize); ax.set_yticklabels([f"{abs(v):.{dec}f}° {'S' if v < 0 else 'N'}" for v in yt], fontsize=labelsize)
    ax.tick_params(length=2, pad=1.5, color="#9a9a9a", labelcolor=MUTE)
    if lat_rotation:
        for t in ax.get_yticklabels(): t.set_rotation(lat_rotation); t.set_va("center"); t.set_ha("center" if lat_rotation == 90 else "right")
        ax.tick_params(axis="y", pad=4)
    if grid: ax.grid(True, color="#cfd4cf", lw=0.4, ls=(0, (1, 2)), zorder=2)
    for s in ax.spines.values(): s.set_linewidth(0.6); s.set_color("#777")

def scale_bar_outside(ax, lat, km, fontsize=6, y=-0.085, right=True):
    """a scale bar below the frame (axes coordinates), its length computed from the panel's longitude span"""
    _, lon_km = km_per_deg(lat); xl = ax.get_xlim(); frac = (km / lon_km) / (xl[1] - xl[0])
    x1 = 0.995 if right else frac + 0.005; x0 = x1 - frac
    ax.plot([x0, x1], [y, y], transform=ax.transAxes, color="k", lw=2.2, solid_capstyle="butt", clip_on=False, zorder=6)
    ax.plot([x0, x0 + frac / 2], [y, y], transform=ax.transAxes, color="white", lw=1.2, solid_capstyle="butt", clip_on=False, zorder=7)
    for xx, lab in ((x0, "0"), (x0 + frac / 2, f"{km / 2:g}"), (x1, f"{km:g} km")):
        ax.text(xx, y - 0.025, lab, transform=ax.transAxes, ha="center", va="top", fontsize=fontsize, color=INK, clip_on=False)

def north_arrow_outside(ax, x=1.045, y=0.93, fontsize=7):
    ax.annotate("N", xy=(x, y + 0.07), xytext=(x, y), xycoords="axes fraction", textcoords="axes fraction", ha="center", va="center", fontsize=fontsize, fontweight="bold",
                arrowprops=dict(arrowstyle="-|>", color="k", lw=1.0, shrinkA=0, shrinkB=0), annotation_clip=False, zorder=6)

def ring(ax, lon, lat, r_km, **kw):
    lat_km, lon_km = km_per_deg(lat); ax.add_patch(Ellipse((lon, lat), 2 * r_km / lon_km, 2 * r_km / lat_km, fill=False, **kw))

def draw_geojson_boundary(ax, gj, **kw):
    coords = gj["coordinates"]; polys = coords if gj["type"] == "MultiPolygon" else [coords]
    for poly in polys:
        r = np.array(poly[0]); ax.plot(r[:, 0], r[:, 1], **kw)

def polys_of(geom):
    """list of exterior rings (Nx2 arrays) of a GeoJSON Polygon / MultiPolygon"""
    if geom["type"] == "Polygon": return [np.array(geom["coordinates"][0])]
    return [np.array(p[0]) for p in geom["coordinates"]]

def add_features(ax, fc, facecolor, edgecolor, lw, zorder=1, pick=None):
    polys = []
    for f in fc["features"]:
        if pick and not pick(f["properties"]): continue
        polys += polys_of(f["geometry"])
    if polys: ax.add_collection(PolyCollection(polys, facecolors=facecolor, edgecolors=edgecolor, linewidths=lw, zorder=zorder))
    return polys

LEG_KW = dict(frameon=False, alignment="left", handlelength=1.3, handleheight=0.9, labelspacing=0.35, borderaxespad=0)

def class_handles(classes, codes, shares=None):
    """colour chip + class name (+ its share) for each code, in the order given"""
    return [Patch(fc=classes[c][1], ec="#999", lw=0.3, label=classes[c][0] + (f" ({shares[c]:.1f}%)" if shares and c in shares else "")) for c in codes]

def class_legend(ax, classes, codes, shares=None, title=None, fontsize=6.2, title_size=6.6, extra=()):
    """a left-column legend like the report's: colour chip, class name and its share; `extra` = further handles"""
    handles = class_handles(classes, codes, shares) + list(extra)
    leg = ax.legend(handles=handles, loc="upper left", fontsize=fontsize, title=title, title_fontsize=title_size, **LEG_KW)
    ax.axis("off"); return leg

def stacked_legends(ax, blocks, gap_mm=3.0, fontsize=6.2, title_size=6.6):
    """several legend blocks in one column, each (title, handles), separated by `gap_mm` of white space (the class entries
    and the symbol entries of Figure 1 set apart). The height of each block is measured with the
    figure's renderer, so the next block starts below it."""
    fig = ax.figure; renderer = fig.canvas.get_renderer(); ax.axis("off")
    h_ax_px = ax.get_window_extent(renderer).height; gap = gap_mm / 25.4 * fig.dpi / h_ax_px
    y, legs = 1.0, []
    for title, handles in blocks:
        leg = Legend(ax, handles, [h.get_label() for h in handles], loc="upper left", bbox_to_anchor=(0, y), fontsize=fontsize, title=title, title_fontsize=title_size, **LEG_KW)
        ax.add_artist(leg); legs.append(leg)
        y -= leg.get_window_extent(renderer).height / h_ax_px + gap
    return legs

def read_geojson(path): return json.load(open(path, encoding="utf-8"))
