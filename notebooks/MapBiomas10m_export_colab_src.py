# %% [markdown]
# # MapBiomas10m_export_colab
# ### MapBiomas land cover at 10 m around the samplers and over the municipality (Figure 1c)
#
# **What it does.** Exports the MapBiomas 10 m layers (Collection 4, from Sentinel-2; MapBiomas, 2026c) on a 5 km box around each sampler and over the municipality of Curitiba clipped to the IBGE boundary, and sums the class areas with exact pixel areas (`ee.Image.pixelArea()`). Figure 1c and the class shares of its legend come from these files.
#
# **How to run.** Google Colab with Google Drive and an Earth Engine Cloud project; *Runtime → Run all*.

# %% [markdown]
# ## 0 · Setup

# %%
import os, csv, json, math, datetime as dt
import numpy as np, pandas as pd
EE_PROJECT = None                 # PARAMETER: your Earth Engine cloud project id (string); None asks for it at authentication
SITES = {"UFPR": {"name": "Centro Politécnico (UFPR), Hirst sampler", "lat": -25.45052412043306, "lon": -49.23249871191231},
         "HC":   {"name": "Hospital de Clínicas, Durham sampler",      "lat": -25.42319, "lon": -49.26223}}
HALF_KM = 5.5  # PARAMETER: half-width of the box around each sampler (the box of Map_layers_export_colab)
YEARS_10M = (2018, 2021, 2024)    # PARAMETER: the two Hirst campaign layers and the WorldCover year
DISCS_KM = (1, 2, 5)
MB10M_ASSET = "projects/mapbiomas-public/assets/brazil/lulc_10m/collection4/mapbiomas_10m_collection4_coverage_v1"  # VERIFIED: MapBiomas product page
MB30M_ASSET = "projects/mapbiomas-public/assets/brazil/lulc/v1"
MB_NAMES = {3: "Forest formation", 4: "Savanna formation", 5: "Mangrove", 6: "Floodable forest", 9: "Forest plantation", 11: "Wetland", 12: "Grassland", 13: "Other non-forest formations",
            15: "Pasture", 18: "Agriculture", 19: "Temporary crop", 20: "Sugar cane", 21: "Mosaic of uses", 23: "Beach, dune and sand spot", 24: "Urban area", 25: "Other non-vegetated areas",
            29: "Rocky outcrop", 30: "Mining", 31: "Aquaculture", 33: "Water", 36: "Perennial crop", 39: "Soybean", 40: "Rice", 41: "Other temporary crops", 46: "Coffee", 47: "Citrus",
            48: "Other perennial crops", 49: "Wooded sandbank vegetation", 50: "Herbaceous sandbank vegetation", 62: "Cotton", 0: "no data"}
MB_COLORS = {3: "#1f8d49", 4: "#7dc975", 9: "#7a5900", 11: "#519799", 12: "#d6bc74", 13: "#d89f5c", 15: "#edde8e", 18: "#e974ed", 19: "#c27ba0", 21: "#ffefc3", 24: "#d4271e",
             25: "#db4d4f", 29: "#ffaa5f", 30: "#9c0027", 33: "#2532e4", 36: "#d082de", 39: "#f5b3c8", 41: "#f54ca9", 46: "#d68fe2", 48: "#e6ccff", 49: "#02d659", 50: "#ad5100"}
WC_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up", 60: "Bare / sparse vegetation", 70: "Snow and ice", 80: "Permanent water bodies",
            90: "Herbaceous wetland", 95: "Mangroves", 100: "Moss and lichen", 0: "no data"}
WC_COLORS = {10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000", 60: "#b4b4b4", 80: "#0064c8", 90: "#0096a0", 95: "#00cf75", 100: "#fae6a0"}

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    BASE = "/content/drive/MyDrive/curitiba_grass_pollen"  # PARAMETER: the Drive folder of the map notebooks (holds raw/boundary/*.shp)
else:
    BASE = os.path.abspath("curitiba_grass_pollen_outputs")
ROOT = os.path.join(BASE, "mapbiomas_10m"); os.makedirs(ROOT, exist_ok=True)
PROV = os.path.join(ROOT, "provenance_log.csv")
def log_provenance(path, source, identifier, params, status_tag):
    new = not os.path.exists(PROV)
    with open(PROV, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new: w.writerow(["written_utc", "file", "source", "identifier", "parameters", "status"])
        w.writerow([dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), os.path.relpath(path, ROOT), source, identifier, json.dumps(params, ensure_ascii=False, default=str), status_tag])
import ee
try:
    ee.Initialize(project=EE_PROJECT)
except Exception:
    ee.Authenticate(); ee.Initialize(project=EE_PROJECT)
import requests
def download_tif(img, region, name, scale, source, identifier, params, status):
    url = img.getDownloadURL({"region": region, "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF"})
    p = os.path.join(ROOT, f"{name}.tif"); open(p, "wb").write(requests.get(url, timeout=600).content)
    log_provenance(p, source, identifier, dict(params, scale=scale, crs="EPSG:4326"), status); print("downloaded", os.path.basename(p), round(os.path.getsize(p) / 1e6, 2), "MB"); return p
def km_per_deg(lat):
    phi = math.radians(lat)
    return 111.13295 - 0.55982 * math.cos(2 * phi) + 0.00117 * math.cos(4 * phi), 111.41288 * math.cos(phi) - 0.09350 * math.cos(3 * phi) + 0.00012 * math.cos(5 * phi)
def site_box(key):
    s = SITES[key]; lat_km, lon_km = km_per_deg(s["lat"])
    return ee.Geometry.Rectangle([s["lon"] - HALF_KM / lon_km, s["lat"] - HALF_KM / lat_km, s["lon"] + HALF_KM / lon_km, s["lat"] + HALF_KM / lat_km])
def site_disc(key, r_km):
    s = SITES[key]; return ee.Geometry.Point([s["lon"], s["lat"]]).buffer(r_km * 1000, maxError=1)
print("outputs ->", ROOT, "| Earth Engine ready")

# %% [markdown]
# ## 1 · The three products
#
# The 10 m asset is one multiband image (`classification_2017` … `classification_2025`). The cell stops with a message if the asset or
# the bands of `YEARS_10M` are not found, so that a renamed asset is noticed and not worked around.

# %%
try:
    MB10 = ee.Image(MB10M_ASSET); bands = MB10.bandNames().getInfo()
except Exception as e:
    raise SystemExit(f"MapBiomas 10 m asset not readable at {MB10M_ASSET}: {e}\nCheck the asset id on https://brasil.mapbiomas.org/iniciativas-e-produtos/cobertura-e-uso-da-terra/cobertura-10m/cobertura/")
missing = [y for y in YEARS_10M if f"classification_{y}" not in bands]
assert not missing, f"bands missing in the 10 m asset: {missing}; available: {bands}"
proj = MB10.select(f"classification_{YEARS_10M[-1]}").projection().getInfo(); scale10 = MB10.select(f"classification_{YEARS_10M[-1]}").projection().nominalScale().getInfo()
print("MapBiomas 10 m: bands", bands[0], "...", bands[-1], "| crs", proj.get("crs"), "| nominal scale", round(scale10, 2), "m")
def mb10_year(y): return MB10.select(f"classification_{y}").rename("classification")
MB_ALL = ee.ImageCollection(MB30M_ASSET)
yc = pd.DataFrame(MB_ALL.reduceColumns(ee.Reducer.toList(2), ["year", "collection_id"]).get("list").getInfo(), columns=["year", "collection_id"]).astype({"year": int})
cov = yc.groupby("collection_id").year.nunique(); CID = float(sorted(cov.index, key=lambda c: (cov[c], float(c)))[-1]); assert math.floor(CID) == 11, CID
MB30 = MB_ALL.filter(ee.Filter.eq("collection_id", CID))
def mb30_year(y): return ee.Image(MB30.filter(ee.Filter.eq("year", int(y))).first()).select("classification")
WC = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map").rename("classification")
print("MapBiomas 30 m collection_id", CID, "| WorldCover v200 (2021) ready")

# %% [markdown]
# ## 2 · Export the 10 m MapBiomas layers on the two boxes

# %%
for key in SITES:
    box = site_box(key)
    for y in YEARS_10M:
        download_tif(mb10_year(y).clip(box).unmask(0).toByte(), box, f"mapbiomas_10m_c4_{y}_{key}_5km", 10, "MapBiomas Sentinel Collection 4 (10 m)", MB10M_ASSET,
                     {"site": key, "half_km": HALF_KM, "year": y, "native_crs": proj.get("crs"), "native_scale_m": round(scale10, 2)}, "VERIFIED product page")

# %% [markdown]
# ## 3 · What the three products say inside the 1, 2 and 5 km discs
#
# Exact pixel areas (`ee.Image.pixelArea`, reduced on each product's own grid), as percentages of the disc. One table for all
# products, sites, years and radii; one cross-tabulation of WorldCover 2021 against MapBiomas 10 m 2021 inside the 2 km disc.

# %%
def class_areas(img, geom, scale, names):
    """area (ha) by class inside geom: the exact pixel area first (the summed input), the class band last (the group field; Earth Engine
    requires the group input after the weighted inputs); the reduction runs in the product's own projection (crs = img.projection())
    at the stated scale, so every product is counted on its own grid"""
    stack = ee.Image.pixelArea().divide(1e4).rename("ha").addBands(img.rename("code"))
    d = stack.reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName="code"), geometry=geom, crs=img.projection(), scale=scale, maxPixels=1e9, bestEffort=False).get("groups").getInfo()
    return {int(g["code"]): g["sum"] for g in d}
PRODUCTS = [(f"MapBiomas 10 m (C4) {y}", mb10_year(y), 10, MB_NAMES) for y in YEARS_10M] + [("ESA WorldCover 2021", WC, 10, WC_NAMES)] + [(f"MapBiomas 30 m (C11) {y}", mb30_year(y), 30, MB_NAMES) for y in (2018, 2024)]
rows = []
for key in SITES:
    for r in DISCS_KM:
        disc = site_disc(key, r)
        for label, img, scale, names in PRODUCTS:
            a = class_areas(img, disc, scale, names); tot = sum(a.values())
            for code, ha in sorted(a.items(), key=lambda kv: -kv[1]):
                rows.append({"site": key, "radius_km": r, "product": label, "code": code, "class": names.get(code, f"code {code}"), "area_ha": round(ha, 2), "share_pct": round(100 * ha / tot, 2), "disc_area_ha": round(tot, 1)})
shares = pd.DataFrame(rows); p = os.path.join(ROOT, "mapbiomas_10m_disc_shares.csv"); shares.to_csv(p, index=False)
log_provenance(p, "DERIVED: class areas by product inside the discs (pixelArea)", "; ".join(sorted({x[0] for x in PRODUCTS})), {"radii_km": DISCS_KM, "sites": list(SITES)}, "DERIVED")
# a compact view: grass-related and built classes within 1 and 2 km of each sampler
view = shares[shares.radius_km.isin((1, 2)) & shares["class"].isin(["Grassland", "Pasture", "Mosaic of uses", "Urban area", "Built-up", "Forest formation", "Tree cover", "Cropland", "Temporary crop", "Soybean", "Other temporary crops"])]
print(view.pivot_table(index=["site", "radius_km", "class"], columns="product", values="share_pct", aggfunc="first").round(1).to_string())
# cross-tabulation WorldCover 2021 x MapBiomas 10 m 2021 within 2 km
for key in SITES:
    disc = site_disc(key, 2); pair = WC.multiply(1000).add(mb10_year(2021)).rename("pair")   # code = 1000*WC + MB
    a = class_areas(pair, disc, 10, {}); ct = []
    for code, ha in a.items():
        wc, mb = divmod(int(code), 1000); ct.append({"worldcover_2021": WC_NAMES.get(wc, wc), "mapbiomas_10m_2021": MB_NAMES.get(mb, mb), "area_ha": round(ha, 2)})
    ct = pd.DataFrame(ct).sort_values("area_ha", ascending=False); p = os.path.join(ROOT, f"crosstab_worldcover2021_mapbiomas10m2021_{key}_2km.csv"); ct.to_csv(p, index=False)
    log_provenance(p, "DERIVED: WorldCover 2021 x MapBiomas 10 m 2021 inside the 2 km disc (ha)", MB10M_ASSET + "; ESA/WorldCover/v200", {"site": key, "radius_km": 2}, "DERIVED")
    print(f"\n{key}, 2 km: the ten largest WorldCover x MapBiomas-10 m pairs (ha)"); print(ct.head(10).to_string(index=False))

# %% [markdown]
# ## 4 · Preview: the 2 km radius in the three products

# %%
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
try:
    import rasterio
except ImportError:
    import subprocess, sys; subprocess.run([sys.executable, "-m", "pip", "-q", "install", "rasterio"], check=True); import rasterio
def read_tif(path):
    with rasterio.open(path) as ds:
        a = ds.read(1); b = ds.bounds; return a, (b.left, b.right, b.bottom, b.top)
def crop(a, e, bbox):
    ny, nx = a.shape; dx = (e[1] - e[0]) / nx; dy = (e[3] - e[2]) / ny
    c0 = max(0, int((bbox[0] - e[0]) / dx)); c1 = min(nx, int(math.ceil((bbox[1] - e[0]) / dx))); r0 = max(0, int((e[3] - bbox[3]) / dy)); r1 = min(ny, int(math.ceil((e[3] - bbox[2]) / dy)))
    return a[r0:r1, c0:c1], (e[0] + c0 * dx, e[0] + c1 * dx, e[3] - r1 * dy, e[3] - r0 * dy)
def draw(ax, a, e, colors, names, title):
    codes = [c for c in sorted(colors) if (a == c).any()]; lut = np.full(int(a.max()) + 1, -1, dtype=np.int16)
    for i, c in enumerate(codes): lut[c] = i
    idx = np.ma.masked_where(lut[a.astype(np.int64)] < 0, lut[a.astype(np.int64)])
    cmap = ListedColormap([colors[c] for c in codes] or ["#fff"]); cmap.set_bad("#f1f1ef")
    ax.imshow(idx, extent=e, cmap=cmap, norm=BoundaryNorm(np.arange(-0.5, len(codes) + 0.5, 1), cmap.N), interpolation="nearest", origin="upper")
    ax.set_title(title, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
    ax.legend(handles=[Patch(fc=colors[c], ec="#999", lw=0.3, label=names.get(c, str(c))) for c in codes], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=2, fontsize=6, frameon=False)
def find_raster(name):
    """the WorldCover and 30 m files of Map_layers_export_colab: in maps_export/ on Drive, or in raw/ if they were copied there"""
    for d in ("maps_export", "raw"):
        p = os.path.join(BASE, d, name)
        if os.path.exists(p): return p
    return os.path.join(BASE, "maps_export", name)
for key, s in SITES.items():
    lat_km, lon_km = km_per_deg(s["lat"]); bb = (s["lon"] - 2.1 / lon_km, s["lon"] + 2.1 / lon_km, s["lat"] - 2.1 / lat_km, s["lat"] + 2.1 / lat_km)
    panels = [(os.path.join(ROOT, f"mapbiomas_10m_c4_2021_{key}_5km.tif"), MB_COLORS, MB_NAMES, "MapBiomas 10 m, Collection 4, 2021"),
              (find_raster(f"worldcover_v200_2021_{key}_5km.tif"), WC_COLORS, WC_NAMES, "ESA WorldCover 2021, 10 m"),
              (find_raster(f"mapbiomas_c11_2024_{key}_5km.tif"), MB_COLORS, MB_NAMES, "MapBiomas 30 m, Collection 11, 2024")]
    panels = [p for p in panels if os.path.exists(p[0])]
    if not panels: print("no raster to preview for", key); continue
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 5.2))
    for ax, (path, colors, names, title) in zip(np.atleast_1d(axes), panels):
        a, e = read_tif(path); a, e = crop(a, e, bb); draw(ax, a, e, colors, names, title)
        ax.plot(s["lon"], s["lat"], marker="^" if key == "UFPR" else "s", ms=8, color="#2a78d6" if key == "UFPR" else "#e4652c", mec="k", mew=0.6, ls="none")
    fig.suptitle(f"{s['name']}: the 2 km radius", fontsize=9); fig.tight_layout()
    p = os.path.join(ROOT, f"preview_10m_products_{key}.png"); fig.savefig(p, dpi=150, facecolor="white"); plt.show(); print("saved", p)
    log_provenance(p, "DERIVED: preview of the 2 km radius in three products", "", {"site": key}, "DERIVED")
print("done; provenance log:", PROV)
print("Copy the content of", ROOT, "into data/maps/rasters/ of the repository  (the CSVs and previews may stay in a subfolder, e.g. raw\\mapbiomas_10m\\).")

# %% [markdown]
# ## 5 · The municipality at 10 m for Figure 1c
#
# The 2024 layer is exported twice on the asset's own grid: clipped with the IBGE municipal mesh (the map and the class shares of
# the legend) and unclipped over the frame of the figure (the muted surroundings). Class areas are summed with
# `ee.Image.pixelArea()` inside the boundary on the same grid, as for Table S1. The IBGE shapefile (`PR_Municipios_2024.shp` with
# its .shx, .dbf and .prj files) must sit in `raw/boundary/` of the Drive folder. The two downloads hold about 8 and 12 million
# pixels (8 and 12 MB); if a download is refused for its size, the cell retries in 2 × 2 tiles on the same grid and joins them.

# %%
import glob
MUNIC_IBGE7 = "4106902"; IBGE_AREA_KM2 = 434.892; AREA_TOL = 0.02; FIG1C_MARGIN_DEG = 0.028; YEAR_1C = 2024
shp = sorted(glob.glob(os.path.join(BASE, "raw", "boundary", "*.shp")))
assert shp, f"put PR_Municipios_2024.shp (+ .shx .dbf .prj) in {os.path.join(BASE, 'raw', 'boundary')}"
import geopandas as gpd
gdf = gpd.read_file(shp[0]); colm = next(c for c in gdf.columns if c.upper() in ("CD_MUN", "CD_GEOCMU", "GEOCODIGO"))
row = gdf[gdf[colm].astype(str).str[:7] == MUNIC_IBGE7]; assert len(row) == 1
CURITIBA = ee.Geometry(row.to_crs(4326).geometry.iloc[0].__geo_interface__)
area_km2 = CURITIBA.area(maxError=1).getInfo() / 1e6; assert abs(area_km2 / IBGE_AREA_KM2 - 1) <= AREA_TOL, area_km2
w, s_, e, n = row.to_crs(4326).total_bounds[[0, 1, 2, 3]]
BOX1C = ee.Geometry.Rectangle([w - FIG1C_MARGIN_DEG, s_ - FIG1C_MARGIN_DEG, e + FIG1C_MARGIN_DEG, n + FIG1C_MARGIN_DEG])
img1c = mb10_year(YEAR_1C)
P = img1c.projection().getInfo(); CRS10, TR10 = P["crs"], P["transform"]
print(f"boundary {os.path.basename(shp[0])}: {area_km2:.1f} km² | 10 m grid {CRS10} {TR10}")

def download_native(img, region, name, params, tiles=1):
    """GeoTIFF on the asset's own grid (crs + crs_transform); on a size refusal, 2 × 2 tiles on the same grid, joined with rasterio"""
    def url_for(reg): return img.getDownloadURL({"region": reg, "crs": CRS10, "crs_transform": TR10, "format": "GEO_TIFF"})
    out = os.path.join(ROOT, f"{name}.tif")
    try:
        open(out, "wb").write(requests.get(url_for(region), timeout=900).content)
        with open(out, "rb") as fh: head = fh.read(4)
        assert head in (b"II*\x00", b"MM\x00*"), "not a GeoTIFF: " + open(out, "rb").read(300).decode("utf-8", "replace")
    except Exception as err:
        print("single download refused (", str(err)[:120], ") -> 2 x 2 tiles")
        import rasterio
        from rasterio.merge import merge
        ring = ee.Geometry(region).bounds().coordinates().get(0).getInfo(); (x0, y0), (x1, y1) = ring[0], ring[2]
        xs = [x0, (x0 + x1) / 2, x1]; ys = [y0, (y0 + y1) / 2, y1]; parts = []
        for i in range(2):
            for j in range(2):
                t = os.path.join(ROOT, f"_{name}_tile{i}{j}.tif"); reg = ee.Geometry.Rectangle([xs[i], ys[j], xs[i + 1], ys[j + 1]]).intersection(ee.Geometry(region), 1)
                open(t, "wb").write(requests.get(url_for(reg), timeout=900).content); parts.append(t)
        srcs = [rasterio.open(t) for t in parts]; arr, tr = merge(srcs); meta = srcs[0].meta.copy(); meta.update(height=arr.shape[1], width=arr.shape[2], transform=tr, compress="deflate")
        with rasterio.open(out, "w", **meta) as dst: dst.write(arr)
        for sr in srcs: sr.close()
        for t in parts: os.remove(t)
    log_provenance(out, "MapBiomas Sentinel Collection 4 (10 m)", MB10M_ASSET, dict(params, crs=CRS10, crs_transform=TR10), "VERIFIED product page")
    print("downloaded", os.path.basename(out), round(os.path.getsize(out) / 1e6, 2), "MB"); return out

download_native(img1c.clip(CURITIBA).unmask(0).toByte(), CURITIBA, f"mapbiomas_10m_c4_{YEAR_1C}_curitiba_ibge", {"year": YEAR_1C, "boundary": os.path.basename(shp[0]), "region": "municipality"})
download_native(img1c.unmask(0).toByte(), BOX1C, f"mapbiomas_10m_c4_{YEAR_1C}_fig1c_box", {"year": YEAR_1C, "region": "Figure 1c frame", "margin_deg": FIG1C_MARGIN_DEG})
# exact class areas inside the boundary, on the native grid
stack = ee.Image.pixelArea().divide(1e4).rename("ha").addBands(img1c.rename("code"))
groups = stack.reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName="code"), geometry=CURITIBA, crs=CRS10, crsTransform=TR10, maxPixels=1e10).get("groups").getInfo()
areas = pd.DataFrame([{"year": YEAR_1C, "code": int(g["code"]), "class": MB_NAMES.get(int(g["code"]), f"code {int(g['code'])}"), "area_ha": round(g["sum"], 2)} for g in groups]).sort_values("area_ha", ascending=False)
areas["share_pct"] = (100 * areas.area_ha / areas.area_ha.sum()).round(2)
pth = os.path.join(ROOT, f"mapbiomas_10m_c4_{YEAR_1C}_curitiba_areas.csv"); areas.to_csv(pth, index=False)
log_provenance(pth, "DERIVED: class areas inside the IBGE boundary (pixelArea, native 10 m grid)", MB10M_ASSET, {"year": YEAR_1C, "boundary": os.path.basename(shp[0])}, "DERIVED")
print(areas.to_string(index=False)); print(f"total {areas.area_ha.sum():,.1f} ha (Table S1 at 30 m: 43,527.2 ha)")
print("Copy the three new files of", ROOT, "into data/maps/rasters/ of the repository  (beside the other rasters).")
