# %% [markdown]
# # Map_layers_export_colab
# ### Map layers for Figures 1, 4 and S1
#
# **What it does.** Exports, as GeoTIFF files: the MapBiomas Collection 11 layers of the municipality at 10-year steps, clipped to the IBGE boundary (30 m); ESA WorldCover 2021 at 10 m (Zanaga et al., 2022) and the MapBiomas 2024 layer within 5 km of each sampler; and the Sentinel-2 near-field classes of 2023/24 around each sampler (10 m). The map scripts in `figures_code/` read these files from `data/maps/rasters/`.
#
# **How to run.** Google Colab with Google Drive and an Earth Engine Cloud project; *Runtime → Run all*.

# %% [markdown]
# ## 0 · Setup

# %%
import os, glob, csv, json, math, datetime as dt
import numpy as np, pandas as pd
EE_PROJECT = None                 # PARAMETER: your Earth Engine cloud project id (string); None asks for it at authentication
SITES = {"UFPR": {"name": "Centro Politécnico (UFPR), Hirst sampler", "lat": -25.45052412043306, "lon": -49.23249871191231},
         "HC":   {"name": "Hospital de Clínicas, Durham sampler",      "lat": -25.42319, "lon": -49.26223}}
MUNIC_IBGE7 = "4106902"           # Curitiba, IBGE code
IBGE_AREA_KM2 = 434.892; AREA_TOL = 0.02
MAP_YEARS = (1985, 1995, 2005, 2015, 2024)      # PARAMETER: the 10-year steps of Figure 4c (1985 and 2024 are the ends of the accuracy assessment)
ALSO_YEARS = (2006, 2022)  # PARAMETER: two more years exported with the same rule
HALF_KM = 5.5                     # PARAMETER: half-width of the box around each sampler (holds the 5 km radius)
# near-field rules of Sentinel2_nearfield_greenness_colab
EXCLUDE_MB = (3, 4, 5, 6, 9, 11, 30, 31, 33); WC_LOWVEG = (20, 30, 40, 50, 60); VEG_P90 = 0.35; AMP_SPLIT = 0.20
CLOUD_MAX = 60; SCL_KEEP = (4, 5, 7); PY = ("2023-07-01", "2024-07-01", 2024)

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    BASE = "/content/drive/MyDrive/curitiba_grass_pollen"  # PARAMETER: the Drive folder that holds raw/boundary/*.shp
else:
    BASE = os.path.abspath("curitiba_grass_pollen_outputs")
ROOT = os.path.join(BASE, "maps_export"); os.makedirs(ROOT, exist_ok=True)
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
print("outputs ->", ROOT, "| Earth Engine ready")

# %% [markdown]
# ## 1 · Municipal boundary (IBGE) and the MapBiomas collection
#
# Reads the IBGE municipal mesh from `raw/boundary/`, selects Curitiba (code 4106902), checks its area against the IBGE value
# (434.892 km², within 2%) and picks MapBiomas Collection 11, as `Land_cover_rasters_and_Table_S1_colab` does.

# %%
shp = sorted(glob.glob(os.path.join(BASE, "raw", "boundary", "*.shp")))
assert shp, f"put PR_Municipios_2024.shp (+ .shx .dbf .prj) in {os.path.join(BASE, 'raw', 'boundary')}"
import geopandas as gpd
g = gpd.read_file(shp[0]); col = next(c for c in g.columns if c.upper() in ("CD_MUN", "CD_GEOCMU", "GEOCODIGO"))
row = g[g[col].astype(str).str[:7] == MUNIC_IBGE7]; assert len(row) == 1
CURITIBA = ee.Geometry(row.to_crs(4326).geometry.iloc[0].__geo_interface__); boundary_source = os.path.basename(shp[0])
area_km2 = CURITIBA.area(maxError=1).getInfo() / 1e6
print(f"boundary: {boundary_source}; {area_km2:.1f} km² against IBGE {IBGE_AREA_KM2} ({100 * (area_km2 / IBGE_AREA_KM2 - 1):+.2f}%)")
assert abs(area_km2 / IBGE_AREA_KM2 - 1) <= AREA_TOL
MB_ALL = ee.ImageCollection("projects/mapbiomas-public/assets/brazil/lulc/v1")
yc = pd.DataFrame(MB_ALL.reduceColumns(ee.Reducer.toList(2), ["year", "collection_id"]).get("list").getInfo(), columns=["year", "collection_id"]).astype({"year": int})
cov = yc.groupby("collection_id").year.nunique(); CID = float(sorted(cov.index, key=lambda c: (cov[c], float(c)))[-1]); assert math.floor(CID) == 11, CID
MB = MB_ALL.filter(ee.Filter.eq("collection_id", CID))
def mapbiomas_year(y): return ee.Image(MB.filter(ee.Filter.eq("year", int(y))).first()).select("classification")
print("MapBiomas collection_id", CID)

# %% [markdown]
# ## 2 · Municipal rasters at the 10-year steps (30 m, IBGE clip)
#

# %%
have = {os.path.basename(p) for p in glob.glob(os.path.join(BASE, "raw", "mapbiomas_c11_curitiba_*_ibge.tif"))}
for y in sorted(set(MAP_YEARS) | set(ALSO_YEARS)):
    name = f"mapbiomas_c11_curitiba_{y}_ibge"
    if name + ".tif" in have: print("exists in raw/:", name); continue
    download_tif(mapbiomas_year(y).clip(CURITIBA).unmask(0), CURITIBA, name, 30, "MapBiomas Collection 11", "projects/mapbiomas-public/assets/brazil/lulc/v1", {"year": y, "boundary": boundary_source, "region": "municipality"}, "VERIFIED asset")

# %% [markdown]
# ## 3 · ESA WorldCover 10 m and MapBiomas 2024 around each sampler

# %%
WC = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")
for key in SITES:
    box = site_box(key)
    download_tif(WC.clip(box).unmask(0), box, f"worldcover_v200_2021_{key}_5km", 10, "ESA WorldCover 10 m v200 (2021)", "ESA/WorldCover/v200; Zanaga et al. 2022, doi 10.5281/zenodo.7254221", {"site": key, "half_km": HALF_KM}, "VERIFIED product page")
    download_tif(mapbiomas_year(2024).clip(box).unmask(0), box, f"mapbiomas_c11_2024_{key}_5km", 30, "MapBiomas Collection 11", "projects/mapbiomas-public/assets/brazil/lulc/v1", {"site": key, "half_km": HALF_KM, "year": 2024}, "VERIFIED asset")

# %% [markdown]
# ## 4 · The Sentinel-2 near-field classes of 2023/24 around each sampler (10 m)
#
# The rules of `Sentinel2_nearfield_greenness_colab`, section 2, for the Level-2A pollen year: EVI from B2, B4, B8 (× 10⁻⁴), pixels kept
# when the scene classification is 4, 5 or 7, scenes with less than 60% cloud; per-pixel 90th and 10th percentiles over the pollen
# year; candidates are not forest/wetland/mining/water in MapBiomas 2024 and not tree cover/water in WorldCover; vegetated when
# p90 ≥ 0.35; turf-like below an amplitude of 0.20, seasonal at or above it.

# %%
d0, d1, layer = PY
L2A = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterDate(d0, d1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX))
def evi_image(img):
    s = img.select(["B2", "B4", "B8"]).multiply(1e-4)
    evi = s.expression("2.5 * (NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1)", {"NIR": s.select("B8"), "RED": s.select("B4"), "BLUE": s.select("B2")}).rename("evi")
    scl = img.select("SCL"); good = scl.eq(SCL_KEEP[0])
    for c in SCL_KEEP[1:]: good = good.Or(scl.eq(c))
    return evi.updateMask(good).updateMask(evi.gt(-1).And(evi.lt(1.5)))
mb = mapbiomas_year(layer)
for key in SITES:
    box = site_box(key); col = L2A.filterBounds(box).map(evi_image)
    n = col.size().getInfo()
    p90 = col.reduce(ee.Reducer.percentile([90])).rename("p90"); p10 = col.reduce(ee.Reducer.percentile([10])).rename("p10"); amp = p90.subtract(p10)
    cand = mb.remap(list(EXCLUDE_MB), [0] * len(EXCLUDE_MB), 1).And(WC.remap(list(WC_LOWVEG), [1] * len(WC_LOWVEG), 0))
    veg = cand.And(p90.gte(VEG_P90))
    cls = ee.Image(0).where(veg.And(amp.lt(AMP_SPLIT)), 1).where(veg.And(amp.gte(AMP_SPLIT)), 2).rename("nearfield_class").toByte()
    params = {"site": key, "pollen_year": "2023/24", "scenes": n, "veg_p90": VEG_P90, "amp_split": AMP_SPLIT, "exclude_mb": EXCLUDE_MB, "wc_lowveg": WC_LOWVEG, "scl_keep": SCL_KEEP, "cloud_max": CLOUD_MAX, "mapbiomas_layer": layer}
    download_tif(cls.clip(box).unmask(0), box, f"s2_2023_24_nearfield_{key}_5km", 10, "Sentinel-2 L2A + MapBiomas C11 + WorldCover (DERIVED)", "COPERNICUS/S2_SR_HARMONIZED", params, "DERIVED")
    download_tif(p90.multiply(10000).toInt16().clip(box).unmask(0), box, f"s2_2023_24_p90evi_{key}_5km", 10, "Sentinel-2 L2A (DERIVED)", "COPERNICUS/S2_SR_HARMONIZED", dict(params, note="p90 EVI x 10000, int16"), "DERIVED")
print("done; provenance log:", PROV)
print("Copy the content of", ROOT, "into data/maps/rasters/ of the repository  (the municipal rasters beside the existing ones; the 5 km files as they are).")
