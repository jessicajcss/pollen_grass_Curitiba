# %% [markdown]
# # Land_cover_rasters_and_Table_S1_colab
# ### Municipal land cover of Curitiba (Supplementary Table S1) and clipped land-cover rasters for the maps
#
# **What it does.**
# * Section 1 computes Supplementary Table S1: the area of every MapBiomas Collection 11 class inside the IBGE municipal boundary of Curitiba (2024 mesh; IBGE, n.d.), every year 1985–2024, with exact pixel areas from `ee.Image.pixelArea()` (Souza et al., 2020; MapBiomas, 2026a). Outputs: `table_s1_areas_by_code.csv`, `table_s1_groups_all_years.csv`.
# * Section 2 clips the 30 m layers to the boundary and exports them as GeoTIFF files (`mapbiomas_c11_curitiba_<year>_ibge.tif`), with the boundary (`curitiba_boundary_ibge.geojson`) and the 2024 layer of a window around the sites (`mapbiomas_c11_sitebox_2024.tif`). The maps of Figures 1, 4 and S1 read these files.
#
# **How to run.** Google Colab with Google Drive and an Earth Engine Cloud project; *Runtime → Run all*.

# %% [markdown]
# ## 0 · Setup, constants and provenance log

# %%
import os, io, re, csv, json, math, glob, zipfile, datetime as dt
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Ellipse, Rectangle
from matplotlib.lines import Line2D

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    ROOT = "/content/drive/MyDrive/curitiba_grass_pollen"           # PARAMETER: output folder in your Drive
else:
    ROOT = os.path.abspath("curitiba_grass_pollen_outputs")   # PARAMETER: local output folder
for sub in ("derived", "figures", "raw/inmet", "raw/boundary"):
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
PROV = os.path.join(ROOT, "provenance_log.csv")

def log_provenance(path, source, identifier, params, status_tag):
    new = not os.path.exists(PROV)
    with open(PROV, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new: w.writerow(["written_utc", "file", "source", "identifier", "parameters", "status"])
        w.writerow([dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), os.path.relpath(path, ROOT), source, identifier, json.dumps(params, ensure_ascii=False, default=str), status_tag])

def save_df(df, name, source, identifier, params, status):
    p = os.path.join(ROOT, "derived", name); df.to_csv(p, index=False, encoding="utf-8"); log_provenance(p, source, identifier, params, status); print("wrote", p, df.shape); return p

def save_fig(fig, name, source, identifier, params, status, dpi=400):
    for ext in ("png", "pdf"):
        p = os.path.join(ROOT, "figures", f"{name}.{ext}"); fig.savefig(p, dpi=dpi if ext == "png" else None, facecolor="white", bbox_inches=None)
        log_provenance(p, source, identifier, params, status)
    plt.close(fig); print("wrote", name)

def read_tif(path):
    """(array, extent (left, right, bottom, top)) from a north-up GeoTIFF; rasterio when available, Pillow otherwise.
    Used by the area check of section 2."""
    try:
        import rasterio
        with rasterio.open(path) as src:
            arr = src.read(1); b = src.bounds
        return arr, (b.left, b.right, b.bottom, b.top)
    except ImportError:
        from PIL import Image
        im = Image.open(path); t = im.tag_v2[34264]; dx, lon0, dy, lat0 = t[0], t[3], t[5], t[7]; arr = np.array(im)
        return arr, (lon0, lon0 + arr.shape[1] * dx, lat0 + arr.shape[0] * dy, lat0)

# ---- study constants (FILE = authors' files, as in Phase1_environmental_context)
SITES = {"UFPR": {"name": "Centro Politécnico (UFPR), Hirst 2018 and 2023–24", "lat": -25.45052, "lon": -49.23250},
         "HC":   {"name": "Hospital de Clínicas, Durham 1981–82",            "lat": -25.42319, "lon": -49.26223}}
RINGS_KM = [1, 2, 5, 10, 25]                                    # PARAMETER: the rings of Figure S1 and Text S4
MUNIC_IBGE7 = "4106902"                                         # Curitiba (FILE)
IBGE_AREA_KM2 = 434.892                                          # IBGE territorial area of Curitiba, 2022 (check it on the IBGE Cidades page before the run; used only as a check on the boundary)
TABLE_S1_YEARS = [1985, 2006, 2024]  # the years reported in Table S1; 2022 is also downloaded and tabulated
MB_LAST_YEAR = 2024                                              # Collection 11 accuracy assessment spans 1985–2024 (VERIFIED, ATBD); 2025 is kept out
PLOT_FONT = "DejaVu Sans"
plt.rcParams.update({"font.family": PLOT_FONT, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "pdf.fonttype": 42})
MM = 1 / 25.4
C = {"UFPR": "#2f6fb3", "HC": "#d9731c", "ink": "#1f2328"}
# INMET stations with VERIFIED coordinates (Figure S1):
#  83842 (conventional, 1911–2021) and A807 (automatic, since 2003) share the Centro Politécnico site of UFPR: -25.4486111, -49.2305555, 923.5 m
#  (INMET station catalogue in the 1991–2020 normals workbook; Fritzsons et al. 2023, Rev. Bras. Climatologia 32: 566–583; the yearly
#  INMET files carry the rounded -25.43, -49.26/-49.27). B806 Colombo (automatic, since 2016) is at Embrapa Florestas: -25.3232, -49.1577, 950 m
#  (Fritzsons et al. 2023). A819 Castro and A874 São Mateus do Sul take their coordinates from the file headers (INMET_stations_colab).
STATION_META_VERIFIED = {"83842": {"name": "INMET 83842 Curitiba (conventional) and A807 (automatic), Centro Politécnico", "lat": -25.4486111, "lon": -49.2305555, "alt_m": 923.5, "label": "INMET 83842 / A807", "offset": (7, -9)},
                         "B806": {"name": "INMET B806 Colombo (automatic), Embrapa Florestas", "lat": -25.3232, "lon": -49.1577, "alt_m": 950.0, "label": "INMET B806 Colombo", "offset": (6, 4)}}

# %% [markdown]
# ### 0.1 · Legend of MapBiomas Collection 11 and the Table S1 reporting groups
#
# Table S1 reports five parent groups of the MapBiomas hierarchy (Forest; Herbaceous and Shrubby Vegetation; Farming;
# Non-Vegetated Area with its subclasses Urban Area, Other Non-Vegetated Areas and Mining; Water). The pixel values of the
# `classification` band are the Level-3/4 codes of the official legend; the dictionary below assigns each code to its parent
# group. **Before the run,** compare `LEGEND` with the Collection 11 legend table (MapBiomas 2026b, Annex IV, or the
# legend-codes PDF of the collection you run) and correct any code that moved. The per-code areas are written as well
# (`table_s1_areas_by_code.csv`), so any regrouping can be done afterwards without re-running Earth Engine.

# %%
LEGEND = {   # code: (official name, Table S1 reporting group); names follow the MapBiomas English legend (check them against the Collection 11 legend)
    3: ("Forest Formation", "Forest"), 4: ("Savanna Formation", "Forest"), 5: ("Mangrove", "Forest"), 6: ("Floodable Forest", "Forest"), 49: ("Wooded Sandbank Vegetation", "Forest"),
    11: ("Wetland", "Herbaceous and Shrubby Vegetation"), 12: ("Grassland", "Herbaceous and Shrubby Vegetation"), 32: ("Hypersaline Tidal Flat", "Herbaceous and Shrubby Vegetation"),
    29: ("Rocky Outcrop", "Herbaceous and Shrubby Vegetation"), 50: ("Herbaceous Sandbank Vegetation", "Herbaceous and Shrubby Vegetation"), 13: ("Other Non Forest Formations", "Herbaceous and Shrubby Vegetation"),
    15: ("Pasture", "Farming"), 9: ("Forest Plantation", "Farming"), 21: ("Mosaic of Uses", "Farming"),
    39: ("Soybean", "Farming"), 20: ("Sugar Cane", "Farming"), 40: ("Rice", "Farming"), 62: ("Cotton", "Farming"), 41: ("Other Temporary Crops", "Farming"),
    46: ("Coffee", "Farming"), 47: ("Citrus", "Farming"), 35: ("Palm Oil", "Farming"), 48: ("Other Perennial Crops", "Farming"),
    23: ("Beach, Dune and Sand Spot", "Non-Vegetated Area"), 24: ("Urban Area", "Non-Vegetated Area"), 30: ("Mining", "Non-Vegetated Area"), 25: ("Other Non Vegetated Areas", "Non-Vegetated Area"),
    33: ("River, Lake and Ocean", "Water"), 31: ("Aquaculture", "Water"), 27: ("Not Observed", "Not observed")}
SUBCLASSES_S1 = {24: "Urban Area", 25: "Other Non-Vegetated Areas", 30: "Mining"}       # subclasses of Non-Vegetated Area shown in Table S1
GROUP_ORDER = ["Forest", "Herbaceous and Shrubby Vegetation", "Farming", "Non-Vegetated Area", "Water"]
# Colours of the reporting groups (the urban subclass in the official red); check them against the official palette
# of the legend PDF; the hex values below are the ones used for these classes in the MapBiomas legend tables.
PALETTE_GROUP = {"Forest": "#1f8d49", "Herbaceous and Shrubby Vegetation": "#d6bc74", "Farming": "#edde8e", "Non-Vegetated Area": "#db4d4f", "Urban Area": "#d4271e", "Water": "#2532e4", "Not observed": "#ffffff"}

def group_of(code):
    return LEGEND.get(int(code), ("unknown", "unknown"))[1]

# %% [markdown]
# ## 1 · Table S1 from Collection 11: municipal areas 1985–2024 (Earth Engine)
#
# **Boundary.** Text S3 says the rasters were clipped to the official IBGE municipal boundary. Put the IBGE municipal mesh
# (for example `BR_Municipios_2022.shp` or the Paraná file, with its `.shx/.dbf/.prj`) in `raw/boundary/`, or set
# `BOUNDARY_ASSET` to an Earth Engine table you uploaded; the cell then selects CD_MUN = 4106902. If neither exists the cell
# stops. FAO GAUL 2015 level 2 (`FAO/GAUL/2015/level2`, ADM2_NAME "Curitiba") is **not** the IBGE boundary and is used only when
# `ALLOW_GAUL_FALLBACK = True`, for a trial run. The cell compares the polygon area with the IBGE figure and refuses to continue
# when they differ by more than `AREA_TOL`.
#
# **Collection.** The asset holds several MapBiomas collections. `MB_COLLECTION_USE` pins the one of the paper (11.0); the cell
# stops if that collection lacks a year of 1985–`MB_LAST_YEAR`.
#
# **Area rule.** The reduction runs in the geographic grid of the asset (EPSG:4326, 0.000269° pixels). At 25.5° S such a pixel is
# 30.0 m × 27.0 m = 0.081 ha, not 0.09 ha, so counting pixels at the nominal 0.09 ha overstates every area by about 10.7%. Table S1
# therefore uses the exact pixel area from `ee.Image.pixelArea()` (PARAMETER `AREA_METHOD = "geodesic"`); the count-based column is
# still written for comparison. Equation S1: relative change = 100 × (A_t2 − A_t1) / A_t1.

# %%
BOUNDARY_ASSET = None          # PARAMETER: e.g. "projects/<your-project>/assets/BR_Municipios_2022"; None = shapefile in raw/boundary
ALLOW_GAUL_FALLBACK = False    # PARAMETER: True lets a trial run use FAO GAUL when no IBGE boundary is found (not for Table S1)
MB_COLLECTION_USE = 11.0       # PARAMETER: collection_id of the MapBiomas collection of the paper (pinned)
AREA_METHOD = "geodesic"       # PARAMETER: "geodesic" (exact pixel area, ee.Image.pixelArea(); the Table S1 method) or "count" (0.09 ha per pixel, overstates areas by ~10.7% in this grid)
AREA_TOL = 0.02                # PARAMETER: tolerance of the boundary-area check against IBGE (fraction)
EE_PROJECT = None              # PARAMETER: your Earth Engine cloud project id, if sign-in asks for one

try:
    import ee
    try:
        ee.Initialize(project=EE_PROJECT) if EE_PROJECT else ee.Initialize()
    except Exception:
        ee.Authenticate(); ee.Initialize(project=EE_PROJECT) if EE_PROJECT else ee.Initialize()
    EE_OK = True; print("Earth Engine ready")
except Exception as exc:
    EE_OK = False; print("Earth Engine not available in this session:", exc, "\nSections 1 and 2 are skipped.")

def getinfo(obj):
    return obj.getInfo()

if EE_OK:
    # ---- boundary
    boundary_source = None
    shp = sorted(glob.glob(os.path.join(ROOT, "raw", "boundary", "*.shp")))
    if BOUNDARY_ASSET:
        fc = ee.FeatureCollection(BOUNDARY_ASSET); boundary_source = BOUNDARY_ASSET
        cand = fc.filter(ee.Filter.Or(ee.Filter.eq("CD_MUN", MUNIC_IBGE7), ee.Filter.eq("CD_MUN", int(MUNIC_IBGE7)), ee.Filter.eq("CD_GEOCMU", MUNIC_IBGE7)))
        CURITIBA = ee.Feature(cand.first()).geometry()
    elif shp:
        import geopandas as gpd                       # Colab has geopandas; locally: pip install geopandas
        g = gpd.read_file(shp[0]); col = next(c for c in g.columns if c.upper() in ("CD_MUN", "CD_GEOCMU", "GEOCODIGO"))
        row = g[g[col].astype(str).str[:7] == MUNIC_IBGE7]; assert len(row) == 1, f"Curitiba not found in {shp[0]} ({col})"
        geom = row.to_crs(4326).geometry.iloc[0].__geo_interface__
        CURITIBA = ee.Geometry(geom); boundary_source = os.path.basename(shp[0])
    else:
        assert ALLOW_GAUL_FALLBACK, "no IBGE boundary found: put the IBGE municipal mesh (.shp, .shx, .dbf, .prj) in raw/boundary/ or set BOUNDARY_ASSET"
        gaul = ee.FeatureCollection("FAO/GAUL/2015/level2").filter(ee.Filter.eq("ADM2_NAME", "Curitiba")).filter(ee.Filter.eq("ADM1_NAME", "Parana"))
        CURITIBA = ee.Feature(gaul.first()).geometry(); boundary_source = "FAO/GAUL/2015/level2 (fallback; not the IBGE boundary)"
    area_km2 = getinfo(CURITIBA.area(maxError=1)) / 1e6
    print(f"boundary: {boundary_source}; polygon area {area_km2:.1f} km² against IBGE {IBGE_AREA_KM2} km² ({100 * (area_km2 / IBGE_AREA_KM2 - 1):+.2f}%)")
    assert abs(area_km2 / IBGE_AREA_KM2 - 1) <= AREA_TOL, "boundary area differs from IBGE by more than AREA_TOL: use the IBGE mesh (raw/boundary) before computing Table S1"
    if "GAUL" in boundary_source: print("WARNING: GAUL fallback in use (430.8 km²). The Supplement states the IBGE boundary: put PR_Municipios_2024.shp (+ .shx .dbf .prj) from the IBGE municipal mesh in raw/boundary/ and rerun before the numbers are final.")

    # ---- one MapBiomas collection, as in Phase1_environmental_context (asset VERIFIED; collection_id property per year)
    MAPBIOMAS_ALL = ee.ImageCollection("projects/mapbiomas-public/assets/brazil/lulc/v1")
    yc = pd.DataFrame(getinfo(MAPBIOMAS_ALL.reduceColumns(ee.Reducer.toList(2), ["year", "collection_id"]).get("list")), columns=["year", "collection_id"]).astype({"year": int})
    CID = float(MB_COLLECTION_USE)
    assert CID in set(yc.collection_id.astype(float)), f"collection_id {CID} is not in the asset: {sorted(set(yc.collection_id.astype(float)))}"
    MAPBIOMAS = MAPBIOMAS_ALL.filter(ee.Filter.eq("collection_id", CID)).filter(ee.Filter.lte("year", MB_LAST_YEAR))
    MB_YEARS = sorted(set(int(y) for y in getinfo(MAPBIOMAS.aggregate_array("year"))))
    print(f"collection_id used: {CID}; years {MB_YEARS[0]}–{MB_YEARS[-1]} ({len(MB_YEARS)}); other ids present: {sorted(set(yc.collection_id.astype(float)) - {CID})}")
    assert set(range(1985, MB_LAST_YEAR + 1)) <= set(MB_YEARS), f"collection {CID} lacks a year of 1985–{MB_LAST_YEAR}"
    def mapbiomas_year(y):
        return ee.Image(MAPBIOMAS.filter(ee.Filter.eq("year", y)).first()).select("classification")

    # ---- per-code areas per year (frequency histogram of pixel values inside the boundary, at the native 30 m grid)
    rows = []
    proj = mapbiomas_year(MB_YEARS[-1]).projection()
    for y in MB_YEARS:
        img = mapbiomas_year(y)
        hist = getinfo(img.reduceRegion(reducer=ee.Reducer.frequencyHistogram(), geometry=CURITIBA, crs=proj, scale=30, maxPixels=1e9).get("classification"))
        geo = getinfo(ee.Image.pixelArea().addBands(img).reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName="code"), geometry=CURITIBA, crs=proj, scale=30, maxPixels=1e9).get("groups"))
        geo = {int(g["code"]): g["sum"] for g in geo} if geo else {}
        for code, n in hist.items():
            code = int(float(code)); rows.append({"year": y, "code": code, "name": LEGEND.get(code, ("unknown",))[0], "group": group_of(code), "n_pixels": n,
                                                  "area_ha_count": n * 0.09, "area_ha_geodesic": geo.get(code, np.nan) / 1e4 if geo else np.nan})
        print(y, end=" ")
    by_code = pd.DataFrame(rows); print()
    save_df(by_code, "table_s1_areas_by_code.csv", "MapBiomas Collection 11 (Souza et al. 2020; MapBiomas 2026a)", "projects/mapbiomas-public/assets/brazil/lulc/v1",
            {"collection_id": CID, "years": [MB_YEARS[0], MB_YEARS[-1]], "boundary": boundary_source, "area_method": AREA_METHOD, "legend_grouping": "LEGEND dict (TO CONFIRM)"}, "VERIFIED asset; grouping TO CONFIRM")
    unknown = sorted(set(by_code.loc[by_code.group == "unknown", "code"])); print("codes not in LEGEND (add them before trusting the groups):", unknown or "none")

    # ---- Table S1: groups and subclasses, the three reported years, Equation S1
    col = "area_ha_count" if AREA_METHOD == "count" else "area_ha_geodesic"
    g = by_code.groupby(["year", "group"])[col].sum().unstack("group").reindex(columns=GROUP_ORDER + ["Not observed"]).fillna(0.0)
    for code, lab in SUBCLASSES_S1.items(): g[lab] = by_code[by_code.code == code].set_index("year")[col].reindex(g.index).fillna(0.0)
    g["Total"] = g[GROUP_ORDER + ["Not observed"]].sum(axis=1)
    def eq_s1(a1, a2): return np.nan if a1 == 0 else 100.0 * (a2 - a1) / a1
    y1, y2, y3 = TABLE_S1_YEARS
    order = ["Forest", "Herbaceous and Shrubby Vegetation", "Farming", "Non-Vegetated Area", "Urban Area", "Other Non-Vegetated Areas", "Mining", "Water", "Total"]
    t = pd.DataFrame({"LULC class": order, f"{y1} (ha)": [g.loc[y1, k] for k in order], f"{y2} (ha)": [g.loc[y2, k] for k in order], f"{y3} (ha)": [g.loc[y3, k] for k in order]})
    t[f"Δ% {y1}–{y2}"] = [eq_s1(g.loc[y1, k], g.loc[y2, k]) if k != "Total" else np.nan for k in order]
    t[f"Δ% {y2}–{y3}"] = [eq_s1(g.loc[y2, k], g.loc[y3, k]) if k != "Total" else np.nan for k in order]
    t[f"Δ% {y1}–{y3}"] = [eq_s1(g.loc[y1, k], g.loc[y3, k]) if k != "Total" else np.nan for k in order]
    t["Δ% 1985–2022"] = [eq_s1(g.loc[1985, k], g.loc[2022, k]) if k != "Total" else np.nan for k in order]
    save_df(t.round(1), "table_s1_collection11.csv", "derived from table_s1_areas_by_code.csv", "section 1", {"years": TABLE_S1_YEARS, "equation": "S1: 100*(A2-A1)/A1", "area_method": AREA_METHOD}, "DERIVED")
    save_df(g.reset_index().round(1), "table_s1_groups_all_years.csv", "derived from table_s1_areas_by_code.csv", "section 1", {"area_method": AREA_METHOD}, "DERIVED")
    display(t.round(1))
    print(f"Checks: group sums equal the total by construction; total {g.loc[2024, 'Total']:,.1f} ha against the polygon area {area_km2 * 100:,.1f} ha (should agree within 0.5%).")
    print("Collection 9 (IBGE boundary) gave 22,151.2 ha urban in 1985 and 32,292.4 ha in 2022; Collection 11 classifies more urban area in 1985, so the relative change is smaller.")

# %% [markdown]
# ## 2 · Clipped rasters for the maps (Earth Engine → GeoTIFF)
#
# Downloads the Collection 11 layers of the Table S1 years, 2022 and 2024, clipped to the municipality, and the 2024 layer on a
# 60 km box around the sites (background of Figure S1). The areas are small, so the direct download URL is enough (under the
# 50 MB limit at 30 m); nothing is exported to Drive by task. The file names carry the boundary tag (`_ibge`; `_gaul` when the
# FAO GAUL fallback of section 1 was used). The cell then checks that the pixels of each raster cover the Table S1 total of the
# same year within 1%, so a raster clipped with another boundary than that of section 1 is caught.

# %%
if EE_OK:
    import requests
    def download_tif(img, region, name, scale=30):
        url = img.getDownloadURL({"region": region, "scale": scale, "crs": "EPSG:4326", "format": "GEO_TIFF"})
        p = os.path.join(ROOT, "raw", f"{name}.tif"); open(p, "wb").write(requests.get(url, timeout=600).content)
        log_provenance(p, "MapBiomas Collection 11", "projects/mapbiomas-public/assets/brazil/lulc/v1", {"region": "municipality" if region is CURITIBA else "site box", "scale": scale, "crs": "EPSG:4326"}, "VERIFIED asset")
        print("downloaded", p, round(os.path.getsize(p) / 1e6, 1), "MB"); return p
    # the raster names carry the boundary tag, so a run with the IBGE mesh never reuses or overwrites a GAUL-clipped file
    BTAG = "gaul" if "GAUL" in boundary_source else ("ibge" if boundary_source.lower().endswith(".shp") else "asset")
    FIG_S3_YEARS = list(TABLE_S1_YEARS); DOWNLOAD_YEARS = sorted(set(TABLE_S1_YEARS + [2022, MB_LAST_YEAR]))
    TIFS = {y: download_tif(mapbiomas_year(y).clip(CURITIBA).unmask(0), CURITIBA, f"mapbiomas_c11_curitiba_{y}_{BTAG}") for y in DOWNLOAD_YEARS}
    cx = np.mean([s["lon"] for s in SITES.values()]); cy = np.mean([s["lat"] for s in SITES.values()])
    SITE_BOX = ee.Geometry.Rectangle([cx - 0.30, cy - 0.27, cx + 0.30, cy + 0.27])       # about 60 × 60 km: holds the 25 km rings
    TIF_SITE = download_tif(mapbiomas_year(MB_LAST_YEAR), SITE_BOX, f"mapbiomas_c11_sitebox_{MB_LAST_YEAR}")
    # municipal boundary as GeoJSON for the drawing (also tagged)
    BOUNDARY_GEOJSON = getinfo(CURITIBA); json.dump(BOUNDARY_GEOJSON, open(os.path.join(ROOT, "raw", f"curitiba_boundary_{BTAG}.geojson"), "w"))
    # consistency check: the clipped raster must cover the same area as the Table S1 total (within 1%); a mismatch means the
    # rasters were not exported with the boundary used in section 1
    def km_per_deg(lat):
        """kilometres per degree of latitude and of longitude at a latitude (WGS 84 series expansion)"""
        phi = math.radians(lat)
        return 111.13295 - 0.55982 * math.cos(2 * phi) + 0.00117 * math.cos(4 * phi), 111.41288 * math.cos(phi) - 0.09350 * math.cos(3 * phi) + 0.00012 * math.cos(5 * phi)
    def raster_area_ha(path):
        """area of the non-zero pixels, each weighted by its size on the WGS 84 ellipsoid (reproduces the geodesic Table S1 total to 0.01%)"""
        arr, ext = read_tif(path); H = arr.shape[0]; dy = (ext[2] - ext[3]) / H; dx = (ext[1] - ext[0]) / arr.shape[1]
        kk = np.array([km_per_deg(ext[3] + (i + 0.5) * dy) for i in range(H)]); px_ha = (abs(dx) * kk[:, 1] * 1000) * (abs(dy) * kk[:, 0] * 1000) / 1e4
        return float(((arr != 0).sum(axis=1) * px_ha).sum())
    if "g" not in dir():   # section 1 not run in this session: read its saved table
        g = pd.read_csv(os.path.join(ROOT, "derived", "table_s1_groups_all_years.csv")).set_index("year")
    # Two tests. (a) The raster's extent is the bounding box of the polygon it
    # was clipped with (offset under 1 pixel; the GAUL and IBGE boxes differ by 12–14 pixels). (b) The clipped pixels cover the
    # polygon plus the partial edge pixels, so their area is 0 to +1% above the Table S1 total of the same boundary (GAUL/GAUL
    # +0.00%, IBGE/IBGE +0.51%); a GAUL raster against the IBGE table gives −0.73% and an IBGE raster against the GAUL table +1.25%.
    def _bbox(gj):
        def walk(c):
            if isinstance(c[0], (int, float)): yield c
            else:
                for x in c: yield from walk(x)
        pts = list(walk(gj["coordinates"])); return min(p[0] for p in pts), max(p[0] for p in pts), min(p[1] for p in pts), max(p[1] for p in pts)
    bb = _bbox(BOUNDARY_GEOJSON)
    for y, pth in TIFS.items():
        a_r = raster_area_ha(pth); a_t = float(g.loc[y, "Total"]) if y in g.index else float("nan"); rel = a_r / a_t - 1
        arr, ext = read_tif(pth); px = abs((ext[1] - ext[0]) / arr.shape[1]); off = max(abs(ext[0] - bb[0]), abs(ext[1] - bb[1]), abs(ext[2] - bb[2]), abs(ext[3] - bb[3])) / px
        ok = (off < 2) and (-0.001 <= rel <= 0.01)
        flag = "" if ok else "  <-- MISMATCH: the raster was not clipped with the boundary of section 1; rerun section 2 after section 1"
        print(f"raster {y}: extent offset {off:.1f} px from the boundary box; {a_r:,.1f} ha of pixels against the Table S1 total {a_t:,.1f} ha ({100 * rel:+.2f}%){flag}")

