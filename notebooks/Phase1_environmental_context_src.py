# %% [markdown]
# Phase1_environmental_context · version 2.4
# ### The environmental context of the Curitiba grass-pollen campaigns
#
# **What this notebook does.** It describes the land, the greenness of the grass, the weather and the air around the two pollen
# samplers of the study, with open satellite and station data processed in Google Earth Engine (Gorelick et al., 2017). It produces
# every environmental table and figure input of the manuscript and the Supplement (Supplementary Text S4).
#
# | section | question | data |
# |---|---|---|
# | S5 | How much grassland, pasture and mosaic of uses surrounded each sampler, 1985–2024? | MapBiomas Collection 11, 30 m |
# | S6, S6.1 | When did the grass-dominated land green up, peak and dry out, 2000–2024? | MODIS MOD13Q1 EVI, 250 m |
# | S7 | What does the official MODIS phenology product say? | MODIS MCD12Q2, 500 m |
# | S8 | How green was the land near the Hirst sampler in the campaign years? | Sentinel-2, 10 m |
# | S9, S9.5 | Were the campaign years warm, cold, wet or dry? How much heat had built up by spring? | ERA5-Land; INMET station A807 |
# | S10 | How much rain fell in each season? | CHIRPS v2.0 |
# | S11 | Which ENSO phase was each campaign spring in? | Relative Oceanic Niño Index (RONI) |
# | S12 | What can be said about 1981–1982? | GIMMS NDVI3g; Landsat MSS scene inventory |
# | S13, S13.1 | What was the air like? | Sentinel-5P TROPOMI NO₂; SISAM (CAMS reanalysis) |
# | S15, S16 | One table per campaign; automatic checks | all of the above |
#
# **What it does not do.** It estimates no pollen–environment effect. Twelve monthly means per campaign cannot support one.
#
# **How to run.** Open the notebook in Google Colab, sign in to Google Drive and Earth Engine, set `EE_PROJECT` in S2, put the
# input files listed in S1 into `raw/`, then choose *Runtime → Run all*. Typical run time: 40–70 minutes.
# The outputs go to `phase1_outputs_v2_4/derived/` (tables), `figures/` and `provenance_log.csv` (one row per file written,
# with its source, identifier, parameters and status tag).
#
# **Status tags in the provenance log.** FILE = authors' files; VERIFIED = read on the product page or in the paper;
# PARAMETER = an analyst's choice, reported with the result; DERIVED = computed here.

# %% [markdown]
# ## S1 · Setup: packages, Google Drive folder, provenance log
#
# Inputs placed by the user in `raw/` (inside the Drive folder `DD`):
# * `raw/inmet/`: the yearly zip files of the INMET automatic stations, 2003–2024 ("Dados Históricos Anuais"; INMET, n.d.-b).
# * `raw/sisam/`: the SISAM exports for the municipality of Curitiba (Palmeira et al., 2019).
# * `raw/boundary/`: the IBGE municipal mesh of 2024 (IBGE, n.d.).
#
# A run never overwrites an earlier one: if the output folder already holds a finished run, the notebook stops.
# Every input is checked by `require()`; a failed check stops the run and is written to `RUN_CHECKS.csv`.

# %%
import sys, subprocess
pkgs = ["earthengine-api>=1.4", "geopandas", "shapely", "pyproj", "statsmodels", "openpyxl", "geopy"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)

# %%
import os, sys, io, json, math, glob, re, time, zipfile, unicodedata, datetime as dt, textwrap, urllib.request
import numpy as np, pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import stats, signal
try:
    display
except NameError:               # plain Python (not IPython): fall back to print
    display = print

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    DD = "/content/drive/MyDrive/curitiba_grass_pollen"   # <- change if your Drive copy lives elsewhere
else:
    DD = os.environ.get("DD", os.path.abspath("./data_digging"))
RAW_IN = os.path.join(DD, "phase1_outputs", "raw")  # the input files placed by the authors (INMET and SISAM zips, IBGE mesh)
P1 = os.path.join(DD, "phase1_outputs_v2_4")  # every output goes to its own folder; a finished run is never overwritten
if os.path.exists(os.path.join(P1, "derived", "RUN_CHECKS.csv")):
    raise RuntimeError(f"{P1} already holds a finished run. Rename that folder before running again: nothing is overwritten.")
for sub in ("raw/enso", "derived", "figures", "boundaries"):
    os.makedirs(os.path.join(P1, sub), exist_ok=True)
for sub in ("inmet", "sisam"):
    os.makedirs(os.path.join(RAW_IN, sub), exist_ok=True)
PROV = os.path.join(P1, "provenance_log.csv")
REQUIRED = []  # fail-closed input checks, written to RUN_CHECKS.csv by S16
def require(ok, what):
    """Record an input check and stop the run when it fails."""
    REQUIRED.append({"check": what, "result": "PASS" if ok else "FAIL", "detail": "input check (the run stops on FAIL)"})
    if not ok:
        raise RuntimeError("input check failed: " + what)

def log_provenance(path, source, identifier, params, status_tag):
    """One row per file written: the record behind every table and figure."""
    row = pd.DataFrame([{"timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                         "file": os.path.relpath(path, P1), "source": source, "identifier": identifier,
                         "parameters": json.dumps(params, ensure_ascii=False, default=str), "status_tag": status_tag}])
    row.to_csv(PROV, mode="a", index=False, header=not os.path.exists(PROV))

def save_df(df, name, source, identifier, params, status):
    p = os.path.join(P1, "derived", name); df.to_csv(p, index=False)
    log_provenance(p, source, identifier, params, status); return p

def _norm(s):
    """Upper-case, accent-free text for header and name matching (INMET and SISAM files mix accents across years)."""
    return "".join(ch for ch in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(ch)).upper().strip()

def save_fig(name, dpi=150):
    p = os.path.join(P1, "figures", name); plt.tight_layout(); plt.savefig(p, dpi=dpi); plt.show()
    return p

print("Outputs go to:", P1)

# %% [markdown]
# ## S2 · Study constants
#
# * **Sites.** Hirst sampler, roof of the Centro Politécnico Administration Building (25.4505° S, 49.2325° W; 25 m above ground;
#   2018 and 2023–2024). Durham sampler, 16th-floor terrace of the Hospital de Clínicas (25.4232° S, 49.2622° W; 1981–1982).
#   Coordinates supplied by the author team. In the code, `UFPR` is the Hirst site and `HC` the Durham site.
# * **Pollen year.** 1 July to 30 June, so that the spring season stays in one year.
# * **Reference climate.** 1991–2020, the WMO standard normal; 1961–1990 as a second reference for 1981–1982.
# * **Rings.** Earth Engine buffers of 1, 2, 5, 10 and 25 km and the 10–25 km annulus, each drawn within 1 m of the true circle
#   (`BUFFER_MAX_ERROR_M`; Google, n.d.-a).
# * **Grass-dominated pixel.** A MODIS pixel counts as grass-dominated when grassland, pasture and mosaic of uses cover at least
#   half of its area in the 30 m MapBiomas layer (`MASK_SHARE_MIN`; Khwarahm et al., 2017; Zhang et al., 2017); 25% and 75% are a
#   sensitivity test (`MASK_SHARE_SENS`; Löw and Duveiller, 2014).
# * **MCD12Q2 quality.** Pixel-years of best or good overall quality (`MCD_QA_MAX`; Gray et al., 2022).

# %%
EE_PROJECT = os.environ.get("EE_PROJECT", "")        # <- your Earth Engine Cloud project id, e.g. "ee-yourname" (required by current GEE accounts)

HC_LATLON = (-25.42319437931897, -49.262227828568534)  # Hospital de Clínicas terrace, supplied by the author team (FILE); set to None to geocode the address instead
HC_ADDRESS = "Rua General Carneiro, 181, Curitiba, Paraná, Brasil"     # VERIFIED street address of the Complexo HC-UFPR (gov.br)
CITY_POINT = (-(25 + 26/60), -(49 + 16/60))                            # manuscript Study-site paragraph, 25°26′ S 49°16′ W (FILE)

SITES = {
    # name: dict(lat, lon, height_m, instrument, status)
    "CP_rooftop_2018_2324": dict(lat=-25.45052412043306, lon=-49.23249871191231, height_m=25.0,
                                 instrument="Hirst volumetric, grains m-3; Administration Building rooftop, Centro Politécnico (UFPR)",
                                 status="FILE: coordinate supplied by the author team"),
    "HC_terrace_1981_82":   dict(lat=None, lon=None, height_m=None,
                                 instrument="Durham gravimetric, grains cm-2 per 24 h; 16th-floor terrace, Hospital de Clínicas (UFPR)",
                                 status="set in the next cell (FILE when HC_LATLON is given)"),
}
CAMPAIGNS = {   # name: (start, end, site, pollen-year label)
    "durham_1981_82": ("1981-08-01", "1982-07-31", "HC_terrace_1981_82", "1981/82"),
    "hirst_2018":     ("2018-01-01", "2018-12-31", "CP_rooftop_2018_2324", "2017/18 and 2018/19"),
    "hirst_2023_24":  ("2023-08-01", "2024-07-31", "CP_rooftop_2018_2324", "2023/24"),
}
REF_START, REF_END = 1991, 2020                       # reference (normal) period, inclusive (WMO climatological standard normal)
ALT_REF = (1961, 1990)  # second reference: WMO fixed period for long-term change (WMO-No. 1203, 2017); used in S9 for 1981/82
ERA_LONG_START = 1961                                 # first year of the long ERA5-Land monthly series (asset starts 1950)
BUFFERS_KM = [1, 2, 5, 10, 25]                        # PARAMETER
MIN_PIX = 10                                          # PARAMETER (S6): a MODIS series needs ≥ 10 valid 250 m pixels (≈ 0.6 km²) per composite to count as a landscape mean
SNR_MIN = 3.0                                         # PARAMETER (S6): a greenness cycle must have amplitude ≥ SNR_MIN × the series' residual noise (SD of raw − smoothed)
MIN_PIX_500 = 10  # PARAMETER (S7): MCD12Q2 medians need ≥ 10 masked 500 m pixels
MB_COLLECTION_USE = 11.0  # S5: MapBiomas Collection 11.0, pinned; the run stops if a year of 1985–MB_LAST_YEAR is missing
MB_LAST_YEAR = 2024                                   # S5: last MapBiomas year used (Collection 11 accuracy was assessed for 1985–2024; the 2025 layer is kept out of trends by default)
BUFFER_MAX_ERROR_M = 1.0  # S4: maximum departure of the ring polygons from the circle, metres
MASK_SHARE_MIN = 0.50  # S6/S7 PARAMETER: a MODIS pixel is grass-dominated when >= 50 % of its area is grass-dominated in the 30 m layer
MASK_SHARE_SENS = (0.25, 0.75)  # S6.1 PARAMETER: thresholds of the sensitivity test
MCD_QA_MAX = 1  # S7 PARAMETER: MCD12Q2 QA_Overall_1 kept at 0 (best) and 1 (good)
MUNIC_IBGE7 = "4106902"                               # Curitiba, 7-digit IBGE code (6-digit 410690 in SIH MUNIC_RES; FILE)
POLLEN_YEAR_START_MONTH = 7                           # July–June pollen year

def pollen_year(ts):
    """Label a timestamp with its July–June pollen year (e.g. 2023-09 -> '2023/24')."""
    ts = pd.Timestamp(ts); y = ts.year if ts.month >= POLLEN_YEAR_START_MONTH else ts.year - 1
    return f"{y}/{str(y + 1)[-2:]}"

def season_pollen_year(ts):
    """Pollen year to which a month belongs in the seasonal windows: as pollen_year(), except June, which opens the June–August
    pre-season window of the NEXT pollen year. So JJA of 1981/82 is June–August 1981; SON, DJF and MAM fall inside the pollen year."""
    ts = pd.Timestamp(ts)
    return pollen_year(ts + pd.DateOffset(months=1)) if ts.month == 6 else pollen_year(ts)

def pollen_year_day(ts):
    """Days since 1 July of the timestamp's pollen year (0 = 1 Jul … 364/365 = 30 Jun). Plotting on this axis keeps a
    July–June season as one unbroken line; plotting on calendar day-of-year wraps December into January."""
    ts = pd.Timestamp(ts); y0 = int(pollen_year(ts)[:4])
    return (ts - pd.Timestamp(y0, POLLEN_YEAR_START_MONTH, 1)).days

PY_MONTH_TICKS = [(pd.Timestamp(2001, m, 1) - pd.Timestamp(2001, 7, 1)).days % 365 for m in (7, 8, 9, 10, 11, 12, 1, 2, 3, 4, 5, 6)]
PY_MONTH_LABELS = ["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]
def pollen_year_axis(ax):
    ax.set_xticks(PY_MONTH_TICKS); ax.set_xticklabels(PY_MONTH_LABELS); ax.set_xlim(-5, 370); ax.set_xlabel("month of the July–June pollen year")

CAMPAIGN_PY = {"durham_1981_82": ["1981/82"], "hirst_2018": ["2017/18", "2018/19"], "hirst_2023_24": ["2023/24"]}
CP, HC = "CP_rooftop_2018_2324", "HC_terrace_1981_82"
SITE_LIST = [CP, HC]
SITE_SHORT = {CP: "UFPR", HC: "HC"}

# %% [markdown]
# ### S2.1 · Distance between the two sites
#
# Checks the coordinate of the Hospital de Clínicas terrace and the distance between the samplers (4.26 km).

# %%
def haversine_km(a, b):
    la1, lo1, la2, lo2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))

if HC_LATLON:
    hc_lat, hc_lon = HC_LATLON; hc_status = "FILE: terrace coordinate supplied by the author team"
else:
    hc_lat = hc_lon = None
    try:
        from geopy.geocoders import Nominatim
        loc = Nominatim(user_agent="curitiba_grass_pollen", timeout=20).geocode(HC_ADDRESS, addressdetails=True)
        if loc is not None:
            hc_lat, hc_lon = loc.latitude, loc.longitude
            hc_status = f"GEOCODED (OSM Nominatim) from '{HC_ADDRESS}': {loc.address}"
    except Exception as exc:
        print("Geocoding failed:", exc)
    if hc_lat is None:
        hc_lat, hc_lon = CITY_POINT; hc_status = "PLACEHOLDER: manuscript city-level point 25°26′S 49°16′W"
SITES[HC].update(lat=hc_lat, lon=hc_lon, status=hc_status)
print(f"HC terrace point: {hc_lat:.5f}, {hc_lon:.5f}  [{hc_status}]")
print(f"distance HC point ↔ manuscript city point: {haversine_km((hc_lat, hc_lon), CITY_POINT):.2f} km")
print(f"distance HC ↔ UFPR Hirst site: {haversine_km((hc_lat, hc_lon), (SITES[CP]['lat'], SITES[CP]['lon'])):.2f} km")
sites_df = pd.DataFrame(SITES).T; display(sites_df)
sites_df.reset_index().rename(columns={"index": "site"}).to_csv(os.path.join(P1, "derived", "sites_used.csv"), index=False)
log_provenance(os.path.join(P1, "derived", "sites_used.csv"), "site coordinates", "S2", {"HC_ADDRESS": HC_ADDRESS, "CITY_POINT": CITY_POINT}, "see status column")

# %% [markdown]
# ## S3 · The pollen series used to mark the pollen months on the environmental plots
#
# Monthly means of 2023–2024 (campaign file), monthly means of 2018 read from Figure 20 of Camargo (2019), and the 1981–1982
# half-month deposition read from Figure 6 of Azevedo Junior (2024). They are drawn on top of the environmental series only.

# %%
tidy_path = os.path.join(DD, "data_in", "pollen_health_monthly_tidy.csv")
M = list(range(1, 13))
h24 = [5.0, 4.4, 6.1, 2.8, 1.9, 2.4, 2.2, 6.0, 7.8, 5.1, 4.6, 2.5]
h18 = [6, 10, 8, 5, 1, 1, 1, 5, 6, 4, 3, 1]
durham_semi = [33, 26, 11, 31, 38, 16, 12, 3, 1, 2, 9, 0, 0, 0, 0, 0, 2, 5, 0, 9, 29, 114, 37, 29]   # Jan-1st half … Dec-2nd half
if os.path.exists(tidy_path):
    tidy = pd.read_csv(tidy_path)
else:
    ym24 = [f"2024-{m:02d}" if m <= 7 else f"2023-{m:02d}" for m in M]
    tidy = pd.concat([
        pd.DataFrame({"campaign": "hirst_2023_24", "year_month": ym24, "month": M, "value": h24, "unit": "grains m-3 monthly mean", "status": "FILE"}),
        pd.DataFrame({"campaign": "hirst_2018", "year_month": [f"2018-{m:02d}" for m in M], "month": M, "value": h18, "unit": "grains m-3 monthly mean (rounded)", "status": "FIGURE: Camargo 2019 Fig. 20"}),
    ])
tidy["value"] = pd.to_numeric(tidy["value"], errors="coerce")
tidy["date"] = pd.to_datetime(tidy["year_month"].astype(str) + "-01")
durham = pd.DataFrame({"date": [pd.Timestamp(1981 if m >= 8 else 1982, m, 1 if h == 0 else 16) for m in M for h in (0, 1)],
                       "value": [durham_semi[2 * (m - 1) + h] for m in M for h in (0, 1)]}).sort_values("date").reset_index(drop=True)
pollen_monthly = {c: tidy[tidy.campaign == c][["date", "value"]].sort_values("date") for c in ("hirst_2018", "hirst_2023_24")}
pollen_monthly["durham_1981_82"] = durham
print({k: len(v) for k, v in pollen_monthly.items()})

# %% [markdown]
# ## S4 · Earth Engine sign-in and areas of interest
#
# Current Earth Engine accounts need a Cloud project: set `EE_PROJECT` in S2. Every later section checks `EE_OK`; without
# Earth Engine the notebook skips the satellite steps and can still re-read the tables it wrote before. S4 draws the rings and
# writes `ring_areas.csv`, the area of each ring against the area of the circle of the same radius.

# %%
EE_OK = False
try:
    import ee
    try:
        ee.Initialize(project=EE_PROJECT or None)
    except Exception:
        ee.Authenticate()
        ee.Initialize(project=EE_PROJECT or None)
    EE_OK = True
    print("Earth Engine ready", f"(project {EE_PROJECT})" if EE_PROJECT else "(no project id given)")
except Exception as exc:
    print("Earth Engine not available in this session:", exc)

def site_geoms():
    out = {}
    for name, s in SITES.items():
        pt = ee.Geometry.Point([s["lon"], s["lat"]])
        g = {"point": pt}
        prev = None
        for r in BUFFERS_KM:
            buf = pt.buffer(r * 1000, BUFFER_MAX_ERROR_M); g[f"buf_{r}km"] = buf
            g[f"ann_{prev or 0}_{r}km"] = buf if prev is None else buf.difference(pt.buffer(prev * 1000, BUFFER_MAX_ERROR_M), BUFFER_MAX_ERROR_M)
            prev = r
        out[name] = g
    return out

GEOMS = site_geoms() if EE_OK else {}

import time
def ee_retry(fn, tries=7, base=5):
    """Run fn(); on Earth Engine quota/transient errors (429 'Too many concurrent aggregations', memory, time-outs)
    wait and retry with exponential back-off (5, 10, 20, 40, 80, 160 s)."""
    for k in range(tries):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc)
            transient = any(t in msg for t in ("429", "Too many", "concurrent", "limit exceeded", "memory", "timed out", "Timed out", "503", "500", "Deadline"))
            if k == tries - 1 or not transient:
                raise
            wait = base * (2 ** k); print(f"  Earth Engine busy ({msg[:70]}…); retrying in {wait} s"); time.sleep(wait)

def getinfo(obj):
    return ee_retry(lambda: obj.getInfo())

def fc_to_df(fc):
    """FeatureCollection -> DataFrame (properties only); one getInfo call with retry. Empty collections return an empty frame."""
    info = getinfo(fc)
    return pd.DataFrame([f["properties"] for f in info.get("features", [])])

def year_windows(start, end, step_years=1):
    """[(s, e), …] calendar windows covering start..end (ISO dates), used to keep each getInfo small."""
    out = []; y0, y1 = int(start[:4]), int(end[:4])
    for y in range(y0, y1 + 1, step_years):
        s_ = max(start, f"{y}-01-01"); e_ = min(end, f"{y + step_years - 1}-12-31")
        if s_ <= e_:
            out.append((s_, e_))
    return out

if EE_OK:  # area of every ring against the circle of the same radius (geodesic area, 1 m error margin)
    _ra_rows = []
    for _site in SITES:
        for _r in BUFFERS_KM:
            _a = getinfo(GEOMS[_site][f"buf_{_r}km"].area(1)) / 1e4; _c = math.pi * (_r * 1000) ** 2 / 1e4
            _ra_rows.append({"site": _site, "ring": f"buf_{_r}km", "circle_ha": round(_c, 2), "polygon_ha": round(_a, 2), "deficit_pct": round(100 * (1 - _a / _c), 4)})
    _ra = pd.DataFrame(_ra_rows); display(_ra)
    save_df(_ra, "ring_areas.csv", "Earth Engine geometry", "ee.Geometry.Point.buffer(radius, maxError)", {"maxError_m": BUFFER_MAX_ERROR_M}, "DERIVED")
    require(bool((_ra.deficit_pct.abs() < 0.25).all()), "every ring within 0.25% of the area of its circle")

def months_chunks(n, size=48):
    return [(i, min(i + size, n)) for i in range(0, n, size)]

def _dated(df):
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"]); return df.sort_values("date")

# %% [markdown]
# ## S5 · Land use and land cover around the samplers, 1985–2024 (MapBiomas Collection 11)
#
# | item | value |
# |---|---|
# | product | annual 30 m land-use and land-cover maps of Brazil from Landsat (Souza et al., 2020; MapBiomas, 2026a, 2026b) |
# | asset | `projects/mapbiomas-public/assets/brazil/lulc/v1`, band `classification`, Collection 11 pinned (`MB_COLLECTION_USE`) |
# | years | 1985–2024, the span of the collection's accuracy assessment (Ferreira Jr. and Matos, 2026) |
# | grass-dominated classes | grassland (12), pasture (15) and mosaic of uses (21); urban area is class 24 |
# | outputs | `mapbiomas_fractions_<site>_<ring>.csv` (class areas per year), `mapbiomas_transitions_<site>_5km_<y0>_<y1>.csv`, `mapbiomas_class21_sensitivity.csv` (the decline with and without mosaic of uses) |
#
# Used in: Results (land-cover change), Figure 4, Table S4, Text S4.

# %%
MB_CODES = {3: "forest formation", 4: "savanna formation", 5: "mangrove", 6: "floodable forest", 9: "forest plantation",
            11: "wetland", 12: "grassland formation", 15: "pasture", 20: "sugar cane", 21: "mosaic of uses", 23: "beach/dune/sand",
            24: "urban area", 25: "other non-vegetated", 29: "rocky outcrop", 30: "mining", 31: "aquaculture", 32: "salt flat",
            33: "river/lake/ocean", 35: "palm oil", 36: "perennial crop", 39: "soybean", 40: "rice", 41: "other temporary crop",
            46: "coffee", 47: "citrus", 48: "other perennial crop", 49: "wooded sandbank", 50: "herbaceous sandbank", 62: "cotton"}
MB_STATUS = "codes 9/12/15/21/24/25 VERIFIED (Collection 9 legend PDF); other labels TO CONFIRM against the official legend"
CLASS_GROUPS = {"grassland_12": [12], "pasture_15": [15], "mosaic_21": [21], "forest_plantation_9": [9], "urban_24": [24],
                "other_nonveg_25": [25], "herbaceous_12_15_21": [12, 15, 21], "herbaceous_12_15": [12, 15], "forest_3_4": [3, 4]}

if EE_OK:
    MAPBIOMAS_ALL = ee.ImageCollection("projects/mapbiomas-public/assets/brazil/lulc/v1")
    # One asset, several MapBiomas collections: the asset holds collection_id 10.0 and 10.1 (1985–2024) and 11.0, which adds a
    # 2025 layer. Collections are produced with different methods, so a time series must come from ONE collection
    # (a .1 suffix is read as a maintenance release of the same collection; check the MapBiomas release notes).
    _yc = getinfo(MAPBIOMAS_ALL.reduceColumns(ee.Reducer.toList(2), ["year", "collection_id"]).get("list"))
    MB_YEAR_COLLECTION = pd.DataFrame(_yc, columns=["year", "collection_id"]).astype({"year": int})
    MB_YEAR_COLLECTION["major"] = MB_YEAR_COLLECTION.collection_id.astype(float).apply(math.floor)
    print("MapBiomas images per collection (major version):")
    display(MB_YEAR_COLLECTION.groupby("major").year.agg(["min", "max", "count"]))
    # Rule: keep ONE exact collection_id (the one with most years, ties broken by the highest id) unless MB_COLLECTION_USE pins it.
    # Default = Collection 11 (ATBD and Accuracy Assessment Appendix, August 2026: Level-1 global accuracy 93.4 %,
    # herbaceous & shrubby 80.2 % producer's / 75.9 % user's, assessed for 1985–2024). Years after MB_LAST_YEAR are left out.
    _cov = MB_YEAR_COLLECTION.groupby("collection_id").year.nunique()
    _cid = float(MB_COLLECTION_USE) if MB_COLLECTION_USE is not None else float(sorted(_cov[_cov == _cov.max()].index, key=float)[-1])
    MAPBIOMAS = MAPBIOMAS_ALL.filter(ee.Filter.eq("collection_id", _cid)).filter(ee.Filter.lte("year", MB_LAST_YEAR))
    MB_YEARS = sorted(set(int(y) for y in getinfo(MAPBIOMAS.aggregate_array("year"))))
    require(set(range(1985, MB_LAST_YEAR + 1)) <= set(MB_YEARS), f"MapBiomas collection {_cid:g} holds every year 1985–{MB_LAST_YEAR}")
    MB_COLLECTIONS = [_cid]; MB_LABEL = f"MapBiomas Collection {_cid:g}"
    _dropped = sorted(set(MB_YEAR_COLLECTION.year) - set(MB_YEARS))
    _dup = MB_YEAR_COLLECTION[MB_YEAR_COLLECTION.collection_id.astype(float) == _cid].year.value_counts().max()
    require(int(_dup) == 1, "one MapBiomas image per year in the collection used")
    print(f"Using {MB_LABEL} only: {MB_YEARS[0]}–{MB_YEARS[-1]}, {len(MB_YEARS)} years; one image per year: {'yes' if _dup == 1 else 'NO · duplicate years, check the asset'}.")
    print(f"Years in the asset not used: {_dropped or 'none'}; other collections present: {sorted(set(MB_YEAR_COLLECTION.collection_id.astype(float)) - {_cid})}")
    log_provenance(os.path.join(P1, "derived", "mapbiomas_collection_used.txt"), "MapBiomas asset inventory", "projects/mapbiomas-public/assets/brazil/lulc/v1",
                   {"collection_id_used": _cid, "years_used": [MB_YEARS[0], MB_YEARS[-1]], "MB_LAST_YEAR": MB_LAST_YEAR, "years_dropped": _dropped, "all": MB_YEAR_COLLECTION.to_dict("records"),
                    "accuracy_source": "Ferreira Jr. & Matos 2026, ATBD Collection 11 Accuracy Assessment Appendix v1 (Aug 2026)"}, "VERIFIED asset; collection choice PARAMETER")
    MB_YEAR_COLLECTION.assign(used=lambda d: (d.collection_id.astype(float) == _cid) & (d.year <= MB_LAST_YEAR)).to_csv(os.path.join(P1, "derived", "mapbiomas_collection_used.txt"), index=False)

def mapbiomas_year(y):
    y = int(min(max(y, MB_YEARS[0]), MB_YEARS[-1]))
    return ee.Image(MAPBIOMAS.filter(ee.Filter.eq("year", y)).first()).select("classification")

if EE_OK:
    MB_STACK = ee.Image.cat([mapbiomas_year(y).rename(f"y{y}") for y in MB_YEARS])   # one multi-band image: one aggregation per ring

def class_area_table(geom, years=None):
    """Area (ha) of every MapBiomas class inside geom, per year, plus the class groups defined above.
    One frequency-histogram aggregation over the multi-band year stack (pixel counts per class and year) and one mean
    pixel-area aggregation; area = count × mean pixel area. Two Earth Engine calls per ring, so the per-user limit on
    concurrent aggregations (HTTP 429) is not touched. Pixel area varies by < 0.1 % inside a 25 km ring at 25° S."""
    years = years or MB_YEARS
    stack = MB_STACK.select([f"y{y}" for y in years])
    hist = getinfo(stack.reduceRegion(ee.Reducer.frequencyHistogram(), geom, 30, maxPixels=1e10, tileScale=4))
    px_m2 = getinfo(ee.Image.pixelArea().reduceRegion(ee.Reducer.mean(), geom, 30, maxPixels=1e10, tileScale=4))["area"]
    rows = []
    for y in years:
        d = {int(float(k)): float(v) * px_m2 / 1e4 for k, v in (hist.get(f"y{y}") or {}).items() if int(float(k)) != 0}   # 0 = no data
        row = {"year": y, "total_ha": sum(d.values()), "mean_pixel_area_m2": px_m2}
        for g, codes in CLASS_GROUPS.items():
            row[g] = sum(d.get(c, 0.0) for c in codes)
        for c, v in d.items():
            row[f"class_{c}_ha"] = v
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("year").fillna(0.0)
    for g in CLASS_GROUPS:
        df[g + "_frac"] = df[g] / df["total_ha"]
    return df

def transition_table(geom, y0, y1):
    """From→to area (ha) between two MapBiomas years inside geom (grouped sum of pixel area)."""
    pair = mapbiomas_year(y0).toInt32().multiply(1000).add(mapbiomas_year(y1).toInt32()).rename("pair")
    area = ee.Image.pixelArea().divide(1e4).rename("ha")
    res = area.addBands(pair).reduceRegion(ee.Reducer.sum().group(groupField=1, groupName="pair"), geom, 30, maxPixels=1e10, tileScale=4)
    rows = []
    for g in getinfo(res.get("groups")):
        code = int(g["pair"]); a, b = code // 1000, code % 1000
        rows.append({"from_code": a, "from": MB_CODES.get(a, f"code {a}"), "to_code": b, "to": MB_CODES.get(b, f"code {b}"), "area_ha": g["sum"]})
    return pd.DataFrame(rows).sort_values("area_ha", ascending=False)

if EE_OK:
    lc_tables = {}            # (site, ring) -> table
    for site in SITE_LIST:
        rings = [k for k in GEOMS[site] if k.startswith(("buf_", "ann_"))]
        for ring in rings:
            df = class_area_table(GEOMS[site][ring])
            save_df(df, f"mapbiomas_fractions_{site}_{ring}.csv", MB_LABEL + " (Souza et al. 2020)",
                    "projects/mapbiomas-public/assets/brazil/lulc/v1", {"site": site, "ring": ring, "groups": CLASS_GROUPS, "coord_status": SITES[site]["status"]}, "VERIFIED asset; " + MB_STATUS + "; collection choice PARAMETER (see mapbiomas_collection_used.txt)")
            lc_tables[(site, ring)] = df
        for (y0, y1) in [(MB_YEARS[0], MB_YEARS[-1]), (MB_YEARS[0], 2018), (2018, MB_YEARS[-1])]:
            tr = transition_table(GEOMS[site]["buf_5km"], y0, y1)
            save_df(tr, f"mapbiomas_transitions_{site}_5km_{y0}_{y1}.csv", MB_LABEL, "projects/mapbiomas-public/assets/brazil/lulc/v1",
                    {"site": site, "buffer_km": 5, "years": [y0, y1]}, "VERIFIED asset; " + MB_STATUS + "; collection choice PARAMETER (see mapbiomas_collection_used.txt)")
    # class-21 sensitivity: decline 1985–2024 and share of the loss before 2000, with and without mosaic of uses, every ring
    sens21 = []
    for (site, ring), df in lc_tables.items():
        d = df.set_index("year")
        for col in ("herbaceous_12_15_21_frac", "herbaceous_12_15_frac", "mosaic_21_frac"):
            a, m, b = (float(d.loc[y, col]) for y in (MB_YEARS[0], 2000, MB_YEARS[-1]))
            sens21.append({"site": SITE_SHORT[site], "ring": ring, "definition": col, "frac_1985": round(a, 4), "frac_2000": round(m, 4), "frac_2018": round(float(d.loc[2018, col]), 4),
                           "frac_2024": round(b, 4), "decline_pct": round(100 * (1 - b / a), 2) if a else None,
                           "share_of_loss_before_2000_pct": round(100 * (a - m) / (a - b), 1) if a != b else None})
    save_df(pd.DataFrame(sens21), "mapbiomas_class21_sensitivity.csv", "derived from MapBiomas", "S5", {"years": [MB_YEARS[0], 2000, 2018, MB_YEARS[-1]]}, "DERIVED")
    # figure: grass-dominated and urban fractions by ring, one row per site
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for i, site in enumerate(SITE_LIST):
        for (st, ring), df in lc_tables.items():
            if st == site and ring.startswith("buf_"):
                axes[i, 0].plot(df.year, 100 * df["herbaceous_12_15_21_frac"], label=ring.replace("buf_", ""))
                axes[i, 1].plot(df.year, 100 * df["urban_24_frac"], label=ring.replace("buf_", ""))
        axes[i, 0].set_title(f"{SITE_SHORT[site]}: grass-dominated classes 12+15+21, % of buffer"); axes[i, 1].set_title(f"{SITE_SHORT[site]}: urban class 24, % of buffer")
        for ax in axes[i]:
            ax.legend(title="radius", fontsize=8)
            for c, (s, e, st2, _) in CAMPAIGNS.items():
                if st2 == site:
                    ax.axvspan(int(s[:4]), int(e[:4]) + 0.9, color="orange", alpha=0.15)
    save_fig("mapbiomas_fractions_both_sites.png")
    # side-by-side: 5 km ring, key years
    cmp_rows = []
    for site in SITE_LIST:
        d = lc_tables[(site, "buf_5km")]
        for y in sorted(set([MB_YEARS[0], 2000, 2018, 2023, 2024, MB_YEARS[-1]])):
            r = d[d.year == y]
            if len(r):
                cmp_rows.append({"site": SITE_SHORT[site], "year": y, "grass_classes_frac": round(float(r["herbaceous_12_15_21_frac"].iloc[0]), 3),
                                 "urban_frac": round(float(r["urban_24_frac"].iloc[0]), 3), "forest_frac": round(float(r["forest_3_4_frac"].iloc[0]), 3)})
    lc_cmp = pd.DataFrame(cmp_rows); save_df(lc_cmp, "mapbiomas_site_comparison_5km.csv", "derived from MapBiomas", "S5", {"ring": "buf_5km"}, "DERIVED")
    display(lc_cmp.pivot(index="year", columns="site", values=["grass_classes_frac", "urban_frac"]))

# %% [markdown]
# ## S6 · Greenness of the grass-dominated pixels, 2000–2024 (MODIS MOD13Q1 EVI), and its dates per pollen year
#
# | item | value |
# |---|---|
# | product | MOD13Q1 V061 enhanced vegetation index (EVI), 250 m, 16-day composites, quality flag ≤ 1 (LP DAAC, n.d.-a) |
# | mask | share of each 250 m pixel covered by classes 12, 15 and 21 in the 30 m layer of the composite's year (`reduceResolution`, area-weighted mean; Google, n.d.-b); a pixel enters when the share is at least 50% |
# | pixel floor | a composite with fewer than 10 valid grass pixels is set to missing (`MIN_PIX`); only the 10 km rings meet it at both sites |
# | smoothing | Savitzky–Golay filter, window of 7 composites, polynomial order 2 (Savitzky and Golay, 1964) |
# | cycles | stretches between successive minima; amplitude = maximum minus the lower bounding minimum; a cycle is kept when its amplitude reaches 0.05 EVI, 35% of the year's range and 3 times the residual noise, its maximum lies inside the stretch and at least 3 composites stand at or above half the amplitude |
# | dates | MCD12Q2 definitions (Gray et al., 2022): green-up at 15% of the amplitude, 50%, 75% and 90% on the rising limb, peak, last 90% (senescence; Rojo et al., 2022), 50% and 15% (dormancy) on the falling limb. The column `onset_75pct_Khwarahm` holds the date at 75% of the amplitude |
# | outputs | `mod13q1_evi_<site>_<mask>_<ring>_2000_2024.csv`, `evi_climatology_anomalies_*.csv`, `phenology_metrics_mod13q1.csv`, `mod13q1_pixel_counts_by_series.csv` |
#
# The date at 75% of the maximum, the rule of Khwarahm et al. (2017), is read from the saved series by `steps/step2_greenness_phenology.py`.
# Used in: Results (greenness phenology), Figure 3D, Figures S3 and S4, Table S4, Text S4.

# %%
if EE_OK:
    MOD13 = ee.ImageCollection("MODIS/061/MOD13Q1")

def mb_mask_for_image(img, codes):
    """Server-side MapBiomas mask of the image's own year (clamped to the MapBiomas span)."""
    y = ee.Number(img.date().get("year")).min(MB_YEARS[-1]).max(MB_YEARS[0])
    lc = ee.Image(MAPBIOMAS.filter(ee.Filter.eq("year", y)).first()).select("classification")
    mask = lc.eq(codes[0])
    for c in codes[1:]:
        mask = mask.Or(lc.eq(c))
    return mask

MASKS = {"grass": [12, 15, 21], "allveg": [3, 4, 9, 12, 15, 21]}

def mb_share_for_image(img, codes, proj):
    """Share of each coarse pixel (projection proj) covered by the 30 m MapBiomas classes `codes` in the image's own year:
    the mean of the 0/1 class indicator over the 30 m pixels inside the coarse pixel (reduceResolution, area-weighted)."""
    y = ee.Number(img.date().get("year")).min(MB_YEARS[-1]).max(MB_YEARS[0])
    lc = ee.Image(MAPBIOMAS.filter(ee.Filter.eq("year", y)).first()).select("classification")
    return lc.remap(codes, [1] * len(codes), 0).reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(proj)

def mod13_series(geom, start, end, codes, scale=250, share_min=None):
    share_min = MASK_SHARE_MIN if share_min is None else share_min
    def f(img):
        good = img.select("SummaryQA").lte(1)
        share = mb_share_for_image(img, codes, img.select("EVI").projection())
        evi = img.select("EVI").multiply(0.0001).updateMask(good).updateMask(share.gte(share_min))
        r = evi.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), geom, scale, maxPixels=1e9, tileScale=4)
        return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"), "evi": r.get("EVI_mean"), "n_pix": r.get("EVI_count")})
    parts = [fc_to_df(MOD13.filterDate(s_, ee.Date(e_).advance(1, "day")).map(f)) for s_, e_ in year_windows(start, end, 2)]
    return _dated(pd.concat([p for p in parts if not p.empty], ignore_index=True)) if any(not p.empty for p in parts) else pd.DataFrame()

def evi_climatology(df, value="evi", years=(2001, 2024)):
    """Median / quartiles of each 16-day composite (by start day-of-year) over `years`, and anomalies of every observation."""
    d = df.copy(); d["doy"] = d.date.dt.dayofyear; d["year"] = d.date.dt.year
    # composites start on fixed DOYs (1, 17, …); map each date to the nearest 16-day bin so leap years line up
    d["bin"] = ((d["doy"] - 1) // 16) * 16 + 1
    ref = d[(d.year >= years[0]) & (d.year <= years[1])].groupby("bin")[value].agg(median="median", q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75), n="count").reset_index()
    out = d.merge(ref, on="bin", how="left")
    out["anom"] = out[value] - out["median"]
    out["iqr_pos"] = (out[value] - out["median"]) / (out["q75"] - out["q25"]).replace(0, np.nan)
    return out, ref

def phenology_metrics(df, value="evi", window=7, poly=2, min_amp=0.05, min_amp_frac=0.35, min_len_50=3, snr_min=None):
    """MCD12Q2-style dates on a Savitzky–Golay-smoothed series. One dict per detected cycle.
    The series is the VALID composites in date order (a missing composite is not
    interpolated, so the filter steps over a 29- or 32-day gap as if it were 16 days); dates are composite START dates; candidate cycles
    are the stretches between successive local minima of the smoothed curve (argrelmin, order 3: lower than 3 composites on each
    side) plus the window ends; stretches of fewer than 5 composites are skipped; base = seg.min(), the LOWER of the two bounding
    minima, and the same base serves both limbs (MCD12Q2 measures each limb from its own minimum); range and residual noise are those
    of the window passed in (one pollen year). MCD12Q2 also requires 0.1 EVI2 per limb and takes 35 % of a three-year range.
    Three tests of these choices are reported in Supplementary Text S4 (steps/step2_greenness_phenology.py).
    A candidate cycle (segment between smoothed local minima) is kept when: amplitude ≥ min_amp AND ≥ min_amp_frac × the
    range of the smoothed series in the window (the MCD12Q2 rule: ≥ 35 % of the annual range, Gray et al. 2022); the peak is
    not the first or last point of the segment (an edge peak is an unresolved cycle, not a season); and at least min_len_50
    composites lie at ≥ 50 % of the amplitude (3 composites ≈ 48 days; PARAMETER). The last two guards keep one-composite
    spikes from being read as cycles."""
    d = df.dropna(subset=[value]).sort_values("date").reset_index(drop=True)
    if len(d) < window + 2:
        return []
    y = signal.savgol_filter(d[value].values, window, poly); t = d["date"].values
    rng_all = float(y.max() - y.min()); resid_sd = float(np.std(d[value].values - y))
    snr_min = SNR_MIN if snr_min is None else snr_min
    mins = signal.argrelmin(y, order=3)[0]
    bounds = [0, *mins, len(y) - 1]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = y[a:b + 1]
        if len(seg) < 5:
            continue
        base, pk = seg.min(), int(np.argmax(seg)); amp = seg[pk] - base
        if amp < max(min_amp, min_amp_frac * rng_all, snr_min * resid_sd):     # absolute floor, 35 % of the window range (MCD12Q2 rule), and SNR_MIN × residual noise
            continue
        if pk in (0, len(seg) - 1):
            continue
        if int((seg >= base + 0.5 * amp).sum()) < min_len_50:
            continue
        def first_cross(frac):
            idx = np.where(seg[:pk + 1] >= base + frac * amp)[0]; return t[a + idx[0]] if len(idx) else None
        def last_cross(frac):
            idx = np.where(seg[pk:] >= base + frac * amp)[0]; return t[a + pk + idx[-1]] if len(idx) else None
        trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
        out.append({"cycle_start": str(t[a])[:10], "cycle_end": str(t[b])[:10],
                    "greenup_15": str(first_cross(.15))[:10], "midgreenup_50": str(first_cross(.50))[:10],
                    "onset_75pct_Khwarahm": str(first_cross(.75))[:10], "maturity_90": str(first_cross(.90))[:10],
                    "peak": str(t[a + pk])[:10], "senescence_90": str(last_cross(.90))[:10],
                    "midgreendown_50": str(last_cross(.50))[:10], "dormancy_15": str(last_cross(.15))[:10],
                    "base": round(float(base), 3), "amplitude": round(float(amp), 3), "evi_area_16d_units": round(float(trap(seg - base)), 3),
                    "resid_sd": round(resid_sd, 4), "snr": round(float(amp / resid_sd), 1) if resid_sd > 0 else None,
                    "n_composites_ge_75pct": int((seg >= base + 0.75 * amp).sum())})
    return out

def phenology_by_pollen_year(df, value="evi", **kw):
    """Run phenology_metrics inside each July–June window (one window = one pollen year)."""
    d = df.dropna(subset=[value]).copy(); d["py"] = d.date.apply(pollen_year)
    rows = []
    for py, seg in d.groupby("py"):
        y0 = int(py[:4])
        if seg.date.min() > pd.Timestamp(y0, 8, 15) or seg.date.max() < pd.Timestamp(y0 + 1, 5, 15):   # incomplete window
            continue
        for cyc in phenology_metrics(seg, value=value, **kw):
            rows.append({"pollen_year": py, **cyc})
    return pd.DataFrame(rows)

def doy_to_pyday(doy):
    """Calendar day-of-year -> day of the July–June pollen year (1 Jul = 0; leap days ignored)."""
    return (np.asarray(doy) - 182) % 365

if EE_OK:
    evi_series = {}           # (site, mask, ring) -> 16-day series
    RINGS_EVI = ("buf_1km", "buf_2km", "buf_5km", "buf_10km", "ann_10_25km")
    for site in SITE_LIST:
        for mask_name, codes in MASKS.items():
            for ring in RINGS_EVI:
                df = mod13_series(GEOMS[site][ring], "2000-02-01", "2025-01-01", codes)
                save_df(df, f"mod13q1_evi_{SITE_SHORT[site]}_{mask_name}_{ring}_2000_2024.csv", "MODIS MOD13Q1 v061 EVI (Didan; VERIFIED asset)", "MODIS/061/MOD13Q1",
                        {"site": site, "ring": ring, "mask": mask_name, "codes": codes, "qa": "SummaryQA<=1", "mask_share_min": MASK_SHARE_MIN, "buffer_max_error_m": BUFFER_MAX_ERROR_M}, "VERIFIED asset")
                evi_series[(site, mask_name, ring)] = df

    # --- per-composite pixel floor: a 16-day value computed from fewer than MIN_PIX pixels is set to NaN before anything else
    #     (single composites with 1–15 pixels give spikes such as EVI 0.58 on 2017-12-19 in the HC 10 km grass series; the HC 5 km
    #     mask holds 9 pixels in 2024, so that year drops out instead of passing as a mean)
    for key, df in evi_series.items():
        if not df.empty and "n_pix" in df:
            df.loc[pd.to_numeric(df["n_pix"], errors="coerce").fillna(0) < MIN_PIX, "evi"] = np.nan
    # --- pixel sufficiency: how many 250 m pixels stand behind each series?
    npix_rows = []
    for (site, mask_name, ring), df in evi_series.items():
        n = pd.to_numeric(df["n_pix"], errors="coerce").dropna() if (not df.empty and "n_pix" in df) else pd.Series(dtype=float)
        if not df.empty and df["evi"].notna().sum() > 9:
            _v = df.dropna(subset=["evi"]).sort_values("date")["evi"].values; _sd = float(np.std(_v - signal.savgol_filter(_v, 7, 2))); _rng = float(np.ptp(signal.savgol_filter(_v, 7, 2)))
        else:
            _sd, _rng = np.nan, np.nan
        npix_rows.append({"site": SITE_SHORT[site], "mask": mask_name, "ring": ring, "n_composites": int(len(df)),
                          "n_pix_median": float(n.median()) if len(n) else 0.0, "n_pix_p10": float(n.quantile(.1)) if len(n) else 0.0,
                          "share_composites_ge_MIN_PIX": round(float((n >= MIN_PIX).mean()), 3) if len(n) else 0.0,
                          "resid_sd": round(_sd, 4), "smoothed_range": round(_rng, 3), "snr_range_over_sd": round(_rng / _sd, 1) if _sd and _sd > 0 else None,
                          "usable": bool(len(n) and n.median() >= MIN_PIX)})
    npix = pd.DataFrame(npix_rows)
    save_df(npix, "mod13q1_pixel_counts_by_series.csv", "derived from MOD13Q1 series (valid-pixel counts after QA and MapBiomas masks)", "notebook S6",
            {"MIN_PIX": MIN_PIX, "rule": "series usable when the median valid-pixel count per composite >= MIN_PIX"}, "PARAMETER (MIN_PIX)")
    print(f"Median number of valid 250 m pixels per 16-day composite (usable when ≥ MIN_PIX = {MIN_PIX}) and residual noise (SD of raw − smoothed EVI):")
    display(npix.pivot(index=["site", "mask"], columns="ring", values="n_pix_median")[list(RINGS_EVI)].round(1))
    display(npix.pivot(index=["site", "mask"], columns="ring", values="resid_sd")[list(RINGS_EVI)].round(4))
    # one ring for both sites: the smallest ring whose grass series passes MIN_PIX at BOTH sites, so the two landscapes are compared at the same scale
    PRIMARY_RING_SITE = {}
    for site in SITE_LIST:
        ok = [r for r in RINGS_EVI if npix[(npix.site == SITE_SHORT[site]) & (npix["mask"] == "grass") & (npix.ring == r)].usable.any()]
        PRIMARY_RING_SITE[SITE_SHORT[site]] = ok[0] if ok else "ann_10_25km"
    _common = [r for r in RINGS_EVI if all(npix[(npix.site == st) & (npix["mask"] == "grass") & (npix.ring == r)].usable.any() for st in SITE_SHORT.values())]
    COMMON_RING = _common[0] if _common else "ann_10_25km"
    PRIMARY_RING = {st: COMMON_RING for st in SITE_SHORT.values()}
    print("Smallest usable grass ring per site:", PRIMARY_RING_SITE, "| common ring used for figures, S7 and S15 (same scale at both sites):", COMMON_RING)
    _pr = os.path.join(P1, "derived", "primary_ring.json"); json.dump({"MIN_PIX": MIN_PIX, "SNR_MIN": SNR_MIN, "primary_ring": PRIMARY_RING, "smallest_usable_ring_per_site": PRIMARY_RING_SITE, "common_ring": COMMON_RING}, open(_pr, "w"))
    log_provenance(_pr, "S6 pixel-sufficiency rule", "notebook S6", {"MIN_PIX": MIN_PIX, "SNR_MIN": SNR_MIN, "primary_ring": PRIMARY_RING, "per_site": PRIMARY_RING_SITE}, "PARAMETER")
    USABLE = {(r.site, r["mask"], r.ring) for _, r in npix.iterrows() if r.usable}

    # climatology + anomalies, phenology per pollen year (only for series with enough pixels)
    phen_rows = []
    for (site, mask_name, ring), df in evi_series.items():
        if df.empty or (SITE_SHORT[site], mask_name, ring) not in USABLE:
            continue
        out, ref = evi_climatology(df)
        out["site"], out["mask"], out["ring"] = SITE_SHORT[site], mask_name, ring
        save_df(out, f"evi_climatology_anomalies_{SITE_SHORT[site]}_{mask_name}_{ring}.csv", "derived from MOD13Q1", "notebook evi_climatology", {"ref_years": [2001, 2024], "MIN_PIX": MIN_PIX}, "DERIVED")
        ph = phenology_by_pollen_year(df); ph["site"], ph["mask"], ph["ring"] = SITE_SHORT[site], mask_name, ring; phen_rows.append(ph)
    pheno = pd.concat(phen_rows, ignore_index=True) if phen_rows else pd.DataFrame(columns=["pollen_year", "site", "mask", "ring"])
    pheno["is_primary_ring"] = [PRIMARY_RING.get(st) == rg for st, rg in zip(pheno.get("site", []), pheno.get("ring", []))]
    save_df(pheno, "phenology_metrics_mod13q1.csv", "derived (MCD12Q2-style metrics + Khwarahm 75 % onset)", "notebook phenology_by_pollen_year",
            {"window": 7, "poly": 2, "min_amp": 0.05, "min_amp_frac": 0.35, "min_len_50": 3, "SNR_MIN": SNR_MIN, "sites": SITE_LIST, "MIN_PIX": MIN_PIX, "primary_ring": PRIMARY_RING}, "method VERIFIED (definitions; 35 % rule from the MCD12Q2 guide); smoothing, min_len_50, SNR_MIN and MIN_PIX PARAMETER")
    print("Phenology of the campaign pollen years, grass pixels, primary ring of each site:")
    display(pheno[pheno.pollen_year.isin(["2017/18", "2018/19", "2023/24"]) & (pheno["mask"] == "grass") & pheno.is_primary_ring])

    # figure 1: campaign years against the 2001–2024 envelope (grass pixels, primary ring) on a July–June axis, one row per site
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), sharey=True)
    for i, site in enumerate(SITE_LIST):
        ring = PRIMARY_RING[SITE_SHORT[site]]
        out, ref = evi_climatology(evi_series[(site, "grass", ring)])
        ref = ref.assign(pyd=doy_to_pyday(ref.bin)).sort_values("pyd")
        out = out.assign(pyd=out.date.apply(pollen_year_day), py=out.date.apply(pollen_year))
        for ax, (camp, pys) in zip(axes[i], [("hirst_2018", ["2017/18", "2018/19"]), ("hirst_2023_24", ["2023/24"])]):
            ax.fill_between(ref.pyd, ref.q25, ref.q75, color="grey", alpha=.25, label="2001–2024 interquartile")
            ax.plot(ref.pyd, ref["median"], color="k", lw=1, label="median")
            for py in pys:
                seg = out[out.py == py].sort_values("pyd")
                ax.plot(seg.pyd, seg.evi, marker="o", ms=3, label=f"{py}")
            if site == CP:
                pol = pollen_monthly[camp]; ax2 = ax.twinx()
                ax2.bar(pol.date.apply(pollen_year_day) + 15, pol.value, width=22, alpha=.25, color="tab:brown"); ax2.set_ylabel("Poaceae, grains m⁻³ (monthly mean; 2018 = FIGURE)")
            ax.set_title(f"{SITE_SHORT[site]}: grass-pixel EVI, {ring.replace('buf_', '').replace('ann_', 'annulus ').replace('_', '–')} · {camp}" + ("" if site == CP else " (no pollen record at HC in these years)"), fontsize=10)
            pollen_year_axis(ax); ax.legend(fontsize=7, loc="upper left")
        axes[i, 0].set_ylabel("EVI")
    save_fig("evi_grass_primary_ring_campaigns_vs_climatology_both_sites.png")

    # figure 2: the two sites' median annual EVI cycle (grass pixels and all vegetation) in each site's primary ring
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for site in SITE_LIST:
        ring = PRIMARY_RING[SITE_SHORT[site]]
        for mask_name, ls in (("grass", "-"), ("allveg", "--")):
            if (SITE_SHORT[site], mask_name, ring) not in USABLE:
                continue
            _, ref = evi_climatology(evi_series[(site, mask_name, ring)]); ref = ref.assign(pyd=doy_to_pyday(ref.bin)).sort_values("pyd")
            ax.plot(ref.pyd, ref["median"], ls, label=f"{SITE_SHORT[site]} {mask_name}, {ring} (median 2001–2024)")
    pollen_year_axis(ax); ax.set_ylabel("EVI"); ax.legend(fontsize=8); ax.set_title("Median annual greenness cycle, primary ring of each site")
    save_fig("evi_median_cycle_site_comparison.png")

    # figure 3: all rings at once (grass mask), median cycle per ring: does the near field green up later than the region?
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for ax, site in zip(axes, SITE_LIST):
        for ring in RINGS_EVI:
            if (SITE_SHORT[site], "grass", ring) not in USABLE:
                continue
            _, ref = evi_climatology(evi_series[(site, "grass", ring)]); ref = ref.assign(pyd=doy_to_pyday(ref.bin)).sort_values("pyd")
            ax.plot(ref.pyd, ref["median"], label=ring)
        pollen_year_axis(ax); ax.set_title(f"{SITE_SHORT[site]}: median grass-pixel EVI by ring (series with ≥ {MIN_PIX} pixels)", fontsize=10); ax.legend(fontsize=7)
    axes[0].set_ylabel("EVI"); save_fig("evi_grass_median_cycle_by_ring_both_sites.png")

# %% [markdown]
# ## S6.1 · Sensitivity test: grass-share thresholds of 25% and 75%
#
# The 10 km and 10–25 km series and their dates are rebuilt with the grass-share thresholds of 25% and 75% (Löw and Duveiller, 2014).
# Outputs: `mod13q1_evi_*_share25.csv`, `*_share75.csv`, `phenology_mask_share_sensitivity_*.csv`. Used in: Text S4.

# %%
def first_cycles(df):
    """first cycle of each pollen year (the cycle that carries the main green-up), whole rows"""
    ph_ = phenology_by_pollen_year(df)
    if ph_.empty:
        return ph_
    return ph_.sort_values(["pollen_year", "cycle_start"]).groupby("pollen_year").head(1).reset_index(drop=True)
SENS_KEYS = ["greenup_15", "midgreenup_50", "onset_75pct_Khwarahm", "peak", "senescence_90", "dormancy_15"]
def _to_pyd(v):
    return np.nan if v in (None, "None", "nan", "NaT") or (isinstance(v, float) and np.isnan(v)) else pollen_year_day(pd.Timestamp(v))
def _pyd_label(v):
    return (pd.Timestamp(2001, 7, 1) + pd.Timedelta(days=int(round(v)))).strftime("%d %b")
def share_sensitivity_tables(series_by_key):
    """series_by_key: {(site_short, ring, share): 16-day series with the MIN_PIX floor applied} -> (medians, campaign years)"""
    summ, camp = [], []
    for (st, ring, share), df in series_by_key.items():
        fc = first_cycles(df)
        if fc.empty:
            continue
        row = {"site": st, "ring": ring, "share_min": share, "n_pollen_years": len(fc), "median_pixels": float(pd.to_numeric(df.n_pix, errors="coerce").median())}
        for k in SENS_KEYS:
            pyd = fc[k].apply(_to_pyd).dropna()
            row[k + "_median"] = _pyd_label(pyd.median()) if len(pyd) else None
        summ.append(row)
        for py in ("2017/18", "2018/19", "2023/24"):
            r = fc[fc.pollen_year == py]
            camp.append({"site": st, "ring": ring, "share_min": share, "pollen_year": py, **{k: (r[k].iloc[0] if len(r) else None) for k in SENS_KEYS}})
    return pd.DataFrame(summ), pd.DataFrame(camp)

if EE_OK:
    sens_series = {}
    for site in SITE_LIST:
        for ring in ("buf_10km", "ann_10_25km"):
            sens_series[(SITE_SHORT[site], ring, MASK_SHARE_MIN)] = evi_series[(site, "grass", ring)]
            for thr in MASK_SHARE_SENS:
                df = mod13_series(GEOMS[site][ring], "2000-02-01", "2025-01-01", MASKS["grass"], share_min=thr)
                df.loc[pd.to_numeric(df["n_pix"], errors="coerce").fillna(0) < MIN_PIX, "evi"] = np.nan
                save_df(df, f"mod13q1_evi_{SITE_SHORT[site]}_grass_{ring}_share{int(round(thr * 100))}.csv", "MODIS MOD13Q1 v061 EVI", "MODIS/061/MOD13Q1",
                        {"site": site, "ring": ring, "mask_share_min": thr, "qa": "SummaryQA<=1", "MIN_PIX": MIN_PIX}, "VERIFIED asset; DERIVED")
                sens_series[(SITE_SHORT[site], ring, thr)] = df
                print(SITE_SHORT[site], ring, f"share >= {thr:.2f}: median pixels per composite", float(pd.to_numeric(df.n_pix, errors="coerce").median()))
    sens_med, sens_camp = share_sensitivity_tables(sens_series)
    save_df(sens_med, "phenology_mask_share_sensitivity_medians.csv", "derived", "S6.1", {"thresholds": [MASK_SHARE_MIN, *MASK_SHARE_SENS]}, "DERIVED")
    save_df(sens_camp, "phenology_mask_share_sensitivity_campaign_years.csv", "derived", "S6.1", {"thresholds": [MASK_SHARE_MIN, *MASK_SHARE_SENS]}, "DERIVED")
    display(sens_med); display(sens_camp[sens_camp.ring == "buf_10km"])

# %% [markdown]
# ## S7 · The MODIS land-cover-dynamics product (MCD12Q2 V061), 2001–2024
#
# A second MODIS product, built on the two-band EVI (EVI2), read with the same 50% grass-share rule on its 500 m grid and only
# pixel-years of best or good overall quality (`QA_Overall_1` of 0 or 1; Gray et al., 2022; LP DAAC, n.d.-b). The unfiltered medians
# are written as a sensitivity file. Outputs: `mcd12q2_v061_grass_median_2001_2024.csv`, `..._noQA.csv`. Used in: Results, Figure S4, Table S4.

# %%
PHEN_BANDS = ["NumCycles", "Greenup_1", "MidGreenup_1", "Maturity_1", "Peak_1", "Senescence_1", "MidGreendown_1", "Dormancy_1",
              "EVI_Minimum_1", "EVI_Amplitude_1", "EVI_Area_1", "QA_Overall_1", "Greenup_2", "Peak_2", "Senescence_2", "Dormancy_2"]
DATE_BANDS = tuple(b for b in PHEN_BANDS if b.split("_")[0] in ("Greenup", "MidGreenup", "Maturity", "Peak", "Senescence", "MidGreendown", "Dormancy"))

def mcd12q2_year(geom, year, codes, qa_max=None):
    """500 m pixels whose grass-dominated share is >= MASK_SHARE_MIN (same rule as S6) and, when qa_max is given,
    whose QA_Overall_1 is <= qa_max."""
    img = ee.Image(ee.ImageCollection("MODIS/061/MCD12Q2").filterDate(f"{year}-01-01", f"{year}-12-31").first())
    y = min(max(year, MB_YEARS[0]), MB_YEARS[-1])
    share = mapbiomas_year(y).remap(codes, [1] * len(codes), 0).reduceResolution(ee.Reducer.mean(), maxPixels=1024).reproject(img.select("NumCycles").projection())
    mask = share.gte(MASK_SHARE_MIN)
    if qa_max is not None:
        mask = mask.And(img.select("QA_Overall_1").lte(qa_max))
    med = getinfo(img.select(PHEN_BANDS).updateMask(mask).reduceRegion(ee.Reducer.median().combine(ee.Reducer.count(), sharedInputs=True), geom, 500, maxPixels=1e9, tileScale=4))
    row = {"year": year, "qa_max": qa_max, "n_pix_500m": med.get("NumCycles_count")}
    for k in PHEN_BANDS:
        v = med.get(k + "_median")
        if v is None:
            row[k] = None
        elif k in DATE_BANDS:
            d = dt.date(1970, 1, 1) + dt.timedelta(days=int(round(v)))
            row[k] = str(d); row[k + "_doy"] = d.timetuple().tm_yday
        else:
            row[k] = v
    return row

if EE_OK:
    RINGS_Q2 = ("buf_5km", "buf_10km", "ann_10_25km")
    rows = []
    for site in SITE_LIST:
        for ring in RINGS_Q2:
            for yr in range(2001, 2025):
                try:
                    r = mcd12q2_year(GEOMS[site][ring], yr, MASKS["grass"], MCD_QA_MAX); r["site"], r["ring"] = SITE_SHORT[site], ring
                    r["sufficient_pixels"] = bool(r.get("n_pix_500m") is not None and r["n_pix_500m"] >= MIN_PIX_500)
                    rows.append(r)
                except Exception as exc:
                    print(site, ring, yr, "skipped:", exc)
    q2 = pd.DataFrame(rows)
    for col in [c for c in q2.columns if c.endswith("_doy")]:
        q2.loc[~q2.sufficient_pixels, col] = np.nan                       # medians over < MIN_PIX_500 pixels are not landscape values
        q2[col + "_rank_pct"] = q2.groupby(["site", "ring"])[col].rank(pct=True).round(2)
    save_df(q2, "mcd12q2_v061_grass_median_2001_2024.csv", "MODIS MCD12Q2 v061 (VERIFIED asset; User Guide read)", "MODIS/061/MCD12Q2",
            {"sites": SITE_LIST, "rings": list(RINGS_Q2), "mask": f"MapBiomas 12/15/21 share >= {MASK_SHARE_MIN}", "QA_Overall_1_max": MCD_QA_MAX, "n_pix_500m": "masked 500 m pixels with a NumCycles value", "MIN_PIX_500": MIN_PIX_500}, "VERIFIED asset; MIN_PIX_500, MCD_QA_MAX PARAMETER")
    # sensitivity: the same medians without the QA filter, 10 km and 10–25 km
    rows_nq = []
    for site in SITE_LIST:
        for ring in ("buf_10km", "ann_10_25km"):
            for yr in range(2001, 2025):
                try:
                    r = mcd12q2_year(GEOMS[site][ring], yr, MASKS["grass"], None); r["site"], r["ring"] = SITE_SHORT[site], ring
                    r["sufficient_pixels"] = bool(r.get("n_pix_500m") is not None and r["n_pix_500m"] >= MIN_PIX_500)
                    rows_nq.append(r)
                except Exception as exc:
                    print(site, ring, yr, "skipped (no QA filter):", exc)
    q2nq = pd.DataFrame(rows_nq)
    for col in [c for c in q2nq.columns if c.endswith("_doy")]:
        q2nq.loc[~q2nq.sufficient_pixels, col] = np.nan
    save_df(q2nq, "mcd12q2_v061_grass_median_2001_2024_noQA.csv", "MODIS MCD12Q2 v061", "MODIS/061/MCD12Q2",
            {"mask": f"MapBiomas 12/15/21 share >= {MASK_SHARE_MIN}", "QA_Overall_1_max": None, "MIN_PIX_500": MIN_PIX_500}, "VERIFIED asset; sensitivity")
    _qa_cmp = pd.concat([q2[q2.ring.isin(["buf_10km", "ann_10_25km"]) & q2.sufficient_pixels].assign(qa=f"QA<={MCD_QA_MAX}"), q2nq[q2nq.sufficient_pixels].assign(qa="all")])
    display(_qa_cmp.groupby(["site", "ring", "qa"])[["n_pix_500m", "Greenup_1_doy", "Peak_1_doy", "Senescence_1_doy"]].median().round(1))
    _ring_q2 = {st: (PRIMARY_RING.get(st) if PRIMARY_RING.get(st) in RINGS_Q2 else "buf_10km") for st in SITE_SHORT.values()} if "PRIMARY_RING" in globals() else {st: "buf_10km" for st in SITE_SHORT.values()}
    print("Rows shown for the primary ring of each site:", _ring_q2)
    _sel = q2[q2.year.isin([2018, 2023, 2024]) & [(_ring_q2.get(st) == rg) for st, rg in zip(q2.site, q2.ring)]]
    display(_sel[["site", "ring", "year", "n_pix_500m", "sufficient_pixels", "NumCycles", "Greenup_1", "Peak_1", "Senescence_1", "Dormancy_1", "Greenup_1_doy_rank_pct", "Peak_1_doy_rank_pct"]])

# %% [markdown]
# ## S8 · Greenness at 10 m in the Hirst years (Sentinel-2)
#
# | item | value |
# |---|---|
# | product | Sentinel-2 surface reflectance (Level-2A) and, where Level-2A is missing, top-of-atmosphere reflectance (Level-1C) masked with Cloud Score+ (Drusch et al., 2012) |
# | cloud mask | scenes with less than 60% cloud; pixels of the scene classes vegetation, bare soil and low-probability cloud/unclassified |
# | outputs | `s2_evi_<site>_*.csv`, `s2_evi_monthly_medians.csv`, `s2_scene_counts_by_halfyear.csv` |
#
# Used in: Figure S5. The near field of the Hirst sampler at 1 and 2 km is analysed in `Sentinel2_nearfield_greenness_colab_r29`.

# %%
if EE_OK:
    S2 = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")          # Level-2A surface reflectance (SCL available)
    S2_TOA = ee.ImageCollection("COPERNICUS/S2_HARMONIZED")         # Level-1C top-of-atmosphere (global archive from 2015-06-27; asset VERIFIED)
    CSPLUS = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")  # Cloud Score+ (asset page: available from 2015-06-27; band cs_cdf 0–1; example threshold 0.60, "0.50–0.65 generally work well"; linked by system:index)
    CS_THRESH = 0.6                                                   # PARAMETER

def s2_scene_counts(geom, start, end):
    """How many Sentinel-2 scenes exist per half-year in the L2A and the L1C collections over geom. The GEE asset page warns "2017-2018 L2 coverage in
    the EE collection is not yet global", and ESA's notice reports worldwide Level-2A dissemination "as of 13 December" (2018,
    orbits S2A 18152 / S2B 9243)."""
    rows = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        for a, b in ((f"{y}-01-01", f"{y}-07-01"), (f"{y}-07-01", f"{y + 1}-01-01")):
            a, b = max(a, start), min(b, end)
            if a >= b:
                continue
            rows.append({"from": a, "to": b, "L2A_scenes": getinfo(S2.filterBounds(geom).filterDate(a, b).size()),
                         "L1C_scenes": getinfo(S2_TOA.filterBounds(geom).filterDate(a, b).size()),
                         "L1C_with_CloudScorePlus": getinfo(S2_TOA.filterBounds(geom).filterDate(a, b).linkCollection(CSPLUS, ["cs_cdf"]).filter(ee.Filter.listContains("system:band_names", "cs_cdf")).size())})
    return pd.DataFrame(rows)

def s2_evi_series(geom, start, end, codes=None, scale=20, max_cloud=60, source="L2A"):
    """Per-scene mean EVI of the masked pixels in geom. source='L2A': SCL cloud mask; source='L1C': Cloud Score+ cs_cdf ≥ CS_THRESH
    (scenes without a linked Cloud Score+ image are dropped, so the count is reported by s2_scene_counts). TOA and SR EVI
    differ in level (atmospheric path radiance changes TOA EVI); the `source` column keeps them apart and the figure labels them."""
    def f(img):
        if source == "L2A":
            scl = img.select("SCL"); clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(7))
        else:
            clear = img.select("cs_cdf").gte(CS_THRESH)
        sr = img.select(["B2", "B4", "B8"]).multiply(0.0001)
        nir, red, blue = sr.select("B8"), sr.select("B4"), sr.select("B2")
        evi = nir.subtract(red).multiply(2.5).divide(nir.add(red.multiply(6)).subtract(blue.multiply(7.5)).add(1)).rename("EVI").updateMask(clear)
        if codes:
            evi = evi.updateMask(mb_mask_for_image(img, codes))
        r = evi.reduceRegion(ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True), geom, scale, maxPixels=1e9, tileScale=4)
        return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"), "evi": r.get("EVI_mean"), "n_pix": r.get("EVI_count"),
                                 "cloud_pct": img.get("CLOUDY_PIXEL_PERCENTAGE")})
    parts = []
    for s_, e_ in year_windows(start, end, 1):
        for h0, h1 in ((f"{s_[:4]}-01-01", f"{s_[:4]}-07-01"), (f"{s_[:4]}-07-01", f"{int(s_[:4]) + 1}-01-01")):
            a, b = max(h0, start), min(h1, end)
            if a >= b:
                continue
            base = (S2 if source == "L2A" else S2_TOA).filterBounds(geom).filterDate(a, b).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", max_cloud))
            col = base if source == "L2A" else base.linkCollection(CSPLUS, ["cs_cdf"]).filter(ee.Filter.listContains("system:band_names", "cs_cdf"))
            parts.append(fc_to_df(col.map(f)))
    parts = [p for p in parts if not p.empty]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    # several tiles can cover the same day: average per date
    df = df.groupby("date", as_index=False).agg(evi=("evi", "mean"), n_pix=("n_pix", "sum"), cloud_pct=("cloud_pct", "mean"), n_scenes=("evi", "size"))
    df["source"] = source
    return df.sort_values("date")

if EE_OK:
    S2_WINDOWS = [("hirst_2018", ("2017-07-01", "2019-01-01")), ("hirst_2023_24", ("2023-01-01", "2025-01-01"))]
    # (a) availability check at the UFPR 5 km ring, then the source per campaign: L2A when it has ≥ 2 scenes per month on average, else L1C
    s2_counts = pd.concat([s2_scene_counts(GEOMS[CP]["buf_5km"], a, b).assign(campaign=c) for c, (a, b) in S2_WINDOWS], ignore_index=True)
    save_df(s2_counts, "s2_scene_counts_by_halfyear.csv", "Sentinel-2 archive inventory (L2A vs L1C)", "COPERNICUS/S2_SR_HARMONIZED; COPERNICUS/S2_HARMONIZED", {"geom": "UFPR buf_5km"}, "VERIFIED assets")
    display(s2_counts)
    S2_SOURCE = {}
    for c, (a, b) in S2_WINDOWS:
        sub = s2_counts[s2_counts.campaign == c]; months = (pd.Timestamp(b) - pd.Timestamp(a)).days / 30.4
        S2_SOURCE[c] = "L2A" if sub.L2A_scenes.sum() >= 2 * months else ("L1C" if sub.L1C_scenes.sum() > sub.L2A_scenes.sum() else "L2A")
    print("Sentinel-2 source per campaign (L2A = surface reflectance with SCL mask; L1C = top-of-atmosphere with Cloud Score+):", S2_SOURCE)

    s2 = {}                   # (site, camp, ring, mask) -> series. HC has no pollen in these years; its series is the landscape comparison.
    for site in SITE_LIST:
        for camp, (s, e) in S2_WINDOWS:
            for ring, scale in (("buf_1km", 10), ("buf_5km", 20)):
                for mask_name, codes in (("grass", MASKS["grass"]), ("allland_1km", None)):
                    if mask_name == "allland_1km" and ring != "buf_1km":
                        continue
                    df = s2_evi_series(GEOMS[site][ring], s, e, codes, scale, source=S2_SOURCE[camp])
                    src_id = "COPERNICUS/S2_SR_HARMONIZED" if S2_SOURCE[camp] == "L2A" else "COPERNICUS/S2_HARMONIZED + GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
                    save_df(df, f"s2_evi_{SITE_SHORT[site]}_{mask_name}_{ring}_{camp}.csv", f"Sentinel-2 {S2_SOURCE[camp]} (VERIFIED asset)", src_id,
                            {"site": site, "ring": ring, "mask": mask_name, "scale_m": scale, "max_cloud_pct": 60, "source": S2_SOURCE[camp],
                             "mask_rule": "SCL in {4,5,7}" if S2_SOURCE[camp] == "L2A" else f"cs_cdf >= {CS_THRESH} (QA60 fallback)"},
                            "VERIFIED asset; SCL classes VERIFIED (asset page)" if S2_SOURCE[camp] == "L2A" else "VERIFIED assets (Cloud Score+ 2015-06-27 →); TOA level differs from SR")
                    s2[(site, camp, ring, mask_name)] = df
    rows = []
    for (site, camp, ring, mask_name), df in s2.items():
        if df.empty:
            continue
        m = df.set_index("date").resample("MS").agg(evi_median=("evi", "median"), n_dates=("evi", "count")).reset_index()
        m["site"], m["campaign"], m["ring"], m["mask"], m["source"] = SITE_SHORT[site], camp, ring, mask_name, S2_SOURCE[camp]; rows.append(m)
    s2m = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not s2m.empty:
        save_df(s2m, "s2_evi_monthly_medians.csv", "derived from Sentinel-2", "notebook", {"agg": "monthly median of clear-scene means", "sources": S2_SOURCE}, "DERIVED")
        fig, axes = plt.subplots(2, 2, figsize=(13, 7.5))
        for i, site in enumerate(SITE_LIST):
            for ax, (camp, _) in zip(axes[i], S2_WINDOWS):
                for (st, c, ring, mask_name), df in s2.items():
                    if st == site and c == camp and not df.empty:
                        ax.plot(df.date, df.evi, marker=".", lw=.8, label=f"{mask_name} {ring} (n_pix median {int(df.n_pix.median())})")
                if site == CP:
                    pol = pollen_monthly[camp]; ax2 = ax.twinx(); ax2.bar(pol.date + pd.Timedelta(days=15), pol.value, width=22, alpha=.25, color="tab:brown"); ax2.set_ylabel("Poaceae, grains m⁻³ (monthly)")
                ax.set_title(f"{SITE_SHORT[site]}: Sentinel-2 EVI ({S2_SOURCE[camp]}) · {camp}", fontsize=10); ax.legend(fontsize=7); ax.set_ylabel("EVI")
        save_fig("s2_evi_campaigns_both_sites.png")

# %% [markdown]
# ## S9 · Weather of each campaign year (ERA5-Land): anomalies, thermal time and hot days
#
# | item | value |
# |---|---|
# | product | ERA5-Land daily aggregates, 0.1° (Muñoz-Sabater et al., 2021), sampled at each site's own native cell |
# | anomalies | monthly and seasonal, against 1991–2020 and against 1961–1990 |
# | thermal time | growing degree-days from 1 July with a base of 5 °C, up to the day before the stated date (McMaster and Wilhelm, 1997) |
# | hot days | days with a maximum above 30 °C from September to February (Davies et al., 2022), reported from station A807 because ERA5-Land underestimates the daily maximum |
# | outputs | `era5land_monthly_anomalies_vs_1991_2020.csv`, `thermal_time_from_1Jul_1991_2024.csv`, `era5land_vs_inmet_bias.csv` |
#
# Used in: Results (weather), Figures S6 and S7, Table S4.

# %%
if EE_OK:
    ERA5L_D = ee.ImageCollection("ECMWF/ERA5_LAND/DAILY_AGGR")
    ERA_AVAILABLE = getinfo(ee.Image(ERA5L_D.first()).bandNames())
    ERA_WANT = ["temperature_2m", "temperature_2m_min", "temperature_2m_max", "dewpoint_temperature_2m", "total_precipitation_sum",
                "surface_solar_radiation_downwards_sum", "u_component_of_wind_10m", "v_component_of_wind_10m", "volumetric_soil_water_layer_1"]
    ERA_BANDS = [b for b in ERA_WANT if b in ERA_AVAILABLE]
    print("ERA5-Land daily bands used:", ERA_BANDS, "| missing:", [b for b in ERA_WANT if b not in ERA_AVAILABLE])
    # The product's own 0.1° grid. Every point extraction below passes crs=ERA_PROJ, so the reducer reads the native ERA5-Land
    # cell that contains each site. A monthly composite loses the native projection (its default is WGS84 at 1°); sampled
    # without crs=ERA_PROJ, both sites would fall in one rescaled 0.1° cell. Daily images keep their projection and use the same call.
    ERA_PROJ = ee.Image(ERA5L_D.first()).select(ERA_BANDS[0]).projection()

def era_postprocess(df):
    for c in ["temperature_2m", "temperature_2m_min", "temperature_2m_max", "dewpoint_temperature_2m"]:
        if c in df:
            df[c] = df[c] - 273.15
    if "total_precipitation_sum" in df:
        df["precip_mm"] = df["total_precipitation_sum"] * 1000
    if "surface_solar_radiation_downwards_sum" in df:
        df["ssrd_MJ_m2"] = df["surface_solar_radiation_downwards_sum"] / 1e6
    if {"u_component_of_wind_10m", "v_component_of_wind_10m"} <= set(df):
        df["wind10_ms"] = np.hypot(df["u_component_of_wind_10m"], df["v_component_of_wind_10m"])
    if {"temperature_2m", "dewpoint_temperature_2m"} <= set(df):
        a, b = 17.625, 243.04      # Magnus constants (Alduchov & Eskridge 1996; TO CONFIRM)
        df["rh_pct"] = 100 * np.exp(a * df["dewpoint_temperature_2m"] / (b + df["dewpoint_temperature_2m"])) / np.exp(a * df["temperature_2m"] / (b + df["temperature_2m"]))
    return df

def era_daily(point, start, end):
    """Daily values of the native ERA5-Land cell containing `point` (crs=ERA_PROJ); one getInfo per calendar year (keeps payloads small)."""
    parts = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        s, e = max(start, f"{y}-01-01"), min(end, f"{y}-12-31")
        if s > e:
            continue
        def f(img):
            v = img.select(ERA_BANDS).reduceRegion(ee.Reducer.first(), point, crs=ERA_PROJ)
            return ee.Feature(None, v.set("date", img.date().format("YYYY-MM-dd")))
        parts.append(fc_to_df(ERA5L_D.filterDate(s, ee.Date(e).advance(1, "day")).map(f)))
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    return era_postprocess(_dated(df)) if not df.empty else df

def era_monthly(point, y0, y1):
    """Monthly means (precip: monthly sum; hot days: count of Tmax > 30 °C) computed server-side, one getInfo."""
    start = ee.Date(f"{y0}-01-01"); n = (y1 - y0 + 1) * 12
    def f(m):
        d0 = start.advance(m, "month"); d1 = d0.advance(1, "month")
        sub = ERA5L_D.filterDate(d0, d1)
        mean = sub.select([b for b in ERA_BANDS if b != "total_precipitation_sum"]).mean()
        props = mean.reduceRegion(ee.Reducer.first(), point, crs=ERA_PROJ)
        if "total_precipitation_sum" in ERA_BANDS:
            props = props.combine(sub.select("total_precipitation_sum").sum().reduceRegion(ee.Reducer.first(), point, crs=ERA_PROJ))
        if "temperature_2m_max" in ERA_BANDS:
            hot = sub.select("temperature_2m_max").map(lambda i: i.gt(273.15 + 30).rename("hot")).sum().reduceRegion(ee.Reducer.first(), point, crs=ERA_PROJ)
            props = props.set("days_gt_30C", hot.get("hot"))
        return ee.Feature(None, props.set("date", d0.format("YYYY-MM-dd")).set("n_days", sub.size()))
    parts = [fc_to_df(ee.FeatureCollection(ee.List.sequence(i0, i1 - 1).map(f))) for i0, i1 in months_chunks(n, 48)]
    parts = [p for p in parts if not p.empty]
    df = _dated(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame()
    df = df[df.n_days > 0] if not df.empty else df
    return era_postprocess(df) if not df.empty else df

def gdd_by_date(point, years, base_c, start_mmdd="07-01", until_mmdd=("09-01", "10-01", "11-01")):
    """Σ(T2m − base)+ from start_mmdd up to the day BEFORE each date in until_mmdd (filterDate end is exclusive), per year,
    server-side; T2m is the ERA5-Land daily mean of 24 hourly values. Evaluated 8 years at a time."""
    years = list(years); parts = []
    for i in range(0, len(years), 8):
        rows = []
        for y in years[i:i + 8]:
            props = {"year": y, "base_c": base_c}
            for u in until_mmdd:
                sub = ERA5L_D.filterDate(f"{y}-{start_mmdd}", f"{y}-{u}").select("temperature_2m")
                gdd = sub.map(lambda im: im.subtract(273.15 + base_c).max(0).rename("gdd")).sum()
                props[f"gdd_to_{u}"] = gdd.reduceRegion(ee.Reducer.first(), point, crs=ERA_PROJ).get("gdd")
            rows.append(ee.Feature(None, props))
        parts.append(fc_to_df(ee.FeatureCollection(rows)))
    return pd.concat([p for p in parts if not p.empty], ignore_index=True)

if EE_OK:
    # (a) monthly 1980–1982 and 1991–2024 at the ERA5-Land cell of EACH site. The two sites are a few km apart and may share
    #     one 9 km cell; the cell centres are printed so the reader knows whether the two series are identical.
    try:
        proj = ee.Image(ERA5L_D.first()).select(ERA_BANDS[0]).projection()
        cell_centre = {SITE_SHORT[site]: getinfo(ee.Image.pixelLonLat().reproject(proj).reduceRegion(ee.Reducer.first(), GEOMS[site]["point"], crs=proj)) for site in SITE_LIST}
    except Exception as exc:
        cell_centre = {"note": f"cell centres not retrieved: {exc}"}
    print("ERA5-Land cell centres (same values = same cell):", cell_centre)
    era_parts = []
    for site in SITE_LIST:
        a = era_monthly(GEOMS[site]["point"], ERA_LONG_START, 2024); a["site"] = SITE_SHORT[site]; era_parts.append(a)
    era_mon = pd.concat(era_parts, ignore_index=True)
    # identity check: two different native cells must not give identical series
    _chk = era_mon.pivot_table(index="date", columns="site", values="temperature_2m")
    if _chk.shape[1] == 2 and np.allclose(_chk.iloc[:, 0].dropna(), _chk.iloc[:, 1].dropna()[: len(_chk.iloc[:, 0].dropna())], atol=1e-9, equal_nan=True):
        print("WARNING: the two sites returned identical monthly temperatures. Check cell_centre above; if the centres differ, the sampling is wrong.")
    else:
        print("ERA5-Land check: HC and UFPR monthly series differ (distinct native cells); mean |ΔT2m| =", round(float((_chk.iloc[:, 0] - _chk.iloc[:, 1]).abs().mean()), 3), "°C")
    save_df(era_mon, "era5land_monthly_1961_2024.csv", "ERA5-Land daily aggregates (Muñoz-Sabater et al. 2021)", "ECMWF/ERA5_LAND/DAILY_AGGR",
            {"sites": SITE_LIST, "cell_centres": cell_centre, "years": [ERA_LONG_START, 2024], "sampling": "native cell (crs=ERA_PROJ)"}, "VERIFIED asset")
    # climatologies per site: 1991–2020 (standard normal) and 1961–1990 (fixed reference for long-term change), anomalies against both,
    # and the percentile rank of every month among all years of the same calendar month (1961–2024)
    vars_ = [v for v in ["temperature_2m", "temperature_2m_max", "temperature_2m_min", "rh_pct", "precip_mm", "ssrd_MJ_m2", "wind10_ms", "volumetric_soil_water_layer_1", "days_gt_30C"] if v in era_mon]
    era_mon["month"] = era_mon.date.dt.month; era_mon["year"] = era_mon.date.dt.year
    ref = era_mon[(era_mon.year >= REF_START) & (era_mon.year <= REF_END)]
    clim = ref.groupby(["site", "month"])[vars_].agg(["mean", "std"]); clim.columns = [f"{a}_{b}" for a, b in clim.columns]
    ref2 = era_mon[(era_mon.year >= ALT_REF[0]) & (era_mon.year <= ALT_REF[1])]
    clim2 = ref2.groupby(["site", "month"])[vars_].mean(); clim2.columns = [f"{v}_mean_{ALT_REF[0]}_{ALT_REF[1]}" for v in clim2.columns]
    anom = era_mon.merge(clim.reset_index(), on=["site", "month"], how="left").merge(clim2.reset_index(), on=["site", "month"], how="left")
    for v in vars_:
        anom[v + "_anom"] = anom[v] - anom[v + "_mean"]; anom[v + "_z"] = anom[v + "_anom"] / anom[v + "_std"].replace(0, np.nan)
        anom[f"{v}_anom_{ALT_REF[0]}_{ALT_REF[1]}"] = anom[v] - anom[f"{v}_mean_{ALT_REF[0]}_{ALT_REF[1]}"]
        anom[v + "_rank_pct_all_years"] = anom.groupby(["site", "month"])[v].rank(pct=True).round(2)
    anom["pollen_year"] = anom.date.apply(pollen_year)
    save_df(anom, "era5land_monthly_anomalies_vs_1991_2020.csv", "derived from ERA5-Land", "notebook",
            {"ref": [REF_START, REF_END], "alt_ref": list(ALT_REF), "rank_years": [ERA_LONG_START, 2024], "per_site": True}, "DERIVED")
    # (b) daily series for the campaign windows, at the campaign's own site
    era_daily_series = {}
    for camp, (s, e, site, _) in CAMPAIGNS.items():
        s_ext = f"{int(s[:4]) - 1}-07-01"
        df = era_daily(GEOMS[site]["point"], s_ext, e); df["site"] = SITE_SHORT[site]
        save_df(df, f"era5land_daily_{camp}.csv", "ERA5-Land daily aggregates", "ECMWF/ERA5_LAND/DAILY_AGGR", {"campaign": camp, "site": site, "window": [s_ext, e]}, "VERIFIED asset")
        era_daily_series[camp] = df
    # (c) thermal time per year (1991–2024 plus 1981) for three bases, up to 1 Sep / 1 Oct / 1 Nov, per site
    gparts = []
    for site in SITE_LIST:
        for b in (0.0, 5.0, 10.0):
            g = gdd_by_date(GEOMS[site]["point"], list(range(REF_START, 2025)) + [1981], b); g["site"] = SITE_SHORT[site]; gparts.append(g)
    gdd_all = pd.concat(gparts, ignore_index=True)
    for col in [c for c in gdd_all.columns if c.startswith("gdd_to_")]:
        gdd_all[col + "_rank_pct"] = gdd_all[gdd_all.year >= REF_START].groupby(["site", "base_c"])[col].rank(pct=True).round(2)
    save_df(gdd_all, "thermal_time_from_1Jul_1991_2024.csv", "derived from ERA5-Land", "notebook gdd_by_date",
            {"start": "07-01", "bases": [0, 5, 10], "until": ["09-01", "10-01", "11-01"], "per_site": True}, "PARAMETER (bases, start date)")
    display(gdd_all[gdd_all.year.isin([1981, 2018, 2023]) & (gdd_all.base_c == 5.0)].sort_values(["site", "year"]))

    # figure: monthly temperature and rainfall anomalies for the three pollen years (each at its own site's cell)
    camp_site = {"1981/82": "HC", "2017/18": "UFPR", "2018/19": "UFPR", "2023/24": "UFPR"}
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)
    for camp, pys in CAMPAIGN_PY.items():
        for py in pys:
            seg = anom[(anom.pollen_year == py) & (anom.site == camp_site[py])].sort_values("date")
            x = ((seg.month - POLLEN_YEAR_START_MONTH) % 12) + 1
            axes[0].plot(x, seg["temperature_2m_anom"], marker="o", label=py); axes[1].bar(x + {"1981/82": -.25, "2017/18": -.1, "2018/19": .05, "2023/24": .25}.get(py, 0), seg["precip_mm_anom"], width=.15, label=py)
    axes[0].axhline(0, color="k", lw=.8); axes[1].axhline(0, color="k", lw=.8)
    axes[0].set_ylabel("T2m anomaly, °C (vs 1991–2020)"); axes[1].set_ylabel("rain anomaly, mm/month")
    for ax in axes:
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(["Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May", "Jun"]); ax.legend(fontsize=8)
    save_fig("era5land_anomalies_pollen_years.png")

# %% [markdown]
# ### S9.5 · INMET automatic station A807 (Curitiba), from the yearly "Dados Históricos" zip files
#
# Station A807 shares the Centro Politécnico site with the conventional station 83842 (Fritzsons et al., 2023). Hourly values are
# turned into daily values when at least 20 of 24 hours are valid (`INMET_MIN_HOURS`), and into monthly values when at least 25 days
# are valid (`INMET_MIN_DAYS`). The station is compared with ERA5-Land, 2003–2024. Used in: Results, Figure S7, Table S4.

# %%
INMET_CODES = ("A807",)          # PARAMETER: automatic station(s) to extract from the yearly zips
INMET_MIN_HOURS = 20             # PARAMETER: valid hours per UTC day for a daily mean / sum / max / min
INMET_MIN_DAYS = 25              # PARAMETER: valid days per month for a monthly value

INMET_VARS = {   # standard name -> substrings (accent-free, upper case) that identify the column in either layout
    "precip_mm": ["PRECIPITACAO TOTAL"], "pressure_hPa": ["PRESSAO ATMOSFERICA AO NIVEL DA ESTACAO"], "rad_kJ_m2": ["RADIACAO GLOBAL"],
    "t2m": ["TEMPERATURA DO AR - BULBO SECO", "TEMPERATURA DO AR, BULBO SECO"], "tdew": ["TEMPERATURA DO PONTO DE ORVALHO"],
    "tmax_h": ["TEMPERATURA MAXIMA NA HORA ANT"], "tmin_h": ["TEMPERATURA MINIMA NA HORA ANT"],
    "rh_pct": ["UMIDADE RELATIVA DO AR, HORARIA", "UMIDADE RELATIVA DO AR HORARIA"], "rh_max_h": ["UMIDADE REL. MAX"], "rh_min_h": ["UMIDADE REL. MIN"],
    "wind_dir_deg": ["VENTO, DIRECAO"], "gust_ms": ["VENTO, RAJADA"], "wind_ms": ["VENTO, VELOCIDADE"]}

def parse_inmet_hourly(raw_bytes, source_name=""):
    """One station-year file of the Dados Históricos service -> (hourly DataFrame in UTC, metadata dict). Accepts the
    2000–2018 layout (`DATA (YYYY-MM-DD);HORA (UTC)`, `2011-01-01;00:00`) and the 2019+ layout (`Data;Hora UTC`,
    `2019/01/01;0000 UTC`)."""
    lines = raw_bytes.decode("latin-1").splitlines()
    hdr = next((i for i, ln in enumerate(lines[:25]) if ln.count(";") >= 10), None)
    if hdr is None:
        raise ValueError(f"{source_name}: no header line with ≥ 10 ';' in the first 25 lines")
    meta = {}
    for ln in lines[:hdr]:
        k, _, v = ln.partition(":;")
        if _:
            meta[_norm(k)] = v.strip()
    def _num(key):
        v = next((meta[k] for k in meta if key in k), None)
        try:
            return float(str(v).replace(",", "."))
        except (TypeError, ValueError):
            return None
    meta_out = {"station_code": next((meta[k] for k in meta if "CODIGO" in k), None), "station_name": next((meta[k] for k in meta if "ESTACAO" in k), None),
                "uf": meta.get("UF"), "lat": _num("LATITUDE"), "lon": _num("LONGITUDE"), "alt_m": _num("ALTITUDE"),
                "founded": next((meta[k] for k in meta if "FUNDACAO" in k), None), "layout": "2019+" if _norm(lines[hdr]).startswith("DATA;HORA UTC") else "2000-2018", "source": source_name}
    raw = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";", dtype=str, keep_default_na=False, engine="python")
    raw = raw.loc[:, [c for c in raw.columns if not str(c).startswith("Unnamed")]]
    cols = list(raw.columns)
    date = pd.to_datetime(raw[cols[0]].str.strip().str.replace("/", "-", regex=False), format="%Y-%m-%d", errors="coerce")
    hour = pd.to_numeric(raw[cols[1]].str.extract(r"(\d{1,2})")[0], errors="coerce")
    out = pd.DataFrame({"datetime_utc": date + pd.to_timedelta(hour, unit="h")})
    mapped = {}
    for std, keys in INMET_VARS.items():
        col = next((c for c in cols[2:] if any(k in _norm(c) for k in keys)), None)
        if col is not None:
            v = pd.to_numeric(raw[col].str.strip().str.replace(",", ".", regex=False), errors="coerce")
            out[std] = v.mask(v <= -9999)
            mapped[std] = col
    out["station_code"] = meta_out["station_code"]
    meta_out["columns_mapped"] = mapped; meta_out["columns_unmapped"] = [c for c in cols[2:] if c not in mapped.values()]
    return out.dropna(subset=["datetime_utc"]).reset_index(drop=True), meta_out

def load_bdmep(path):
    """Daily BDMEP export (conventional station): `;`-separated, decimal comma, metadata header, first column 'Data Medicao'."""
    with open(path, encoding="latin-1") as fh:
        lines = fh.readlines()
    hdr = next(i for i, l in enumerate(lines) if _norm(l).startswith(("DATA", "DATA MEDICAO")))
    df = pd.read_csv(io.StringIO("".join(lines[hdr:])), sep=";", decimal=",", encoding="latin-1")
    df.columns = [c.strip().lower() for c in df.columns]
    return df.loc[:, ~df.columns.str.startswith("unnamed")]

def inmet_from_folder(folder, codes=INMET_CODES):
    """Streams every *.zip in the folder (one per year, all stations) and parses only the members of `codes`; also parses
    loose hourly CSVs of the same layout. Returns (hourly DataFrame, inventory DataFrame, list of metadata dicts)."""
    hourly, inv, metas = [], [], []
    for zp in sorted(glob.glob(os.path.join(folder, "*.zip")) + glob.glob(os.path.join(folder, "*.ZIP"))):
        with zipfile.ZipFile(zp) as z:
            names = z.namelist(); hits = [n for n in names if n.upper().endswith(".CSV") and any(f"_{c}_" in os.path.basename(n).upper() for c in codes)]
            inv.append({"file": os.path.basename(zp), "members": len(names), "station_members": len(hits), "matched": "; ".join(os.path.basename(h) for h in hits)})
            for n in hits:
                try:
                    df, meta = parse_inmet_hourly(z.read(n), f"{os.path.basename(zp)}:{os.path.basename(n)}"); hourly.append(df); metas.append(meta)
                except Exception as exc:
                    print("INMET member not parsed:", zp, n, "->", exc)
    for csv in sorted(glob.glob(os.path.join(folder, "*.csv")) + glob.glob(os.path.join(folder, "*.CSV"))):
        with open(csv, "rb") as fh:
            head = fh.read(4000).decode("latin-1")
        if any(ln.count(";") >= 10 for ln in head.splitlines()[:25]):
            try:
                df, meta = parse_inmet_hourly(open(csv, "rb").read(), os.path.basename(csv)); hourly.append(df); metas.append(meta)
                inv.append({"file": os.path.basename(csv), "members": 1, "station_members": 1, "matched": meta.get("station_code")})
            except Exception as exc:
                print("INMET csv not parsed:", csv, "->", exc)
        else:
            inv.append({"file": os.path.basename(csv), "members": 1, "station_members": 0, "matched": "daily BDMEP layout? -> load_bdmep"})
    h = pd.concat(hourly, ignore_index=True).drop_duplicates("datetime_utc").sort_values("datetime_utc") if hourly else pd.DataFrame()
    return h, pd.DataFrame(inv), metas

def inmet_daily_from_hourly(h):
    """UTC-day aggregates with validity counts; a day needs ≥ INMET_MIN_HOURS valid hours."""
    g = h.groupby(h.datetime_utc.dt.floor("D"))
    d = pd.DataFrame({"n_hours_t2m": g["t2m"].count(), "t2m": g["t2m"].mean(), "tmax": g["tmax_h"].max() if "tmax_h" in h else np.nan, "tmin": g["tmin_h"].min() if "tmin_h" in h else np.nan,
                      "n_hours_precip": g["precip_mm"].count() if "precip_mm" in h else 0, "precip_mm": g["precip_mm"].sum(min_count=1) if "precip_mm" in h else np.nan,
                      "rh_pct": g["rh_pct"].mean() if "rh_pct" in h else np.nan, "wind_ms": g["wind_ms"].mean() if "wind_ms" in h else np.nan,
                      "gust_ms": g["gust_ms"].max() if "gust_ms" in h else np.nan, "n_hours_rad": g["rad_kJ_m2"].count() if "rad_kJ_m2" in h else 0,
                      "rad_MJ_m2": (g["rad_kJ_m2"].sum(min_count=1) / 1000) if "rad_kJ_m2" in h else np.nan})
    d.loc[d.n_hours_t2m < INMET_MIN_HOURS, ["t2m", "tmax", "tmin", "rh_pct", "wind_ms", "gust_ms"]] = np.nan
    d.loc[d.n_hours_precip < INMET_MIN_HOURS, "precip_mm"] = np.nan
    d.loc[d.n_hours_rad < 6, "rad_MJ_m2"] = np.nan          # radiation is reported for daylight hours only; fewer than 6 valid hours = no usable daily sum
    return d.rename_axis("date").reset_index()

def inmet_monthly_from_daily(d):
    d = d.assign(month_start=d.date.dt.to_period("M").dt.to_timestamp())
    g = d.groupby("month_start")
    m = pd.DataFrame({"n_days_t": g["t2m"].count(), "t2m": g["t2m"].mean(), "tmax": g["tmax"].mean(), "tmin": g["tmin"].mean(),
                      "tmax_abs": g["tmax"].max(), "days_gt_30C": g["tmax"].apply(lambda s: int((s > 30).sum())),
                      "n_days_p": g["precip_mm"].count(), "precip_mm": g["precip_mm"].sum(min_count=1), "rh_pct": g["rh_pct"].mean(), "rad_MJ_m2": g["rad_MJ_m2"].mean()})
    m.loc[m.n_days_t < INMET_MIN_DAYS, ["t2m", "tmax", "tmin", "tmax_abs", "days_gt_30C"]] = np.nan
    m.loc[m.n_days_p < INMET_MIN_DAYS, "precip_mm"] = np.nan
    return m.rename_axis("date").reset_index()

def _bias_stats(a, b):
    """a = ERA5-Land, b = station; both Series aligned. Returns bias (a−b), RMSE, Pearson r, n."""
    m = pd.concat([a, b], axis=1).dropna()
    if len(m) < 3:
        return {"bias": None, "rmse": None, "r": None, "n": int(len(m))}
    x, y = m.iloc[:, 0].astype(float), m.iloc[:, 1].astype(float)
    r = round(float(np.corrcoef(x, y)[0, 1]), 3) if x.std() > 0 and y.std() > 0 else None
    return {"bias": round(float((x - y).mean()), 3), "rmse": round(float(np.sqrt(((x - y) ** 2).mean())), 3), "r": r, "n": int(len(m))}

inmet_h, inmet_inv, inmet_meta = inmet_from_folder(os.path.join(RAW_IN, "inmet"))
if not inmet_inv.empty:
    display(inmet_inv)
if inmet_h.empty:
    print("INMET: no hourly station data found in raw/inmet/ (put the yearly zips there)")
else:
    layouts = sorted({m["layout"] for m in inmet_meta}); st = inmet_meta[0]
    print(f"INMET {st['station_code']} {st['station_name']} ({st['lat']}, {st['lon']}, {st['alt_m']} m, founded {st['founded']}): "
          f"{len(inmet_h)} hourly rows, {inmet_h.datetime_utc.min().date()} → {inmet_h.datetime_utc.max().date()}, layouts met: {layouts}")
    print("columns mapped:", st["columns_mapped"]); print("columns not used:", st["columns_unmapped"])
    y0, y1 = inmet_h.datetime_utc.dt.year.min(), inmet_h.datetime_utc.dt.year.max()
    save_df(inmet_h, f"inmet_{st['station_code']}_hourly_utc_{y0}_{y1}.csv", "INMET Dados Históricos (automatic station, hourly UTC)", "portal.inmet.gov.br/dadoshistoricos",
            {"station": st, "codes": list(INMET_CODES), "missing_value": -9999}, "FILE (layout verified on the 2011 file)")
    inmet_d = inmet_daily_from_hourly(inmet_h)
    save_df(inmet_d, f"inmet_{st['station_code']}_daily_utc.csv", "derived from INMET hourly", "notebook inmet_daily_from_hourly", {"day": "UTC", "INMET_MIN_HOURS": INMET_MIN_HOURS}, "PARAMETER (validity thresholds)")
    inmet_m = inmet_monthly_from_daily(inmet_d)
    save_df(inmet_m, f"inmet_{st['station_code']}_monthly.csv", "derived from INMET daily", "notebook inmet_monthly_from_daily", {"INMET_MIN_DAYS": INMET_MIN_DAYS}, "PARAMETER")
    # (a) station climatology over its own record and campaign-year anomalies (a 22-year mean, not a WMO normal)
    inmet_m["month"] = inmet_m.date.dt.month; inmet_m["year"] = inmet_m.date.dt.year
    full = inmet_m[(inmet_m.year >= 2003) & (inmet_m.year <= 2024)]
    clim_st = full.groupby("month")[["t2m", "tmax", "tmin", "precip_mm", "days_gt_30C"]].mean().add_suffix("_clim")
    st_an = inmet_m.merge(clim_st.reset_index(), on="month", how="left")
    for v in ("t2m", "tmax", "tmin", "precip_mm", "days_gt_30C"):
        st_an[v + "_anom"] = st_an[v] - st_an[v + "_clim"]
    st_an["pollen_year"] = st_an.date.apply(pollen_year)
    save_df(st_an, f"inmet_{st['station_code']}_monthly_anomalies_vs_2003_2024.csv", "derived from INMET monthly", "notebook", {"clim_years": [2003, 2024], "note": "22-year station mean, not a WMO normal"}, "DERIVED")
    # (b) ERA5-Land vs station: monthly at both cells, 2003–2024
    _em = os.path.join(P1, "derived", "era5land_monthly_1961_2024.csv")
    rows = []
    if os.path.exists(_em):
        em = pd.read_csv(_em, parse_dates=["date"])
        for site_short, g in em.groupby("site"):
            mm = g.merge(inmet_m, on="date", suffixes=("_era", "_st"))
            pairs = [("temperature_2m", "t2m"), ("temperature_2m_max", "tmax"), ("temperature_2m_min", "tmin"), ("precip_mm_era", "precip_mm_st"), ("days_gt_30C_era", "days_gt_30C_st")]
            for a, b in pairs:
                if a in mm and b in mm:
                    r = _bias_stats(mm[a], mm[b]); r.update({"scale": "monthly 2003–2024", "era_cell": site_short, "variable": b.replace("_st", "")}); rows.append(r)
                    if b in ("t2m", "tmax", "tmin"):
                        for mo, gm in mm.groupby(mm.date.dt.month):
                            rr = _bias_stats(gm[a], gm[b]); rr.update({"scale": f"monthly, calendar month {mo:02d}", "era_cell": site_short, "variable": b}); rows.append(rr)
    else:
        print("ERA5-Land monthly file not found. Run S9 first; the station products above are complete on their own.")
    # (c) ERA5-Land vs station: daily, campaign windows (UFPR cell files written by S9)
    for camp in ("hirst_2018", "hirst_2023_24"):
        _ed = os.path.join(P1, "derived", f"era5land_daily_{camp}.csv")
        if os.path.exists(_ed):
            ed = pd.read_csv(_ed, parse_dates=["date"]).merge(inmet_d, on="date", suffixes=("_era", "_st"))
            for a, b in (("temperature_2m", "t2m"), ("temperature_2m_max", "tmax"), ("temperature_2m_min", "tmin"), ("precip_mm_era", "precip_mm_st")):
                if a in ed and b in ed:
                    r = _bias_stats(ed[a], ed[b]); r.update({"scale": f"daily, {camp} window", "era_cell": "UFPR", "variable": b.replace("_st", "")}); rows.append(r)
            if {"temperature_2m_max", "tmax"} <= set(ed):
                rows.append({"scale": f"daily, {camp} window", "era_cell": "UFPR", "variable": "days_gt_30C (count in window)", "bias": int((ed.temperature_2m_max > 30).sum()) - int((ed.tmax > 30).sum()),
                             "rmse": None, "r": None, "n": int(ed.tmax.notna().sum())})
    bias = pd.DataFrame(rows)
    if not bias.empty:
        save_df(bias, "era5land_vs_inmet_bias.csv", "derived (ERA5-Land minus INMET A807)", "notebook S9.5", {"design": "Menezes et al. 2026; Krüger & Di Napoli 2022"}, "DERIVED")
        show = bias[~bias.scale.str.contains("calendar month")]
        display(show.pivot_table(index=["scale", "era_cell"], columns="variable", values=["bias", "r"], aggfunc="first").round(2))
        tm = bias[(bias.variable == "tmax") & bias.scale.str.startswith("daily")]
        if len(tm):
            ok = (tm.bias.abs() < 1.0).all() and (tm.r > 0.9).all()
            print("Decision rule (Tmax, daily, campaign windows): |bias| < 1 °C and r > 0.9 →", "PASS: ERA5-Land absolute values may be reported with the bias stated" if ok else "FAIL: report station values for the campaign years; ERA5-Land for anomalies only")
        # figure: seasonal bias of T2m/Tmax/Tmin per calendar month (HC cell, nearest to the station) + daily Tmax scatter for 2023–24
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for v in ("t2m", "tmax", "tmin"):
            seg = bias[(bias.variable == v) & bias.scale.str.contains("calendar month") & (bias.era_cell == "HC")].copy()
            if len(seg):
                seg["mo"] = seg.scale.str[-2:].astype(int); seg = seg.sort_values("mo"); axes[0].plot(seg.mo, seg.bias, marker="o", label=v)
        axes[0].axhline(0, color="k", lw=.8); axes[0].set_xticks(range(1, 13)); axes[0].set_ylabel("ERA5-Land − A807, °C\n(monthly means 2003–2024, HC cell)"); axes[0].set_xlabel("calendar month"); axes[0].legend(fontsize=8)
        _ed = os.path.join(P1, "derived", "era5land_daily_hirst_2023_24.csv")
        if os.path.exists(_ed):
            ed = pd.read_csv(_ed, parse_dates=["date"]).merge(inmet_d, on="date")
            if {"temperature_2m_max", "tmax"} <= set(ed):
                axes[1].scatter(ed.tmax, ed.temperature_2m_max, s=6, alpha=.5); lim = [min(ed.tmax.min(), ed.temperature_2m_max.min()), max(ed.tmax.max(), ed.temperature_2m_max.max())]
                axes[1].plot(lim, lim, "k--", lw=.8); axes[1].axvline(30, color="grey", lw=.6); axes[1].axhline(30, color="grey", lw=.6)
                axes[1].set_xlabel("A807 daily Tmax, °C (UTC day)"); axes[1].set_ylabel("ERA5-Land Tmax, UFPR cell, °C"); axes[1].set_title("2023–24 window", fontsize=10)
        save_fig("inmet_vs_era5land.png")
# daily BDMEP exports of the conventional station 83842 placed in raw/inmet/ are listed here
_bd = [f for f in glob.glob(os.path.join(RAW_IN, "inmet", "*.csv")) if not any(ln.count(";") >= 10 for ln in open(f, encoding="latin-1").read(4000).splitlines()[:25])]
print("BDMEP daily files present:", [os.path.basename(f) for f in _bd] or "none")

# %% [markdown]
# ## S10 · Seasonal rainfall of each pollen year, 1981–2024 (CHIRPS v2.0)
#
# CHIRPS v2.0 daily rainfall (Funk et al., 2015) within 10 km of each site, summed over June–August before the pollen year,
# September–November, December–February and March–May, and ranked among the 43 pollen years 1981/82–2023/24. A window with a
# missing month is left empty. Output: `chirps_monthly_10km_1981_2024.csv`, `chirps_window_sums_by_pollen_year.csv`. Used in: Results, Figure S6, Table S4.

# %%
def chirps_monthly(geom, y0, y1):
    col = ee.ImageCollection("UCSB-CHG/CHIRPS/DAILY").select("precipitation")
    proj = ee.Image(col.first()).projection()          # native 0.05° grid: composites lose it, so it is passed explicitly (see S9 note)
    start = ee.Date(f"{y0}-01-01"); n = (y1 - y0 + 1) * 12
    def f(m):
        d0 = start.advance(m, "month"); d1 = d0.advance(1, "month"); sub = col.filterDate(d0, d1)
        tot = sub.sum().reduceRegion(ee.Reducer.mean(), geom, crs=proj, maxPixels=1e9).get("precipitation")
        return ee.Feature(None, {"date": d0.format("YYYY-MM-dd"), "precip_mm": tot, "n_days": sub.size()})
    parts = [fc_to_df(ee.FeatureCollection(ee.List.sequence(i0, i1 - 1).map(f))) for i0, i1 in months_chunks(n, 48)]
    parts = [p for p in parts if not p.empty]
    df = _dated(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame()
    return df[df.n_days > 0] if not df.empty else df

def window_sums(dfm, value="precip_mm"):
    """Season-window sums per pollen year: JJA (the June–August BEFORE the pollen year, season_pollen_year), SON, DJF, MAM (inside it),
    and the whole July–June pollen year. A window with a missing month is NaN."""
    d = dfm.copy(); d["py"] = d.date.apply(pollen_year); d["spy"] = d.date.apply(season_pollen_year); d["m"] = d.date.dt.month
    win = {"JJA_preseason": [6, 7, 8], "SON_spring": [9, 10, 11], "DJF_summer": [12, 1, 2], "MAM_autumn": [3, 4, 5]}
    rows = []
    for py, g in d.groupby("py"):
        if len(g) < 12:
            continue
        r = {"pollen_year": py, "annual": g[value].sum()}
        gs = d[d.spy == py]
        for k, ms in win.items():
            sel = gs[gs.m.isin(ms)]
            r[k] = sel[value].sum() if len(sel) == len(ms) else np.nan
        rows.append(r)
    out = pd.DataFrame(rows)
    for k in ["annual", *win]:
        out[k + "_rank_pct"] = out[k].rank(pct=True).round(2)
    return out

if EE_OK:
    chparts, chwparts = [], []
    for site in SITE_LIST:
        ch = chirps_monthly(GEOMS[site]["buf_10km"], 1981, 2024); ch["site"] = SITE_SHORT[site]; chparts.append(ch)
        w = window_sums(ch); w["site"] = SITE_SHORT[site]; chwparts.append(w)
    ch_all, chw = pd.concat(chparts, ignore_index=True), pd.concat(chwparts, ignore_index=True)
    save_df(ch_all, "chirps_monthly_10km_1981_2024.csv", "CHIRPS v2.0 daily (Funk et al. 2015)", "UCSB-CHG/CHIRPS/DAILY", {"sites": SITE_LIST, "buffer_km": 10}, "VERIFIED asset")
    save_df(chw, "chirps_window_sums_by_pollen_year.csv", "derived from CHIRPS", "notebook window_sums", {"windows": "JJA/SON/DJF/MAM", "per_site": True}, "PARAMETER (windows)")
    display(chw[chw.pollen_year.isin(["1981/82", "2017/18", "2018/19", "2023/24"])].sort_values(["site", "pollen_year"]))

# %% [markdown]
# ## S11 · ENSO phase of each campaign season (Relative Oceanic Niño Index)
#
# The Relative Oceanic Niño Index (RONI) of the NOAA Climate Prediction Center: the ERSSTv6 Niño-3.4 sea-surface temperature anomaly
# minus the 20° N–20° S tropical-mean anomaly, rescaled to the variance of the Niño-3.4 index (L'Heureux et al., 2024; NOAA Climate
# Prediction Center, 2026). Output: `roni_long.csv`. Used in: Results, Figure S6d, Text S2, Table S4.

# %%
ONI_SEASONS = ["DJF", "JFM", "FMA", "MAM", "AMJ", "MJJ", "JJA", "JAS", "ASO", "SON", "OND", "NDJ"]
def read_cpc_seasonal(url, local):
    """CPC 'SEAS YR TOTAL ANOM' text files (RONI.ascii.txt): long DataFrame (year, period 1..12, season, value = last column)."""
    if not os.path.exists(local):
        try:
            urllib.request.urlretrieve(url, local)
        except Exception as exc:
            print("download failed:", exc, "; save the file manually as", local); return pd.DataFrame()
    rows = []
    for line in open(local, encoding="utf-8", errors="ignore"):
        tok = line.split()
        if len(tok) >= 3 and tok[0] in ONI_SEASONS and tok[1].isdigit():
            rows.append({"year": int(tok[1]), "period": ONI_SEASONS.index(tok[0]) + 1, "season": tok[0], "value": float(tok[-1])})
    return pd.DataFrame(rows)

roni = read_cpc_seasonal("https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt", os.path.join(P1, "raw", "enso", "RONI.ascii.txt"))
require(not roni.empty and roni.year.min() <= 1980 and roni.year.max() >= 2024, "RONI file read and covering 1980–2024")
camp_roni = roni[roni.year.isin([1981, 1982, 2017, 2018, 2019, 2023, 2024])].pivot(index="year", columns="season", values="value")[ONI_SEASONS]
display(camp_roni)
save_df(roni, "roni_long.csv", "NOAA CPC Relative Oceanic Niño Index (L'Heureux et al. 2024)", "https://www.cpc.ncep.noaa.gov/data/indices/RONI.ascii.txt",
        {"accessed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}, "VERIFIED index")

# %% [markdown]
# ## S12 · What exists for 1981–1982: GIMMS NDVI3g and the Landsat MSS scene inventory
#
# GIMMS NDVI3g at 1/12° (about 9 km; Pinzon and Tucker, 2014) within 10 km of the Hospital de Clínicas, compared with its 1982–2013
# climatology; and an inventory of the Landsat MSS scenes over the site in 1981–1982. Outputs: `gimms3g_ndvi_10km_HC_1981_2013_with_anomalies.csv`,
# `landsat_mss_scene_inventory_1981_82.csv`. Used in: Results, Figure S8, Table S4.

# %%
if EE_OK:
    GIMMS = ee.ImageCollection("NASA/GIMMS/3GV0")
    def gimms_series(geom, start, end):
        def f(img):
            r = img.select("ndvi").reduceRegion(ee.Reducer.mean(), geom, 9277)
            return ee.Feature(None, {"date": img.date().format("YYYY-MM-dd"), "ndvi": r.get("ndvi")})
        parts = [fc_to_df(GIMMS.filterDate(s_, ee.Date(e_).advance(1, "day")).map(f)) for s_, e_ in year_windows(start, end, 5)]
        parts = [p for p in parts if not p.empty]
        return _dated(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame()
    g = gimms_series(GEOMS[HC]["buf_10km"], "1981-07-01", "2014-01-01")
    g["year"] = g.date.dt.year; g["doy"] = g.date.dt.dayofyear
    # bin = day of year of the composite's calendar date in a non-leap year, so the 1st and 16th of each month keep their own bin
    g["bin"] = pd.to_datetime("2001-" + g.date.dt.strftime("%m-%d")).dt.dayofyear
    refg = g[(g.year >= 1982) & (g.year <= 2013)].groupby("bin")["ndvi"].agg(median="median", q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75)).reset_index()
    g = g.merge(refg, on="bin", how="left"); g["anom"] = g.ndvi - g["median"]
    save_df(g, "gimms3g_ndvi_10km_HC_1981_2013_with_anomalies.csv", "GIMMS NDVI3g (Pinzon & Tucker 2014)", "NASA/GIMMS/3GV0", {"site": HC, "buffer_km": 10, "ref": [1982, 2013]}, "VERIFIED asset; HC coordinate FILE (one 9 km pixel covers both sites)")
    seg = g[(g.date >= "1981-07-01") & (g.date <= "1982-06-30")].assign(pyd=lambda d: d.date.apply(pollen_year_day))
    refp = refg.assign(pyd=doy_to_pyday(refg.bin)).sort_values("pyd")
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.fill_between(refp.pyd, refp.q25, refp.q75, color="grey", alpha=.25, label="1982–2013 IQR"); ax.plot(refp.pyd, refp["median"], "k", lw=1, label="median")
    ax.plot(seg.pyd, seg.ndvi, "o-", ms=3, label="Jul 1981–Jun 1982")
    ax2 = ax.twinx(); ax2.bar(durham.date.apply(pollen_year_day) + 7, durham.value, width=12, alpha=.25, color="tab:brown"); ax2.set_ylabel("Poaceae, grains cm⁻² d⁻¹ (semi-monthly, FIGURE)")
    ax.set_title("GIMMS NDVI3g, ~9 km pixel(s) over Curitiba, pollen year 1981/82"); pollen_year_axis(ax); ax.set_ylabel("NDVI"); ax.legend(fontsize=8)
    save_fig("gimms_1981_82_vs_climatology.png")

    rows = []
    for cid in ("LANDSAT/LM02/C02/T1", "LANDSAT/LM03/C02/T1", "LANDSAT/LM04/C02/T1", "LANDSAT/LM02/C02/T2", "LANDSAT/LM03/C02/T2", "LANDSAT/LM04/C02/T2"):
        try:  # Tier 1 and Tier 2 (lower geometric quality); the T2 asset ids are TO CONFIRM
            col = ee.ImageCollection(cid).filterBounds(GEOMS[HC]["point"]).filterDate("1981-06-01", "1983-01-01")
            info = getinfo(col.reduceColumns(ee.Reducer.toList(3), ["system:time_start", "CLOUD_COVER", "system:index"]).get("list"))
        except Exception as exc:
            print(cid, "not readable:", str(exc)[:80]); continue
        for t, cc, idx in info:
            rows.append({"collection": cid, "date": pd.to_datetime(t, unit="ms").date(), "cloud_cover_pct": cc, "scene": idx})
    mss = pd.DataFrame(rows).sort_values("date") if rows else pd.DataFrame(columns=["collection", "date", "cloud_cover_pct", "scene"])
    save_df(mss, "landsat_mss_scene_inventory_1981_82.csv", "Landsat MSS Collection 2 Tier 1 and Tier 2 (DN)", "LANDSAT/LM02|LM03|LM04/C02/T1|T2", {"site": HC, "window": ["1981-06-01", "1982-12-31"]}, "VERIFIED assets (T1); T2 ids TO CONFIRM")
    print(f"MSS scenes over the site Jun 1981–Dec 1982: {len(mss)} (by collection: {mss.collection.value_counts().to_dict() if len(mss) else {}}); with cloud cover < 20 %: {(mss.cloud_cover_pct < 20).sum() if len(mss) else 0}")

# %% [markdown]
# ## S13 · Air quality: Sentinel-5P TROPOMI tropospheric NO₂
#
# Monthly mean tropospheric NO₂ column (Veefkind et al., 2012) within 1 km and 5 km of each sampler, July 2018 to December 2024.
# Output: `s5p_no2_monthly_<site>_buf_<r>km_2018_2024.csv`. Used in: Results (air quality), Figure S9.

# %%
def s5p_monthly(geom, start, end):
    col = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2").select("tropospheric_NO2_column_number_density")
    proj = ee.Image(col.first()).projection()          # native 0.01° grid (composites lose it; see S9 note)
    s = ee.Date(start); n = int((pd.Timestamp(end).year - pd.Timestamp(start).year) * 12 + pd.Timestamp(end).month - pd.Timestamp(start).month) + 1
    def f(m):
        d0 = s.advance(m, "month"); d1 = d0.advance(1, "month"); sub = col.filterDate(d0, d1)
        v = sub.mean().reduceRegion(ee.Reducer.mean(), geom, crs=proj, maxPixels=1e9).get("tropospheric_NO2_column_number_density")
        return ee.Feature(None, {"date": d0.format("YYYY-MM-dd"), "no2_trop_mol_m2": v, "n_img": sub.size()})
    parts = [fc_to_df(ee.FeatureCollection(ee.List.sequence(i0, i1 - 1).map(f))) for i0, i1 in months_chunks(n, 36)]
    parts = [p for p in parts if not p.empty]
    df = _dated(pd.concat(parts, ignore_index=True)) if parts else pd.DataFrame()
    return df[df.n_img > 0] if not df.empty else df

if EE_OK:
    for site in SITE_LIST:
        for ring in ("buf_1km", "buf_5km"):
            df = s5p_monthly(GEOMS[site][ring], "2018-07-01", "2024-12-01")
            save_df(df, f"s5p_no2_monthly_{SITE_SHORT[site]}_{ring}_2018_2024.csv", "Sentinel-5P TROPOMI NO2 L3 (VERIFIED asset)", "COPERNICUS/S5P/OFFL/L3_NO2", {"site": site, "ring": ring}, "VERIFIED asset")


# %% [markdown]
# ### S13.1 · SISAM: daily PM2.5, O3 and NO2 for the municipality of Curitiba
#
# SISAM, the environmental health information system of the Brazilian National Institute for Space Research (INPE), distributes
# fields of the CAMS reanalysis for Brazilian municipalities (Palmeira et al., 2019; Inness et al., 2019; Jacobson et al., 2024).
# The section reads the municipal exports of 2010–2025 from `raw/sisam/`, keeps Curitiba (IBGE code 4106902) and writes monthly
# values and the completeness of each year. Used in: Results (air quality), Figure S9, Table S4.

# %%
SISAM_UF, SISAM_MUN, SISAM_CD_MUN = "PARANA", "CURITIBA", "4106902"    # PARAMETER: municipality kept (accent-free match; IBGE 7-digit code)
SISAM_CHUNK = 500_000                                                   # rows per chunk when streaming the bulk files

def _sisam_kind(first_line):
    h = first_line.lstrip("﻿").strip().lower()
    if "datahora" in h and "municipio_nome" in h:
        return "bulk_6h"            # type A: dados_sisam-YYYY.zip -> task_NNNN.dados_sisam.YYYY.csv (all municipalities, 00/06/12/18 UTC)
    if "cd_mun" in h and "reanalise" in h:
        return "reanalise_daily"    # type B: sisam_municipio_reanalise_diario_<start>_<end>.zip (one municipality, daily)
    return "unknown"

def _sisam_read_stream(fh, kind, source):
    """Parses one open CSV stream of either SISAM layout and returns only the rows of the chosen municipality."""
    if kind == "bulk_6h":
        parts = []
        for chunk in pd.read_csv(fh, chunksize=SISAM_CHUNK, encoding="utf-8", dtype={"uf_nome": str, "municipio_nome": str}, low_memory=False):
            sel = chunk[(chunk["uf_nome"].map(_norm) == SISAM_UF) & (chunk["municipio_nome"].map(_norm) == SISAM_MUN)]
            if len(sel):
                parts.append(sel)
        df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if not df.empty:
            df["datetime_utc"] = pd.to_datetime(df["datahora"], errors="coerce"); df["date"] = df.datetime_utc.dt.floor("D"); df["hour_utc"] = df.datetime_utc.dt.hour
    else:
        df = pd.read_csv(fh, encoding="utf-8-sig", dtype={"CD_MUN": str})
        df = df[df["CD_MUN"].astype(str).str.strip() == SISAM_CD_MUN] if "CD_MUN" in df else df
        if not df.empty:
            raw = df["data"].astype(str).str.strip()
            d = pd.to_datetime(raw, format="%d/%m/%Y", errors="coerce")                  # layout seen in the 2019 export
            if d.isna().mean() > 0.5:
                d = pd.to_datetime(raw, format="%Y-%m-%d", errors="coerce")              # ISO fallback
            if d.isna().mean() > 0.5:
                d = pd.to_datetime(raw, dayfirst=True, errors="coerce")                  # last resort: let pandas infer
            if d.isna().any():
                print(f"SISAM {source}: {int(d.isna().sum())} of {len(d)} dates not parsed (examples: {raw[d.isna()].head(3).tolist()})")
            df["date"] = d; df = df[df.date.notna()]
    df["source_file"] = source
    return df

def sisam_from_folder(folder):
    """Streams every zip (and loose csv) in raw/sisam/, detects the layout from the header line and keeps the municipality rows.
    Returns (bulk 6-hourly DataFrame, daily 'reanálise' DataFrame, inventory DataFrame)."""
    bulk, rean, inv = [], [], []
    items = []
    for zp in sorted(glob.glob(os.path.join(folder, "*.zip")) + glob.glob(os.path.join(folder, "*.ZIP"))):
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            if n.lower().endswith(".csv"):
                items.append((f"{os.path.basename(zp)}:{os.path.basename(n)}", lambda z=z, n=n: z.open(n)))
    for csv in sorted(glob.glob(os.path.join(folder, "*.csv")) + glob.glob(os.path.join(folder, "*.CSV"))):
        items.append((os.path.basename(csv), lambda csv=csv: open(csv, "rb")))
    for source, opener in items:
        with opener() as fh:
            head = fh.readline().decode("utf-8-sig", errors="replace")
        kind = _sisam_kind(head)
        t0 = time.time()
        if kind == "unknown":
            inv.append({"source": source, "layout": kind, "rows_kept": 0, "header": head.strip()[:160]}); print("SISAM: unknown layout, header:", head.strip()[:200]); continue
        with opener() as fh:
            df = _sisam_read_stream(fh, kind, source)
        inv.append({"source": source, "layout": kind, "rows_kept": int(len(df)), "first": str(df.date.min().date()) if len(df) else None, "last": str(df.date.max().date()) if len(df) else None, "seconds": round(time.time() - t0, 1)})
        (bulk if kind == "bulk_6h" else rean).append(df)
    b = pd.concat(bulk, ignore_index=True).drop_duplicates("datetime_utc").sort_values("datetime_utc") if bulk else pd.DataFrame()
    r = pd.concat(rean, ignore_index=True).drop_duplicates("date").sort_values("date") if rean else pd.DataFrame()
    return b, r, pd.DataFrame(inv)

SISAM_BULK_VARS = ["co_ppb", "no2_ppb", "o3_ppb", "pm25_ugm3", "so2_ugm3", "precipitacao_mmdia", "temperatura_c", "umidade_relativa_percentual", "vento_velocidade_ms"]
SISAM_REAN_VARS = ["pm10_reanalise", "pm2_5_reanalise", "o3_reanalise", "no2_reanalise", "co_reanalise", "so2_reanalise"]

def sisam_bulk_daily(b):
    """Daily values from the four synoptic hours: mean of the values present for concentrations, temperature, humidity and wind;
    for `precipitacao_mmdia` (a daily quantity by its name) the maximum of the values present. `n_hours_*` says how many of
    the four hours carried a value. Read it before trusting a daily mean (the sample file had PM2.5 at 00 UTC only)."""
    g = b.groupby("date"); out = {}
    for v in SISAM_BULK_VARS:
        if v in b:
            out[v] = g[v].max() if v == "precipitacao_mmdia" else g[v].mean(); out["n_hours_" + v] = g[v].count()
    if "temperatura_c" in b:
        out["temperatura_c_max4"] = g["temperatura_c"].max(); out["temperatura_c_min4"] = g["temperatura_c"].min()
    return pd.DataFrame(out).rename_axis("date").reset_index()

sisam_b, sisam_r, sisam_inv = sisam_from_folder(os.path.join(RAW_IN, "sisam"))
if not sisam_inv.empty:
    display(sisam_inv)
if sisam_b.empty and sisam_r.empty:
    print("SISAM: no files in raw/sisam/ yet")
if not sisam_b.empty:
    y0, y1 = sisam_b.date.dt.year.min(), sisam_b.date.dt.year.max()
    comp = sisam_b.groupby("hour_utc")[[v for v in SISAM_BULK_VARS if v in sisam_b]].apply(lambda d: d.notna().mean()).round(2)
    print("SISAM bulk: share of rows with a value, by synoptic hour (UTC):"); display(comp)
    save_df(comp.reset_index(), "sisam_bulk_variable_completeness_by_hour.csv", "derived from SISAM bulk", "notebook", {"municipality": SISAM_MUN}, "DERIVED")
    save_df(sisam_b.drop(columns=["datahora"], errors="ignore"), f"sisam_bulk_{SISAM_MUN.lower()}_6hourly_{y0}_{y1}.csv", "SISAM bulk download (INPE/CPTEC–Fiocruz), model-based estimates at the municipal point",
            "sisam.cptec.inpe.br (dados_sisam-YYYY.zip)", {"columns": list(sisam_b.columns), "point": sisam_b[["longitude", "latitude"]].iloc[0].to_dict() if {"longitude", "latitude"} <= set(sisam_b) else None,
                                                     "model_source": "per SISAM documentation"}, "FILE (layout verified on dados_sisam-2019.zip); provenance of the estimates TO CONFIRM")
    sisam_bd = sisam_bulk_daily(sisam_b)
    save_df(sisam_bd, f"sisam_bulk_{SISAM_MUN.lower()}_daily_{y0}_{y1}.csv", "derived from SISAM bulk 6-hourly", "notebook sisam_bulk_daily", {"rule": "mean of synoptic values present; precipitation = max"}, "DERIVED; aggregation rule PARAMETER")
if not sisam_r.empty:
    y0r, y1r = sisam_r.date.dt.year.min(), sisam_r.date.dt.year.max()
    save_df(sisam_r, f"sisam_reanalise_{SISAM_MUN.lower()}_daily_{y0r}_{y1r}.csv", "SISAM municipal daily 'reanálise' export", "sisam.cptec.inpe.br (sisam_municipio_reanalise_diario)",
            {"columns": list(sisam_r.columns), "units": "not stated in the file header; check the SISAM page (bulk file states ppb for gases and µg m⁻³ for PM/SO2)"}, "FILE (layout verified 23 Nov 2026); units TO CONFIRM")
# monthly summaries (long format) for both products, the campaign-window table and a figure with the campaigns shaded
sis_rows = []
if not sisam_b.empty:
    m = sisam_bd.set_index("date")[[v for v in SISAM_BULK_VARS if v in sisam_bd]].resample("MS").agg(["mean", "count"])
    for v in m.columns.levels[0]:
        for d_, r_ in m[v].iterrows():
            sis_rows.append({"product": "bulk_6h", "variable": v, "date": d_, "mean": r_["mean"], "n_days": int(r_["count"])})
if not sisam_r.empty:
    m = sisam_r.set_index("date")[[v for v in SISAM_REAN_VARS if v in sisam_r]].resample("MS").agg(["mean", "count"])
    for v in m.columns.levels[0]:
        for d_, r_ in m[v].iterrows():
            sis_rows.append({"product": "reanalise_daily", "variable": v, "date": d_, "mean": r_["mean"], "n_days": int(r_["count"])})
sisam_m = pd.DataFrame(sis_rows)
SISAM_MIN_CLIM_YEARS = 10      # PARAMETER: years needed before a monthly climatology, anomalies and percentiles are computed
if not sisam_m.empty:
    sisam_m["pollen_year"] = sisam_m.date.apply(pollen_year); sisam_m["season_py"] = sisam_m.date.apply(season_pollen_year); sisam_m["season"] = sisam_m.date.dt.month.map({6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON", 12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM"})
    sisam_m["month"] = sisam_m.date.dt.month; sisam_m["year"] = sisam_m.date.dt.year
    # climatology over all complete months of each product/variable (a product mean over its own years, not a WMO normal), anomalies, percentile of the month among its years
    ok = sisam_m[sisam_m.n_days >= 20].copy()
    nyr = ok.groupby(["product", "variable"]).year.nunique().rename("clim_years").reset_index()
    sisam_m = sisam_m.merge(nyr, on=["product", "variable"], how="left")
    clim = ok.groupby(["product", "variable", "month"])["mean"].mean().rename("clim_mean").reset_index()
    sisam_m = sisam_m.merge(clim, on=["product", "variable", "month"], how="left")
    sisam_m["anom"] = sisam_m["mean"] - sisam_m["clim_mean"]
    sisam_m["rank_pct_all_years"] = ok.groupby(["product", "variable", "month"])["mean"].rank(pct=True).round(2)
    sisam_m.loc[sisam_m.clim_years.fillna(0) < SISAM_MIN_CLIM_YEARS, ["clim_mean", "anom", "rank_pct_all_years"]] = np.nan
    yrs_txt = {f"{p_}/{v_}": f"{int(ok[(ok['product'] == p_) & (ok.variable == v_)].year.min())}–{int(ok[(ok['product'] == p_) & (ok.variable == v_)].year.max())} ({n_} y)" for (p_, v_), n_ in ok.groupby(["product", "variable"]).year.nunique().items()}
    print("SISAM years per product/variable (complete months):", yrs_txt)
    save_df(sisam_m, f"sisam_monthly_{SISAM_MUN.lower()}.csv", "derived from SISAM products", "notebook",
            {"min_days_note": "n_days < 20 → do not interpret", "climatology": f"mean of each calendar month over all years with ≥ 20 days, only when ≥ {SISAM_MIN_CLIM_YEARS} years exist", "years": yrs_txt}, "DERIVED; SISAM_MIN_CLIM_YEARS PARAMETER")
    camp_py = sorted({py for v in CAMPAIGN_PY.values() for py in v})
    sw = sisam_m[sisam_m.season_py.isin(camp_py)].groupby(["product", "variable", "season_py", "season"]).agg(mean=("mean", "mean"), anom=("anom", "mean"), rank_pct_mean=("rank_pct_all_years", "mean"), months=("mean", "count"), clim_years=("clim_years", "first")).reset_index().rename(columns={"season_py": "pollen_year"})
    save_df(sw, "sisam_campaign_windows.csv", "derived from SISAM monthly", "notebook", {"seasons": "JJA pre-season, SON, DJF, MAM of each campaign pollen year", "anom": "season mean of the monthly anomalies against the product's own climatology"}, "DERIVED")
    if len(sw):
        display(sw.pivot_table(index=["product", "variable"], columns=["pollen_year", "season"], values=["mean", "anom"]).round(1))
    # where both products cover the same year: PM2.5 bulk (pm25_ugm3) vs 'reanálise' (pm2_5_reanalise): tells whether they are the same model field
    if not sisam_b.empty and not sisam_r.empty and "pm25_ugm3" in sisam_bd and "pm2_5_reanalise" in sisam_r:
        both = sisam_bd[["date", "pm25_ugm3"]].merge(sisam_r[["date", "pm2_5_reanalise"]], on="date").dropna()
        if len(both) > 10:
            st_ = _bias_stats(both.pm25_ugm3, both.pm2_5_reanalise); print("PM2.5 bulk vs 'reanálise' daily (bulk − reanálise):", st_)
            save_df(pd.DataFrame([st_]), "sisam_bulk_vs_reanalise_pm25.csv", "derived", "notebook", {"n_days": int(len(both))}, "DERIVED")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, (vb, vr, lab) in zip(axes, [("pm25_ugm3", "pm2_5_reanalise", "PM2.5"), ("o3_ppb", "o3_reanalise", "O₃"), ("no2_ppb", "no2_reanalise", "NO₂")]):
        for prod, v, ls in (("bulk_6h", vb, "-"), ("reanalise_daily", vr, "--")):
            seg = sisam_m[(sisam_m["product"] == prod) & (sisam_m.variable == v) & (sisam_m.n_days >= 20)].sort_values("date")
            if len(seg):
                ax.plot(seg.date, seg["mean"], ls, marker=".", label=f"{prod}: {v}")
        for camp, (s, e, _, _) in CAMPAIGNS.items():
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="grey", alpha=.12)
        ax.set_ylabel(lab + " (file units)"); ax.legend(fontsize=7)
    for ax in axes:
        ax.set_xlim(sisam_m.date.min() - pd.DateOffset(months=6), sisam_m.date.max() + pd.DateOffset(months=6))
    axes[-1].set_xlabel("month (campaign windows shaded)"); axes[0].set_title(f"SISAM monthly means, {SISAM_MUN.title()} · units as in the files; 'reanálise' units TO CONFIRM", fontsize=10)
    save_fig("sisam_monthly_curitiba.png")
    # SISAM temperature against the INMET station and the ERA5-Land HC cell (same months): a quick plausibility check of the meteorological fields
    if not sisam_b.empty and "temperatura_c" in sisam_bd:
        chk = sisam_bd.set_index("date")["temperatura_c"].resample("MS").mean().rename("sisam_t").reset_index()
        for name, path, col in (("INMET A807", os.path.join(P1, "derived", "inmet_A807_monthly.csv"), "t2m"), ("ERA5-Land HC cell", os.path.join(P1, "derived", "era5land_monthly_1961_2024.csv"), "temperature_2m")):
            if os.path.exists(path):
                o = pd.read_csv(path, parse_dates=["date"]); o = o[o.site == "HC"] if "site" in o else o
                print(f"SISAM 6-h mean temperature vs {name} (SISAM − other):", _bias_stats(chk.merge(o, on="date").sisam_t, chk.merge(o, on="date")[col]))

# %% [markdown]
# ## S15 · One table per campaign: each campaign in its environmental context
#
# Reads the tables written above and builds `SYNTHESIS_campaign_context.csv`: ENSO state, temperature and rainfall anomalies of
# June–August and September–November, days above 30 °C from September to February, thermal time to 1 October with its percentile,
# greenness dates and the MCD12Q2 dates of the season, read from the MCD12Q2 layer of the year in which the season peaks
# (layer YY+1 for pollen year YYYY/YY+1). Used in: Table S4.

# %%
def _read(name):
    p = os.path.join(P1, "derived", name)
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

synth = []
anom_df = _read("era5land_monthly_anomalies_vs_1991_2020.csv"); gdd_df = _read("thermal_time_from_1Jul_1991_2024.csv")
chw_df = _read("chirps_window_sums_by_pollen_year.csv"); ph_df = _read("phenology_metrics_mod13q1.csv")
roni_df = _read("roni_long.csv"); q2_df = _read("mcd12q2_v061_grass_median_2001_2024.csv")
_prj = os.path.join(P1, "derived", "primary_ring.json")
PR = json.load(open(_prj))["primary_ring"] if os.path.exists(_prj) else {"UFPR": "buf_10km", "HC": "buf_10km"}  # written by S6; default 10 km
print("EVI / MCD12Q2 ring used per site in the synthesis:", PR)
st_an_df = _read("inmet_A807_monthly_anomalies_vs_2003_2024.csv"); sw_df = _read("sisam_campaign_windows.csv")
if not sw_df.empty:
    sw_df["pollen_year"] = sw_df.pollen_year.astype(str)
lc5_by_site = {"UFPR": _read(f"mapbiomas_fractions_{CP}_buf_5km.csv"), "HC": _read(f"mapbiomas_fractions_{HC}_buf_5km.csv")}
lc10_by_site = {"UFPR": _read(f"mapbiomas_fractions_{CP}_buf_10km.csv"), "HC": _read(f"mapbiomas_fractions_{HC}_buf_10km.csv")}
camp_site = {"1981/82": "HC", "2017/18": "UFPR", "2018/19": "UFPR", "2023/24": "UFPR"}
pol_peak = {"1981/82": "Nov (2nd half; FIGURE 114, Camargo 2022 quotes 117)", "2017/18": "Feb 10 (FIGURE)", "2018/19": "Aug–Sep (daily max 27; monthly Sep 6, Aug 5, FIGURE)", "2023/24": "Sep 7.8 (FILE); Mar 6.1"}
for py in ["1981/82", "2017/18", "2018/19", "2023/24"]:
    y0 = int(py[:4]); st = camp_site[py]; r = {"pollen_year": py, "site": st, "pollen_maximum": pol_peak[py]}
    if not anom_df.empty:
        a = anom_df[(anom_df.pollen_year == py) & (anom_df.get("site", st) == st)]; a = a.assign(date=pd.to_datetime(a.date))
        a_s = anom_df[anom_df.get("site", st) == st].assign(date=lambda z: pd.to_datetime(z.date)); a_s = a_s[a_s.date.apply(season_pollen_year) == py]
        alt = f"temperature_2m_anom_{ALT_REF[0]}_{ALT_REF[1]}"
        for lab, ms in (("JJA", [6, 7, 8]), ("SON", [9, 10, 11]), ("DJF", [12, 1, 2]), ("MAM", [3, 4, 5])):
            s = a_s[a_s.date.dt.month.isin(ms)]
            r[f"T2m_anom_{lab}"] = round(s["temperature_2m_anom"].mean(), 2) if len(s) else None
            if alt in s:
                r[f"T2m_anom_{lab}_vs{ALT_REF[0]}_{str(ALT_REF[1])[-2:]}"] = round(s[alt].mean(), 2) if len(s) else None
            r[f"rain_anom_{lab}_mm"] = round(s["precip_mm_anom"].sum(), 0) if len(s) else None
        hot = a[a.date.dt.month.isin([9, 10, 11, 12, 1, 2])]; r["days_gt_30C_Sep_Feb"] = int(hot["days_gt_30C"].sum()) if len(hot) and "days_gt_30C" in hot else None
    if not gdd_df.empty:
        gg = gdd_df[(gdd_df.year == y0) & (gdd_df.base_c == 5.0) & (gdd_df.get("site", st) == st)]
        if len(gg):
            r["gdd5_to_1Sep"] = round(float(gg["gdd_to_09-01"].iloc[0]), 0); r["gdd5_to_1Sep_rank_pct"] = gg["gdd_to_09-01_rank_pct"].iloc[0]
            r["gdd5_to_1Oct"] = round(float(gg["gdd_to_10-01"].iloc[0]), 0); r["gdd5_to_1Oct_rank_pct"] = gg["gdd_to_10-01_rank_pct"].iloc[0]
    if not chw_df.empty:
        c = chw_df[(chw_df.pollen_year == py) & (chw_df.get("site", st) == st)]
        if len(c):
            for k in ("JJA_preseason", "SON_spring", "DJF_summer", "annual"):
                r[f"chirps_{k}_mm"] = round(float(c[k].iloc[0]), 0); r[f"chirps_{k}_rank_pct"] = c[k + "_rank_pct"].iloc[0]
    if not roni_df.empty:
        o = roni_df[(roni_df.year == y0) & (roni_df.period == 10)]   # SON of the pollen year's first calendar year
        r["RONI_SON"] = o.value.iloc[0] if len(o) else None
    # INMET A807 station anomalies (2003 → only; 22-year station mean) and the station's hot-day count in Sep–Feb
    if not st_an_df.empty and "pollen_year" in st_an_df:
        a_st = st_an_df[st_an_df.pollen_year == py]
        a_sts = st_an_df[pd.to_datetime(st_an_df.date).apply(season_pollen_year) == py]  # JJA = June–August before the pollen year
        if len(a_st):
            for lab, ms in (("JJA", [6, 7, 8]), ("SON", [9, 10, 11]), ("DJF", [12, 1, 2]), ("MAM", [3, 4, 5])):
                s_ = a_sts[pd.to_datetime(a_sts.date).dt.month.isin(ms)]
                r[f"inmet_T2m_anom_{lab}"] = round(s_["t2m_anom"].mean(), 2) if len(s_) else None
                r[f"inmet_rain_anom_{lab}_mm"] = round(s_["precip_mm_anom"].sum(), 0) if len(s_) else None
            s_ = a_st[pd.to_datetime(a_st.date).dt.month.isin([9, 10, 11, 12, 1, 2])]
            r["inmet_days_gt_30C_Sep_Feb"] = int(s_["days_gt_30C"].sum()) if len(s_) and s_["days_gt_30C"].notna().any() else None
    # SISAM seasonal means (model-based estimates; units as in the files; two products kept apart)
    if not sw_df.empty:
        for prod in ("bulk_6h", "reanalise_daily"):
            for var in ("pm25_ugm3", "o3_ppb", "no2_ppb", "pm2_5_reanalise", "o3_reanalise", "no2_reanalise"):
                for lab in ("SON", "DJF"):
                    k = sw_df[(sw_df["product"] == prod) & (sw_df.variable == var) & (sw_df.pollen_year == py) & (sw_df.season == lab)]
                    if len(k) and pd.notna(k["mean"].iloc[0]):
                        r[f"sisam_{prod}_{var}_{lab}"] = round(float(k["mean"].iloc[0]), 1)
                        if "anom" in k and pd.notna(k["anom"].iloc[0]):
                            r[f"sisam_{prod}_{var}_{lab}_anom"] = round(float(k["anom"].iloc[0]), 1)
    ring = PR.get(st, "buf_10km"); r["evi_ring_used"] = ring
    if not ph_df.empty:
        p5 = ph_df[(ph_df.pollen_year == py) & (ph_df.ring == ring) & (ph_df["mask"] == "grass") & (ph_df.get("site", st) == st)]
        r["evi_cycles"] = len(p5); r["evi_peak_dates"] = "; ".join(p5.peak.astype(str)); r["evi_senescence_dates"] = "; ".join(p5.senescence_90.astype(str))
        r["evi_onset75_dates"] = "; ".join(p5.onset_75pct_Khwarahm.astype(str)); r["evi_amplitudes"] = "; ".join(p5.amplitude.astype(str))
    # MCD12Q2 layer that holds the pollen year's growing season: the product files a cycle under the calendar year of its PEAK
    # (seen in the data: the 2018 layer carries Greenup 2017-09-18 / Peak 2018-01-10; the 2024 layer Greenup 2023-09-10 / Peak 2024-02-17),
    # so pollen year YYYY/YY+1 → layer YY+1.
    cal_year = None if py == "1981/82" else int(py[:4]) + 1
    if not q2_df.empty and cal_year:
        q = q2_df[(q2_df.year == cal_year) & (q2_df.ring == ring) & (q2_df.get("site", st) == st)]
        if q.empty:
            q = q2_df[(q2_df.year == cal_year) & (q2_df.ring == "buf_10km") & (q2_df.get("site", st) == st)]
        if len(q):
            r["mcd12q2_year"] = cal_year; r["mcd12q2_ring"] = q.ring.iloc[0]; r["mcd12q2_numcycles"] = q.NumCycles.iloc[0]; r["mcd12q2_peak_1"] = q.Peak_1.iloc[0]; r["mcd12q2_senescence_1"] = q.Senescence_1.iloc[0]
    # land-cover year: the calendar year that holds most of the campaign's sampling (1981/82 → 1985, the first MapBiomas year)
    lc_year = {"1981/82": None, "2017/18": 2018, "2018/19": 2018, "2023/24": 2024}[py]
    lc5 = lc5_by_site.get(st, pd.DataFrame())
    if not lc5.empty:
        yy = lc_year or int(lc5.year.min()); l = lc5[lc5.year == yy]
        if len(l):
            r["mapbiomas_year"] = yy; r["grass_classes_frac_5km"] = round(float(l["herbaceous_12_15_21_frac"].iloc[0]), 3); r["urban_frac_5km"] = round(float(l["urban_24_frac"].iloc[0]), 3)
        l10 = lc10_by_site.get(st, pd.DataFrame()); l10 = l10[l10.year == yy] if not l10.empty else l10
        if len(l10):
            r["grass_classes_frac_10km"] = round(float(l10["herbaceous_12_15_21_frac"].iloc[0]), 3); r["urban_frac_10km"] = round(float(l10["urban_24_frac"].iloc[0]), 3)
    synth.append(r)
synth = pd.DataFrame(synth)
save_df(synth, "SYNTHESIS_campaign_context.csv", "derived from all outputs of this notebook", "notebook S15", {}, "DERIVED; read the status tags of each input table")
display(synth.T)

# %% [markdown]
# ### S15.1 · The two sites side by side
#
# Writes `SYNTHESIS_site_comparison.csv`, the land cover and greenness of the Centro Politécnico and the Hospital de Clínicas side by side.

# %%
cmp_rows = []
for st in ("HC", "UFPR"):
    r = {"site": st}
    lc = lc5_by_site.get(st, pd.DataFrame())
    for y in (sorted({int(lc.year.min()), 2018, int(lc.year.max())}) if not lc.empty else ()):
        if (lc.year == y).any():
            l = lc[lc.year == y].iloc[0]; r[f"grass_frac_5km_{y}"] = round(float(l["herbaceous_12_15_21_frac"]), 3); r[f"urban_frac_5km_{y}"] = round(float(l["urban_24_frac"]), 3)
    ring = PR.get(st, "buf_10km"); r["evi_ring_used"] = ring
    ev = _read(f"evi_climatology_anomalies_{st}_grass_{ring}.csv")
    if not ev.empty:
        med = ev.groupby("bin")["median"].first(); r["evi_grass_median_max"] = round(float(med.max()), 3); r["evi_grass_median_min"] = round(float(med.min()), 3); r["evi_grass_doy_of_median_peak"] = int(med.idxmax()); r["evi_grass_doy_of_median_min"] = int(med.idxmin())
    npx = _read("mod13q1_pixel_counts_by_series.csv")
    if not npx.empty:
        k = npx[(npx.site == st) & (npx["mask"] == "grass") & (npx.ring == ring)]
        r["evi_grass_n_pix_median"] = float(k.n_pix_median.iloc[0]) if len(k) else None
    if not q2_df.empty and "site" in q2_df:
        q = q2_df[(q2_df.site == st) & (q2_df.ring == ring)]
        if q.empty:
            q = q2_df[(q2_df.site == st) & (q2_df.ring == "buf_10km")]
        if len(q):
            r["mcd12q2_ring"] = q.ring.iloc[0]; r["mcd12q2_peak_doy_median_2001_2024"] = float(q["Peak_1_doy"].median()); r["mcd12q2_greenup_doy_median_2001_2024"] = float(q["Greenup_1_doy"].median()); r["mcd12q2_numcycles_mode"] = q["NumCycles"].mode().iloc[0] if q["NumCycles"].notna().any() else None
    if not anom_df.empty and "site" in anom_df:
        a = anom_df[(anom_df.site == st)]
        if len(a):
            r["era5land_T2m_mean_1991_2020"] = round(float(a.drop_duplicates("month")["temperature_2m_mean"].mean()), 2); r["era5land_rain_annual_1991_2020_mm"] = round(float(a.drop_duplicates("month")["precip_mm_mean"].sum()), 0)
    cmp_rows.append(r)
site_cmp = pd.DataFrame(cmp_rows)
save_df(site_cmp, "SYNTHESIS_site_comparison.csv", "derived from the outputs of this notebook", "notebook S15.1", {}, "DERIVED")
display(site_cmp.T)

# %% [markdown]
# ## S16 · Automatic checks and the provenance log
#
# Re-reads the files on disk and runs 27 automatic checks (22 on content, 5 on file presence), for example that the two sites do not
# return identical ERA5-Land series. The input checks of S1–S11 are added to the same table. Writes `RUN_CHECKS.csv` and a zip of the outputs.

# %%
checks = []
def _chk(name, ok, detail):
    checks.append({"check": name, "result": "PASS" if ok else "WARN", "detail": detail})
def _read(name):                     # same reader as S15 (repeated so this cell runs on its own)
    p_ = os.path.join(P1, "derived", name)
    return pd.read_csv(p_) if os.path.exists(p_) else pd.DataFrame()
_prj = os.path.join(P1, "derived", "primary_ring.json")
PR = json.load(open(_prj))["primary_ring"] if os.path.exists(_prj) else {"UFPR": "buf_10km", "HC": "buf_10km"}

em = _read("era5land_monthly_1961_2024.csv")
if not em.empty and "site" in em:
    pv = em.pivot_table(index="date", columns="site", values="temperature_2m")
    if pv.shape[1] == 2:
        d = float((pv.iloc[:, 0] - pv.iloc[:, 1]).abs().mean()); _chk("S9 ERA5-Land: HC and UFPR read different cells", d > 1e-6, f"mean |ΔT2m| between sites = {d:.3f} °C")
else:
    _chk("S9 ERA5-Land monthly file present", False, "era5land_monthly_1961_2024.csv missing; re-run S9")

_mbc = os.path.join(P1, "derived", "mapbiomas_collection_used.txt")
if os.path.exists(_mbc):
    mbc = pd.read_csv(_mbc)
    used = mbc[mbc.used] if "used" in mbc else mbc
    _chk("S5 MapBiomas: exactly one collection_id used, one image per year", used.collection_id.nunique() == 1 and used.year.value_counts().max() == 1,
         f"used: collection {sorted(used.collection_id.unique().tolist())}, {int(used.year.min())}–{int(used.year.max())}, {len(used)} images; in asset: {sorted(mbc.collection_id.unique().tolist())}")
else:
    _chk("S5 MapBiomas collection inventory present", False, "mapbiomas_collection_used.txt missing; re-run S5")

npx = _read("mod13q1_pixel_counts_by_series.csv")
if not npx.empty:
    bad = npx[(npx["mask"] == "grass") & (~npx.usable.astype(bool))]
    _chk("S6 MODIS: grass series with enough pixels in the primary rings", True, f"unusable grass series (median n_pix < {MIN_PIX}): " + (", ".join(f"{r.site} {r.ring} ({r.n_pix_median:.0f})" for _, r in bad.iterrows()) or "none"))
    for st, rg in PR.items():
        k = npx[(npx.site == st) & (npx["mask"] == "grass") & (npx.ring == rg)]
        _chk(f"S6 primary ring {st} = {rg}", bool(len(k) and k.usable.iloc[0]), f"median n_pix {float(k.n_pix_median.iloc[0]) if len(k) else 'NA'}")
else:
    _chk("S6 pixel-count table present", False, "mod13q1_pixel_counts_by_series.csv missing; re-run S6")

ph = _read("phenology_metrics_mod13q1.csv")
if not ph.empty and "peak" in ph:
    prim = ph[ph["is_primary_ring"].astype(bool)] if "is_primary_ring" in ph else ph
    low = prim[prim.get("snr", pd.Series(np.inf, index=prim.index)) < SNR_MIN] if "snr" in prim else prim.iloc[0:0]
    narrow = prim[prim.get("n_composites_ge_75pct", pd.Series(9, index=prim.index)) <= 1] if "n_composites_ge_75pct" in prim else prim.iloc[0:0]
    _chk("S6 phenology: cycles in the primary ring pass the noise floor", len(low) == 0, f"{len(low)} cycles below SNR_MIN = {SNR_MIN}; {len(narrow)} cycles whose top (≥ 75 %) is one composite wide (short pulses, kept and flagged)")
    multi = prim[prim["mask"] == "grass"].groupby(["site", "pollen_year"]).size()
    _chk("S6 phenology: cycles per pollen year (grass, primary ring)", True, "years with 2+ cycles: " + (", ".join(f"{a} {b}" for (a, b), n in multi[multi > 1].items()) or "none"))

q2c = _read("mcd12q2_v061_grass_median_2001_2024.csv")
if not q2c.empty:
    for st, rg in PR.items():
        k = q2c[(q2c.site == st) & (q2c.ring == rg)] if rg in set(q2c.ring) else q2c[(q2c.site == st) & (q2c.ring == "buf_10km")]
        suff = k.sufficient_pixels.astype(bool) if "sufficient_pixels" in k else k.NumCycles.notna()
        _chk(f"S7 MCD12Q2 medians available for {st} with ≥ {MIN_PIX_500} pixels", bool(len(k)) and suff.mean() > 0.8, f"ring {k.ring.iloc[0] if len(k) else 'NA'}: {int(suff.sum()) if len(k) else 0} of {len(k)} years; median pixels {k.n_pix_500m.median() if 'n_pix_500m' in k and len(k) else 'NA'}")

s2c = _read("s2_scene_counts_by_halfyear.csv")
if not s2c.empty:
    for camp, g in s2c.groupby("campaign"):
        _chk(f"S8 Sentinel-2 scenes for {camp}", g.L2A_scenes.sum() + g.L1C_scenes.sum() > 0, f"L2A {int(g.L2A_scenes.sum())}, L1C {int(g.L1C_scenes.sum())}, L1C with Cloud Score+ {int(g.L1C_with_CloudScorePlus.sum())}")

inm = _read("inmet_A807_monthly.csv")
if not inm.empty:
    yrs = pd.to_datetime(inm.date).dt.year
    _chk("S9.5 INMET A807 parsed", True, f"{yrs.min()}–{yrs.max()}, {int(inm.n_days_t.ge(globals().get("INMET_MIN_DAYS", 25)).sum())} complete months; campaign years covered: {sorted(set(yrs) & {2017, 2018, 2023, 2024})}")
    bb = _read("era5land_vs_inmet_bias.csv")
    if not bb.empty:
        tm = bb[(bb.variable == "tmax") & bb.scale.str.startswith("daily")]
        if len(tm):
            _chk("S9.5 ERA5-Land Tmax vs station (daily, campaign windows): |bias| < 1 °C and r > 0.9", bool((tm.bias.abs() < 1).all() and (tm.r > 0.9).all()), "; ".join(f"{a}: bias {b:+.2f}, r {c:.2f}, n {d}" for a, b, c, d in zip(tm.scale, tm.bias, tm.r, tm.n)))
else:
    _chk("S9.5 INMET yearly zips present in raw/inmet/", False, "no station data parsed (place the Dados Históricos zips there)")
_sm = _read("sisam_monthly_curitiba.csv")
if not _sm.empty:
    cov = _sm.groupby(["product"]).date.agg(["min", "max"]).astype(str)
    _chk("S13.1 SISAM parsed", True, "; ".join(f"{p_}: {a} → {b}" for p_, (a, b) in cov.iterrows()))
    gas = _sm[(_sm["product"] == "bulk_6h") & _sm.variable.isin(["no2_ppb", "o3_ppb", "co_ppb", "so2_ppb"])]
    _chk("S13.1 SISAM bulk gases present", bool(len(gas) and gas["mean"].notna().any()), "bulk gas columns empty in every year parsed (2019 sample: empty); gases only from the 'reanálise' product" if not (len(gas) and gas["mean"].notna().any()) else "present")
else:
    _chk("S13.1 SISAM files present in raw/sisam/", False, "nothing parsed")
for f in ("SYNTHESIS_campaign_context.csv", "SYNTHESIS_site_comparison.csv", "chirps_window_sums_by_pollen_year.csv", "thermal_time_from_1Jul_1991_2024.csv", "roni_long.csv"):
    _chk(f"file {f}", os.path.exists(os.path.join(P1, "derived", f)), "present" if os.path.exists(os.path.join(P1, "derived", f)) else "missing")

# ring areas against the circle, the grass-share rule and the MCD12Q2 QA filter
_ra = _read("ring_areas.csv")
if not _ra.empty:
    _chk("S4 rings within 0.25% of the circle area (1 m tolerance)", bool((_ra.deficit_pct.abs() < 0.25).all()), f"deficit {_ra.deficit_pct.min():+.3f}% to {_ra.deficit_pct.max():+.3f}% of the circle")
_ss = _read("phenology_mask_share_sensitivity_medians.csv")
_chk("S6.1 grass-share sensitivity table written", not _ss.empty, f"{len(_ss)} series (thresholds {sorted(_ss.share_min.unique().tolist()) if not _ss.empty else 'none'})")
_chk("S7 MCD12Q2 read with QA_Overall_1 <= MCD_QA_MAX", (not q2c.empty) and ("qa_max" in q2c) and bool((q2c.qa_max == MCD_QA_MAX).all()), f"MCD_QA_MAX = {MCD_QA_MAX}")
run_checks = pd.concat([pd.DataFrame(REQUIRED), pd.DataFrame(checks)], ignore_index=True)
save_df(run_checks, "RUN_CHECKS.csv", "notebook S16 self-checks and the S1–S11 input checks", "notebook", {"version": "2.4"}, "DERIVED")
pd.set_option("display.max_colwidth", 200); display(run_checks)
print(f"{(run_checks.result == 'WARN').sum()} WARN of {len(run_checks)} checks")
if os.path.exists(PROV):
    display(pd.read_csv(PROV).tail(40))
# one zip with every output (derived tables, figures, provenance log)
_zp = os.path.join(P1, "phase1_v2_4_outputs.zip")
with zipfile.ZipFile(_zp, "w", zipfile.ZIP_DEFLATED) as _z:
    for _sub in ("derived", "figures"):
        for _f in sorted(glob.glob(os.path.join(P1, _sub, "*"))):
            _z.write(_f, os.path.join(_sub, os.path.basename(_f)))
    _z.write(PROV, "provenance_log.csv")
    for _f in sorted(glob.glob(os.path.join(P1, "raw", "enso", "*"))):
        _z.write(_f, os.path.join("raw", "enso", os.path.basename(_f)))
print("Send this file:", _zp, f"({os.path.getsize(_zp) / 1e6:.1f} MB)")
