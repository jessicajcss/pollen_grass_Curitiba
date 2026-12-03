# %% [markdown]
# # FigS1_period_imagery_colab
# ### The green vegetation around each sampler in August of its campaign (Supplementary Figure S1b–d)
#
# **What it does.** Finds one cloud-free August image per campaign and exports its NDVI from top-of-atmosphere reflectance at the native pixel size: Landsat 2 MSS of 4 August 1981 around the Hospital de Clínicas (60 m), after a geolocation check against Landsat 5 TM, and Sentinel-2 Level-1C with the Cloud Score+ mask of 8 August 2018 and 17 August 2023 around the Centro Politécnico (10 m). The two sensors record red and near-infrared light in different bands, so the NDVI of 1981 is not comparable with that of 2018 and 2023.
#
# **How to run.** Google Colab with Google Drive and an Earth Engine Cloud project; *Runtime → Run all*.

# %% [markdown]
# ## 0 · Setup, parameters and provenance log

# %%
import os, io, sys, csv, json, math, subprocess, datetime as dt
import numpy as np, pandas as pd
try:
    import rasterio
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "rasterio"], check=True); import rasterio
import requests
import matplotlib.pyplot as plt

EE_PROJECT = None                 # PARAMETER: your Earth Engine cloud project id (string); None asks for it at authentication
SITES = {"HC":   {"name": "Hospital de Clínicas terrace, Durham sampler (Aug 1981–Jul 1982)", "lat": -25.42319, "lon": -49.26223},
         "UFPR": {"name": "Centro Politécnico rooftop, Hirst sampler (2018; Aug 2023–Jul 2024)", "lat": -25.45052412043306, "lon": -49.23249871191231}}
RADIUS_M = 2000                   # PARAMETER: circle drawn and used for the cloud-free fraction (the near field of Text S4)
BOX_HALF_M = 2300                 # PARAMETER: half-width of the exported square (circle plus margin)
REG_HALF_M = 8000                 # PARAMETER: half-width of the square used for the MSS geolocation check (rivers and avenues inside)
WINDOWS = {   # campaign -> (site, first day, day after the last, preferred months)
    "durham_1981": ("HC",   "1981-10-01", "1981-12-01"),
    "hirst_2018":  ("UFPR", "2018-10-01", "2018-12-01"),
    "hirst_2023":  ("UFPR", "2023-10-01", "2023-12-01")}
WIDER = {"durham_1981": ("1981-08-01", "1982-08-01"), "hirst_2018": ("2018-01-01", "2019-01-01"), "hirst_2023": ("2023-08-01", "2024-08-01")}   # whole campaign, used only if no date reaches MIN_CLEAR in Oct–Nov
TM_WINDOWS = (("1984-10-01", "1984-12-01"), ("1985-10-01", "1985-12-01"))   # PARAMETER: Landsat 5 TM reference (first TM springs)
MID = "10-31"                     # PARAMETER: tie-break, nearest to 31 October (middle of the window)
MIN_CLEAR = 0.95                  # PARAMETER: a date qualifies when at least 95% of the 2 km circle is cloud-free
CS_THRESH = 0.60  # PARAMETER: Cloud Score+ cs_cdf threshold (as in Phase1_environmental_context)
MAX_SHIFT_PX = 1.0                # PARAMETER: MSS geolocation accepted when the shift against TM is at most one MSS pixel
SKIP_EXISTING = True              # PARAMETER: files already in the Drive folder are not downloaded again
MSS_WINDOW = ("1981-08-01", "1982-08-01")   # PARAMETER: the whole Durham campaign
S2_WINDOWS = {   # Hirst images for the three candidate months; key "campaign|season" -> (site, first day, day after the last)
    "hirst_2018|oct_nov": ("UFPR", "2018-10-01", "2018-12-01"), "hirst_2023|oct_nov": ("UFPR", "2023-10-01", "2023-12-01"),
    "hirst_2018|aug":     ("UFPR", "2018-08-01", "2018-09-01"), "hirst_2023|aug":     ("UFPR", "2023-08-01", "2023-09-01"),
    "hirst_2018|apr":     ("UFPR", "2018-04-01", "2018-05-01"), "hirst_2024|apr":     ("UFPR", "2024-04-01", "2024-05-01")}
FIXED_STRETCH = (0.03, 0.30)      # PARAMETER: TOA reflectance range of the MSS false colours (one stretch for every date, so haze is visible)
BRIGHT_GREEN = 0.25               # PARAMETER: MSS green TOA above this inside the circle is counted as possible cloud (diagnostic only)
S2_CRS = "EPSG:32722"             # the UTM grid of the near-field notebook (used for the cloud-free fraction; exports use the tile grid itself)

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    ROOT = "/content/drive/MyDrive/curitiba_grass_pollen/fig_s1_period"   # PARAMETER: output folder in your Drive
else:
    ROOT = os.path.abspath("fig_s1_period_outputs")
for sub in ("raw", "derived", "figures"):
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
PROV = os.path.join(ROOT, "provenance_log.csv")
def log_provenance(path, source, identifier, params, status_tag):
    new = not os.path.exists(PROV)
    with open(PROV, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(["utc_time", "file", "source", "identifier", "parameters", "status"])
        w.writerow([dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), path, source, identifier, json.dumps(params, ensure_ascii=False), status_tag])
print("outputs ->", ROOT)

import ee
try:
    ee.Initialize(project=EE_PROJECT)
except Exception:
    ee.Authenticate()
    ee.Initialize(project=EE_PROJECT)
print("Earth Engine ready")

def point(site): return ee.Geometry.Point([SITES[site]["lon"], SITES[site]["lat"]])
def circle(site): return point(site).buffer(RADIUS_M)
def box(site, half): return point(site).buffer(half).bounds()
def days_from_mid(date_str):
    d = dt.date.fromisoformat(date_str); m = dt.date(d.year, int(MID[:2]), int(MID[3:])); return abs((d - m).days)
def choose(df, mid=None):
    """highest cloud-free fraction; ties (within 0.01) to the date nearest the middle of the window (31 October by default)"""
    df = df.copy(); df["days_from_mid"] = df["date"].map(days_from_mid) if mid is None else df["date"].map(lambda d: abs((dt.date.fromisoformat(d) - mid).days))
    top = df["clear_frac"].max(); best = df[df["clear_frac"] >= top - 0.01].sort_values("days_from_mid")
    return best.iloc[0]
def download(img, region, path, crs, crs_transform=None, scale=None):
    """one multiband GeoTIFF from Earth Engine (synchronous; the exports are small)"""
    p = {"region": region, "crs": crs, "format": "GEO_TIFF", "filePerBand": False}
    if crs_transform is not None: p["crs_transform"] = crs_transform
    else: p["scale"] = scale
    r = requests.get(img.getDownloadURL(p), timeout=600); r.raise_for_status()
    with open(path, "wb") as f: f.write(r.content)
    return path

# %% [markdown]
# ## 1 · Landsat 5 TM reference (Tier 1) for the geolocation check of the MSS scenes

# %%
TM = ee.ImageCollection("LANDSAT/LT05/C02/T1_TOA")
def tm_clear(img):
    qa = img.select("QA_PIXEL"); return qa.bitwiseAnd(0b11011).eq(0).rename("clear")
rows = []
for a, b in TM_WINDOWS:
    col = TM.filterBounds(circle("HC")).filterDate(a, b)
    for idx in col.aggregate_array("system:index").getInfo():
        img = col.filter(ee.Filter.eq("system:index", idx)).first()
        frac = tm_clear(img).unmask(0).reduceRegion(ee.Reducer.mean(), box("HC", REG_HALF_M), scale=30, maxPixels=1e9).get("clear")
        info = ee.Dictionary({"clear_frac_reg_box": frac, "date": img.date().format("YYYY-MM-dd")}).combine(img.toDictionary(["LANDSAT_PRODUCT_ID", "CLOUD_COVER", "GEOMETRIC_RMSE_MODEL"])).getInfo()
        info["system_index"] = idx; rows.append(info)
tmc = pd.DataFrame(rows).sort_values("date")
p = os.path.join(ROOT, "derived", "tm_candidates_1984_85.csv"); tmc.to_csv(p, index=False)
log_provenance(p, "Earth Engine", "LANDSAT/LT05/C02/T1_TOA", {"windows": TM_WINDOWS, "box_half_m": REG_HALF_M}, "DERIVED")
print(tmc[[c for c in ("date", "system_index", "CLOUD_COVER", "clear_frac_reg_box", "GEOMETRIC_RMSE_MODEL") if c in tmc]].to_string(index=False))
tm_pick = tmc.sort_values(["clear_frac_reg_box", "date"], ascending=[False, True]).iloc[0]
TM_IMG = TM.filter(ee.Filter.eq("system:index", tm_pick["system_index"])).first()
print("TM reference:", tm_pick["system_index"], tm_pick["date"], "clear", round(tm_pick["clear_frac_reg_box"], 3))
TM_FILES = {}
for _, r in tmc[tmc.clear_frac_reg_box >= 0.99].iterrows():   # every clear TM date (the fallback panel), green band added for the false colour
    im = TM.filter(ee.Filter.eq("system:index", r["system_index"])).first(); tm_proj = im.select("B3").projection()
    tm_img = im.select(["B2", "B3", "B4"]).addBands(im.normalizedDifference(["B4", "B3"]).rename("NDVI")).addBands(tm_clear(im).toFloat())
    tm_path = os.path.join(ROOT, "raw", f"tm_HC_{r['date'].replace('-', '')}_toa_30m_v3.tif")
    if not (SKIP_EXISTING and os.path.exists(tm_path)):
        download(tm_img.reproject(tm_proj), box("HC", BOX_HALF_M), tm_path, tm_proj.crs().getInfo(), crs_transform=tm_proj.getInfo()["transform"])
    TM_FILES[r["date"]] = tm_path
    log_provenance(tm_path, "Earth Engine", r["system_index"], {"bands": "B2,B3,B4 TOA, NDVI=(B4-B3)/(B4+B3), clear", "grid": "native TM 30 m"}, "DERIVED")

# %% [markdown]
# ## 2 · Landsat MSS, Durham campaign: every candidate exported, checked for geolocation and shown for the cloud check
#
# The MSS cloud flag (QA_PIXEL) can miss cumulus clouds and their shadows, because the MSS cloud algorithm has no thermal band.
# The cell therefore (a) keeps only precision terrain-corrected scenes (`PROCESSING_LEVEL` L1TP; L1GS scenes have systematic
# geometry only), (b) exports every candidate and checks its geolocation against TM, (c) ranks the candidates that pass by the
# USGS scene cloud cover (`CLOUD_COVER`), then by the cloud-free fraction of the circle, and (d) draws the false colour of every
# candidate, so that the date used can be confirmed by eye. The cloud flag is reported, not used to choose.

# %%
MSS = (ee.ImageCollection("LANDSAT/LM02/C02/T1").merge(ee.ImageCollection("LANDSAT/LM02/C02/T2"))
       .merge(ee.ImageCollection("LANDSAT/LM03/C02/T1")).merge(ee.ImageCollection("LANDSAT/LM03/C02/T2")))
MSS_PROPS = ["LANDSAT_PRODUCT_ID", "COLLECTION_CATEGORY", "CLOUD_COVER", "SUN_ELEVATION", "WRS_PATH", "WRS_ROW",
             "GEOMETRIC_RMSE_MODEL", "GEOMETRIC_RMSE_VERIFY", "PROCESSING_LEVEL"]
def mss_clear(img):
    qa = img.select("QA_PIXEL"); sat = img.select("QA_RADSAT")
    bad = qa.bitwiseAnd(1).neq(0).Or(qa.bitwiseAnd(1 << 3).neq(0)).Or(sat.bitwiseAnd(0b1000111111).neq(0))
    return bad.Not().rename("clear")
def mss_toa(img):
    sin_se = ee.Number(img.get("SUN_ELEVATION")).multiply(math.pi / 180).sin()
    bands = [img.select(b).toFloat().multiply(ee.Number(img.get(f"REFLECTANCE_MULT_BAND_{b[1]}")))
                .add(ee.Number(img.get(f"REFLECTANCE_ADD_BAND_{b[1]}"))).divide(sin_se).rename(b) for b in ("B4", "B5", "B6", "B7")]
    toa = ee.Image.cat(bands)
    return toa.addBands(toa.normalizedDifference(["B7", "B5"]).rename("NDVI")).addBands(mss_clear(img).toFloat())
def read(path):
    with rasterio.open(path) as r: return r.read().astype(float)
def phase_shift(p_m, p_t):
    """phase correlation of two single-band images on the same grid (band 1 image, band 2 valid fraction); returns the offset in pixels"""
    m, t = read(p_m), read(p_t); h = min(m.shape[1], t.shape[1]); w = min(m.shape[2], t.shape[2])
    def prep(x, ok):
        x = x[:h, :w].copy(); ok = (ok[:h, :w] > 0.99) & np.isfinite(x); x[~ok] = np.nanmean(x[ok]); x = x - x.mean()
        return x * np.outer(np.hanning(h), np.hanning(w)), ok.mean()
    A, okA = prep(m[0], m[1]); B, okB = prep(t[0], t[1])
    R = np.fft.fft2(A) * np.conj(np.fft.fft2(B)); R /= np.abs(R) + 1e-12; c = np.real(np.fft.ifft2(R))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    def sub(i, j, axis):
        n = c.shape[axis]; a = c[(i - 1) % n, j] if axis == 0 else c[i, (j - 1) % n]; b0 = c[i, j]; b = c[(i + 1) % n, j] if axis == 0 else c[i, (j + 1) % n]
        d = a - 2 * b0 + b; return 0.0 if d == 0 else 0.5 * (a - b) / d
    dy = (iy if iy <= h // 2 else iy - h) + sub(iy, ix, 0); dx = (ix if ix <= w // 2 else ix - w) + sub(iy, ix, 1)   # offset of the MSS image against TM, MSS pixels
    s = float(math.hypot(dx, dy))
    return {"shift_rows_px": round(float(dy), 2), "shift_cols_px": round(float(dx), 2), "shift_px": round(s, 2), "shift_m": round(s * 60, 0),
            "peak_over_sd": round(float(c.max() / c.std()), 1), "valid_mss": round(float(okA), 3), "valid_tm": round(float(okB), 3)}

site = "HC"; d0, d1 = MSS_WINDOW
col = MSS.filterBounds(circle(site)).filterDate(d0, d1)
rows = []
for idx in col.aggregate_array("system:index").getInfo():
    img = col.filter(ee.Filter.eq("system:index", idx)).first(); proj = img.select("B5").projection()
    frac = mss_clear(img).unmask(0).reduceRegion(ee.Reducer.mean(), circle(site), crs=proj, maxPixels=1e8).get("clear")
    info = ee.Dictionary({"qa_clear_frac": frac, "date": img.date().format("YYYY-MM-dd")}).combine(img.toDictionary(MSS_PROPS)).getInfo()
    info["system_index"] = idx; rows.append(info)
cand = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
cand["used_for_choice"] = cand["PROCESSING_LEVEL"].eq("L1TP")
reg = box("HC", REG_HALF_M); MSS_FILES = {}
for i, r in cand[cand.used_for_choice].iterrows():
    img = MSS.filter(ee.Filter.eq("system:index", r["system_index"])).first(); proj = img.select("B5").projection()
    crs = proj.crs().getInfo(); tr = proj.getInfo()["transform"]; tag = r["date"].replace("-", "") + "_" + r["system_index"].split("_")[-2]
    pb = os.path.join(ROOT, "raw", f"mss_HC_{tag}_toa_60m.tif")
    if not (SKIP_EXISTING and os.path.exists(pb)): download(mss_toa(img).reproject(proj), box(site, BOX_HALF_M), pb, crs, crs_transform=tr)
    pm = download(mss_toa(img).select(["B7", "clear"]).reproject(proj), reg, os.path.join(ROOT, "raw", f"reg_mss_{tag}_nir.tif"), crs, crs_transform=tr)
    tnir = TM_IMG.select("B4").addBands(tm_clear(TM_IMG).toFloat()).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(proj)
    pt_ = download(tnir, reg, os.path.join(ROOT, "raw", f"reg_tm_on_mss_{tag}.tif"), crs, crs_transform=tr)
    for k, v in phase_shift(pm, pt_).items(): cand.loc[i, k] = v
    a = read(pb); g = a[0]                                     # green TOA (band B4) of the 4.6 km square
    with rasterio.open(pb) as rr: tr = rr.transform; crs_ = rr.crs
    from rasterio.warp import transform as _wt0
    sx, sy = _wt0("EPSG:4326", crs_, [SITES[site]["lon"]], [SITES[site]["lat"]]); sx, sy = sx[0], sy[0]
    yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]; X = tr.c + tr.a * (xx + 0.5); Y = tr.f + tr.e * (yy + 0.5); inside = np.hypot(X - sx, Y - sy) <= RADIUS_M
    cand.loc[i, "green_p2_box"] = round(float(np.nanpercentile(g, 2)), 3)          # dark-object reflectance: high values mean haze over the whole square
    cand.loc[i, "bright_frac_circle"] = round(float(np.nanmean(g[inside] > BRIGHT_GREEN)), 3)   # possible cloud inside the circle
    cand.loc[i, "ndvi_median_circle"] = round(float(np.nanmedian(a[4][inside])), 3)
    MSS_FILES[r["system_index"]] = pb
    log_provenance(pb, "Earth Engine", r["system_index"], {"bands": "B4,B5,B6,B7 TOA, NDVI=(B7-B5)/(B7+B5), QA clear", "grid": "native MSS 60 m"}, "DERIVED")
cand["geolocation_ok"] = cand.get("shift_px", pd.Series(np.nan, index=cand.index)).le(MAX_SHIFT_PX)
ok = cand[cand.used_for_choice & cand.geolocation_ok].sort_values(["CLOUD_COVER", "qa_clear_frac"], ascending=[True, False])
p = os.path.join(ROOT, "derived", "mss_candidates_durham_v3.csv"); cand.to_csv(p, index=False)
log_provenance(p, "Earth Engine", "LANDSAT/LM02|LM03/C02/T1|T2", {"site": site, "window": [d0, d1], "rule": "L1TP; shift <= 1 px; ranked by CLOUD_COVER; final choice by eye on the fixed-stretch false colour"}, "DERIVED")
print(cand[[c for c in ("date", "system_index", "PROCESSING_LEVEL", "CLOUD_COVER", "qa_clear_frac", "shift_px", "geolocation_ok", "green_p2_box", "bright_frac_circle", "ndvi_median_circle") if c in cand]].to_string(index=False))
USE_MSS = not ok.empty
mss_pick = ok.iloc[0] if USE_MSS else None
print("\nfirst in rank:", (mss_pick["system_index"], mss_pick["date"]) if USE_MSS else "none passes; panel (b) falls back to TM", "\nConfirm on the false colours of section 5 that the circle is free of clouds and shadows.")

# %% [markdown]
# ## 3 · Sentinel-2 Level-1C with Cloud Score+, Hirst campaigns: dates, cloud-free fraction, NDVI at 10 m and its 60 m average

# %%
L1C = ee.ImageCollection("COPERNICUS/S2_HARMONIZED"); CSP = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
def s2_days(site, d0, d1):
    base = L1C.filterBounds(circle(site)).filterDate(d0, d1)
    joined = ee.Join.saveFirst("csp").apply(base, CSP.filterBounds(circle(site)).filterDate(d0, d1), ee.Filter.equals(leftField="system:index", rightField="system:index"))
    col = ee.ImageCollection(joined).filter(ee.Filter.notNull(["csp"])).map(lambda im: im.addBands(ee.Image(im.get("csp")).select("cs_cdf")))
    days = col.aggregate_array("system:time_start").map(lambda t: ee.Date(t).format("YYYY-MM-dd")).distinct().sort()
    def one_day(d):
        d = ee.String(d); t0 = ee.Date.parse("YYYY-MM-dd", d); sub = col.filterDate(t0, t0.advance(1, "day"))
        return sub.mosaic().set({"date": d, "n_tiles": sub.size(), "tiles": sub.aggregate_array("system:index").join(","),
                                 "CLOUDY_PIXEL_PERCENTAGE": sub.aggregate_mean("CLOUDY_PIXEL_PERCENTAGE"), "SPACECRAFT_NAME": sub.first().get("SPACECRAFT_NAME")})
    return ee.ImageCollection.fromImages(days.map(one_day))
def s2_clear(img): return img.select("cs_cdf").gte(CS_THRESH).rename("clear")
def s2_ndvi(img):
    refl = img.select(["B2", "B3", "B4", "B8"]).toFloat().divide(10000)
    return refl.addBands(refl.normalizedDifference(["B8", "B4"]).rename("NDVI")).addBands(img.select("cs_cdf")).addBands(s2_clear(img).toFloat())
def s2_candidates(site, d0, d1):
    days = s2_days(site, d0, d1); rows = []
    for d in days.aggregate_array("date").getInfo():
        img = days.filter(ee.Filter.eq("date", d)).first()
        frac = s2_clear(img).unmask(0).reduceRegion(ee.Reducer.mean(), circle(site), crs=S2_CRS, scale=10, maxPixels=1e9).get("clear")
        rows.append(ee.Dictionary({"date": d, "clear_frac": frac}).combine(img.toDictionary(["n_tiles", "tiles", "CLOUDY_PIXEL_PERCENTAGE", "SPACECRAFT_NAME"])).getInfo())
    return pd.DataFrame(rows).sort_values("date"), days

S2_PICKS = {}
for key, (site, d0, d1) in S2_WINDOWS.items():
    s2c, days = s2_candidates(site, d0, d1)
    p = os.path.join(ROOT, "derived", f"s2_candidates_{key.replace('|', '_')}.csv"); s2c.to_csv(p, index=False)
    log_provenance(p, "Earth Engine", "COPERNICUS/S2_HARMONIZED + GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED", {"site": site, "window": [d0, d1], "cs_cdf": CS_THRESH, "radius_m": RADIUS_M}, "DERIVED")
    print(key); print(s2c[[c for c in ("date", "SPACECRAFT_NAME", "n_tiles", "CLOUDY_PIXEL_PERCENTAGE", "clear_frac") if c in s2c]].to_string(index=False))
    if s2c.empty: print("no date\n"); continue
    mid = dt.date.fromisoformat(d0) + (dt.date.fromisoformat(d1) - dt.date.fromisoformat(d0)) / 2
    pick = choose(s2c, mid); S2_PICKS[key] = pick
    print("chosen:", pick["date"], "clear", round(pick["clear_frac"], 3), "" if pick["clear_frac"] >= MIN_CLEAR else "  <-- below MIN_CLEAR: no clear date in this window", "\n")
    img = s2_ndvi(days.filter(ee.Filter.eq("date", pick["date"])).first())
    tag = f"s2_UFPR_{pick['date'].replace('-', '')}"
    if SKIP_EXISTING and os.path.exists(os.path.join(ROOT, "raw", f"{tag}_toa_10m.tif")):
        print("already written, skipped"); continue
    # a mosaic has no native grid: export on the 10 m grid of the date's first tile (UTM 22S), so no pixel is resampled
    t0 = ee.Date(pick["date"]); tile = L1C.filterBounds(circle(site)).filterDate(t0, t0.advance(1, "day")).first()
    proj10 = tile.select("B4").projection(); proj60 = proj10.atScale(60)
    crs10 = proj10.crs().getInfo(); print("grid of the tile:", crs10)
    p10 = download(img.reproject(proj10), box(site, BOX_HALF_M), os.path.join(ROOT, "raw", f"{tag}_toa_10m.tif"), crs10, crs_transform=proj10.getInfo()["transform"])
    ndvi60 = img.select(["NDVI", "clear"]).reproject(proj10).reduceResolution(ee.Reducer.mean(), maxPixels=64).reproject(proj60)
    p60 = download(ndvi60, box(site, BOX_HALF_M), os.path.join(ROOT, "raw", f"{tag}_ndvi_mean60m.tif"), crs10, crs_transform=proj60.getInfo()["transform"])
    for pth, desc in ((p10, "B2,B3,B4,B8 TOA, NDVI=(B8-B4)/(B8+B4), cs_cdf, clear; 10 m"), (p60, "NDVI and clear fraction averaged from 10 m to 60 m")):
        log_provenance(pth, "Earth Engine", pick["tiles"], {"date": pick["date"], "content": desc, "crs": S2_CRS}, "DERIVED")
    print("written", p10, p60)

# %% [markdown]
# ## 4 · Summary of the chosen dates

# %%
summary = {"mss_candidates": cand[[c for c in ("date", "system_index", "PROCESSING_LEVEL", "CLOUD_COVER", "qa_clear_frac", "shift_px", "geolocation_ok", "green_p2_box", "bright_frac_circle", "ndvi_median_circle") if c in cand]].to_dict("records"),
           "first_in_rank": None if mss_pick is None else {"scene": mss_pick["system_index"], "date": mss_pick["date"]},
           "tm_clear_dates": list(TM_FILES), "tm_reference": {"scene": tm_pick["system_index"], "date": tm_pick["date"]},
           "s2_picks": {k: {"date": pk["date"], "tiles": pk["tiles"], "clear_frac_2km": round(float(pk["clear_frac"]), 3)} for k, pk in S2_PICKS.items()},
           "rule": {"index": "NDVI from TOA reflectance", "mss": "L1TP only; geolocation within one pixel of Landsat 5 TM; final choice by eye on the fixed-stretch false colour (the MSS cloud flag and the USGS scene cloud cover both failed in version 2)",
                    "s2": f"highest Cloud Score+ cloud-free fraction within {RADIUS_M} m (cs_cdf >= {CS_THRESH}); ties to the date nearest the middle of the window"},
           "notebook": "FigS1_period_imagery_colab", "run_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
p = os.path.join(ROOT, "derived", "chosen_scenes_v3.json"); json.dump(summary, open(p, "w"), indent=1, ensure_ascii=False)
log_provenance(p, "derived", "summary", {}, "DERIVED"); print(json.dumps(summary, indent=1, ensure_ascii=False))

# %% [markdown]
# ## 5 · False colour of every MSS candidate (cloud check) and quick look

# %%
def stretch(x):
    lo, hi = np.nanpercentile(x, 2), np.nanpercentile(x, 98); return np.clip((x - lo) / (hi - lo), 0, 1)
from rasterio.warp import transform as _wt
def site_xy(path, site):
    with rasterio.open(path) as r: crs = r.crs
    x, y = _wt("EPSG:4326", crs, [SITES[site]["lon"]], [SITES[site]["lat"]]); return x[0], y[0]
files = [(r["date"], r["system_index"], MSS_FILES[r["system_index"]]) for _, r in cand[cand.used_for_choice].iterrows() if r["system_index"] in MSS_FILES]
files += [(d + " TM", "Landsat 5 TM", pth) for d, pth in TM_FILES.items()]
ncol = 6; nrow = max(1, math.ceil(len(files) / ncol))
fig, axs = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 3.2 * nrow), squeeze=False)
lo, hi = FIXED_STRETCH
for j, (d, idx, pth) in enumerate(files):
    ax = axs[j // ncol, j % ncol]
    with rasterio.open(pth) as r: a = r.read().astype(float); b = r.bounds
    rgb = np.dstack([a[3], a[1], a[0]]) if "TM" not in d else np.dstack([a[2], a[1], a[0]])   # NIR, red, green
    ax.imshow(np.clip((rgb - lo) / (hi - lo), 0, 1), extent=(b.left, b.right, b.bottom, b.top))
    x0, y0 = site_xy(pth, "HC"); ax.add_patch(plt.Circle((x0, y0), RADIUS_M, fill=False, color="yellow", lw=0.8)); ax.plot(x0, y0, "y+")
    row = cand[cand.system_index == idx]
    note = "" if row.empty else f"\ncloud {row.CLOUD_COVER.iloc[0]:.0f}%  shift {row.shift_px.iloc[0]:.2f} px  dark {row.green_p2_box.iloc[0]:.2f}"
    ax.set_title(d + note, fontsize=7); ax.set_xticks([]); ax.set_yticks([])
for k in range(len(files), nrow * ncol): axs[k // ncol, k % ncol].axis("off")
p = os.path.join(ROOT, "figures", "mss_candidates_falsecolour_v3.png"); fig.savefig(p, dpi=130, bbox_inches="tight"); plt.show()
log_provenance(p, "derived", "false colour (NIR, red, green; fixed stretch) of every L1TP MSS candidate of the campaign and of the clear TM dates", {"stretch": FIXED_STRETCH}, "DERIVED")
print("White patches with dark patches beside them are cumulus clouds and their shadows; an overall whitish or bluish cast is haze. Note the dates whose circle is clean.")
print("Done. Send the folder", ROOT, "back for the figure.")
