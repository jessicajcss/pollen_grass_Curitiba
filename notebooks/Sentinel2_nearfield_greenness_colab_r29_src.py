# %% [markdown]
# Sentinel2_nearfield_greenness_colab_r29
# ### Near-field greenness: the low vegetation within 1 and 2 km of the Hirst sampler against the grass-dominated land at 5–10 km
#
# **Why.** The 250 m greenness calendar describes the grass-dominated pixels of the 30 m land-cover product, which does not map the
# lawns, verges and vacant lots nearest the Hirst sampler. This notebook asks whether that near field greens up on the same calendar.
#
# **What it does,** for each Hirst pollen year (2017/18, 2018/19, 2023/24):
# 1. Sentinel-2 EVI at 10 m from bands B2, B4 and B8 (Drusch et al., 2012). Level-1C reflectance with the Cloud Score+ mask
#    (cs_cdf ≥ 0.60) when a pollen year averages fewer than two Level-2A scenes a month; otherwise Level-2A with the scene classes 4, 5 and 7.
# 2. Masks. Near-field candidates are the 10 m pixels within 1 km and 2 km that are not forest, wetland, mining, aquaculture or water in
#    the MapBiomas layer of the pollen year (2018 for both 2018 pollen years, 2024 for 2023/24) and not tree cover or water in ESA
#    WorldCover 2021 (Zanaga et al., 2022). A candidate is low vegetation when its 90th-percentile EVI over the pollen year reaches 0.35.
#    The 2 km class is split at a per-pixel amplitude of 0.20 into a low-amplitude subset (labelled turf-like) and a seasonal subset.
#    The far field is the grass-dominated land (MapBiomas classes 12, 15 and 21) in the 5–10 km annulus.
# 3. Mean EVI of each class on every date (a value is kept when at least half of the class is cloud-free), then monthly medians of at
#    least two dates.
# 4. On each monthly series: the pre-season minimum (lowest median of July–December), the maximum after it, the amplitude and the
#    green-up month, the first month after the minimum at or above the midpoint of the range (the 50% rule of MCD12Q2; Gray et al., 2022).
# 5. Sensitivity test: the 2018/19 series rebuilt with the 2019 MapBiomas layer.
#
# **Outputs** (folder `ROOT/derived/`): `s2_nearfield_monthly.csv`, `s2_nearfield_phase.csv`, `s2_nearfield_pixel_counts.csv`,
# `s2_nearfield_scene_inventory.csv`, `s2_nearfield_per_scene.csv`, `s2_nearfield_date_coverage.csv` and the two layer-sensitivity tables.
# Used in: Results (near-field greenness), Figure S10, Table S5, Text S4.
#
# **How to run.** Google Colab with Google Drive and an Earth Engine Cloud project (`EE_PROJECT`); *Runtime → Run all*.

# %% [markdown]
# ## 0 · Setup, parameters and provenance log

# %%
import os, io, re, csv, json, math, time, datetime as dt
import numpy as np, pandas as pd

EE_PROJECT = None                 # PARAMETER: your Earth Engine cloud project id (string); None asks for it at authentication
SITE = {"name": "Centro Politécnico rooftop (UFPR), Hirst sampler", "lat": -25.45052412043306, "lon": -49.23249871191231}   # the trap (Supplementary Text S4)
LAYER_RULE = "rings"  # PARAMETER: "rings" = the layer years of the land-cover rings (Text S4); "end_year" = the calendar year in which the pollen year ends
BUFFER_MAX_ERROR_M = 1.0  # maximum departure of the ring polygons from the circle, metres (as in Phase1_environmental_context)
SENS_LAYER_2018_19 = 2019  # layer of the sensitivity test of section 6 (the calendar year in which the 2018/19 pollen year ends)
_LAYERS = {"rings": {"2017/18": 2018, "2018/19": 2018, "2023/24": 2024}, "end_year": {"2017/18": 2018, "2018/19": 2019, "2023/24": 2024}}[LAYER_RULE]
POLLEN_YEARS = {"2017/18": ("2017-07-01", "2018-07-01", _LAYERS["2017/18"]), "2018/19": ("2018-07-01", "2019-07-01", _LAYERS["2018/19"]),
                "2023/24": ("2023-07-01", "2024-07-01", _LAYERS["2023/24"])}
#                start         end (excl.)  MapBiomas layer read for the pollen year (LAYER_RULE above)
NEAR_RADII_M = (1000, 2000)       # PARAMETER: near-field rings around the trap
FAR_RING_M = (5000, 10000)        # PARAMETER: far-field annulus (the land of the 250 m calendar)
GRASS_CLASSES = (12, 15, 21)      # MapBiomas grassland, pasture, mosaic of uses (Text S4)
EXCLUDE_MB = (3, 4, 5, 6, 9, 11, 30, 31, 33)   # MapBiomas forest formation, savanna, mangrove, floodable forest, forest plantation, wetland, mining, aquaculture, water: never 'low vegetation'
WC_LOWVEG = (20, 30, 40, 50, 60)  # WorldCover classes kept for the near field: shrubland, grassland, cropland, built-up, bare (tree cover 10 and water 80 excluded)
SCALE_M = 10                      # PARAMETER: sampling scale (B2, B4, B8 are 10 m bands)
CLOUD_MAX = 60  # PARAMETER: scenes with CLOUDY_PIXEL_PERCENTAGE >= 60 are skipped (as in Phase1_environmental_context)
CS_THRESH = 0.60  # PARAMETER: Cloud Score+ cs_cdf threshold for Level-1C scenes (as in Phase1_environmental_context)
SCL_KEEP = (4, 5, 7)  # Level-2A scene classification classes kept: vegetation, bare soil, unclassified/low-probability cloud
MIN_L2A_PER_MONTH = 2.0  # PARAMETER: a pollen year uses Level-2A when it averages at least this many L2A scenes per month, else Level-1C + Cloud Score+
VEG_P90 = 0.35                    # PARAMETER: a near-field pixel is 'vegetated' when its 90th-percentile EVI over the pollen year reaches this value
AMP_SPLIT = 0.20                  # PARAMETER: per-pixel amplitude (p90 − p10 of EVI over the pollen year) below this = turf-like (mown or irrigated), above = seasonal
MIN_PIXELS = 50                   # PARAMETER: a class enters the series only with at least this many pixels (0.5 ha at 10 m)
MIN_DATES = 2  # PARAMETER: a monthly median needs at least this many scene dates
MIN_SCENE_PIXELS = 0.5            # PARAMETER: on a scene, a class value is kept only if at least this fraction of its pixels is cloud-free
FAR_SCALE_M = 30                  # PARAMETER: sampling scale of the far-field grass class (MapBiomas native 30 m; the 5–10 km annulus has about 2.4 million 10 m pixels, far more than a timing reference needs)
CHUNK = 8                         # PARAMETER: scenes per Earth Engine request in section 3 (the server limits concurrent aggregations; 8 scenes = 16 reductions)

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    ROOT = "/content/drive/MyDrive/curitiba_grass_pollen/s2_nearfield"   # PARAMETER: output folder in your Drive
else:
    ROOT = os.path.abspath("s2_nearfield_outputs")
if os.path.exists(os.path.join(ROOT, "derived", "s2_nearfield_phase_layer_sensitivity.csv")):
    raise RuntimeError(f"{ROOT} already holds a finished run. Rename that folder before running again: nothing is overwritten.")
for sub in ("derived", "figures"):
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

# %% [markdown]
# ## 1 · Geometry, scene inventory and the reflectance level of each pollen year

# %%
pt = ee.Geometry.Point([SITE["lon"], SITE["lat"]])
AOI = pt.buffer(FAR_RING_M[1] + 500, BUFFER_MAX_ERROR_M)    # everything the notebook touches lies inside 10.5 km
near = {r: pt.buffer(r, BUFFER_MAX_ERROR_M) for r in NEAR_RADII_M}
far = pt.buffer(FAR_RING_M[1], BUFFER_MAX_ERROR_M).difference(pt.buffer(FAR_RING_M[0], BUFFER_MAX_ERROR_M), BUFFER_MAX_ERROR_M)
buf5 = pt.buffer(5000, BUFFER_MAX_ERROR_M)
for _r, _g in [(r, near[r]) for r in NEAR_RADII_M] + [(5000, buf5)]:  # each circle within 0.25% of its area
    _a = _g.area(1).getInfo(); _c = math.pi * _r ** 2
    print(f"ring {_r} m: polygon {_a / 1e4:.2f} ha, circle {_c / 1e4:.2f} ha ({100 * (_a / _c - 1):+.3f}%)")
    if abs(_a / _c - 1) > 0.0025: raise RuntimeError(f"ring {_r} m departs from its circle by more than 0.25%")

L2A = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED"); L1C = ee.ImageCollection("COPERNICUS/S2_HARMONIZED"); CSP = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
inventory = []
for py, (d0, d1, _) in POLLEN_YEARS.items():
    n2a = L2A.filterBounds(buf5).filterDate(d0, d1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX)).size().getInfo()
    n1c = L1C.filterBounds(buf5).filterDate(d0, d1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX)).size().getInfo()
    source = "L2A" if n2a / 12.0 >= MIN_L2A_PER_MONTH else "L1C"
    inventory.append({"pollen_year": py, "from": d0, "to": d1, "L2A_scenes": n2a, "L1C_scenes": n1c, "cloud_max": CLOUD_MAX, "source_used": source})
inv = pd.DataFrame(inventory); print(inv.to_string(index=False))
p = os.path.join(ROOT, "derived", "s2_nearfield_scene_inventory.csv"); inv.to_csv(p, index=False)
log_provenance(p, "Earth Engine", "COPERNICUS/S2_SR_HARMONIZED; COPERNICUS/S2_HARMONIZED", {"cloud_max": CLOUD_MAX, "rule_L2A_per_month": MIN_L2A_PER_MONTH, "buffer_m": 5000}, "DERIVED")
SOURCE = dict(zip(inv.pollen_year, inv.source_used))

# %% [markdown]
# ## 2 · EVI on every date and the class masks

# %%
# MapBiomas: the asset is an ImageCollection with one image per year (band "classification") and a collection_id property; the same
# rule as Phase1_environmental_context picks the newest complete collection (11) and reads one year's layer from it
MB_ALL = ee.ImageCollection("projects/mapbiomas-public/assets/brazil/lulc/v1")
_yc = pd.DataFrame(MB_ALL.reduceColumns(ee.Reducer.toList(2), ["year", "collection_id"]).get("list").getInfo(), columns=["year", "collection_id"]).astype({"year": int})
MB_CID = 11.0  # pinned: the newest complete collection
_y11 = set(_yc[_yc.collection_id.astype(float) == MB_CID].year)
if not set(range(1985, 2025)) <= _y11: raise RuntimeError("MapBiomas collection 11.0 is missing years 1985–2024 in the asset: stop")
MB = MB_ALL.filter(ee.Filter.eq("collection_id", MB_CID))
def mb_layer(year): return ee.Image(MB.filter(ee.Filter.eq("year", int(year))).first()).select("classification")
print(f"MapBiomas collection_id {MB_CID}: years {int(_yc[_yc.collection_id == MB_CID].year.min())}–{int(_yc[_yc.collection_id == MB_CID].year.max())}")
WC = ee.ImageCollection("ESA/WorldCover/v200").first().select("Map")  # ESA WorldCover 10 m, 2021

# the grid of every reduction (section 2 totals and section 3 per-date counts): UTM, the native projection of the Sentinel-2 tiles
UTM_ZONE = int((SITE["lon"] + 180) // 6) + 1
CRS = f"EPSG:{(32700 if SITE['lat'] < 0 else 32600) + UTM_ZONE}"   # EPSG:32722 (UTM 22S) for the trap
print("reduction grid:", CRS)

def evi_image(img, source):
    s = img.select(["B2", "B4", "B8"]).multiply(1e-4)
    evi = s.expression("2.5 * (NIR - RED) / (NIR + 6 * RED - 7.5 * BLUE + 1)", {"NIR": s.select("B8"), "RED": s.select("B4"), "BLUE": s.select("B2")}).rename("evi")
    if source == "L2A":
        scl = img.select("SCL"); good = scl.eq(SCL_KEEP[0])
        for c in SCL_KEEP[1:]: good = good.Or(scl.eq(c))
    else:
        good = img.select("cs_cdf").gte(CS_THRESH)
    return ee.Image(evi.updateMask(good).updateMask(evi.gt(-1).And(evi.lt(1.5))).copyProperties(img, ["system:time_start", "system:index", "CLOUDY_PIXEL_PERCENTAGE"]))

def tiles(py):
    """the tile images of the pollen year (one image per MGRS tile and date), with EVI and the cloud mask"""
    d0, d1, _ = POLLEN_YEARS[py]; src = SOURCE[py]
    if src == "L2A":
        col = L2A.filterBounds(AOI).filterDate(d0, d1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX))
    else:
        base = L1C.filterBounds(AOI).filterDate(d0, d1).filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", CLOUD_MAX))
        joined = ee.Join.saveFirst("csp").apply(base, CSP.filterBounds(AOI).filterDate(d0, d1), ee.Filter.equals(leftField="system:index", rightField="system:index"))
        col = ee.ImageCollection(joined).filter(ee.Filter.notNull(["csp"])).map(lambda im: im.addBands(ee.Image(im.get("csp")).select("cs_cdf")))   # scenes without a Cloud Score+ image are dropped
    return col.map(lambda im: evi_image(im, src))

def scenes(py):
    """one image per acquisition date: the tiles of a date are mosaicked (the area of interest straddles two MGRS tiles of the same
    orbit), so a date is counted once and its cloud-free fraction is read on the whole class, not on one tile"""
    col = tiles(py)
    days = col.aggregate_array("system:time_start").map(lambda t: ee.Date(t).format("YYYY-MM-dd")).distinct().sort()
    def one_day(d):
        d = ee.String(d); d0 = ee.Date.parse("YYYY-MM-dd", d); sub = col.filterDate(d0, d0.advance(1, "day"))
        return sub.mosaic().set({"system:time_start": sub.aggregate_min("system:time_start"), "date": d, "n_tiles": sub.size(),
                                 "tiles": sub.aggregate_array("system:index").join(","), "CLOUDY_PIXEL_PERCENTAGE": sub.aggregate_mean("CLOUDY_PIXEL_PERCENTAGE")})
    return ee.ImageCollection.fromImages(days.map(one_day))

def masks(py):
    """dictionary name -> ee.Image mask (1 inside the class), plus the images used to define them"""
    d0, d1, layer = POLLEN_YEARS[py]; mb = mb_layer(layer)
    col = scenes(py); p90 = col.reduce(ee.Reducer.percentile([90])).rename("p90"); p10 = col.reduce(ee.Reducer.percentile([10])).rename("p10"); amp = p90.subtract(p10).rename("amp")
    not_tree_water = mb.remap(list(EXCLUDE_MB), [0] * len(EXCLUDE_MB), 1).And(WC.remap(list(WC_LOWVEG), [1] * len(WC_LOWVEG), 0))
    veg = not_tree_water.And(p90.gte(VEG_P90))
    grass_mb = mb.remap(list(GRASS_CLASSES), [1] * len(GRASS_CLASSES), 0)
    out = {}
    for r in NEAR_RADII_M:
        ring = ee.Image.constant(1).clip(near[r]).mask()
        out[f"near_{r // 1000}km_lowveg"] = veg.And(ring)
        if r == max(NEAR_RADII_M):
            out[f"near_{r // 1000}km_turflike"] = veg.And(ring).And(amp.lt(AMP_SPLIT))
            out[f"near_{r // 1000}km_seasonal"] = veg.And(ring).And(amp.gte(AMP_SPLIT))
    out["far_5_10km_grass"] = grass_mb.And(ee.Image.constant(1).clip(far).mask())
    return out, col, p90, amp

NEAR_REGION = near[max(NEAR_RADII_M)]          # every near-field class lies inside the largest near ring
def groups_of(mask_dict):
    """the two reduction groups: (band names, region, scale); near-field classes at SCALE_M inside the 2 km circle, the far field at FAR_SCALE_M inside the annulus"""
    near_k = [k for k in mask_dict if k.startswith("near_")]; far_k = [k for k in mask_dict if k.startswith("far_")]
    return [(near_k, NEAR_REGION, SCALE_M), (far_k, far, FAR_SCALE_M)]
def pixel_counts(mask_dict):
    """pixels in each class: unweighted count of the class mask on the CRS grid, with the regions and scales of the per-date counts"""
    out = {}
    for names, region, scale in groups_of(mask_dict):
        img = ee.Image.cat([mask_dict[k].selfMask().rename(k) for k in names])
        d = img.reduceRegion(reducer=ee.Reducer.count(), geometry=region, scale=scale, crs=CRS, maxPixels=1e9, bestEffort=False).getInfo()
        out.update({k: int(d.get(k) or 0) for k in names})
    return out

counts = []; MASKS = {}; TOTALS = {}
for py in POLLEN_YEARS:
    md, col, p90, amp = masks(py); MASKS[py] = (md, col)
    TOTALS[py] = pixel_counts(md)
    c = dict(TOTALS[py]); c.update({"pollen_year": py, "source": SOURCE[py], "n_dates": col.size().getInfo(), "n_tiles": tiles(py).size().getInfo(), "crs": CRS}); counts.append(c)
    print(py, c)
cnt = pd.DataFrame(counts); p = os.path.join(ROOT, "derived", "s2_nearfield_pixel_counts.csv"); cnt.to_csv(p, index=False)
log_provenance(p, "Earth Engine", "MapBiomas C11; ESA/WorldCover/v200; Sentinel-2", {"veg_p90": VEG_P90, "amp_split": AMP_SPLIT, "exclude_mb": EXCLUDE_MB, "wc_lowveg": WC_LOWVEG, "scale_m": SCALE_M, "far_scale_m": FAR_SCALE_M, "crs": CRS, "count": "unweighted count of the class mask", "per_date": "tiles of a date mosaicked"}, "DERIVED")

# %% [markdown]
# ## 3 · Mean EVI of each class on every date, then monthly medians

# %%
import time
def scene_rows_for(py):
    """one row per date: mean EVI (<class>), cloud-free pixels (<class>_n) and cloud-free fraction (<class>_frac = <class>_n / class total)"""
    md, col = MASKS[py]; names = list(md.keys()); groups = groups_of(md)
    reducer = ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True)
    def one(img):
        d = ee.Dictionary({})
        for gnames, region, scale in groups:
            vals = ee.Image.cat([img.updateMask(md[k]).rename(k) for k in gnames])
            d = d.combine(vals.reduceRegion(reducer=reducer, geometry=region, scale=scale, crs=CRS, maxPixels=1e9))
        return ee.Feature(None, d).set({"date": img.get("date"), "n_tiles": img.get("n_tiles"), "tiles": img.get("tiles"), "cloud_pct": img.get("CLOUDY_PIXEL_PERCENTAGE")})
    dates = col.aggregate_array("date").getInfo(); rows = []; i = 0; chunk = CHUNK
    while i < len(dates):
        batch = dates[i:i + chunk]
        try:
            feats = col.filter(ee.Filter.inList("date", batch)).map(one).getInfo()["features"]
        except ee.EEException as e:
            if "concurrent" in str(e) or "429" in str(e) or "Too many" in str(e):
                chunk = max(1, chunk // 2); print(f"\n  {py}: server busy, pausing 60 s and continuing with chunks of {chunk}"); time.sleep(60); continue
            raise
        if len(feats) != len(batch):
            raise RuntimeError(f"{py}: asked Earth Engine for {len(batch)} dates and got {len(feats)} back")
        rows += [f["properties"] for f in feats]; i += len(batch); print(f"  {py}: {i}/{len(dates)} dates", end="\r")
    print()
    return dates_table(rows, py, names, TOTALS[py]), names

def dates_table(rows, py, names, total):
    """the per-date properties returned by Earth Engine as a table; the combined reducer names them <class>_mean and <class>_count,
    and a class masked on every date of a chunk may come back without them"""
    df = pd.DataFrame(rows)
    for k in names:
        mean_ = df.pop(k + "_mean") if k + "_mean" in df else pd.Series(np.nan, index=df.index)
        cnt_ = df.pop(k + "_count") if k + "_count" in df else pd.Series(0, index=df.index)
        df[k] = pd.to_numeric(mean_, errors="coerce")
        df[k + "_n"] = pd.to_numeric(cnt_, errors="coerce").fillna(0).astype(int)
        df[k + "_frac"] = df[k + "_n"] / total[k] if total[k] else np.nan
    df.insert(0, "pollen_year", py); df.insert(1, "source", SOURCE[py])
    df["date"] = pd.to_datetime(df["date"]); df["month"] = df["date"].dt.to_period("M").astype(str)
    return df.sort_values("date").reset_index(drop=True)

MON_COLS = ["pollen_year", "source", "class", "month", "evi_median", "n_dates", "n_pixels_class"]
def monthly_from_dates(df, py, names, total):
    """monthly medians of the dates on which a class is at least MIN_SCENE_PIXELS cloud-free, and one coverage row per class"""
    out, cov = [], []
    for k in names:
        if total[k] < MIN_PIXELS:
            print(f"  {py} {k}: only {total[k]} pixels (< {MIN_PIXELS}); series skipped"); continue
        ok = df[(df[k + "_frac"] >= MIN_SCENE_PIXELS) & df[k].notna()]
        g = ok.groupby("month")[k].agg(["median", "count"]).reset_index()
        for _, r in g.iterrows():
            out.append({"pollen_year": py, "source": SOURCE[py], "class": k, "month": r["month"], "evi_median": round(float(r["median"]), 4), "n_dates": int(r["count"]), "n_pixels_class": int(total[k])})
        cov.append({"pollen_year": py, "class": k, "n_pixels_class": int(total[k]), "dates": len(df), "dates_kept": len(ok),
                    "median_cloudfree_frac": round(float(df[k + "_frac"].median()), 3), "months_with_data": len(g), "months_usable": int((g["count"] >= MIN_DATES).sum())})
    return out, cov

scene_rows, monthly_rows, coverage_rows = [], [], []
for py in POLLEN_YEARS:
    df, names = scene_rows_for(py); scene_rows.append(df)
    m, c = monthly_from_dates(df, py, names, TOTALS[py]); monthly_rows += m; coverage_rows += c
scn = pd.concat(scene_rows, ignore_index=True); p = os.path.join(ROOT, "derived", "s2_nearfield_per_scene.csv"); scn.to_csv(p, index=False)
log_provenance(p, "Earth Engine", "Sentinel-2 per-date class means (tiles of a date mosaicked)", {"min_scene_pixels": MIN_SCENE_PIXELS, "scale_m": SCALE_M, "far_scale_m": FAR_SCALE_M, "crs": CRS, "chunk": CHUNK}, "DERIVED")
mon = pd.DataFrame(monthly_rows, columns=MON_COLS); mon["usable"] = mon["n_dates"] >= MIN_DATES
p = os.path.join(ROOT, "derived", "s2_nearfield_monthly.csv"); mon.to_csv(p, index=False)
log_provenance(p, "derived", "monthly medians of per-date class means", {"min_dates": MIN_DATES}, "DERIVED")
cov = pd.DataFrame(coverage_rows); p = os.path.join(ROOT, "derived", "s2_nearfield_date_coverage.csv"); cov.to_csv(p, index=False)
log_provenance(p, "derived", "dates kept and usable months per class", {"min_scene_pixels": MIN_SCENE_PIXELS, "min_dates": MIN_DATES}, "DERIVED")
print("coverage (section 4 needs months_usable >= 6):"); print(cov.to_string(index=False))
if mon.usable.any():
    print(mon[mon.usable].pivot_table(index=["pollen_year", "month"], columns="class", values="evi_median").round(3).to_string())
else:
    print(f"no month has {MIN_DATES} or more usable dates in any class: read the coverage table before changing MIN_SCENE_PIXELS or MIN_DATES")

# %% [markdown]
# ## 4 · Phase metrics: minimum, maximum, amplitude and green-up month

# %%
PY_MONTHS = lambda py: pd.period_range(POLLEN_YEARS[py][0], periods=12, freq="M").astype(str).tolist()
MIN_SEARCH_MONTHS = 6             # PARAMETER: the pre-season minimum is searched in the first six months of the pollen year (July–December), before the spring green-up of the 250 m calendar
MIN_PHASE_MONTHS = 6              # PARAMETER: a series needs at least this many usable months for the phase metrics
def phase(series):
    """series: dict month -> evi (usable months only, in pollen-year order); the minimum is the lowest value of the first MIN_SEARCH_MONTHS
    months of the pollen year, the maximum the highest value after it, the green-up the first month after the minimum at or above the midpoint"""
    months = list(series.keys()); vals = np.array([series[m] for m in months], dtype=float)
    if len(vals) < MIN_PHASE_MONTHS: return None
    pre = [j for j, m in enumerate(months) if (int(m[5:7]) - 7) % 12 < MIN_SEARCH_MONTHS]   # July..December
    if not pre: return None
    i_min = min(pre, key=lambda j: vals[j]); later = list(range(i_min + 1, len(vals)))
    if not later: return None
    i_max = max(later, key=lambda j: vals[j]); amp = float(vals[i_max] - vals[i_min]); mid = vals[i_min] + 0.5 * amp
    gu = next((months[j] for j in later if vals[j] >= mid), None)
    return {"month_min": months[i_min], "month_max": months[i_max], "amplitude": round(amp, 3), "greenup_month_midpoint": gu, "n_months": len(vals), "evi_min": round(float(vals[i_min]), 3), "evi_max": round(float(vals[i_max]), 3)}
def month_index(py, m): return PY_MONTHS(py).index(m) if m in PY_MONTHS(py) else None

PH_COLS = ["pollen_year", "source", "class", "n_months", "month_min", "evi_min", "greenup_month_midpoint", "month_max", "evi_max", "amplitude", "greenup_shift_months_vs_far", "min_shift_months_vs_far"]
rows = []
for py in POLLEN_YEARS:
    sub = mon[(mon.pollen_year == py) & mon.usable]
    far_ph = None
    for k in sub["class"].unique():
        s = sub[sub["class"] == k].set_index("month")["evi_median"]; s = s.reindex([m for m in PY_MONTHS(py) if m in s.index])
        met = phase(s.to_dict())
        if met is None:
            print(f"  {py} {k}: {len(s)} usable month(s); phase not read (needs {MIN_PHASE_MONTHS}, with a usable month in July–December and one after it)"); continue
        met.update({"pollen_year": py, "class": k, "source": SOURCE[py]}); rows.append(met)
        if k == "far_5_10km_grass": far_ph = met
    if far_ph:
        for r in rows:
            if r["pollen_year"] == py and isinstance(r["greenup_month_midpoint"], str) and isinstance(far_ph["greenup_month_midpoint"], str):
                r["greenup_shift_months_vs_far"] = month_index(py, r["greenup_month_midpoint"]) - month_index(py, far_ph["greenup_month_midpoint"])
                r["min_shift_months_vs_far"] = month_index(py, r["month_min"]) - month_index(py, far_ph["month_min"])
ph = pd.DataFrame(rows, columns=PH_COLS); p = os.path.join(ROOT, "derived", "s2_nearfield_phase.csv"); ph.to_csv(p, index=False)
log_provenance(p, "derived", "phase metrics (midpoint rule)", {"rule": "first month after the minimum at or above min + 0.5 * amplitude", "min_phase_months": MIN_PHASE_MONTHS}, "DERIVED")
print(ph.to_string(index=False) if len(ph) else "no class has a series long enough for the phase metrics")

# %% [markdown]
# ## 5 · Figure of the monthly series

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"], "font.size": 7.5, "svg.fonttype": "none", "pdf.fonttype": 42})
C = {"far_5_10km_grass": "#66706a", "near_1km_lowveg": "#2a78d6", "near_2km_lowveg": "#7fb0e8", "near_2km_turflike": "#3a8f4e", "near_2km_seasonal": "#e4652c"}
LAB = {"far_5_10km_grass": "grass-dominated land, 5–10 km (reference)", "near_1km_lowveg": "low vegetation within 1 km", "near_2km_lowveg": "low vegetation within 2 km", "near_2km_turflike": "within 2 km, turf-like (small amplitude)", "near_2km_seasonal": "within 2 km, seasonal (large amplitude)"}
STY = {"far_5_10km_grass": "-", "near_1km_lowveg": "-", "near_2km_lowveg": "-", "near_2km_turflike": "--", "near_2km_seasonal": ":"}
fig, axes = plt.subplots(1, 3, figsize=(190 / 25.4, 70 / 25.4), sharey=True)
for ax, py in zip(axes, POLLEN_YEARS):
    months = PY_MONTHS(py); x = np.arange(12); sub = mon[(mon.pollen_year == py) & mon.usable]
    ax.axvspan(0.5, 3.5, color="#dfe7de", lw=0, zorder=0); ax.axvspan(6.5, 9.5, color="#dfe7de", lw=0, zorder=0)
    for k in C:
        s = sub[sub["class"] == k].set_index("month")["evi_median"]
        if s.empty: continue
        y = [s.get(m, np.nan) for m in months]; ax.plot(x, y, color=C[k], ls=STY[k], lw=1.2, marker="o", ms=2.6, label=LAB[k], zorder=3)
        r = ph[(ph.pollen_year == py) & (ph["class"] == k)]
        if len(r) and isinstance(r.iloc[0]["greenup_month_midpoint"], str) and r.iloc[0]["greenup_month_midpoint"] in months:
            j = months.index(r.iloc[0]["greenup_month_midpoint"]); ax.plot([j], [y[j]], marker="^", ms=6, color=C[k], mec="k", mew=0.4, ls="none", zorder=4)
    if sub.empty: ax.text(0.5, 0.5, "no usable month", transform=ax.transAxes, ha="center", va="center", color="#888888")
    ax.set_xticks(x); ax.set_xticklabels([pd.Period(m).strftime("%b") for m in months], fontsize=6.4); ax.set_title(f"{py} · Sentinel-2 {SOURCE[py]}", loc="left", fontsize=7.6)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    ax.grid(axis="y", color="#e4e9e3", lw=0.5); ax.set_axisbelow(True)
axes[0].set_ylabel("monthly median EVI")
# one legend entry per class, gathered from all panels (a class missing from the last panel still gets its entry)
seen = {}
for ax in axes:
    for h_, l_ in zip(*ax.get_legend_handles_labels()): seen.setdefault(l_, h_)
if seen: fig.legend(list(seen.values()), list(seen.keys()), loc="lower center", ncol=3, fontsize=6.4, frameon=False, bbox_to_anchor=(0.5, -0.02))
fig.text(0.01, 0.98, "Near-field low vegetation against the 5–10 km grass: monthly median EVI; triangles: green-up month (midpoint rule); shaded: the Aug–Oct and Feb–Apr pollen windows", fontsize=6.8, va="top")
fig.tight_layout(rect=(0, 0.1, 1, 0.94))
for ext in ("png", "svg"):
    p = os.path.join(ROOT, "figures", f"s2_nearfield_greenness.{ext}"); fig.savefig(p, dpi=400 if ext == "png" else None, facecolor="white"); log_provenance(p, "derived", "figure", {}, "DERIVED")
plt.close(fig)
print("figure saved")
try:   # the Agg backend draws nothing in the notebook: show the saved PNG
    from IPython.display import Image as _Img, display as _display
    _display(_Img(os.path.join(ROOT, "figures", "s2_nearfield_greenness.png"), width=900))
except Exception:
    pass

# sentences with the numbers (copy into the Results once the outcome is read; state the limits of the header)
for py in POLLEN_YEARS:
    sub = ph[ph.pollen_year == py].set_index("class")
    missing = [k for k in ("far_5_10km_grass", "near_2km_lowveg") if k not in sub.index]
    if missing: print(f"{py}: incomplete series, no phase metrics for {', '.join(missing)} (see the coverage table of section 3)"); continue
    f_, n_ = sub.loc["far_5_10km_grass"], sub.loc["near_2km_lowveg"]
    shift = n_.get("greenup_shift_months_vs_far"); shift = None if shift is None or pd.isna(shift) else int(shift)
    def M(m): return pd.Period(m).strftime("%B %Y") if isinstance(m, str) else "n/a"
    print(f"{py} ({SOURCE[py]}): the grass-dominated land at 5–10 km had its minimum in {M(f_.month_min)}, reached the midpoint of its range in {M(f_.greenup_month_midpoint)} and its maximum in {M(f_.month_max)} (amplitude {f_.amplitude:.2f} EVI); "
          f"the low vegetation within 2 km of the trap ({TOTALS[py]['near_2km_lowveg']} pixels) had its minimum in {M(n_.month_min)}, its midpoint in {M(n_.greenup_month_midpoint)} and its maximum in {M(n_.month_max)} (amplitude {n_.amplitude:.2f}); "
          f"green-up shift near minus far: {shift if shift is not None else 'n/a'} month(s).")
print("\nProvenance log:", PROV)


# %% [markdown]
# ## 6 · Sensitivity test: the 2019 MapBiomas layer for 2018/19

# %%
PY_S = f"2018/19 ({SENS_LAYER_2018_19} layer)"
POLLEN_YEARS[PY_S] = (POLLEN_YEARS["2018/19"][0], POLLEN_YEARS["2018/19"][1], SENS_LAYER_2018_19); SOURCE[PY_S] = SOURCE["2018/19"]
md_s, col_s, _p90s, _amps = masks(PY_S); MASKS[PY_S] = (md_s, col_s); TOTALS[PY_S] = pixel_counts(md_s)
df_s, names_s = scene_rows_for(PY_S)
m_s, c_s = monthly_from_dates(df_s, PY_S, names_s, TOTALS[PY_S])
mon_s = pd.DataFrame(m_s, columns=MON_COLS); mon_s["usable"] = mon_s["n_dates"] >= MIN_DATES
rows_s = []; far_s = None
for k in mon_s["class"].unique():
    ss = mon_s[(mon_s["class"] == k) & mon_s.usable].set_index("month")["evi_median"]; ss = ss.reindex([m for m in PY_MONTHS(PY_S) if m in ss.index])
    met = phase(ss.to_dict())
    if met is None: continue
    met.update({"pollen_year": PY_S, "class": k, "source": SOURCE[PY_S]}); rows_s.append(met)
    if k == "far_5_10km_grass": far_s = met
if far_s:
    for r in rows_s:
        if isinstance(r["greenup_month_midpoint"], str) and isinstance(far_s["greenup_month_midpoint"], str):
            r["greenup_shift_months_vs_far"] = month_index(PY_S, r["greenup_month_midpoint"]) - month_index(PY_S, far_s["greenup_month_midpoint"])
            r["min_shift_months_vs_far"] = month_index(PY_S, r["month_min"]) - month_index(PY_S, far_s["month_min"])
ph_s = pd.DataFrame(rows_s, columns=PH_COLS)
main = ph[ph.pollen_year == "2018/19"][["class", "month_min", "greenup_month_midpoint", "month_max", "amplitude", "greenup_shift_months_vs_far"]]
sens = ph_s[["class", "month_min", "greenup_month_midpoint", "month_max", "amplitude", "greenup_shift_months_vs_far"]]
cmp_s = main.merge(sens, on="class", suffixes=("_layer2018", f"_layer{SENS_LAYER_2018_19}"), how="outer")
cmp_s["n_pixels_layer2018"] = cmp_s["class"].map(TOTALS["2018/19"]); cmp_s[f"n_pixels_layer{SENS_LAYER_2018_19}"] = cmp_s["class"].map(TOTALS[PY_S])
for c_ in ("month_min", "greenup_month_midpoint", "month_max"):
    cmp_s[f"same_{c_}"] = cmp_s[f"{c_}_layer2018"] == cmp_s[f"{c_}_layer{SENS_LAYER_2018_19}"]
cmp_s["amplitude_diff"] = (cmp_s[f"amplitude_layer{SENS_LAYER_2018_19}"] - cmp_s["amplitude_layer2018"]).round(3)
p = os.path.join(ROOT, "derived", "s2_nearfield_phase_layer_sensitivity.csv"); cmp_s.to_csv(p, index=False)
log_provenance(p, "derived", "layer-year sensitivity of 2018/19", {"main_layer": 2018, "test_layer": SENS_LAYER_2018_19}, "DERIVED")
p = os.path.join(ROOT, "derived", "s2_nearfield_monthly_layer_sensitivity.csv"); mon_s.to_csv(p, index=False)
log_provenance(p, "derived", "monthly medians, 2018/19 with the test layer", {"test_layer": SENS_LAYER_2018_19}, "DERIVED")
print(cmp_s.to_string(index=False))

