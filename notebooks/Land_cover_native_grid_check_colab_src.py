# %% [markdown]
# # Land_cover_native_grid_check_colab
# ### Land-cover areas on the native grid of the pinned MapBiomas collection, TROPOMI valid observations and the images of Figure S1
#
# **What it does.**
# * Sections 1 to 3 recompute the land-cover numbers of the paper (Results, Figure 4, Supplementary Tables S1 and S4) in one fixed
#   way: MapBiomas Collection 11 pinned by `collection_id`, the native grid of the asset given explicitly to every reduction
#   (`crs` and `crsTransform`), and areas summed pixel by pixel with `ee.Image.pixelArea()`. The results are set beside the
#   numbers printed in the paper, and beside the tables of `Phase1_environmental_context` when they are found in Drive.
# * Section 4 does the same for the municipal areas of Table S1, inside the IBGE boundary only.
# * Section 5 counts, month by month, the valid TROPOMI NO2 observations over each sampler (Supplementary Figure S9).
# * Section 6 lists the identifiers of the images shown in Figure S1b–d.
#
# **How to run.** Google Colab with Google Drive and an Earth Engine Cloud project; *Runtime → Run all* (about 15 minutes).
# Every table is written to `native_grid_check/` in the Drive folder, with `CHECK_SUMMARY.csv` as the one file to read first.

# %% [markdown]
# ## 0 · Setup and parameters

# %%
import os, io, re, csv, json, math, glob, time, datetime as dt
import numpy as np, pandas as pd

EE_PROJECT = None                         # PARAMETER: your Earth Engine cloud project id, if sign-in asks for one
DRIVE_FOLDER = "curitiba_grass_pollen"    # PARAMETER: the Drive folder of the study notebooks
MB_ASSET = "projects/mapbiomas-public/assets/brazil/lulc/v1"
MB_COLLECTION_USE = 11.0                  # PARAMETER: collection_id of the MapBiomas collection of the paper (pinned)
MB_FIRST_YEAR, MB_LAST_YEAR = 1985, 2024  # the span of the collection's accuracy assessment (Ferreira Jr. and Matos, 2026)
BUFFERS_KM = [1, 2, 5, 10, 25]            # the rings of Text S4
BUFFER_MAX_ERROR_M = 1.0                  # maximum departure of the ring polygons from the circle, metres (as in Phase1_environmental_context)
YEAR_CHUNK = 10                           # PARAMETER: years per Earth Engine call in section 2 (lower it if a call runs out of memory)
MUNIC_IBGE7 = "4106902"                   # Curitiba in the IBGE municipal mesh
IBGE_AREA_KM2 = 434.892                   # IBGE territorial area of Curitiba; used only as a check on the boundary
AREA_TOL = 0.02                           # tolerance of that check (fraction)
S5P_FIRST, S5P_LAST = "2018-07-01", "2025-01-01"   # TROPOMI months of Figure S9 (July 2018 to December 2024)

SITES = {   # coordinates of Phase1_environmental_context (supplied by the author team)
    "CP_rooftop_2018_2324": dict(lat=-25.45052412043306, lon=-49.23249871191231, label="Centro Politécnico (Hirst)"),
    "HC_terrace_1981_82":   dict(lat=-25.42319437931897, lon=-49.262227828568534, label="Hospital de Clínicas (Durham)"),
}
GROUPS = {"grassland_12": [12], "pasture_15": [15], "mosaic_21": [21], "urban_24": [24]}   # MapBiomas codes; grass-dominated = 12 + 15 + 21

# Numbers printed in the paper (Results; Figure 4; Supplementary Table S4), used as the comparison when the Phase1 tables are not in Drive
PAPER = {
    ("CP_rooftop_2018_2324", "buf_10km", "grass_share_pct", 1985): 17.4, ("CP_rooftop_2018_2324", "buf_10km", "grass_share_pct", 2024): 6.8,
    ("HC_terrace_1981_82", "buf_10km", "grass_share_pct", 1985): 13.2, ("HC_terrace_1981_82", "buf_10km", "grass_share_pct", 2024): 3.4,
    ("CP_rooftop_2018_2324", "buf_5km", "grass_share_pct", 1985): 4.6, ("CP_rooftop_2018_2324", "buf_5km", "grass_share_pct", 2024): 0.25,
    ("HC_terrace_1981_82", "buf_5km", "grass_share_pct", 1985): 4.0, ("HC_terrace_1981_82", "buf_5km", "grass_share_pct", 2024): 0.70,
    ("CP_rooftop_2018_2324", "buf_5km", "urban_share_pct", 1985): 94.6, ("CP_rooftop_2018_2324", "buf_5km", "urban_share_pct", 2024): 99.6,
    ("HC_terrace_1981_82", "buf_5km", "urban_share_pct", 1985): 93.2, ("HC_terrace_1981_82", "buf_5km", "urban_share_pct", 2024): 96.9,
}
PAPER_DECLINE = {"CP_rooftop_2018_2324": (61, 69), "HC_terrace_1981_82": (74, 84)}   # decline 1985–2024 within 10 km, %, with and without mosaic of uses
PAPER_TRANSITIONS = {"CP_rooftop_2018_2324": (415, 276), "HC_terrace_1981_82": (393, 110)}   # within 5 km, 1985–2024: ha that changed class; pasture to urban
PAPER_TABLE_S1 = {   # ha in 1985, 2006 and 2024 (Supplementary Table S1)
    "Forest": (6074.9, 5629.8, 5520.1), "Herbaceous and Shrubby Vegetation": (148.4, 144.4, 184.6), "Farming": (8577.4, 4814.3, 3782.3),
    "Non-Vegetated Area": (28043.4, 31893.8, 33221.7), "Urban Area": (27977.9, 31728.8, 33139.7), "Water": (683.3, 1045.0, 818.4), "Total": (43527.2, 43527.2, 43527.2)}
# MapBiomas legend: code -> reporting group of Table S1 (as in Land_cover_rasters_and_Table_S1_colab)
S1_GROUP = {3: "Forest", 4: "Forest", 5: "Forest", 6: "Forest", 49: "Forest",
            11: "Herbaceous and Shrubby Vegetation", 12: "Herbaceous and Shrubby Vegetation", 32: "Herbaceous and Shrubby Vegetation", 29: "Herbaceous and Shrubby Vegetation",
            50: "Herbaceous and Shrubby Vegetation", 13: "Herbaceous and Shrubby Vegetation",
            15: "Farming", 9: "Farming", 21: "Farming", 39: "Farming", 20: "Farming", 40: "Farming", 62: "Farming", 41: "Farming", 46: "Farming", 47: "Farming", 35: "Farming", 48: "Farming",
            23: "Non-Vegetated Area", 24: "Non-Vegetated Area", 30: "Non-Vegetated Area", 25: "Non-Vegetated Area", 33: "Water", 31: "Water", 27: "Not observed"}

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    BASE = f"/content/drive/MyDrive/{DRIVE_FOLDER}"
else:
    BASE = os.path.abspath("curitiba_grass_pollen_outputs")
OUT = os.path.join(BASE, "native_grid_check"); os.makedirs(OUT, exist_ok=True)
SUMMARY = []   # rows of CHECK_SUMMARY.csv
def note(check, value, paper, ok, detail=""):
    SUMMARY.append({"check": check, "recomputed": value, "printed in the paper": paper, "agrees": ok, "detail": detail}); print(("OK   " if ok else "DIFF ") + check, "|", value, "| paper:", paper, "|", detail)
def save(df, name):
    p = os.path.join(OUT, name); df.to_csv(p, index=False, encoding="utf-8"); print("wrote", p, df.shape); return p

try:
    import ee
    try:
        ee.Initialize(project=EE_PROJECT) if EE_PROJECT else ee.Initialize()
    except Exception:
        ee.Authenticate(); ee.Initialize(project=EE_PROJECT) if EE_PROJECT else ee.Initialize()
    EE_OK = True; print("Earth Engine ready")
except Exception as exc:
    EE_OK = False; print("Earth Engine not available in this session:", exc)

def getinfo(obj, tries=6, base=5):
    """getInfo with retry on quota or transient errors (5, 10, 20, 40, 80 s)."""
    for k in range(tries):
        try:
            return obj.getInfo()
        except Exception as exc:
            msg = str(exc); transient = any(t in msg for t in ("429", "Too many", "concurrent", "limit exceeded", "memory", "timed out", "Timed out", "503", "500", "Deadline"))
            if k == tries - 1 or not transient: raise
            wait = base * (2 ** k); print(f"  Earth Engine busy ({msg[:70]}…); retrying in {wait} s"); time.sleep(wait)

# %% [markdown]
# ## 1 · The pinned collection, its native grid and the rings
#
# The collection is selected by `collection_id` and must hold one image for every year 1985–2024. The grid of the asset is read
# once (`crs` and the six numbers of `crsTransform`) and checked to be the same in the first and the last year. Every reduction
# below receives this grid, so no pixel is resampled. The rings are the geodesic buffers of `Phase1_environmental_context`.

# %%
if EE_OK:
    MB_ALL = ee.ImageCollection(MB_ASSET)
    yc = pd.DataFrame(getinfo(MB_ALL.reduceColumns(ee.Reducer.toList(2), ["year", "collection_id"]).get("list")), columns=["year", "collection_id"]).astype({"year": int})
    yc["collection_id"] = yc.collection_id.astype(float)
    assert float(MB_COLLECTION_USE) in set(yc.collection_id), f"collection_id {MB_COLLECTION_USE} is not in the asset: {sorted(set(yc.collection_id))}"
    MB = MB_ALL.filter(ee.Filter.eq("collection_id", float(MB_COLLECTION_USE))).filter(ee.Filter.gte("year", MB_FIRST_YEAR)).filter(ee.Filter.lte("year", MB_LAST_YEAR))
    used = yc[(yc.collection_id == float(MB_COLLECTION_USE)) & yc.year.between(MB_FIRST_YEAR, MB_LAST_YEAR)]
    MB_YEARS = sorted(used.year)
    assert MB_YEARS == list(range(MB_FIRST_YEAR, MB_LAST_YEAR + 1)), "the pinned collection must hold exactly one image per year 1985–2024"
    def mb_year(y):
        return ee.Image(MB.filter(ee.Filter.eq("year", int(y))).first()).select("classification")
    p0, p1 = getinfo(mb_year(MB_FIRST_YEAR).projection()), getinfo(mb_year(MB_LAST_YEAR).projection())
    assert p0["crs"] == p1["crs"] and p0["transform"] == p1["transform"], ("the first and last layers are on different grids", p0, p1)
    CRS, TRANSFORM = p0["crs"], p0["transform"]
    ids = getinfo(MB.filter(ee.Filter.inList("year", [MB_FIRST_YEAR, MB_LAST_YEAR])).aggregate_array("system:id"))
    grid = {"asset": MB_ASSET, "collection_id": float(MB_COLLECTION_USE), "years": f"{MB_FIRST_YEAR}–{MB_LAST_YEAR}", "n_images": len(MB_YEARS), "crs": CRS,
            "crsTransform": json.dumps(TRANSFORM), "image_ids_first_last": "; ".join(ids), "other_collection_ids_in_asset": json.dumps(sorted(set(yc.collection_id) - {float(MB_COLLECTION_USE)}))}
    save(pd.DataFrame([grid]), "grid_and_collection.csv"); print(json.dumps(grid, indent=1))

    GEOMS = {}
    for site, s in SITES.items():
        pt = ee.Geometry.Point([s["lon"], s["lat"]]); g = {}; prev = None
        for r in BUFFERS_KM:
            buf = pt.buffer(r * 1000, BUFFER_MAX_ERROR_M); g[f"buf_{r}km"] = buf
            if prev is not None:
                g[f"ann_{prev}_{r}km"] = buf.difference(pt.buffer(prev * 1000, BUFFER_MAX_ERROR_M), BUFFER_MAX_ERROR_M)
            prev = r
        GEOMS[site] = g

# %% [markdown]
# ## 2 · Class areas by ring and year: pixel-area sums on the native grid
#
# For each ring and year the cell sums `ee.Image.pixelArea()` over (a) every pixel with a class, (b) grassland, (c) pasture,
# (d) mosaic of uses and (e) urban area. The reducer weights a pixel by the share of it that lies inside the ring, so the total
# equals the area of the ring. `Phase1_environmental_context` obtained the same areas as pixel counts times the mean pixel area
# of the ring, at a nominal scale of 30 m. The two methods are compared at the end of the cell.

# %%
if EE_OK:
    PA = ee.Image.pixelArea().divide(1e4)   # ha
    def area_bands(years):
        bands = []
        for y in years:
            lc = mb_year(y)
            bands.append(PA.updateMask(lc.neq(0)).rename(f"total__{y}"))
            for name, codes in GROUPS.items():
                bands.append(PA.updateMask(lc.remap(codes, [1] * len(codes), 0).eq(1)).rename(f"{name}__{y}"))
        return ee.Image.cat(bands)
    rows = []
    for site in SITES:
        for ring, geom in GEOMS[site].items():
            got = {}
            for k in range(0, len(MB_YEARS), YEAR_CHUNK):
                yrs = MB_YEARS[k:k + YEAR_CHUNK]
                got.update(getinfo(area_bands(yrs).reduceRegion(reducer=ee.Reducer.sum(), geometry=geom, crs=CRS, crsTransform=TRANSFORM, maxPixels=1e10, tileScale=4)))
            for y in MB_YEARS:
                r = {"site": site, "ring": ring, "year": y, "total_ha": got.get(f"total__{y}") or 0.0}
                for name in GROUPS: r[name + "_ha"] = got.get(f"{name}__{y}") or 0.0
                rows.append(r)
            print(site, ring, "done")
    lc = pd.DataFrame(rows)
    lc["grass_ha"] = lc.grassland_12_ha + lc.pasture_15_ha + lc.mosaic_21_ha; lc["grass_no_mosaic_ha"] = lc.grassland_12_ha + lc.pasture_15_ha
    lc["grass_share_pct"] = 100 * lc.grass_ha / lc.total_ha; lc["grass_no_mosaic_share_pct"] = 100 * lc.grass_no_mosaic_ha / lc.total_ha; lc["urban_share_pct"] = 100 * lc.urban_24_ha / lc.total_ha
    save(lc, "landcover_rings_native_grid.csv")

    # (a) against the numbers printed in the paper
    for (site, ring, col, year), printed in PAPER.items():
        v = float(lc[(lc.site == site) & (lc.ring == ring) & (lc.year == year)][col].iloc[0]); nd = 2 if printed < 1 else 1
        note(f"{SITES[site]['label']}, {ring}, {col}, {year}", round(v, nd), printed, round(v, nd) == printed, f"unrounded {v:.4f}")
    for site, (with21, without21) in PAPER_DECLINE.items():
        a = lc[(lc.site == site) & (lc.ring == "buf_10km")].set_index("year")
        d1 = 100 * (1 - a.grass_ha[MB_LAST_YEAR] / a.grass_ha[MB_FIRST_YEAR]); d2 = 100 * (1 - a.grass_no_mosaic_ha[MB_LAST_YEAR] / a.grass_no_mosaic_ha[MB_FIRST_YEAR])
        note(f"{SITES[site]['label']}, decline of the grass-dominated classes within 10 km, 1985–2024 (%)", f"{d1:.0f}; {d2:.0f} without mosaic of uses", f"{with21}; {without21}",
             round(d1) == with21 and round(d2) == without21, f"unrounded {d1:.2f}; {d2:.2f}")
    last = lc[(lc.ring == "buf_2km") & (lc.grass_ha > 0)].groupby("site").year.max()
    for site in SITES:
        note(f"{SITES[site]['label']}, last year with a grass-dominated pixel within 2 km", int(last[site]) if site in last.index else "none",
             2011 if site.startswith("CP") else "none", (int(last[site]) == 2011) if site.startswith("CP") else (site not in last.index), "paper: 2011 at the Centro Politécnico, none at the Hospital de Clínicas")
    # (b) against the tables of Phase1_environmental_context, every year and ring, when they are in Drive
    cmp_rows = []
    for site in SITES:
        for ring in GEOMS[site]:
            hits = glob.glob(os.path.join(BASE, "**", f"mapbiomas_fractions_{site}_{ring}.csv"), recursive=True)
            if not hits: continue
            old = pd.read_csv(sorted(hits)[-1]).set_index("year"); new = lc[(lc.site == site) & (lc.ring == ring)].set_index("year")
            yrs = [y for y in new.index if y in old.index]
            cmp_rows.append({"site": site, "ring": ring, "years_compared": len(yrs), "file": os.path.relpath(sorted(hits)[-1], BASE),
                             "max_abs_diff_grass_share_pct_points": float((new.grass_share_pct[yrs] - 100 * old.herbaceous_12_15_21_frac[yrs]).abs().max()),
                             "max_abs_diff_urban_share_pct_points": float((new.urban_share_pct[yrs] - 100 * old.urban_24_frac[yrs]).abs().max()),
                             "max_rel_diff_total_area_pct": float((100 * (new.total_ha[yrs] / old.total_ha[yrs] - 1)).abs().max())})
    if cmp_rows:
        cmp_df = pd.DataFrame(cmp_rows); save(cmp_df, "landcover_native_grid_vs_phase1_tables.csv"); print(cmp_df.to_string(index=False))
        worst = cmp_df[["max_abs_diff_grass_share_pct_points", "max_abs_diff_urban_share_pct_points"]].max().max()
        note("largest difference from the Phase1 tables, any ring and year (percentage points of the ring)", round(float(worst), 3), "agreement taken as 0.05 or less", bool(worst <= 0.05), f"{len(cmp_df)} ring tables compared")
    else:
        print("The mapbiomas_fractions_<site>_<ring>.csv tables were not found under", BASE, "- only the printed numbers were compared.")

# %% [markdown]
# ## 3 · Class transitions within 5 km, 1985 to 2024, on the native grid

# %%
if EE_OK:
    tr_rows = []
    for site in SITES:
        pair = mb_year(MB_FIRST_YEAR).toInt32().multiply(1000).add(mb_year(MB_LAST_YEAR).toInt32()).rename("pair")
        res = PA.addBands(pair).reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName="pair"), geometry=GEOMS[site]["buf_5km"], crs=CRS, crsTransform=TRANSFORM, maxPixels=1e10, tileScale=4)
        for g in getinfo(res.get("groups")):
            a, b = int(g["pair"]) // 1000, int(g["pair"]) % 1000
            tr_rows.append({"site": site, "from_code": a, "to_code": b, "area_ha": g["sum"]})
    tr = pd.DataFrame(tr_rows); save(tr, "transitions_5km_1985_2024_native_grid.csv")
    for site, (changed, pasture_urban) in PAPER_TRANSITIONS.items():
        t = tr[tr.site == site]; ch = float(t[(t.from_code != t.to_code) & (t.from_code != 0) & (t.to_code != 0)].area_ha.sum())
        pu = float(t[(t.from_code == 15) & (t.to_code == 24)].area_ha.sum())
        note(f"{SITES[site]['label']}, within 5 km, 1985–2024: ha that changed class; pasture to urban", f"{ch:.0f}; {pu:.0f}", f"{changed}; {pasture_urban}",
             round(ch) == changed and round(pu) == pasture_urban, f"unrounded {ch:.1f}; {pu:.1f}; total of the ring {t.area_ha.sum():.1f} ha")

# %% [markdown]
# ## 4 · Municipal areas of Table S1 inside the IBGE boundary
#
# The boundary is read from the IBGE municipal mesh in `raw/boundary/` of the Drive folder (`*.shp` with its `.shx`, `.dbf` and
# `.prj`), or from `curitiba_boundary_ibge.geojson` written by `Land_cover_rasters_and_Table_S1_colab`. No other boundary is
# accepted. The polygon area is checked against the IBGE territorial area.

# %%
if EE_OK:
    CURITIBA = None; src_b = None
    gj = sorted(glob.glob(os.path.join(BASE, "**", "curitiba_boundary_ibge.geojson"), recursive=True)); shp = sorted(glob.glob(os.path.join(BASE, "**", "boundary", "*.shp"), recursive=True))
    if gj:
        CURITIBA = ee.Geometry(json.load(open(gj[0]))); src_b = os.path.relpath(gj[0], BASE)
    elif shp:
        import geopandas as gpd
        g = gpd.read_file(shp[0]); col = next(c for c in g.columns if c.upper() in ("CD_MUN", "CD_GEOCMU", "GEOCODIGO"))
        row = g[g[col].astype(str).str[:7] == MUNIC_IBGE7]; assert len(row) == 1, f"Curitiba ({MUNIC_IBGE7}) not found in {shp[0]}"
        CURITIBA = ee.Geometry(row.to_crs(4326).geometry.iloc[0].__geo_interface__); src_b = os.path.relpath(shp[0], BASE)
    if CURITIBA is None:
        print("No IBGE boundary under", BASE, "- section 4 skipped. Put the IBGE municipal mesh in raw/boundary/ and run this cell again.")
    else:
        area_km2 = getinfo(CURITIBA.area(maxError=1)) / 1e6
        assert abs(area_km2 / IBGE_AREA_KM2 - 1) <= AREA_TOL, f"boundary area {area_km2:.1f} km² differs from IBGE {IBGE_AREA_KM2} km² by more than {AREA_TOL:.0%}"
        print(f"boundary: {src_b}; polygon area {area_km2:.1f} km² (IBGE {IBGE_AREA_KM2} km², {100 * (area_km2 / IBGE_AREA_KM2 - 1):+.2f}%)")
        s1 = []
        for y in (1985, 2006, 2024):
            res = ee.Image.pixelArea().divide(1e4).addBands(mb_year(y)).reduceRegion(reducer=ee.Reducer.sum().group(groupField=1, groupName="code"), geometry=CURITIBA, crs=CRS, crsTransform=TRANSFORM, maxPixels=1e10, tileScale=4)
            for g in getinfo(res.get("groups")):
                s1.append({"year": y, "code": int(g["code"]), "group": S1_GROUP.get(int(g["code"]), "unknown"), "area_ha": g["sum"]})
        s1 = pd.DataFrame(s1); save(s1, "table_s1_by_code_native_grid.csv")
        unknown = sorted(set(s1[s1.group == "unknown"].code)); print("codes without a group:", unknown or "none")
        t = s1[s1.code != 0].groupby(["year", "group"]).area_ha.sum().unstack("year").fillna(0.0)
        t.loc["Urban Area"] = s1[s1.code == 24].groupby("year").area_ha.sum(); t.loc["Total"] = s1[s1.code != 0].groupby("year").area_ha.sum()
        save(t.reset_index(), "table_s1_groups_native_grid.csv"); print(t.round(1).to_string())
        for grp, printed in PAPER_TABLE_S1.items():
            v = [float(t.loc[grp, y]) if grp in t.index else float("nan") for y in (1985, 2006, 2024)]
            ok = all(abs(a - b) <= max(0.5, 0.001 * b) for a, b in zip(v, printed))   # within 0.5 ha or 0.1%
            note(f"Table S1, {grp}, ha in 1985 / 2006 / 2024", " / ".join(f"{x:.1f}" for x in v), " / ".join(f"{x:.1f}" for x in printed), ok, "agreement within 0.5 ha or 0.1%")

# %% [markdown]
# ## 5 · TROPOMI NO2: valid observations per month over each sampler
#
# The offline Level-3 collection (`COPERNICUS/S5P/OFFL/L3_NO2`) holds several images a day, each masked where the retrieval
# failed its quality filter. For every month the cell counts, pixel by pixel, the images with a valid tropospheric column, then
# averages that count and the column itself over the 1 km and 5 km circles of each sampler. A month with few valid observations
# gives a weak monthly mean; the count is the support that a comparison between the two sites would need.

# %%
if EE_OK:
    S5P = ee.ImageCollection("COPERNICUS/S5P/OFFL/L3_NO2").select("tropospheric_NO2_column_number_density")
    feats = ee.FeatureCollection([ee.Feature(GEOMS[site][f"buf_{r}km"], {"site": site, "buffer_km": r}) for site in SITES for r in (1, 5)])
    months = pd.date_range(S5P_FIRST, S5P_LAST, freq="MS")[:-1]; s5 = []
    for m in months:
        d0 = ee.Date(m.strftime("%Y-%m-%d")); sub = S5P.filterDate(d0, d0.advance(1, "month"))
        n_img = sub.size()
        img = sub.count().rename("n_valid").unmask(0).addBands(sub.mean().rename("no2"))
        fc = img.reduceRegions(collection=feats, reducer=ee.Reducer.mean(), scale=1113.2, tileScale=2).map(lambda f: f.set("images_in_month", n_img))
        for f in getinfo(fc)["features"]:
            p = f["properties"]; s5.append({"month": m.strftime("%Y-%m"), "site": p["site"], "buffer_km": p["buffer_km"], "images_in_month": p.get("images_in_month"),
                                           "valid_observations_per_pixel": p.get("n_valid"), "no2_mol_m2": p.get("no2")})
    s5 = pd.DataFrame(s5); save(s5, "s5p_no2_valid_observations_by_month.csv")
    piv = s5[s5.buffer_km == 1].pivot(index="month", columns="site", values="valid_observations_per_pixel")
    print("valid observations per pixel and month, 1 km circles:"); print(piv.describe().round(1).to_string())
    both = s5[s5.buffer_km == 1].pivot(index="month", columns="site", values="no2_mol_m2").dropna()
    ratio = float(both["CP_rooftop_2018_2324"].mean() / both["HC_terrace_1981_82"].mean())
    note("TROPOMI: months of July 2018–December 2024 with fewer than 10 valid observations per pixel (Centro Politécnico; Hospital de Clínicas)",
         f"{int((piv['CP_rooftop_2018_2324'] < 10).sum())}; {int((piv['HC_terrace_1981_82'] < 10).sum())} of {len(piv)}", "not reported", True,
         f"median valid observations per month {piv['CP_rooftop_2018_2324'].median():.0f} and {piv['HC_terrace_1981_82'].median():.0f}; mean column ratio Centro Politécnico / Hospital de Clínicas {ratio:.3f}")

# %% [markdown]
# ## 6 · Identifiers of the images of Figure S1b–d
#
# Text S4 names the dates: 4 August 1981 (Landsat 2 MSS, path 237, row 78), 8 August 2018 and 17 August 2023 (Sentinel-2
# Level-1C). The cell lists the image identifiers of those dates over each sampler, with the cloud cover of the scene.

# %%
if EE_OK:
    ids = []
    pt_cp = ee.Geometry.Point([SITES["CP_rooftop_2018_2324"]["lon"], SITES["CP_rooftop_2018_2324"]["lat"]]); pt_hc = ee.Geometry.Point([SITES["HC_terrace_1981_82"]["lon"], SITES["HC_terrace_1981_82"]["lat"]])
    for day, pt, site in (("2018-08-08", pt_cp, "Centro Politécnico"), ("2023-08-17", pt_cp, "Centro Politécnico")):
        col = ee.ImageCollection("COPERNICUS/S2_HARMONIZED").filterDate(day, ee.Date(day).advance(1, "day")).filterBounds(pt)
        for f in getinfo(col.reduceColumns(ee.Reducer.toList(3), ["system:index", "PRODUCT_ID", "CLOUDY_PIXEL_PERCENTAGE"]).get("list")):
            ids.append({"figure": "S1c" if day.startswith("2018") else "S1d", "date": day, "site": site, "collection": "COPERNICUS/S2_HARMONIZED", "system_index": f[0], "product_id": f[1], "scene_cloud_pct": f[2]})
    for coll in ("LANDSAT/LM02/C02/T2", "LANDSAT/LM02/C02/T1"):
        col = ee.ImageCollection(coll).filterDate("1981-08-04", "1981-08-05").filterBounds(pt_hc)
        for f in getinfo(col.reduceColumns(ee.Reducer.toList(5), ["system:index", "LANDSAT_PRODUCT_ID", "CLOUD_COVER", "WRS_PATH", "WRS_ROW"]).get("list")):
            ids.append({"figure": "S1b", "date": "1981-08-04", "site": "Hospital de Clínicas", "collection": coll, "system_index": f[0], "product_id": f[1], "scene_cloud_pct": f[2], "path_row": f"{f[3]}/{f[4]}"})
    ids = pd.DataFrame(ids); save(ids, "figure_s1_image_identifiers.csv"); print(ids.to_string(index=False))
    note("Figure S1b–d: images found on the three dates of Text S4", len(ids), "one Landsat 2 MSS scene and the Sentinel-2 tiles of two dates", len(ids) >= 3, "identifiers in figure_s1_image_identifiers.csv")

# %% [markdown]
# ## 7 · Summary
#
# `CHECK_SUMMARY.csv` lists every comparison: the recomputed value, the value printed in the paper and whether they agree.
# A line marked DIFF does not by itself mean an error in the paper: read the unrounded value in the last column first.

# %%
summ = pd.DataFrame(SUMMARY)
if len(summ):
    summ.insert(0, "run_utc", dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")); save(summ, "CHECK_SUMMARY.csv")
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 90); print(summ.drop(columns=["run_utc"]).to_string(index=False))
    print(f"\n{int(summ.agrees.sum())} of {len(summ)} comparisons agree. Send the folder native_grid_check/ (or at least CHECK_SUMMARY.csv) with the manuscript files.")
else:
    print("No comparison was made (Earth Engine not available).")
