# -*- coding: utf-8 -*-
"""
STEP 9 · Land cover recomputed on the native grid, the support of the TROPOMI monthly means, and the images of Figure S1b-d
===========================================================================================================================

What this step answers
    1. Do the ring tables of the paper (pixel counts times the mean pixel area of each ring) agree with a second computation that
       sums the area of each pixel on the native grid of the collection?
    2. How many valid TROPOMI Level-3 images does each grid cell hold per month over the samplers? (A count of gridded orbit images,
       averaged over each buffer. It is not a count of independent retrievals: a ground pixel is several kilometres wide and fills
       several grid cells.)
    3. Which image products cover the samplers on the dates of Figure S1b-d?

Inputs
    data/earth_engine_outputs/native_grid_check/     tables written by notebooks/Land_cover_native_grid_check_colab.ipynb (run of 2 December 2026):
        grid_and_collection.csv                        asset, collection identifier, projection and transform of the images
        landcover_rings_native_grid.csv                class areas of every ring and year, pixel areas summed on the native grid
        transitions_5km_1985_2024_native_grid.csv      class transitions 1985-2024 within 5 km of each sampler
        s5p_no2_valid_observations_by_month.csv        valid Level-3 images per grid cell and month and the mean column, 1 km and 5 km buffers
        figure_s1_image_identifiers.csv                products that cover each sampler on the dates of Figure S1b-d
        CHECK_SUMMARY.csv                              the comparison printed by the notebook itself
    data/earth_engine_outputs/environmental_context/ ring tables and transitions used in the paper (mapbiomas_fractions_*, mapbiomas_transitions_*)
    data/figures/figure_data.json                    the TROPOMI monthly means drawn in Supplementary Figure S9, with their support counts

Outputs (in results/step9/)
    native_grid_vs_ring_tables.csv           one line per ring: ring area both ways and the largest difference of the two shares over the years
    transitions_5km_native_grid_vs_tables.csv  one line per site: largest difference of a transition and the area that changed class
    tropomi_valid_retrievals_summary.csv     one line per buffer: median and range of the valid images per grid cell and month, months below 10 and 5
    tropomi_calendar_month_medians.csv       median valid images per grid cell of each calendar month, by buffer
    tropomi_yearly_maxima.csv                month of the highest column in each full year and the valid images behind it
    tropomi_figure_data_check.csv            the series drawn in Figure S9 against the support table: months, mean column, support counts, months marked
    figure_s1_image_identifiers.csv          copy of the identifiers, after the checks below
    summary.json                             the numbers quoted in Supplementary Text S4

The step stops with an error when the collection identifier is not 11.0, when the 40 annual images or a ring table are missing, when
the notebook comparison holds a line that disagrees, or when the three images of Figure S1b-d are not all listed.

How to run
    python steps/step9_native_grid_and_tropomi_support.py
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NG = ROOT / "data" / "earth_engine_outputs" / "native_grid_check"
EE = ROOT / "data" / "earth_engine_outputs" / "environmental_context"
OUT = ROOT / "results" / "step9"
OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 220)
Q = {}

# ---------------------------------------------------------------- 1. the collection and its grid
g = pd.read_csv(NG / "grid_and_collection.csv").iloc[0]
if float(g.collection_id) != 11.0 or int(g.n_images) != 40 or g.crs != "EPSG:4326":
    raise RuntimeError(f"native-grid check: unexpected collection or grid ({g.collection_id}, {g.n_images} images, {g.crs})")
pixel_deg = float(json.loads(g.crsTransform)[0])
Q["collection"] = {"asset": g.asset, "collection_id": float(g.collection_id), "years": g.years, "images": int(g.n_images), "crs": g.crs,
                   "pixel_size_degrees": round(pixel_deg, 6)}
print(f"Collection identifier {g.collection_id}, {g.n_images} annual images ({g.years}), {g.crs}, pixel of {pixel_deg:.6f} degrees")

# ---------------------------------------------------------------- 2. ring shares both ways
lc = pd.read_csv(NG / "landcover_rings_native_grid.csv")
if lc.duplicated(["site", "ring", "year"]).any():
    raise RuntimeError("native-grid check: duplicated (site, ring, year)")
# a class area of zero is a valid result only where the ring itself was mapped: every ring-year must hold a positive, finite mapped area,
# no missing class area, and no class larger than its ring
area_cols = [c for c in lc.columns if c.endswith("_ha")]
if lc[area_cols].isna().any().any() or not (lc.total_ha > 0).all() or (lc[[c for c in area_cols if c != "total_ha"]].max(axis=1) > lc.total_ha + 1e-6).any():
    raise RuntimeError("native-grid check: a ring-year has a missing area, no mapped area, or a class larger than its ring")
rows = []
for (site, ring), n in lc.groupby(["site", "ring"]):
    f = EE / f"mapbiomas_fractions_{site}_{ring}.csv"
    if not f.exists():
        raise RuntimeError(f"ring table of the paper not found: {f.name}")
    p = pd.read_csv(f).set_index("year"); n = n.set_index("year")
    if list(n.index) != list(p.index):
        raise RuntimeError(f"{site} {ring}: the two tables do not hold the same years")
    d_grass = (100 * n.grass_ha / n.total_ha - 100 * p.herbaceous_12_15_21 / p.total_ha).abs()
    d_urban = (100 * n.urban_24_ha / n.total_ha - 100 * p.urban_24 / p.total_ha).abs()
    rows.append({"site": site, "ring": ring, "years": len(n), "ring_ha_native_grid": round(float(n.total_ha.iloc[0]), 2), "ring_ha_ring_table": round(float(p.total_ha.iloc[0]), 2),
                 "largest_ring_area_difference_ha": round(float((n.total_ha - p.total_ha).abs().max()), 3),
                 "largest_difference_grass_share_pp": round(float(d_grass.max()), 4), "largest_difference_urban_share_pp": round(float(d_urban.max()), 4)})
rings = pd.DataFrame(rows); rings.to_csv(OUT / "native_grid_vs_ring_tables.csv", index=False)
print("\nRing tables of the paper against the pixel-area sums on the native grid:"); print(rings.to_string(index=False))
Q["rings"] = {"rings": int(len(rings)), "years": int(rings.years.min()), "ring_years": int(rings.years.sum()),
              "largest_ring_area_difference_ha": float(rings.largest_ring_area_difference_ha.max()),
              "largest_difference_grass_share_pp": float(rings.largest_difference_grass_share_pp.max()),
              "largest_difference_urban_share_pp": float(rings.largest_difference_urban_share_pp.max())}

# ---------------------------------------------------------------- 3. transitions within 5 km
tr = pd.read_csv(NG / "transitions_5km_1985_2024_native_grid.csv"); rows = []
for site, a in tr.groupby("site"):
    p = pd.read_csv(EE / f"mapbiomas_transitions_{site}_5km_1985_2024.csv")
    m = a.merge(p, on=["from_code", "to_code"], how="outer", suffixes=("", "_table"))
    rows.append({"site": site, "transitions": len(m), "largest_difference_ha": round(float((m.area_ha.fillna(0) - m.area_ha_table.fillna(0)).abs().max()), 3),
                 "changed_class_ha_native_grid": round(float(a[a.from_code != a.to_code].area_ha.sum()), 1),
                 "changed_class_ha_ring_table": round(float(p[p.from_code != p.to_code].area_ha.sum()), 1)})
trs = pd.DataFrame(rows); trs.to_csv(OUT / "transitions_5km_native_grid_vs_tables.csv", index=False)
print("\nClass transitions 1985-2024 within 5 km:"); print(trs.to_string(index=False))
Q["transitions_largest_difference_ha"] = float(trs.largest_difference_ha.max())

# ---------------------------------------------------------------- 4. the comparison printed by the notebook
chk = pd.read_csv(NG / "CHECK_SUMMARY.csv")
if not chk.agrees.all():
    raise RuntimeError("native-grid check: the notebook comparison holds a line that disagrees:\n" + chk[~chk.agrees].to_string())
# the notebook table holds the land-cover lines, which compare a recomputed number with a printed one, and two lines of another kind:
# the TROPOMI support (nothing was printed to compare) and the count of the images found for Figure S1b-d
land = chk[~chk.check.str.startswith(("TROPOMI", "Figure S1"))]
Q["notebook_comparison"] = {"lines": int(len(chk)), "land_cover_lines": int(len(land)), "land_cover_lines_that_agree": int(land.agrees.sum()),
                            "run_utc": str(chk.run_utc.iloc[0])}
print(f"\nComparison printed by the notebook: {int(land.agrees.sum())} of {len(land)} land-cover lines agree with the printed numbers "
      f"(run {chk.run_utc.iloc[0]}); the other {len(chk) - len(land)} lines record the TROPOMI support and the images found")

# ---------------------------------------------------------------- 5. TROPOMI: valid retrievals per pixel and month
s = pd.read_csv(NG / "s5p_no2_valid_observations_by_month.csv")
if s.duplicated(["month", "site", "buffer_km"]).any():
    raise RuntimeError("TROPOMI table: duplicated (month, site, buffer)")
s["date"] = pd.to_datetime(s.month + "-01"); s["calendar_month"] = s.date.dt.month; s["year"] = s.date.dt.year
months = sorted(s.month.unique()); expected = [m.strftime("%Y-%m") for m in pd.date_range(months[0] + "-01", months[-1] + "-01", freq="MS")]
if months != expected or s.groupby(["site", "buffer_km"]).size().nunique() != 1:
    raise RuntimeError("TROPOMI table: a month or a buffer is missing")
v = "valid_observations_per_pixel"
summ = s.groupby(["site", "buffer_km"])[v].agg(months="count", median="median", lowest="min", highest="max",
                                               months_below_10=lambda x: int((x < 10).sum()), months_below_5=lambda x: int((x < 5).sum())).round(2).reset_index()
summ.to_csv(OUT / "tropomi_valid_retrievals_summary.csv", index=False)
cal = s.groupby(["site", "buffer_km", "calendar_month"])[v].median().unstack("calendar_month").round(1)
cal.to_csv(OUT / "tropomi_calendar_month_medians.csv")
pk = []
for (site, b, y), grp in s[s.year.between(2019, 2024)].groupby(["site", "buffer_km", "year"]):
    grp = grp.dropna(subset=["no2_mol_m2"])
    if len(grp) != 12:
        raise RuntimeError(f"TROPOMI table: {site} {b} km {y} does not hold 12 monthly means")
    i = grp.no2_mol_m2.idxmax()
    pk.append({"site": site, "buffer_km": int(b), "year": int(y), "month_of_the_highest_column": int(grp.loc[i, "calendar_month"]),
               "valid_retrievals_per_pixel_in_that_month": round(float(grp.loc[i, v]), 1)})
pk = pd.DataFrame(pk); pk.to_csv(OUT / "tropomi_yearly_maxima.csv", index=False)
print("\nTROPOMI, valid Level-3 images per grid cell and month, buffer means (July 2018 to December 2024):"); print(summ.to_string(index=False))
print("\nMedian of each calendar month:"); print(cal.to_string())
print("\nMonth of the highest column in each full year, with its valid images per grid cell:"); print(pk.to_string(index=False))
cp = pk[pk.site.str.startswith("CP")]; hc1 = pk[pk.site.str.startswith("HC") & (pk.buffer_km == 1)]
out_of_season = hc1[~hc1.month_of_the_highest_column.between(5, 8)]
Q["tropomi"] = {"months": int(len(months)), "first_month": months[0], "last_month": months[-1],
                "median_lowest_buffer": float(summ["median"].min()), "median_highest_buffer": float(summ["median"].max()),
                "lowest_month": float(summ.lowest.min()), "highest_month": float(summ.highest.max()),
                "months_below_10_fewest": int(summ.months_below_10.min()), "months_below_10_most": int(summ.months_below_10.max()),
                "may_august_median_lowest": float(cal[[5, 6, 7, 8]].min().min()), "may_august_median_highest": float(cal[[5, 6, 7, 8]].max().max()),
                "october_april_median_lowest": float(cal[[10, 11, 12, 1, 2, 3, 4]].min().min()), "october_april_median_highest": float(cal[[10, 11, 12, 1, 2, 3, 4]].max().max()),
                "centro_politecnico_maxima_in_may_august": f"{int(cp.month_of_the_highest_column.between(5, 8).sum())} of {len(cp)}",
                "centro_politecnico_maxima_support_lowest": float(cp.valid_retrievals_per_pixel_in_that_month.min()),
                "centro_politecnico_maxima_support_highest": float(cp.valid_retrievals_per_pixel_in_that_month.max()),
                "hospital_1km_out_of_season_maxima": [{"year": int(r.year), "month": int(r.month_of_the_highest_column), "valid_retrievals": float(r.valid_retrievals_per_pixel_in_that_month)}
                                                      for r in out_of_season.itertuples()]}

# ---------------------------------------------------------------- 5b. the series drawn in Figure S9 are those of the support table
fd = json.load(open(ROOT / "data" / "figures" / "figure_data.json", encoding="utf-8"))["s5p"]
FIG_SITE = {"UFPR": "CP_rooftop_2018_2324", "HC": "HC_terrace_1981_82"}; fchk = []
for key, rows_ in fd.items():
    site_, ring_ = key.split("|"); b_ = int(ring_.replace("buf_", "").replace("km", ""))
    f = pd.DataFrame(rows_); f["month"] = f.date.str[:7]
    m = f.merge(s[(s.site == FIG_SITE[site_]) & (s.buffer_km == b_)], on="month", how="outer", indicator=True)
    if not (m._merge == "both").all() or "valid_images_per_cell" not in m:
        raise RuntimeError(f"Figure S9 data, {key}: months or support counts missing")
    rel = float(((m.no2 - m.no2_mol_m2).abs() / m.no2_mol_m2).max()); dif = float((m.valid_images_per_cell - m[v]).abs().max())
    if rel > 0.01 or dif > 0.006:
        raise RuntimeError(f"Figure S9 data, {key}: mean column or support count differs from the support table ({rel:.4f}, {dif:.3f})")
    fchk.append({"series": key, "months": len(m), "largest_relative_difference_of_the_mean_column": round(rel, 4),
                 "largest_difference_of_the_support_count": round(dif, 3), "months_marked_below_10": int((m.valid_images_per_cell < 10).sum())})
fchk = pd.DataFrame(fchk); fchk.to_csv(OUT / "tropomi_figure_data_check.csv", index=False)
print("\nSeries drawn in Figure S9 against the support table:"); print(fchk.to_string(index=False))
Q["figure_s9"] = {"months_marked_1km": {r.series: int(r.months_marked_below_10) for r in fchk.itertuples() if r.series.endswith("buf_1km")},
                  "largest_relative_difference_of_the_mean_column": float(fchk.largest_relative_difference_of_the_mean_column.max())}

# ---------------------------------------------------------------- 6. images of Figure S1b-d
ids = pd.read_csv(NG / "figure_s1_image_identifiers.csv")
if sorted(ids.figure) != ["S1b", "S1c", "S1d"]:
    raise RuntimeError("Figure S1: expected one image for each of S1b, S1c and S1d, found " + ", ".join(ids.figure))
ids.to_csv(OUT / "figure_s1_image_identifiers.csv", index=False)
print("\nImages that cover the samplers on the dates of Figure S1b-d:"); print(ids[["figure", "date", "site", "collection", "product_id", "scene_cloud_pct"]].to_string(index=False))
Q["figure_s1"] = ids.fillna("")[["figure", "date", "collection", "product_id", "scene_cloud_pct"]].to_dict("records")

json.dump(Q, open(OUT / "summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
