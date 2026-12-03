# -*- coding: utf-8 -*-
"""STEP 4 · The observed weather at the Centro Politecnico site, from the conventional INMET station 83842
====================================================================================================

What this step answers
    How warm, cold, wet or dry the 1981-1982 Durham pollen year and the 2017/18 and 2018/19 Hirst pollen years were at station 83842
    (Curitiba, 25.4486 S, 49.2306 W, 923.5 m; daily record 1 January 1980 to 24 July 2021), against the station's own 1991-2020 means:
    monthly and seasonal anomalies, thermal time from 1 July, days above 30 C from September to February, and the rainfall recorded
    in each window, ranked among the station's pollen years. It also compares the ERA5-Land cell of the Hospital de Clinicas with the station in 1981/82.

Inputs
    data/stations/dados_83842_D_1980-01-01_2021-07-24.csv   daily BDMEP export of INMET station 83842 (INMET, n.d.-a)
    data/figures/figure_data.json                          ERA5-Land monthly values of 1981/82 (written by the Earth Engine notebook)

Outputs (in results/step4/)
    inmet_83842_monthly_1980_2021.csv, inmet_83842_seasonal_campaign_years.csv, inmet_83842_thermal_time_by_pollen_year.csv,
    inmet_83842_hot_days_sep_feb.csv, inmet_83842_rain_windows_by_pollen_year.csv, era5land_HC_vs_station_83842_1981_82.csv,
    station_83842_summary.json

Rules (manuscript Methods; Supplementary Text S2)
    Daily values as given. A month enters a mean only with at least 25 valid days of that variable.
    A seasonal value needs its three months valid. When a month is missing the seasonal value is left empty and the mean of the
    months available is written apart, with the months it used (an observed-window statistic, labelled as such in the paper).
    June-August is the early-season window of the pollen year: June precedes the pollen year and July and August open it.
    Thermal time (growing degree-days; McMaster and Wilhelm, 1997): the sum of max(daily mean - 5 C, 0) from 1 July up to the day before
    the stated date; gaps of up to 3 days are filled by linear interpolation. Hot day: maximum above 30 C. A September-February count
    with fewer than 170 of its 181 or 182 days reported is a lower bound and enters no reference statistic.
    A rainfall total is the sum over the days reported. It enters a ranking only when 90% of the days of its window are reported,
    and the days reported are written beside it, because rain on a missing day would raise the total and could change the rank.
    Each ranking uses the pollen years that pass these rules.

How to run
    python steps/step4_station_83842.py
    (or: python steps/step4_station_83842.py <bdmep_csv> <figure_data.json> <out_dir>)
"""
import sys, io, json, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
if len(sys.argv) > 3:
    csv_path, fig_json, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
else:   # default locations inside the repository
    csv_path = ROOT / 'data' / 'stations' / 'dados_83842_D_1980-01-01_2021-07-24.csv'
    fig_json = ROOT / 'data' / 'figures' / 'figure_data.json'
    out = ROOT / 'results' / 'step4'
out.mkdir(parents=True, exist_ok=True)
lines = csv_path.read_text(encoding="latin-1").splitlines()
meta = dict(l.split(":", 1) for l in lines[:12] if ":" in l and not l.startswith("Data Medicao"))
hdr = next(i for i, l in enumerate(lines) if l.startswith("Data Medicao"))
df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";", na_values=["null"]); df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
df.columns = ["date", "evap_mm", "insol_h", "prec_mm", "tmax", "tmean", "tmin", "rh", "rh_min", "wind_ms"]
df["date"] = pd.to_datetime(df.date)
if df.date.duplicated().any():
    raise RuntimeError("station 83842: duplicated dates in the daily file")
for _c in ("tmean", "tmax", "tmin", "prec_mm"):
    _v = pd.to_numeric(df[_c], errors="coerce")
    if not np.isfinite(_v.dropna()).all() or (_c == "prec_mm" and (_v.dropna() < 0).any()):
        raise RuntimeError(f"station 83842: non-finite or negative values in {_c}")
df = df.set_index("date").asfreq("D").reset_index()
df["year"] = df.date.dt.year; df["month"] = df.date.dt.month
df["py"] = np.where(df.month >= 7, df.year, df.year - 1); df["pollen_year"] = df.py.astype(str) + "/" + (df.py + 1).astype(str).str[-2:]
df["pyd"] = (df.date - pd.to_datetime(df.py.astype(str) + "-07-01")).dt.days
MIN_DAYS = 25; REF = (1991, 2020)

# ---- monthly series with validity counts
g = df.groupby(["year", "month"])
mon = pd.DataFrame({"n_t": g.tmean.count(), "n_tmax": g.tmax.count(), "n_tmin": g.tmin.count(), "tmean": g.tmean.mean(), "tmax": g.tmax.mean(), "tmin": g.tmin.mean(),
                    "days_gt_30C": g.tmax.apply(lambda s: int((s > 30).sum())),
                    "n_p": g.prec_mm.count(), "prec_mm": g.prec_mm.sum(min_count=1), "rh": g.rh.mean(), "n_rh": g.rh.count()}).reset_index()
# each variable is kept only when that variable has MIN_DAYS valid days in the month
mon.loc[mon.n_t < MIN_DAYS, "tmean"] = np.nan
mon.loc[mon.n_tmax < MIN_DAYS, ["tmax", "days_gt_30C"]] = np.nan; mon.loc[mon.n_tmin < MIN_DAYS, "tmin"] = np.nan
mon.loc[mon.n_p < MIN_DAYS, "prec_mm"] = np.nan; mon.loc[mon.n_rh < MIN_DAYS, "rh"] = np.nan
mon["date"] = pd.to_datetime(mon.year.astype(str) + "-" + mon.month.astype(str).str.zfill(2) + "-01")
clim = mon[mon.year.between(*REF)].groupby("month")[["tmean", "tmax", "tmin", "prec_mm", "rh"]].mean().add_suffix("_clim")
mon = mon.merge(clim, left_on="month", right_index=True, how="left")
for v in ("tmean", "tmax", "tmin", "prec_mm", "rh"): mon[v + "_anom"] = mon[v] - mon[v + "_clim"]
_py = pd.Series(np.where(mon.month >= 7, mon.year, mon.year - 1), index=mon.index); mon["pollen_year"] = _py.astype(str) + "/" + (_py + 1).astype(str).str[-2:]
mon.to_csv(out / "inmet_83842_monthly_1980_2021.csv", index=False)

# ---- annual means of the reference period as a check on the published normals
ann = mon[mon.year.between(*REF)].groupby("year").agg(tmean=("tmean", "mean"), rh=("rh", "mean"), prec=("prec_mm", "sum"), n_months_t=("tmean", "count"), n_months_p=("prec_mm", "count"))
complete = ann[(ann.n_months_t == 12) & (ann.n_months_p == 12)]
normals_check = {"years_complete_1991_2020": int(len(complete)), "tmean_mean": round(complete.tmean.mean(), 2), "rh_mean": round(complete.rh.mean(), 1), "prec_mean": round(complete.prec.mean(), 1),
                 "published_normals_1991_2020": {"tmean": 17.8, "rh": 80.5, "prec": 1630.7, "tmax": 23.8, "tmin": 13.8}}

# ---- seasonal anomalies of the campaign pollen years
# A seasonal value needs its three months valid for that variable. With a month missing, the seasonal column stays empty and the mean of
# the available months goes to the "_available_months" column with the months it used (observed-window statistic).
SEAS = {"JJA": [6, 7, 8], "SON": [9, 10, 11], "DJF": [12, 1, 2], "MAM": [3, 4, 5]}
MONTH_ABBR = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"}
def season_rows(py_label):
    y0 = int(py_label[:4]); rows = []
    for s_, months in SEAS.items():
        sel = mon[((mon.year == y0) & mon.month.isin([m for m in months if m >= 6])) | ((mon.year == y0 + 1) & mon.month.isin([m for m in months if m < 6]))]
        row = {"pollen_year": py_label, "season": s_}
        for v in ("tmean", "tmax", "tmin"):
            ok = sel[sel[v].notna()]; n = int(len(ok)); row[f"n_months_{v}"] = n
            row[f"{v}_anom"] = ok[v + "_anom"].mean() if n == 3 else np.nan
            row[f"{v}_anom_available_months"] = ok[v + "_anom"].mean() if n else np.nan
            row[f"months_used_{v}"] = "-".join(MONTH_ABBR[m] for m in ok.month)
        row["tmean"] = sel.tmean.mean() if row["n_months_tmean"] == 3 else np.nan
        row["n_months"] = row["n_months_tmean"]
        rows.append(row)
    return rows
seas = pd.DataFrame(sum((season_rows(p) for p in ("1981/82", "2017/18", "2018/19")), [])); seas.to_csv(out / "inmet_83842_seasonal_campaign_years.csv", index=False)

# ---- thermal time from 1 July (Tmean - 5 °C)+; only whole internal gaps of at most 3 days are interpolated; percentiles among the station years
def fill_short_gaps(x, max_gap=3):
    """linear interpolation of internal runs of missing days no longer than max_gap; longer runs stay missing"""
    miss = x.isna(); run_id = (miss != miss.shift()).cumsum(); run_len = miss.groupby(run_id).transform("sum")
    filled = x.interpolate(limit_area="inside")
    return x.where(~miss | (run_len > max_gap), filled)
d = df.copy(); d["tmean_f"] = fill_short_gaps(d.tmean)
d["gdd"] = (d.tmean_f - 5).clip(lower=0)
tt = []
for py, grp in d.groupby("py"):
    if py < 1980 or py > 2019: continue
    grp = grp.sort_values("date"); c = grp.gdd.cumsum(); missing = int(grp.tmean_f.isna().sum())
    def at(md):
        # the sum runs from 1 July up to the day BEFORE md (end-exclusive), as ERA5-Land filterDate(start, end) does in Phase1_environmental_context
        m, dd = md; row = grp[(grp.date.dt.month == m) & (grp.date.dt.day == dd)]
        if not len(row): return np.nan
        i = row.index[0]; prev = grp.loc[:i].iloc[:-1]
        return float(prev.gdd.sum()) if len(prev) and not prev.tmean_f.isna().any() else np.nan
    tt.append({"pollen_year": f"{py}/{str(py + 1)[-2:]}", "year": py, "gdd_to_09-01": at((9, 1)), "gdd_to_10-01": at((10, 1)), "gdd_to_11-01": at((11, 1)), "missing_days_jul_jun": missing})
tt = pd.DataFrame(tt)
for col in ("gdd_to_09-01", "gdd_to_10-01", "gdd_to_11-01"):
    ref = tt[tt.year.between(1991, 2019)][col].dropna()
    tt[col + "_pct_1991_2019"] = tt[col].apply(lambda v: np.nan if np.isnan(v) else round(100 * (ref <= v).mean()))
    ref80 = tt[tt.year.between(1980, 2019)][col].dropna()
    tt[col + "_pct_1980_2019"] = tt[col].apply(lambda v: np.nan if np.isnan(v) else round(100 * (ref80 <= v).mean()))
tt.to_csv(out / "inmet_83842_thermal_time_by_pollen_year.csv", index=False)

# ---- hot days September–February per pollen year
hot = df[df.month.isin([9, 10, 11, 12, 1, 2])].groupby("py").agg(days_gt_30C=("tmax", lambda s: int((s > 30).sum())), n_valid=("tmax", "count")).reset_index()
hot = hot[hot.py.between(1980, 2019)]; hot["pollen_year"] = hot.py.astype(str) + "/" + (hot.py + 1).astype(str).str[-2:]; hot["complete"] = hot.n_valid >= 170
hot["n_days_window"] = [int((pd.Timestamp(py + 1, 3, 1) - pd.Timestamp(py, 9, 1)).days) for py in hot.py]
hot["status"] = np.where(hot.complete, "count", "lower bound (fewer than 170 days reported)")
hot.to_csv(out / "inmet_83842_hot_days_sep_feb.csv", index=False)

# ---- rainfall per window with ranks among station pollen years
WINDOWS = {"JJA_early_season": ((6, 1), (9, 1), 0), "SON_spring": ((9, 1), (12, 1), 0), "DJF_summer": ((12, 1), (3, 1), 1), "MAM_autumn": ((3, 1), (6, 1), 1),
           "annual": ((7, 1), (7, 1), 1)}   # (first day, day after the last, years added to the end); the annual window is the pollen year, 1 July to 30 June
def window_sum(py, lab):
    (m0, d0), (m1, d1), dy = WINDOWS[lab]
    y_start = py + (1 if lab == "MAM_autumn" else 0)
    t0 = pd.Timestamp(y_start, m0, d0); t1 = pd.Timestamp(py + dy, m1, d1) if lab != "MAM_autumn" else pd.Timestamp(py + 1, m1, d1)
    sel = df[(df.date >= t0) & (df.date < t1)]
    return sel.prec_mm.sum(min_count=1), int(sel.prec_mm.count()), int((t1 - t0).days)
rain = []
for py in range(1980, 2020):
    row = {"pollen_year": f"{py}/{str(py + 1)[-2:]}"}
    for lab in WINDOWS:
        s, n, N = window_sum(py, lab); row[lab] = s if n >= 0.9 * N else np.nan; row[lab + "_n"] = n; row[lab + "_days"] = N
    rain.append(row)
rain = pd.DataFrame(rain)
for lab in ("JJA_early_season", "SON_spring", "DJF_summer", "MAM_autumn", "annual"):
    rain[lab + "_rank_pct"] = rain[lab].rank(pct=True).round(2); rain[lab + "_rank"] = rain[lab].rank(ascending=False)
# how far the driest June-August windows stand apart: the gap that rain on the missing days would have to close to change the rank
_j = rain[["pollen_year", "JJA_early_season", "JJA_early_season_n", "JJA_early_season_days"]].dropna().sort_values("JJA_early_season")
rain.to_csv(out / "inmet_83842_rain_windows_by_pollen_year.csv", index=False)
_j.head(5).to_csv(out / "inmet_83842_driest_june_august_windows.csv", index=False)

# ---- ERA5-Land (Hospital de Clínicas cell) against the station, 1981/82 monthly means
F = json.load(open(fig_json, encoding="utf-8"))
era = pd.DataFrame([r for r in F["era5_campaign_months"] if r.get("pollen_year") == "1981/82" and r.get("site") == "HC"])
cmp_rows = []
if len(era):
    era["date"] = pd.to_datetime(era.date)
    m81 = mon[mon.pollen_year == "1981/82"].set_index("date")
    for _, r in era.iterrows():
        st = m81.loc[r.date] if r.date in m81.index else None
        cmp_rows.append({"month": r.date.strftime("%Y-%m"), "era5_t2m": r.get("temperature_2m"), "station_tmean": None if st is None else st.tmean, "era5_tmax": r.get("temperature_2m_max"), "station_tmax": None if st is None else st.tmax,
                         "era5_precip": r.get("precip_mm"), "station_prec": None if st is None else st.prec_mm, "era5_days_gt_30C": r.get("days_gt_30C"), "station_days_gt_30C": None if st is None else st.days_gt_30C})
cmp = pd.DataFrame(cmp_rows); cmp.to_csv(out / "era5land_HC_vs_station_83842_1981_82.csv", index=False)

# ---- summary
camp = {}
for py in ("1981/82", "2017/18", "2018/19"):
    s = seas[seas.pollen_year == py].set_index("season"); t = tt[tt.pollen_year == py]; h = hot[hot.pollen_year == py]; rr = rain[rain.pollen_year == py]
    _r = lambda ser: {k: (None if pd.isna(v) else round(float(v), 2)) for k, v in ser.items()}
    camp[py] = {"tmean_anom_vs_1991_2020": _r(s.tmean_anom), "tmax_anom": _r(s.tmax_anom), "tmin_anom": _r(s.tmin_anom),
                "tmean_anom_available_months": {k: [None if pd.isna(v) else round(float(v), 2), s.months_used_tmean[k]] for k, v in s.tmean_anom_available_months.items()},
                "n_months_per_season": s.n_months.to_dict(),
                "thermal_time_to_1Sep": None if t.empty else t["gdd_to_09-01"].iloc[0], "thermal_time_to_1Oct": None if t.empty else t["gdd_to_10-01"].iloc[0], "thermal_time_to_1Nov": None if t.empty else t["gdd_to_11-01"].iloc[0],
                "pct_1Oct_among_1991_2019": None if t.empty else t["gdd_to_10-01_pct_1991_2019"].iloc[0], "pct_1Oct_among_1980_2019": None if t.empty else t["gdd_to_10-01_pct_1980_2019"].iloc[0],
                "missing_days": None if t.empty else int(t.missing_days_jul_jun.iloc[0]),
                "hot_days_sep_feb": None if h.empty else int(h.days_gt_30C.iloc[0]), "hot_days_valid": None if h.empty else int(h.n_valid.iloc[0]),
                "hot_days_window_days": None if h.empty else int(h.n_days_window.iloc[0]), "hot_days_status": None if h.empty else str(h.status.iloc[0]),
                "rain_days_reported": {} if rr.empty else {k: [int(rr[k + "_n"].iloc[0]), int(rr[k + "_days"].iloc[0])] for k in ("JJA_early_season", "SON_spring", "DJF_summer", "MAM_autumn", "annual")},
                "rain": {} if rr.empty else {k: (None if pd.isna(rr[k].iloc[0]) else round(float(rr[k].iloc[0]), 1)) for k in ("JJA_early_season", "SON_spring", "DJF_summer", "MAM_autumn", "annual")},
                "rain_rank_wettest_first": {} if rr.empty else {k: (None if pd.isna(rr[k + "_rank"].iloc[0]) else int(rr[k + "_rank"].iloc[0])) for k in ("JJA_early_season", "SON_spring", "DJF_summer", "MAM_autumn", "annual")}}
summary = {"station": {k.strip(): v.strip() for k, v in meta.items()}, "rows": int(len(df)), "first": str(df.date.min().date()), "last": str(df.date.max().date()), "missing_share": {c: round(float(df[c].isna().mean()), 3) for c in ("tmean", "tmax", "tmin", "prec_mm", "rh")},
           "years_with_lt_330_valid_tmean": {int(k): int(v) for k, v in df.groupby("year").tmean.count().items() if v < 330}, "normals_check": normals_check, "campaign_years": camp,
           "thermal_time_1991_2019_reference_n": int(tt[tt.year.between(1991, 2019)]["gdd_to_10-01"].notna().sum()), "hot_days_range_complete_years": [int(hot[hot.complete].days_gt_30C.min()), int(hot[hot.complete].days_gt_30C.max())]}
json.dump(summary, open(out / "station_83842_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
print(json.dumps(summary, indent=1, ensure_ascii=False, default=str))
