# -*- coding: utf-8 -*-
"""
STEP 8 · Air-quality calendar of the SISAM reanalysis, and a check that the figure data agree with the other steps
==================================================================================================================

What this step answers
    1. For each pollutant of the SISAM municipal export (2010-2025): does every month hold one value on every calendar day?
       In which month did each year peak? What were the mean concentrations in August-September and February-April?
    2. Do the series stored for the figures (data/figures/figure_data.json) agree with the tables of steps 2, 3 and 5 and with
       the pollen file? The figures are drawn from that file, so a stale copy would show here.

Inputs
    data/figures/figure_data.json   written with the Earth Engine notebook outputs; holds the SISAM monthly table
                                    (mean and number of daily values of each month, dates de-duplicated before counting)
    data/pollen/poaceae_hirst_2023_2024_monthly_means.csv, data/health/asthma_admissions_curitiba_monthly_2023_2024.csv
    results/step2/medians_and_campaign_years.csv, results/step3/grass_and_urban_shares.csv   (steps 2 and 3 must run first)

Outputs (in results/step8/)
    sisam_month_coverage.csv        months with a value on every calendar day, for each pollutant
    sisam_peak_months.csv           month of the highest monthly mean of each year, for each pollutant
    sisam_summary.csv               the counts and means printed in the paper
    figure_data_consistency.csv     each comparison between the figure data and the other steps

How to run
    python steps/step8_air_quality_and_figure_data.py      (after steps 2 and 3)

Notes (manuscript Methods and Limitations; Supplementary Text S4)
    SISAM distributes fields of the CAMS reanalysis for each municipality (Palmeira et al., 2019; Inness et al., 2019).
    They describe a regional background, not the air at the samplers, and enter no model.
"""
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "step8"
OUT.mkdir(parents=True, exist_ok=True)
F = json.load(open(ROOT / "data" / "figures" / "figure_data.json", encoding="utf-8"))

# ---------------------------------------------------------------------------------------------- 1. SISAM municipal export
VARS = {"pm2_5_reanalise": "PM2.5", "o3_reanalise": "O3", "no2_reanalise": "NO2", "pm10_reanalise": "PM10"}
m = pd.DataFrame(F["sisam_monthly"])
r = m[m["product"] == "reanalise_daily"].copy()
r["date"] = pd.to_datetime(r["date"]); r["year"] = r.date.dt.year; r["month"] = r.date.dt.month
r["calendar_days"] = r.date.dt.days_in_month
if r.duplicated(["variable", "date"]).any():
    raise RuntimeError("SISAM monthly table: duplicated (variable, month) rows")

cov, peaks, summ = [], [], []
for v, name in VARS.items():
    g = r[r.variable == v].sort_values("date")
    expected = pd.date_range("2010-01-01", "2025-12-01", freq="MS")
    if list(g.date) != list(expected):
        raise RuntimeError(f"SISAM {name}: the table does not hold the 192 months of 2010-2025 once each")
    cov.append({"pollutant": name, "months": len(g), "months_with_a_value_on_every_calendar_day": int((g.n_days == g.calendar_days).sum()),
                "months_with_fewer_values": int((g.n_days < g.calendar_days).sum()), "months_with_more_values": int((g.n_days > g.calendar_days).sum()),
                "fewest_values_in_a_month": int(g.n_days.min())})
    pk = g.loc[g.groupby("year")["mean"].idxmax()].set_index("year").month
    for y, mo in pk.items():
        peaks.append({"pollutant": name, "year": y, "month_of_highest_monthly_mean": int(mo)})
    summ.append({"pollutant": name, "years": int(pk.size), "years_peak_in_September": int((pk == 9).sum()),
                 "years_peak_in_August_or_September": int(pk.isin([8, 9]).sum()), "years_peak_in_May_to_August": int(pk.isin([5, 6, 7, 8]).sum()),
                 "mean_August_September": round(g[g.month.isin([8, 9])]["mean"].mean(), 1),
                 "mean_February_April": round(g[g.month.isin([2, 3, 4])]["mean"].mean(), 1)})
cov = pd.DataFrame(cov); cov.to_csv(OUT / "sisam_month_coverage.csv", index=False)
pd.DataFrame(peaks).to_csv(OUT / "sisam_peak_months.csv", index=False)
summ = pd.DataFrame(summ); summ.to_csv(OUT / "sisam_summary.csv", index=False)
pd.set_option("display.width", 220)
print("SISAM municipal export, 2010-2025. Months with one value on every calendar day (dates de-duplicated before counting):")
print(cov.to_string(index=False))
print("\nMonth of the highest monthly mean of each year, and seasonal means (ug m-3):")
print(summ.to_string(index=False))

# ---------------------------------------------------------------------------------------------- 2. figure data against the other steps
rows = []
def compare(what, in_figure_data, in_step, tolerance=0.0):
    same = len(in_figure_data) == len(in_step) and all(abs(float(a) - float(b)) <= tolerance for a, b in zip(in_figure_data, in_step))
    rows.append({"series": what, "values_compared": len(in_step), "tolerance": tolerance, "agree": bool(same)})

# pollen, 2023-2024 monthly means (figure data are ordered January to December)
pol = pd.read_csv(ROOT / "data" / "pollen" / "poaceae_hirst_2023_2024_monthly_means.csv").sort_values("month")
compare("monthly mean Poaceae concentration, 2023-2024 (Figures 3C and 5)", F["pollen"]["h24"], list(pol.mean_grains_m3))
# admissions (figure data are ordered January to December)
adm = pd.read_csv(ROOT / "data" / "health" / "asthma_admissions_curitiba_monthly_2023_2024.csv")
adm["month"] = adm.year_month.str[-2:].astype(int)
compare("monthly asthma admissions (Figure 5)", F["pollen"]["adm"], list(adm.sort_values("month").admissions_J45_J46))
# greenness medians (figure data hold days since 1 July; step 2 holds dates)
med = pd.read_csv(ROOT / "results" / "step2" / "medians_and_campaign_years.csv")
def day(s):   # "13 Sep" -> days since 1 July
    t = pd.to_datetime(s + " 2001", format="%d %b %Y"); y0 = 2001 if t.month >= 7 else 2000
    return (t.replace(year=2001 if t.month >= 7 else 2002) - pd.Timestamp("2001-07-01")).days
for site, key in (("Centro", "UFPR|buf_10km"), ("Hospital", "HC|buf_10km")):
    row = med[med.site.str.startswith(site) & med.what.str.startswith("median")].iloc[0]
    fd = F["phen_median"][key]
    compare(f"median greenness dates, {site} ring (Figure 3D; Figure S4)",
            [fd["greenup_15"], fd["onset_75pct_Khwarahm"], fd["peak"], fd["senescence_90"], fd["k75max"]],
            [day(row.greenup_15), day(row.pct75_of_amplitude), day(row.peak), day(row.senescence_90), day(row.pct75_of_maximum)])
# land cover, grass-dominated and urban shares within 10 km in 1985 and 2024
lc = pd.read_csv(ROOT / "results" / "step3" / "grass_and_urban_shares.csv")
for site, key in (("Centro", "UFPR|buf_10km"), ("Hospital", "HC|buf_10km")):
    fd = F["lc"][key]; i85, i24 = fd["year"].index(1985), fd["year"].index(2024)
    g = lc[lc.site.str.startswith(site) & (lc.ring == "buf_10km")]
    herb = g[g.classes.str.startswith("grassland + pasture +")].iloc[0]; urb = g[g.classes.str.startswith("urban")].iloc[0]
    compare(f"grass-dominated and urban shares within 10 km, 1985 and 2024, {site} ring (Figure 4a)",
            [100 * fd["herb"][i85], 100 * fd["herb"][i24], 100 * fd["urban"][i85], 100 * fd["urban"][i24]],
            [herb.share_1985_pct, herb.share_2024_pct, urb.share_1985_pct, urb.share_2024_pct], tolerance=0.011)
con = pd.DataFrame(rows); con.to_csv(OUT / "figure_data_consistency.csv", index=False)
print("\nFigure data against the other steps:")
print(con.to_string(index=False))
if not con.agree.all():
    raise RuntimeError("figure_data.json disagrees with the step outputs: " + "; ".join(con[~con.agree].series))
