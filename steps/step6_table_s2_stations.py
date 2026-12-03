# -*- coding: utf-8 -*-
"""
STEP 6 · Supplementary Table S2 and the hot days at station A807, from the daily file of the four automatic stations
====================================================================================================================

What this step answers
    1. The difference in the annual mean of the daily minimum temperature (Tmin) between INMET A807 (Curitiba) and three comparator
       stations: B806 (Colombo), A819 (Castro) and A874 (Sao Mateus do Sul), on the days both stations of a pair reported.
    2. How many daily values the completeness rule removes when the valid hours are counted on each variable and not on air
       temperature alone.
    3. The days with a maximum above 30 C at A807 from September to February of each pollen year, with the days that have a daily maximum.
    4. Whether the completeness rule changes the A807 monthly means that the paper compares with ERA5-Land (Supplementary Figure S7).

Input
    data/stations/inmet_daily_all_stations.csv   daily values of the four automatic stations, written by
                                                  notebooks/INMET_stations_colab.ipynb (run of 2 December 2026). A daily value of a
                                                  variable needs 20 of 24 valid hours of that variable; duplicated timestamps are removed.
                                                  The columns n_hours_<variable> hold the valid hours.
    data/stations/inmet_daily_all_stations_hours_on_air_temperature.csv
                                                  the same hourly files with the valid hours of every variable counted on air
                                                  temperature (sensitivity test of the completeness rule).
Output (in results/step6/)
    table_s2.csv                                   Table S2 (days paired)
    table_s2_sensitivity_separate_annual_means.csv  annual means of each station computed separately
    table_s2_rule_on_air_temperature.csv           Table S2 with the valid hours counted on air temperature (sensitivity test)
    era5land_minus_a807_two_rules.csv              mean ERA5-Land minus A807 difference of the monthly minimum, mean and maximum under both rules
    a807_months_changed_by_the_rule.csv            the A807 months of 2003-2024 whose mean daily maximum or minimum depends on the rule
    hours_per_variable.csv                         days accepted on air temperature and on each variable, by station
    a807_hot_days_sep_feb.csv                      hot days and days with a daily maximum, September-February, by pollen year

Rules (Supplementary Text S2)
    Only the days on which both stations have a daily Tmin are used. A year enters with at least 330 such common days. The annual files
    of 2003-2026 were read (2026 to 31 October), and the complete calendar years to 2025 are eligible. The difference
    is Curitiba minus the comparator, averaged over the common days of each year, then over the years (mean, standard deviation and
    range of the annual differences). Hot day: daily maximum above 30 C (Davies et al., 2022). A day with 20 to 23 hourly maxima can
    miss its hottest hour, so a count of hot days is a minimum.

How to run
    python steps/step6_table_s2_stations.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "step6"
OUT.mkdir(parents=True, exist_ok=True)
CURITIBA = "A807"
COMPARATORS = {"B806": "Colombo", "A819": "Castro", "A874": "Sao Mateus do Sul"}
MIN_DAYS = 330
MIN_HOURS = 20
LAST_COMPLETE_YEAR = 2025    # the archive ends on 31 October 2026
MIN_DAYS_MONTH = 25          # valid days of air temperature that a monthly mean needs (environmental-context notebook)

d = pd.read_csv(ROOT / "data" / "stations" / "inmet_daily_all_stations.csv", parse_dates=["date"])
d["year"] = d.date.dt.year
if d.duplicated(["station_code", "date"]).any():
    raise RuntimeError("station file: duplicated (station, date) rows")
if not pd.to_numeric(d.tmin, errors="coerce").dropna().between(-30, 45).all():
    raise RuntimeError("station file: daily minimum temperature outside -30 to 45 C")
for v in ("tmax", "tmin"):          # the completeness rule must hold in the file: no daily value with fewer than 20 valid hours of its variable
    if (d[v].notna() & (d["n_hours_" + v] < MIN_HOURS)).any():
        raise RuntimeError(f"station file: a daily {v} rests on fewer than {MIN_HOURS} valid hours of that variable")

# Table S2: the two stations are compared on the SAME days. For each pair, keep the days on which both have a valid daily Tmin,
# take the mean Curitiba-minus-comparator difference of each calendar year with at least MIN_DAYS such common days, then
# average those annual differences (mean, SD, range).
def table_s2(daily):
    wide = daily.pivot(index="date", columns="station_code", values="tmin")
    rows, sens = [], []
    for code, name in COMPARATORS.items():
        if code not in wide.columns:
            continue
        both = wide[[CURITIBA, code]].dropna()
        both = both.assign(year=both.index.year, diff=both[CURITIBA] - both[code])
        yearly = both.groupby("year").agg(common_days=("diff", "count"), diff=("diff", "mean"))
        ok = yearly[(yearly.common_days >= MIN_DAYS) & (yearly.index <= LAST_COMPLETE_YEAR)]
        rows.append({"comparator": f"{code} {name}", "years": f"{ok.index.min()}-{ok.index.max()}", "n_years": len(ok),
                     "years_used": ", ".join(str(y) for y in ok.index),
                     "mean_difference_C": round(ok["diff"].mean(), 2), "sd_C": round(ok["diff"].std(), 2),
                     "min_C": round(ok["diff"].min(), 2), "max_C": round(ok["diff"].max(), 2),
                     "common_days_min": int(ok.common_days.min()), "common_days_max": int(ok.common_days.max())})
        # sensitivity: annual means of each station computed separately (days need not coincide)
        annual = daily[daily.station_code.isin([CURITIBA, code])].groupby(["station_code", "year"]).agg(n=("tmin", "count"), tmin=("tmin", "mean"))
        comp = annual[annual.n >= MIN_DAYS].tmin.unstack(0).dropna(); comp = comp[comp.index <= LAST_COMPLETE_YEAR]
        dd = comp[CURITIBA] - comp[code]
        sens.append({"comparator": f"{code} {name}", "method": "separate annual means", "n_years": len(dd),
                     "mean_difference_C": round(dd.mean(), 2), "sd_C": round(dd.std(), 2)})
    return pd.DataFrame(rows), pd.DataFrame(sens)

tab, sens = table_s2(d)
tab.to_csv(OUT / "table_s2.csv", index=False)
sens.to_csv(OUT / "table_s2_sensitivity_separate_annual_means.csv", index=False)

# Sensitivity test of the completeness rule: the same hourly files with the valid hours counted on air temperature
alt = pd.read_csv(ROOT / "data" / "stations" / "inmet_daily_all_stations_hours_on_air_temperature.csv", parse_dates=["date"])
alt["year"] = alt.date.dt.year
if alt.duplicated(["station_code", "date"]).any() or len(alt) != len(d):
    raise RuntimeError("station file of the sensitivity test: duplicated rows, or not the same station-days as the main file")
tab_alt, _ = table_s2(alt)
tab_alt.to_csv(OUT / "table_s2_rule_on_air_temperature.csv", index=False)

# ERA5-Land minus A807 under the two rules. The environmental-context notebook accepts an A807 day on 20 valid hours of air temperature
# (the file of the sensitivity test); the station notebook accepts each daily extreme on 20 valid hours of its own variable.
def a807_monthly(daily):
    a = daily[daily.station_code == CURITIBA].set_index("date"); g = a.groupby(a.index.to_period("M").to_timestamp())
    m = pd.DataFrame({"n_days_t": g["t2m"].count(), "t2m": g["t2m"].mean(), "tmax": g["tmax"].mean(), "tmin": g["tmin"].mean()})
    m.loc[m.n_days_t < MIN_DAYS_MONTH, ["t2m", "tmax", "tmin"]] = float("nan")
    return m[(m.index.year >= 2003) & (m.index.year <= 2024)]

era = pd.read_csv(ROOT / "data" / "earth_engine_outputs" / "environmental_context" / "era5land_monthly_anomalies_vs_1991_2020.csv", parse_dates=["date"])
era = era[era.site == "UFPR"].set_index("date")[["temperature_2m_min", "temperature_2m", "temperature_2m_max"]]
if era.index.duplicated().any() or len(era.loc["2003-01-01":"2024-12-01"]) != 264:
    raise RuntimeError("ERA5-Land monthly table: the Centro Politecnico cell does not hold the 264 months of 2003-2024 once each")
m_air, m_own = a807_monthly(alt), a807_monthly(d)
PERIODS = (("2003-2024", "2003-01-01", "2024-12-31"), ("2018", "2018-01-01", "2018-12-31"), ("August 2023 to June 2024", "2023-08-01", "2024-06-30"))
two = []
for rule, m in (("20 valid hours of air temperature", m_air), ("20 valid hours of the variable itself", m_own)):
    k = era.join(m, how="inner")
    for name, a0, a1 in PERIODS:
        s = k.loc[a0:a1]
        two.append({"rule": rule, "period": name, "months": int(s.t2m.notna().sum()),
                    "minimum_C": round(float((s.temperature_2m_min - s.tmin).mean()), 3), "mean_C": round(float((s.temperature_2m - s.t2m).mean()), 3),
                    "maximum_C": round(float((s.temperature_2m_max - s.tmax).mean()), 3)})
two = pd.DataFrame(two); two.to_csv(OUT / "era5land_minus_a807_two_rules.csv", index=False)
chg = m_air.join(m_own, lsuffix="_air_temperature_rule", rsuffix="_own_variable_rule")
chg = chg[((chg.tmax_air_temperature_rule - chg.tmax_own_variable_rule).abs() > 1e-9) | ((chg.tmin_air_temperature_rule - chg.tmin_own_variable_rule).abs() > 1e-9)]
chg = chg[["tmax_air_temperature_rule", "tmax_own_variable_rule", "tmin_air_temperature_rule", "tmin_own_variable_rule"]].round(3).rename_axis("month").reset_index()
chg.to_csv(OUT / "a807_months_changed_by_the_rule.csv", index=False)

# Valid hours counted on each variable: days accepted on air temperature, on the variable, and on one but not the other
hv = []
for code, g in d.groupby("station_code"):
    on_t = g.n_hours_t2m >= MIN_HOURS
    for v in ("tmax", "tmin"):
        on_v = g["n_hours_" + v] >= MIN_HOURS
        hv.append({"station_code": code, "variable": v, "days_with_20h_air_temperature": int(on_t.sum()), "days_with_20h_of_the_variable": int(on_v.sum()),
                   "accepted_on_air_temperature_but_not_on_the_variable": int((on_t & ~on_v).sum()),
                   "accepted_on_the_variable_only": int((~on_t & on_v).sum()),
                   "days_on_which_the_two_rules_differ": int((on_t ^ on_v).sum()), "days_that_pass_either_rule": int((on_t | on_v).sum())})
hv = pd.DataFrame(hv); hv.to_csv(OUT / "hours_per_variable.csv", index=False)

# Hot days at A807, September to February of each pollen year
a = d[d.station_code == CURITIBA].set_index("date").asfreq("D")
hot = []
for py in range(2003, 2026):
    w = a.loc[f"{py}-09-01":str((pd.Timestamp(py + 1, 3, 1) - pd.Timedelta(days=1)).date())]
    hot.append({"pollen_year": f"{py}/{str(py + 1)[-2:]}", "days_in_window": len(w), "days_with_a_daily_maximum": int(w.tmax.notna().sum()),
                "days_with_all_24_hourly_maxima": int((w.n_hours_tmax == 24).sum()),
                "days_above_30C": int((w.tmax > 30).sum()),
                "largest_possible_rise_days": int((w.tmax.isna() | ((w.n_hours_tmax < 24) & (w.tmax <= 30))).sum()),
                "days_accepted_on_air_temperature_without_a_daily_maximum": int(((w.n_hours_t2m >= MIN_HOURS) & w.tmax.isna()).sum())})
hot = pd.DataFrame(hot); hot.to_csv(OUT / "a807_hot_days_sep_feb.csv", index=False)

pd.set_option("display.width", 220)
print("Tmin, Curitiba (A807) minus comparator, on the days both stations reported, over years with at least 330 such days:")
print(tab.to_string(index=False))
print("\nSensitivity, annual means computed separately for each station:")
print(sens.to_string(index=False))
print("\nSensitivity, valid hours counted on air temperature (Table S2 recomputed):")
print(tab_alt[["comparator", "n_years", "mean_difference_C", "sd_C", "min_C", "max_C", "common_days_min", "common_days_max"]].to_string(index=False))
print("\nValid hours counted on each variable (a daily value needs 20):")
print(hv.to_string(index=False))
print("\nERA5-Land (Centro Politecnico cell) minus A807, mean of the monthly differences, under the two completeness rules:")
print(two.to_string(index=False))
print("\nA807 months of 2003-2024 whose mean daily maximum or minimum depends on the rule:")
print(chg.to_string(index=False))
print("\nA807, days above 30 C from September to February (a minimum: a day with 20 to 23 hourly maxima can miss its hottest hour):")
print(hot[hot.pollen_year.isin(["2017/18", "2018/19", "2023/24"])].to_string(index=False))
