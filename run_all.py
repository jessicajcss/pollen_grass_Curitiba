# -*- coding: utf-8 -*-
"""
ONE COMMAND · run every local step afresh and check the results against the numbers printed in the paper
========================================================================================================

How to run (from this folder):
    python run_all.py               complete run: every step must run and every number must match
    python run_all.py --partial     allows steps whose input files are absent; the run is labelled PARTIAL

What happens
    1. The outputs of earlier runs listed below are removed, so that no number can come from an old file.
    2. Each step in steps/ (1 to 9) runs in turn and writes its tables to results/stepN/. Each step gets a status:
           OK        it ended without error and wrote every expected file during this run
           FAILED    it stopped with an error or did not write an expected file (see results/logs/)
           SKIPPED   an input file is absent, or a step it depends on did not end OK
    3. Each number in expected_values.csv is recomputed from the output of its step and compared with the printed value.
       A number is read only when its step is OK. Results: OK, DIFFERENT, ERROR (the value could not be read), NOT RUN.
       Text and dates must match exactly. Numbers must match at the precision printed (1.1 equals 1.10).
    4. results/CHECKS.csv holds the comparison and results/MANIFEST.json the evidence of the run: status and duration of
       each step, SHA-256 of every input, output and code file and of every file of the repository, and the Python and
       package versions.

Exit code
    0   every step OK and every number OK (with --partial: every step that ran is OK and every number read is OK)
    1   a step FAILED, a number is DIFFERENT or in ERROR, or a step was SKIPPED without --partial

"OK" means the code reproduced the printed number from the archived inputs. It checks the arithmetic of the reported
summaries. It does not check the assumptions behind them, the source observations or the remote datasets.

Figures are drawn by a separate command:  python figures_code/make_all_figures.py
Nothing here needs an internet connection or a Google account.
"""
import hashlib, json, platform, re, subprocess, sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RES = ROOT / "results"
D = ROOT / "data"
EE = D / "earth_engine_outputs" / "environmental_context"
PARTIAL = "--partial" in sys.argv[1:]

# ------------------------------------------------------------------ the steps, their inputs and the files each must write
STEPS = [
    {"id": "step1", "script": "step1_pollen_counts.py",
     "inputs": [D / "pollen/poaceae_hirst_2023_2024_monthly_means.csv", D / "pollen/poaceae_hirst_2018_read_from_figure.csv"],
     "outputs": ["step1/conversion_factor.csv", "step1/monthly_counts_and_intervals.csv", "step1/possible_counts_per_month.csv",
                 "step1/month_comparisons.csv", "step1/high_against_other_months.csv"]},
    {"id": "step2", "script": "step2_greenness_phenology.py",
     "inputs": [EE / "mod13q1_evi_UFPR_grass_buf_10km_2000_2024.csv", EE / "mod13q1_evi_HC_grass_buf_10km_2000_2024.csv",
                EE / "phenology_metrics_mod13q1.csv"],
     "outputs": ["step2/cycles_by_pollen_year.csv", "step2/medians_and_campaign_years.csv", "step2/rule_tests.csv",
                 "step2/smoothing_window_sensitivity.csv", "step2/check_against_notebook.csv"]},
    {"id": "step3", "script": "step3_land_cover_change.py",
     "inputs": [EE / f"mapbiomas_fractions_{s}_{r}.csv" for s in ("CP_rooftop_2018_2324", "HC_terrace_1981_82")
                for r in ("buf_1km", "buf_2km", "buf_5km", "buf_10km", "buf_25km", "ann_10_25km")]
               + [EE / f"mapbiomas_transitions_{s}_5km_1985_2024.csv" for s in ("CP_rooftop_2018_2324", "HC_terrace_1981_82")],
     "outputs": ["step3/grass_and_urban_shares.csv", "step3/largest_transitions_5km.csv"]},
    {"id": "step4", "script": "step4_station_83842.py",
     "inputs": [D / "stations/dados_83842_D_1980-01-01_2021-07-24.csv", D / "figures/figure_data.json"],
     "outputs": ["step4/inmet_83842_monthly_1980_2021.csv", "step4/inmet_83842_seasonal_campaign_years.csv",
                 "step4/inmet_83842_thermal_time_by_pollen_year.csv", "step4/inmet_83842_hot_days_sep_feb.csv",
                 "step4/inmet_83842_rain_windows_by_pollen_year.csv", "step4/inmet_83842_driest_june_august_windows.csv",
                 "step4/era5land_HC_vs_station_83842_1981_82.csv", "step4/station_83842_summary.json"]},
    {"id": "step5", "script": "step5_hospital_admissions.py",
     "inputs": [D / "health/asthma_admissions_curitiba_monthly_2023_2024.csv", D / "pollen/poaceae_hirst_2023_2024_monthly_means.csv"],
     "outputs": ["step5/admissions_rates.csv"]},
    {"id": "step6", "script": "step6_table_s2_stations.py",
     "inputs": [D / "stations/inmet_daily_all_stations.csv", D / "stations/inmet_daily_all_stations_hours_on_air_temperature.csv",
                EE / "era5land_monthly_anomalies_vs_1991_2020.csv"],
     "outputs": ["step6/table_s2.csv", "step6/table_s2_sensitivity_separate_annual_means.csv", "step6/table_s2_rule_on_air_temperature.csv",
                 "step6/hours_per_variable.csv", "step6/a807_hot_days_sep_feb.csv", "step6/era5land_minus_a807_two_rules.csv",
                 "step6/a807_months_changed_by_the_rule.csv"]},
    {"id": "step7", "script": "step7_nearfield_phase.py",
     "inputs": [D / "earth_engine_outputs/near_field/s2_nearfield_per_scene.csv", D / "earth_engine_outputs/near_field/s2_nearfield_phase.csv"],
     "outputs": ["step7/table_s5_with_crossing_intervals.csv", "step7/nearfield_matched_dates.csv", "step7/nearfield_monthly_medians.csv"]},
    {"id": "step8", "script": "step8_air_quality_and_figure_data.py", "needs": ["step2", "step3"],
     "inputs": [D / "figures/figure_data.json", D / "health/asthma_admissions_curitiba_monthly_2023_2024.csv",
                D / "pollen/poaceae_hirst_2023_2024_monthly_means.csv"],
     "outputs": ["step8/sisam_month_coverage.csv", "step8/sisam_peak_months.csv", "step8/sisam_summary.csv",
                 "step8/figure_data_consistency.csv"]},
    {"id": "step9", "script": "step9_native_grid_and_tropomi_support.py",
     "inputs": [D / "earth_engine_outputs/native_grid_check" / f for f in
                ("grid_and_collection.csv", "landcover_rings_native_grid.csv", "transitions_5km_1985_2024_native_grid.csv",
                 "s5p_no2_valid_observations_by_month.csv", "figure_s1_image_identifiers.csv", "CHECK_SUMMARY.csv")]
               + [EE / f"mapbiomas_fractions_{s}_{r}.csv" for s in ("CP_rooftop_2018_2324", "HC_terrace_1981_82")
                  for r in ("buf_1km", "buf_2km", "buf_5km", "buf_10km", "buf_25km", "ann_1_2km", "ann_2_5km", "ann_5_10km", "ann_10_25km")]
               + [EE / f"mapbiomas_transitions_{s}_5km_1985_2024.csv" for s in ("CP_rooftop_2018_2324", "HC_terrace_1981_82")]
               + [D / "figures/figure_data.json"],
     "outputs": ["step9/native_grid_vs_ring_tables.csv", "step9/transitions_5km_native_grid_vs_tables.csv",
                 "step9/tropomi_valid_retrievals_summary.csv", "step9/tropomi_calendar_month_medians.csv", "step9/tropomi_yearly_maxima.csv",
                 "step9/tropomi_figure_data_check.csv", "step9/figure_s1_image_identifiers.csv", "step9/summary.json"]},
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def describe(path):
    p = Path(path)
    return {"file": str(p.relative_to(ROOT)).replace("\\", "/"), "bytes": p.stat().st_size, "sha256": sha256(p)}


# ------------------------------------------------------------------ 1. start clean: results/ exists and holds no output of an earlier run
RES.mkdir(exist_ok=True)
(RES / "logs").mkdir(exist_ok=True)
removed = 0
for old in [RES / o for s in STEPS for o in s["outputs"]] + [RES / "CHECKS.csv", RES / "MANIFEST.json"] \
        + [RES / "logs" / (s["script"][:-3] + ".txt") for s in STEPS]:
    if old.is_file():
        old.unlink(); removed += 1
print("=" * 100)
print(f"{'PARTIAL run' if PARTIAL else 'Complete run'}: {removed} output files of earlier runs removed before starting")

# ------------------------------------------------------------------ 2. run the steps
status, record = {}, []
for s in STEPS:
    missing = [p for p in s["inputs"] if not p.exists()]
    blocked = [n for n in s.get("needs", []) if status.get(n) != "OK"]
    rec = {"step": s["id"], "script": "steps/" + s["script"], "seconds": 0.0, "return_code": None, "reason": ""}
    if missing or blocked:
        status[s["id"]] = "SKIPPED"
        rec["reason"] = (f"input not found: {', '.join(p.name for p in missing)}" if missing
                         else f"needs {', '.join(blocked)}, which did not end OK")
    else:
        t0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "steps" / s["script"])], capture_output=True, text=True, cwd=ROOT)
        rec["seconds"], rec["return_code"] = round(time.time() - t0, 1), r.returncode
        (RES / "logs" / (s["script"][:-3] + ".txt")).write_text(r.stdout + r.stderr, encoding="utf-8")
        not_written = [o for o in s["outputs"] if not (RES / o).is_file() or (RES / o).stat().st_mtime < t0 - 2]
        if r.returncode != 0:
            status[s["id"]] = "FAILED"
            rec["reason"] = "stopped with an error: " + (r.stderr.strip().splitlines()[-1][:200] if r.stderr.strip() else "no message")
        elif not_written:
            status[s["id"]] = "FAILED"; rec["reason"] = "expected output not written in this run: " + ", ".join(not_written)
        else:
            status[s["id"]] = "OK"
    rec["status"] = status[s["id"]]
    rec["inputs"] = [describe(p) for p in s["inputs"] if p.exists()]
    rec["outputs"] = [describe(RES / o) for o in s["outputs"] if (RES / o).is_file()] if status[s["id"]] != "SKIPPED" else []
    record.append(rec)
    print(f"{status[s['id']]:8s}{s['script']:42s}{rec['seconds']:6.1f} s  {rec['reason']}")
print("=" * 100)


# ------------------------------------------------------------------ 3. recompute each printed number from the output of its step
def csv(p):
    return pd.read_csv(RES / p)

mc = lambda m: csv("step1/monthly_counts_and_intervals.csv").set_index("month").loc[m]
cp = lambda m: csv("step1/month_comparisons.csv").set_index("month_b").loc[m]
cf = lambda q: csv("step1/conversion_factor.csv").set_index("quantity").value[q]
hl = lambda h: csv("step1/high_against_other_months.csv").query("high_month == @h")
hl5 = lambda h: hl(h).query("other_is_one_of_the_five_lowest").largest_p.max()
hlr = lambda o: (lambda r: f'{r.smallest_p:.2f}-{r.largest_p:.2f}')(hl("September").set_index("other_month").loc[o])
med = lambda site, col: csv("step2/medians_and_campaign_years.csv").query("site.str.startswith(@site) and what.str.startswith('median')", engine="python")[col].iloc[0]
camp = lambda py: csv("step2/medians_and_campaign_years.csv").query("site.str.startswith('Centro') and what == @py", engine="python").iloc[0]
tests = lambda t: csv("step2/rule_tests.csv").query("test.str.startswith(@t)", engine="python")
sm = lambda w: csv("step2/smoothing_window_sensitivity.csv").query("site.str.startswith('Centro') and window_composites == @w", engine="python").iloc[0]
lc = lambda site, ring, cls: csv("step3/grass_and_urban_shares.csv").query("site.str.startswith(@site) and ring == @ring and classes.str.startswith(@cls)", engine="python").iloc[0]
st = lambda: json.load(open(RES / "step4/station_83842_summary.json", encoding="utf-8"))["campaign_years"]
rw = lambda: csv("step4/inmet_83842_rain_windows_by_pollen_year.csv").set_index("pollen_year").loc["1981/82"]
dry = lambda: csv("step4/inmet_83842_driest_june_august_windows.csv")
adm = lambda: csv("step5/admissions_rates.csv")
arow = lambda ym: (lambda r: f'{int(r.admissions_J45_J46)}, {r.rate_per_100k:.1f} ({r.exact95_low:.1f}-{r.exact95_high:.1f})')(adm().set_index("year_month").loc[ym])
s2 = lambda c: csv("step6/table_s2.csv").query("comparator.str.startswith(@c)", engine="python").iloc[0]
nf = lambda: csv("step7/table_s5_with_crossing_intervals.csv")
aq = lambda p: csv("step8/sisam_summary.csv").set_index("pollutant").loc[p]
s2alt = lambda c: csv("step6/table_s2_rule_on_air_temperature.csv").query("comparator.str.startswith(@c)", engine="python").iloc[0]
s2sens = lambda: csv("step6/table_s2_sensitivity_separate_annual_means.csv")
hv = lambda c: csv("step6/hours_per_variable.csv").query("station_code == @c and variable == 'tmin'").iloc[0]
hot = lambda: csv("step6/a807_hot_days_sep_feb.csv").set_index("pollen_year").loc[["2017/18", "2018/19", "2023/24"]]
s9 = lambda: json.load(open(RES / "step9/summary.json", encoding="utf-8"))
GRASS, NO_MOSAIC = "grassland + pasture +", "grassland + pasture ("

GET = {
    "s1_conversion_factor": lambda: f'{cf("conversion factor CF (grains m-3 per grain counted)"):.3f}',
    "s1_examined_share": lambda: f'{cf("examined fraction of the daily trace (%)"):.2f}',
    "s1_september": lambda: f'{int(mc("September").grains_if_every_day_valid)} ({mc("September").exact95_low}-{mc("September").exact95_high})',
    "s1_march": lambda: f'{int(mc("March").grains_if_every_day_valid)} ({mc("March").exact95_low}-{mc("March").exact95_high})',
    "s1_august": lambda: f'{int(mc("August").grains_if_every_day_valid)} ({mc("August").exact95_low}-{mc("August").exact95_high})',
    "s1_sep_vs_mar": lambda: f'{cp("March").p_every_day_valid:.2f}; {cp("March").smallest_p_with_20_or_more_valid_days:.2f}',
    "s1_sep_vs_aug": lambda: f'{cp("August").p_every_day_valid:.2f}; {cp("August").smallest_p_with_20_or_more_valid_days:.2f}',
    "s1_impossible_means": lambda: ", ".join(csv("step1/monthly_counts_and_intervals.csv").query("number_of_possible_pairs == 0").month),
    "s1_sep_vs_lowest": lambda: f'{hl5("September"):.4f} ({", ".join(hl("September").query("other_is_one_of_the_five_lowest").other_month)})',
    "s1_mar_aug_vs_lowest": lambda: f'{hl5("March"):.3f}; {hl5("August"):.3f}',
    "s1_sep_vs_oct_jan": lambda: f'{hlr("October")}; {hlr("January")}',
    "s2_medians_centro": lambda: ", ".join(med("Centro", c) for c in ("greenup_15", "pct75_of_maximum", "pct75_of_amplitude", "peak", "senescence_90")),
    "s2_medians_hospital": lambda: ", ".join(med("Hospital", c) for c in ("greenup_15", "pct75_of_maximum", "pct75_of_amplitude", "peak", "senescence_90")),
    "s2_campaign_75max": lambda: ", ".join(camp(f"campaign year {y}").pct75_of_maximum for y in ("2017/18", "2018/19", "2023/24")),
    "s2_base_over_max": lambda: " and ".join(f'{float(med(s, "base_over_maximum").split()[0]):.2f}' for s in ("Centro", "Hospital")),
    "s2_test_separate_base": lambda: ", ".join(str(tests("separate")[c].sum()) for c in ("greenup_15_moved", "pct75_of_amplitude_moved", "peak_moved")),
    "s2_test_regular_grid": lambda: ", ".join(str(tests("regular")[c].sum()) for c in ("greenup_15_moved", "pct75_of_amplitude_moved", "peak_moved")),
    "s2_smoothing_peak_2018": lambda: ", ".join(sm(w)["2018/19_peak"] for w in (5, 7, 9)),
    "s2_smoothing_greenup_2023": lambda: ", ".join(sm(w)["2023/24_greenup_15"] for w in (5, 7, 9)),
    "s2_notebook_cycles": lambda: (lambda r: f"{int(r.cycles_matched)} of {int(r.cycles_notebook)}; identical {bool(r.identical)}")(csv("step2/check_against_notebook.csv").iloc[0]),
    "s3_10km_centro": lambda: f'{lc("Centro", "buf_10km", GRASS).share_1985_pct:.1f} -> {lc("Centro", "buf_10km", GRASS).share_2024_pct:.1f}',
    "s3_10km_hospital": lambda: f'{lc("Hospital", "buf_10km", GRASS).share_1985_pct:.1f} -> {lc("Hospital", "buf_10km", GRASS).share_2024_pct:.1f}',
    "s3_decline": lambda: f'{lc("Centro", "buf_10km", GRASS).decline_pct:.0f} and {lc("Hospital", "buf_10km", GRASS).decline_pct:.0f}',
    "s3_decline_no_mosaic": lambda: f'{lc("Centro", "buf_10km", NO_MOSAIC).decline_pct:.0f} and {lc("Hospital", "buf_10km", NO_MOSAIC).decline_pct:.0f}',
    "s3_5km": lambda: f'{lc("Centro", "buf_5km", GRASS).share_1985_pct:.1f} -> {lc("Centro", "buf_5km", GRASS).share_2024_pct:.2f}; '
                      f'{lc("Hospital", "buf_5km", GRASS).share_1985_pct:.1f} -> {lc("Hospital", "buf_5km", GRASS).share_2024_pct:.2f}',
    "s3_ring_area": lambda: str(lc("Centro", "buf_5km", "urban").ring_area_ha),
    "s4_thermal_hot": lambda: f'{st()["1981/82"]["thermal_time_to_1Oct"]:.0f}; {st()["1981/82"]["hot_days_sep_feb"]}',
    "s4_rain_jja": lambda: f'{rw().JJA_early_season:.0f} ({int(rw().JJA_early_season_n)}); {int(rw().JJA_early_season_rank)}',
    "s4_rain_year": lambda: f'{rw().annual:.0f} ({int(rw().annual_n)}); {int(rw().annual_rank)}',
    "s4_rain_gap": lambda: f'{dry().JJA_early_season.iloc[2] - dry().JJA_early_season.iloc[1]:.0f}',
    "s4_hot_2018": lambda: f'{st()["2018/19"]["hot_days_sep_feb"]} ({st()["2018/19"]["hot_days_valid"]} of {st()["2018/19"]["hot_days_window_days"]}); '
                           f'{st()["2018/19"]["hot_days_status"].split(" (")[0]}',
    "s4_seasons_1981": lambda: (lambda c: f'{c["tmean_anom_available_months"]["JJA"][0]:.1f} ({c["tmean_anom_available_months"]["JJA"][1]}); '
                                          f'{c["tmean_anom_vs_1991_2020"]["SON"]:.1f}; {c["tmean_anom_vs_1991_2020"]["DJF"]:.1f}; '
                                          f'{c["tmean_anom_vs_1991_2020"]["MAM"]:.1f}')(st()["1981/82"]),
    "s5_total": lambda: str(adm().admissions_J45_J46.sum()),
    "s5_april": lambda: arow("2024-04"),
    "s5_january": lambda: arow("2024-01"),
    "s6_B806": lambda: (lambda r: f"{r.mean_difference_C} +- {r.sd_C} (n = {r.n_years})")(s2("B806")),
    "s6_A819": lambda: (lambda r: f"{r.mean_difference_C} +- {r.sd_C} (n = {r.n_years})")(s2("A819")),
    "s6_A874": lambda: (lambda r: f"{r.mean_difference_C} +- {r.sd_C} (n = {r.n_years})")(s2("A874")),
    "s6_common_days": lambda: "; ".join(f"{int(s2(c).common_days_min)}-{int(s2(c).common_days_max)}" for c in ("B806", "A819", "A874")),
    "s7_amplitudes": lambda: f"{nf().amplitude.min():.3f}-{nf().amplitude.max():.3f}; {int(nf().greenup_shift_months_vs_far.min())}",
    "s7_matched": lambda: (lambda m: "; ".join((lambda v: str(int(v.min())) if v.min() == v.max() else f"{int(v.min())} to {int(v.max())}")(m[m.pollen_year == py].greenup_shift_months_vs_far)
                                             for py in ("2017/18", "2018/19", "2023/24")))(csv("step7/nearfield_matched_dates.csv")),
    "s6_sensitivity": lambda: (lambda s: "; ".join(f"{v:.2f}" for v in s.mean_difference_C) + " (n = " + "; ".join(str(int(n)) for n in s.n_years) + ")")(s2sens()),
    "s6_rule_air_temperature": lambda: "; ".join(f"{s2alt(c).mean_difference_C} +- {s2alt(c).sd_C}" for c in ("B806", "A819", "A874")),
    "s6_hours_rule": lambda: "; ".join(f"{int(hv(c).days_on_which_the_two_rules_differ)} of {int(hv(c).days_that_pass_either_rule)}" for c in ("A807", "B806", "A819", "A874")),
    "s6_hot_days_a807": lambda: "; ".join(f"{int(r.days_above_30C)} ({int(r.days_with_a_daily_maximum)} of {int(r.days_in_window)}; {int(r.days_with_all_24_hourly_maxima)})" for r in hot().itertuples()),
    "s6_era5_minus_a807": lambda: "; ".join(", ".join(f"{r[c]:.2f}" for c in ("minimum_C", "mean_C", "maximum_C")) for _, r in
                                            csv("step6/era5land_minus_a807_two_rules.csv").query("rule.str.contains('air temperature')", engine="python").iterrows()),
    "s6_era5_minus_a807_own_rule": lambda: "; ".join(", ".join(f"{r[c]:.2f}" for c in ("minimum_C", "mean_C", "maximum_C")) for _, r in
                                                     csv("step6/era5land_minus_a807_two_rules.csv").query("rule.str.contains('variable itself')", engine="python").iterrows()),
    "s6_month_changed": lambda: (lambda c: f'{len(c)} month ({c.month.iloc[0][:7]}); {abs(c.tmax_air_temperature_rule.iloc[0] - c.tmax_own_variable_rule.iloc[0]):.2f}; '
                                           f'{abs(c.tmin_air_temperature_rule.iloc[0] - c.tmin_own_variable_rule.iloc[0]):.2f}')(csv("step6/a807_months_changed_by_the_rule.csv")),
    "s6_hot_days_rise": lambda: "; ".join(str(int(v)) for v in hot().largest_possible_rise_days),
    "s9_native_grid": lambda: (lambda q: f'{q["rings"]["rings"]} rings, {q["rings"]["years"]} years; {q["rings"]["largest_ring_area_difference_ha"]:.1f}; '
                                         f'{q["rings"]["largest_difference_grass_share_pp"]:.3f}; {q["rings"]["largest_difference_urban_share_pp"]:.3f}; '
                                         f'{q["transitions_largest_difference_ha"]:.1f}')(s9()),
    "s9_notebook_comparison": lambda: (lambda q: f'{q["notebook_comparison"]["land_cover_lines_that_agree"]} of {q["notebook_comparison"]["land_cover_lines"]} land-cover lines; '
                                                 f'collection {q["collection"]["collection_id"]:.1f}')(s9()),
    "s9_tropomi_support": lambda: (lambda q: f'{q["median_lowest_buffer"]:.0f} ({q["lowest_month"]:.1f}-{q["highest_month"]:.0f}); '
                                             f'{q["may_august_median_lowest"]:.0f}-{q["may_august_median_highest"]:.0f}; '
                                             f'{q["october_april_median_lowest"]:.0f}-{q["october_april_median_highest"]:.0f}; '
                                             f'{q["months_below_10_fewest"]}-{q["months_below_10_most"]} of {q["months"]}')(s9()["tropomi"]),
    "s9_tropomi_maxima": lambda: (lambda q: f'{q["centro_politecnico_maxima_in_may_august"]}; {q["centro_politecnico_maxima_support_lowest"]:.0f}-{q["centro_politecnico_maxima_support_highest"]:.0f}; '
                                            + " and ".join(f'{m["valid_retrievals"]:.0f}' for m in q["hospital_1km_out_of_season_maxima"]))(s9()["tropomi"]),
    "s9_figure_s9_marks": lambda: (lambda q: f'{q["months_marked_1km"]["UFPR|buf_1km"]}; {q["months_marked_1km"]["HC|buf_1km"]} of {s9()["tropomi"]["months"]}')(s9()["figure_s9"]),
    "s9_figure_s1": lambda: "; ".join(r["product_id"] for r in sorted(s9()["figure_s1"], key=lambda r: r["figure"])),
    "s8_complete_months": lambda: "; ".join(str(int(v)) for v in csv("step8/sisam_month_coverage.csv").set_index("pollutant")
                                            .loc[["PM2.5", "O3", "NO2", "PM10"], "months_with_a_value_on_every_calendar_day"]),
    "s8_peak_months": lambda: f'{int(aq("O3").years_peak_in_September)}; {int(aq("PM2.5").years_peak_in_August_or_September)}; {int(aq("NO2").years_peak_in_May_to_August)}',
    "s8_seasonal_means": lambda: f'{aq("O3").mean_August_September:.1f} and {aq("O3").mean_February_April:.1f}; '
                                 f'{aq("PM2.5").mean_August_September:.1f} and {aq("PM2.5").mean_February_April:.1f}',
    "s8_figure_data": lambda: (lambda c: f"{int(c.agree.sum())} of {len(c)}")(csv("step8/figure_data_consistency.csv")),
}

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")


def same(printed, got):
    """Text between the numbers must be identical; each number must agree at the precision printed."""
    printed, got = str(printed).strip(), str(got).strip()
    if [t.strip() for t in NUMBER.split(printed)] != [t.strip() for t in NUMBER.split(got)]:
        return False
    a, b = NUMBER.findall(printed), NUMBER.findall(got)
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        decimals = len(x.split(".")[1]) if "." in x else 0
        if abs(float(x) - float(y)) > 0.5 * 10 ** (-decimals) + 1e-12:
            return False
    return True


expected = pd.read_csv(ROOT / "expected_values.csv", dtype=str, keep_default_na=False)
if expected.id.duplicated().any() or set(expected.id) != set(GET):
    raise SystemExit("expected_values.csv and run_all.py list different checks: "
                     f"{sorted(set(expected.id) ^ set(GET))}")
checks = []
for e in expected.itertuples():
    row = {"id": e.id, "step": e.step, "where in the paper": e.where_in_the_paper, "quantity": e.quantity, "printed": e.printed,
           "recomputed": "", "result": "", "note": ""}
    if status.get(e.step) != "OK":
        row["result"] = "NOT RUN"; row["note"] = f"{e.step} {status.get(e.step, 'unknown')}"
    else:
        try:
            row["recomputed"] = GET[e.id]()
            row["result"] = "OK" if same(e.printed, row["recomputed"]) else "DIFFERENT"
        except Exception as exc:              # reported apart from a difference: the value could not be read
            row["result"] = "ERROR"; row["note"] = f"{type(exc).__name__}: {exc}"[:200]
    checks.append(row)
tab = pd.DataFrame(checks)
tab.to_csv(RES / "CHECKS.csv", index=False)
pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 64); pd.set_option("display.max_rows", 200)
print(tab[["result", "where in the paper", "quantity", "printed", "recomputed"]].to_string(index=False))

# ------------------------------------------------------------------ 4. evidence of the run
import importlib.metadata as md
def version(pkg):
    try:
        return md.version(pkg)
    except Exception:
        return "not installed"
counts = {k: int((tab.result == k).sum()) for k in ("OK", "DIFFERENT", "ERROR", "NOT RUN")}
steps_bad = [k for k, v in status.items() if v == "FAILED"]
steps_skipped = [k for k, v in status.items() if v == "SKIPPED"]
complete = not steps_bad and not steps_skipped and counts["OK"] == len(tab)
passed = not steps_bad and counts["DIFFERENT"] == 0 and counts["ERROR"] == 0 and (PARTIAL or not steps_skipped)
manifest = {
    "run": {"finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "mode": "partial" if PARTIAL else "complete",
            "complete_and_all_numbers_reproduced": bool(complete), "exit_code": 0 if passed else 1,
            "expected_values_text_version": sorted(set(expected.text_version))},
    "environment": {"python": platform.python_version(), "platform": platform.platform(),
                    "packages": {p: version(p) for p in ("numpy", "pandas", "scipy", "matplotlib", "Pillow")}},
    "steps": record,
    "checks": counts,
    "code": [describe(p) for p in [ROOT / "run_all.py", ROOT / "expected_values.csv", *sorted((ROOT / "steps").glob("*.py"))]],
    "figure_data": describe(D / "figures/figure_data.json") if (D / "figures/figure_data.json").exists() else None,
    # every file of the repository as it stood when this run ended (the manifest itself and Python caches left out, figures included if drawn)
    "repository_files": [describe(q) for q in sorted(ROOT.rglob("*")) if q.is_file() and "__pycache__" not in q.parts and q != RES / "MANIFEST.json"],
}
json.dump(manifest, open(RES / "MANIFEST.json", "w", encoding="utf-8"), indent=1)

print("\n" + "=" * 100)
print(f"Steps: {sum(v == 'OK' for v in status.values())} OK, {len(steps_bad)} FAILED, {len(steps_skipped)} SKIPPED"
      + (f"   (failed: {', '.join(steps_bad)})" if steps_bad else "") + (f"   (skipped: {', '.join(steps_skipped)})" if steps_skipped else ""))
print(f"Numbers: {counts['OK']} of {len(tab)} reproduced as printed; {counts['DIFFERENT']} different, {counts['ERROR']} in error, "
      f"{counts['NOT RUN']} not run")
if complete:
    print("RESULT: COMPLETE. Every step ran in this run and every listed number was reproduced from the archived inputs.")
elif passed:
    print("RESULT: PARTIAL. The steps that ran reproduced their numbers. The numbers marked NOT RUN were not checked.")
else:
    print("RESULT: NOT REPRODUCED. See the rows above and results/logs/.")
print("Saved: results/CHECKS.csv (the comparison) and results/MANIFEST.json (step status, file hashes, versions)")
print("Next: python figures_code/make_all_figures.py   (draws every figure into results/figures/)")
sys.exit(0 if passed else 1)
