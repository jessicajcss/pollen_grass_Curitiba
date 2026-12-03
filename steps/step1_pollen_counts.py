# -*- coding: utf-8 -*-
"""
STEP 1 · From grains counted under the microscope to grains per cubic metre of air
=================================================================================

What this step answers
    1. Why one grain counted on the slide equals 4.501 grains per cubic metre (the conversion factor).
    2. How much of the daily tape the single central traverse examined (1.54%).
    3. How many grains lie behind each monthly mean of the 2023-2024 campaign, and how uncertain each mean is.
    4. Whether September 2023 really differs from March 2024 and August 2023.
    5. Which published monthly means cannot be produced by whole grains (February and November).
    6. Whether the three highest months differ from the other months by more than counting error.

Inputs (in data/pollen/)
    poaceae_hirst_2023_2024_monthly_means.csv   monthly means of the 2023-2024 Hirst campaign
    poaceae_hirst_2018_read_from_figure.csv     2018 daily maxima reported by Camargo (2019)

Outputs (in results/step1/)
    conversion_factor.csv          every quantity behind the factor
    monthly_counts_and_intervals.csv  grains counted and exact 95% interval of each month, if every day was valid
    possible_counts_per_month.csv  every (grains, valid days) pair that reproduces each published mean
    month_comparisons.csv          exact tests of September against March and August
    high_against_other_months.csv  the same test, September, March and August against every other month

How to run
    python steps/step1_pollen_counts.py

Methods and sources (all cited in the manuscript)
    Conversion factor: Equation 1 of the manuscript (sampler geometry from the campaign records).
    Exact Poisson interval: Garwood (1936), Biometrika 28, 437-442.
    Comparison of two Poisson counts: exact test conditional on their sum, Przyborowski and Wilenski (1940), Biometrika 31, 313-323.
    Minimum examined fraction of the tape: Galan et al. (2014), Aerobiologia 30, 385-395.
"""
from pathlib import Path
import math
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "pollen"
OUT = ROOT / "results" / "step1"
OUT.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------------------------
# 1. The conversion factor (Equation 1)
#    A Hirst trap sucks 10 litres of air per minute through a 14 mm slit onto a sticky tape that
#    moves 2 mm per hour. One day of air therefore lands on a strip 14 mm wide and 48 mm long.
#    Under the microscope only one central line (a "traverse") 0.216 mm wide was examined.
# ----------------------------------------------------------------------------------------------
SLIT_WIDTH_MM = 14.0            # useful width of the tape (the sampler orifice)
DRUM_SPEED_MM_PER_H = 2.0       # tape advance
HOURS = 24
FIELD_WIDTH_MM = 0.216          # width of one camera field at 400x (40x objective)
FLOW_L_PER_MIN = 10.0           # air flow of the sampler

trace_length_mm = DRUM_SPEED_MM_PER_H * HOURS                 # 48 mm
sampled_area_mm2 = SLIT_WIDTH_MM * trace_length_mm             # 672 mm2
examined_area_mm2 = FIELD_WIDTH_MM * trace_length_mm           # 10.368 mm2
air_volume_m3 = FLOW_L_PER_MIN * 60 * HOURS / 1000             # 14.4 m3
CF = sampled_area_mm2 / (examined_area_mm2 * air_volume_m3)    # grains m-3 per grain counted
examined_fraction = examined_area_mm2 / sampled_area_mm2

pd.DataFrame([
    ("trace length (mm)", trace_length_mm), ("sampled area (mm2)", sampled_area_mm2),
    ("examined area of one traverse (mm2)", examined_area_mm2), ("air volume per day (m3)", air_volume_m3),
    ("conversion factor CF (grains m-3 per grain counted)", round(CF, 3)),
    ("examined fraction of the daily trace (%)", round(100 * examined_fraction, 2)),
], columns=["quantity", "value"]).to_csv(OUT / "conversion_factor.csv", index=False)
print(f"Conversion factor CF = {CF:.3f} grains m-3 per grain counted; one traverse examines {100*examined_fraction:.2f}% of the trace")

# The 2018 daily maxima expressed as grains counted
d18 = pd.read_csv(DATA / "poaceae_hirst_2018_read_from_figure.csv")
for v in sorted(d18.daily_maximum_grains_m3_reported.dropna().unique(), reverse=True):
    print(f"2018 daily maximum {v:.0f} grains m-3 = {v / CF:.2f} x CF, that is {round(v / CF)} grains counted")


# ----------------------------------------------------------------------------------------------
# 2. Which whole-number counts can produce each monthly mean?
#    Every daily value is CF x (whole grains counted). A monthly mean is therefore CF x N / n,
#    with N the grains counted in the month and n the valid days. Both are whole numbers, so only
#    some means are possible. We list every (N, n) that rounds to the published mean.
# ----------------------------------------------------------------------------------------------
def possible_pairs(mean, days_in_month, min_days=1):
    pairs = []
    for n in range(min_days, days_in_month + 1):
        for N in range(0, 400):
            if round(CF * N / n + 1e-9, 1) == mean:
                pairs.append((N, n))
    return pairs


def exact_interval(N, n, level=0.95):
    """Exact (Garwood 1936) interval of a Poisson count N, turned into a mean concentration over n days."""
    a = 1 - level
    lo = stats.chi2.ppf(a / 2, 2 * N) / 2 if N > 0 else 0.0
    hi = stats.chi2.ppf(1 - a / 2, 2 * N + 2) / 2
    return CF * lo / n, CF * hi / n


m = pd.read_csv(DATA / "poaceae_hirst_2023_2024_monthly_means.csv")
# checks on the input: the twelve months August 2023 to July 2024, once each, with finite positive means
_ym = [f"{y}-{mo:02d}" for y, mo in zip(m.year, m.month)]
if _ym != [str(x) for x in pd.period_range("2023-08", "2024-07", freq="M")]:
    raise RuntimeError(f"monthly means file: expected August 2023 to July 2024 once each and in order, found {_ym}")
if not (pd.to_numeric(m.mean_grains_m3, errors="coerce") > 0).all():
    raise RuntimeError("monthly means file: every mean must be a finite positive number")
m["days_in_month"] = [pd.Period(f"{y}-{mo:02d}").days_in_month for y, mo in zip(m.year, m.month)]
rows, pair_rows = [], []
for r in m.itertuples():
    pairs = possible_pairs(r.mean_grains_m3, r.days_in_month)
    for N, n in pairs:
        pair_rows.append((r.year, r.month_name, r.mean_grains_m3, N, n))
    full = [p for p in pairs if p[1] == r.days_in_month]          # every day valid
    if full:
        N, n = full[0]
        lo, hi = exact_interval(N, n)
        rows.append((r.year, r.month_name, r.mean_grains_m3, N, n, round(lo, 1), round(hi, 1), len(pairs)))
    else:
        rows.append((r.year, r.month_name, r.mean_grains_m3, None, r.days_in_month, None, None, len(pairs)))
tab = pd.DataFrame(rows, columns=["year", "month", "published_mean", "grains_if_every_day_valid", "valid_days",
                                  "exact95_low", "exact95_high", "number_of_possible_pairs"])
tab.to_csv(OUT / "monthly_counts_and_intervals.csv", index=False)
pd.DataFrame(pair_rows, columns=["year", "month", "published_mean", "grains_N", "valid_days_n"]).to_csv(
    OUT / "possible_counts_per_month.csv", index=False)
print("\nMonthly means of 2023-2024, if every day of the month was valid:")
print(tab.to_string(index=False))
impossible = tab[tab.number_of_possible_pairs == 0]
print("\nMeans that no whole number of grains can produce, for any number of valid days:",
      ", ".join(f"{a} {b} ({c})" for a, b, c in zip(impossible.month, impossible.year, impossible.published_mean)) or "none")


# ----------------------------------------------------------------------------------------------
# 3. Is September really higher than March and August?
#    Two Poisson counts N1 (over n1 days) and N2 (over n2 days) come from the same daily rate if,
#    given their total, N1 behaves like a binomial draw with probability n1 / (n1 + n2).
#    This is the exact conditional test (Przyborowski and Wilenski, 1940).
# ----------------------------------------------------------------------------------------------
def conditional_test(N1, n1, N2, n2):
    return stats.binomtest(N1, N1 + N2, n1 / (n1 + n2)).pvalue


def get(month_name):
    r = m[m.month_name == month_name].iloc[0]
    return r.mean_grains_m3, r.days_in_month


comp = []
s_mean, s_days = get("September")
for other in ("March", "August"):
    o_mean, o_days = get(other)
    Ns = [p for p in possible_pairs(s_mean, s_days) if p[1] == s_days][0][0]
    No = [p for p in possible_pairs(o_mean, o_days) if p[1] == o_days][0][0]
    p_full = conditional_test(Ns, s_days, No, o_days)
    # smallest p over every pair that reproduces both means with 20 or more valid days in each month
    p_min = min(conditional_test(a, b, c, d)
                for a, b in possible_pairs(s_mean, s_days, 20) for c, d in possible_pairs(o_mean, o_days, 20))
    comp.append(("September 2023", other, Ns, No, round(p_full, 2), round(p_min, 2)))
comp = pd.DataFrame(comp, columns=["month_a", "month_b", "grains_a_every_day_valid", "grains_b_every_day_valid",
                                   "p_every_day_valid", "smallest_p_with_20_or_more_valid_days"])
comp.to_csv(OUT / "month_comparisons.csv", index=False)
print("\nExact conditional tests:")
print(comp.to_string(index=False))
print("\nReading: under these scenario assumptions, a p-value above 0.05 is a lack of evidence for a difference. It does not show that the two months were equal.")


# ----------------------------------------------------------------------------------------------
# 4. Do the highest months differ from the other months by more than counting error?
#    The same exact test, with September, March and August each set against every other month.
#    Each comparison runs over every pair (grains, valid days) that reproduces the two published
#    means with 20 or more valid days in each month, and the table keeps its smallest and its largest
#    p. A month whose mean no whole count reproduces (February, November) cannot be tested.
#    The test covers counting error only: it says whether two monthly sums of counted grains differ
#    by more than chance on the traverse, under a constant factor and independent Poisson counts.
# ----------------------------------------------------------------------------------------------
HIGH = ("September", "March", "August")
rows = []
for hi in HIGH:
    h_mean, h_days = get(hi)
    for r in m.itertuples():
        if r.month_name in HIGH:
            continue
        ph, po = possible_pairs(h_mean, h_days, 20), possible_pairs(r.mean_grains_m3, r.days_in_month, 20)
        if not ph or not po:
            rows.append((hi, r.month_name, r.mean_grains_m3, len(ph), len(po), None, None)); continue
        ps = [conditional_test(a, b, c, d) for a, b in ph for c, d in po]
        rows.append((hi, r.month_name, r.mean_grains_m3, len(ph), len(po), float(f"{min(ps):.2g}"), float(f"{max(ps):.2g}")))
hl = pd.DataFrame(rows, columns=["high_month", "other_month", "other_published_mean", "pairs_high_month", "pairs_other_month",
                                 "smallest_p", "largest_p"])
lowest5 = list(m.sort_values("mean_grains_m3").month_name[:5])
hl["other_is_one_of_the_five_lowest"] = hl.other_month.isin(lowest5)
hl.to_csv(OUT / "high_against_other_months.csv", index=False)
print("\nSeptember, March and August against every other month (pairs with 20 or more valid days per month):")
print(hl.to_string(index=False))
print("\nThe five lowest months:", ", ".join(lowest5))
print("Largest p of each high month against the five lowest months:",
      "; ".join(f"{h} {hl[(hl.high_month == h) & hl.other_is_one_of_the_five_lowest].largest_p.max():.2g}" for h in HIGH))
