# -*- coding: utf-8 -*-
"""
STEP 7 · Near-field greenness: when does the low vegetation near the trap green up, and how sure is the month?
=================================================================================================================

What this step answers
    Supplementary Table S5 and Figure S10 compare the Sentinel-2 EVI of the low vegetation within 1 and 2 km of the Hirst trap with
    that of the grass-dominated land at 5-10 km. This step recomputes the phase of each monthly series from the per-date class means
    saved by the notebook, and adds three things the notebook table does not carry:
      1. a guard: a series without a finite, positive amplitude gets no green-up month;
      2. the crossing interval: the last usable month below the midpoint and the first usable month at or above it, with the months
         in between that had fewer than two usable dates;
      3. a matched-date test: the near-field and far-field series are rebuilt from the dates on which BOTH classes were at least half
         cloud-free, so the two series of a comparison rest on the same images.

Input
    data/earth_engine_outputs/near_field/s2_nearfield_per_scene.csv   one row per image date: class mean EVI and cloud-free fraction
    data/earth_engine_outputs/near_field/s2_nearfield_phase.csv       phase table written by the notebook (for the cross-check)
Output (in results/step7/)
    table_s5_with_crossing_intervals.csv   phase of each series with its crossing interval (Table S5)
    nearfield_matched_dates.csv            matched-date test: dates in common, crossing intervals and amplitudes of each pair
    nearfield_monthly_medians.csv          the monthly medians behind both tables, with the number of dates in each month

Rules (Supplementary Text S4)
    A class value is kept on a date when at least half of the class pixels are cloud-free. A monthly median needs two such dates.
    Minimum: the lowest monthly median of July-December. Maximum: the highest median after it. Green-up month: the first month after
    the minimum at or above the minimum plus half the amplitude (the 50% rule of the MCD12Q2 definitions; Gray et al., 2022).

How to run
    python steps/step7_nearfield_phase.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NF = ROOT / "data" / "earth_engine_outputs" / "near_field"
OUT = ROOT / "results" / "step7"
OUT.mkdir(parents=True, exist_ok=True)
MIN_FRACTION = 0.5       # share of the class pixels that must be cloud-free on a date
MIN_DATES = 2            # dates needed for a monthly median
MIN_MONTHS = 6           # usable months needed for the phase metrics
FAR = "far_5_10km_grass"
NEAR = ["near_1km_lowveg", "near_2km_lowveg", "near_2km_turflike", "near_2km_seasonal"]   # 'turflike' is the low-amplitude subset
LABEL = {FAR: "grass-dominated land, 5-10 km", "near_1km_lowveg": "low vegetation within 1 km", "near_2km_lowveg": "low vegetation within 2 km",
         "near_2km_turflike": "within 2 km, low amplitude", "near_2km_seasonal": "within 2 km, seasonal"}


def months_of(py):
    y = int(py[:4]); return [f"{y}-{m:02d}" for m in range(7, 13)] + [f"{y + 1}-{m:02d}" for m in range(1, 7)]


def monthly(scenes, cls, keep=None):
    """usable monthly medians of one class; `keep` restricts the dates (matched-date test)"""
    ok = scenes[(scenes[cls + "_frac"] >= MIN_FRACTION) & scenes[cls].notna()]
    if keep is not None:
        ok = ok[ok.date.isin(keep)]
    g = ok.groupby("month")[cls].agg(["median", "count"])
    return g["median"].where(g["count"] >= MIN_DATES).dropna().round(4), g["count"]


def phase(series, py):
    """phase of one monthly series (usable months only), with the guard and the crossing interval"""
    ms = [m for m in months_of(py) if m in series.index]; v = np.array([series[m] for m in ms], dtype=float)
    if len(v) < MIN_MONTHS:
        return None
    pre = [j for j, m in enumerate(ms) if m in months_of(py)[:6]]
    if not pre:
        return None
    i_min = min(pre, key=lambda j: v[j]); later = list(range(i_min + 1, len(v)))
    if not later:
        return None
    i_max = max(later, key=lambda j: v[j]); amp = float(v[i_max] - v[i_min])
    out = {"n_months": len(v), "month_min": ms[i_min], "evi_min": round(float(v[i_min]), 3), "month_max": ms[i_max],
           "evi_max": round(float(v[i_max]), 3), "amplitude": round(amp, 3), "greenup_month_midpoint": None, "last_usable_month_below": None,
           "months_without_two_dates_in_interval": "", "interval_months": None, "maximum_at_last_usable_month": i_max == len(v) - 1}
    if not np.isfinite(amp) or amp <= 0:          # guard: a flat or falling series has no green-up
        return out
    mid = v[i_min] + 0.5 * amp
    j_up = next(j for j in later if v[j] >= mid)
    allm = months_of(py); a, b = allm.index(ms[j_up - 1]), allm.index(ms[j_up])
    out.update({"greenup_month_midpoint": ms[j_up], "last_usable_month_below": ms[j_up - 1],
                "months_without_two_dates_in_interval": " ".join(allm[a + 1:b]), "interval_months": b - a})
    return out


scenes = pd.read_csv(NF / "s2_nearfield_per_scene.csv", parse_dates=["date"])
if scenes.duplicated(["pollen_year", "date"]).any():
    raise RuntimeError("near-field file: duplicated (pollen year, date) rows")
rows, matched, med = [], [], []
for py, sc in scenes.groupby("pollen_year"):
    allm = months_of(py)
    ph = {k: phase(monthly(sc, k)[0], py) for k in [FAR] + NEAR}
    for k in [FAR] + NEAR:
        s_all, n_all = monthly(sc, k)
        med += [{"pollen_year": py, "series": "all usable dates", "compared_with": "", "class": k, "month": m, "dates": int(n_all[m]),
                 "monthly_median_evi": float(s_all[m]) if m in s_all.index else None} for m in allm if m in n_all.index]
    for k in [FAR] + NEAR:
        if ph[k] is None:
            continue
        r = {"pollen_year": py, "class": k, "label": LABEL[k], **ph[k]}
        if ph[FAR] and ph[k]["greenup_month_midpoint"] and ph[FAR]["greenup_month_midpoint"]:
            r["greenup_shift_months_vs_far"] = allm.index(ph[k]["greenup_month_midpoint"]) - allm.index(ph[FAR]["greenup_month_midpoint"])
        rows.append(r)
    # matched dates: each near class against the far class on the dates both were at least half cloud-free
    for k in NEAR:
        both = sc[(sc[k + "_frac"] >= MIN_FRACTION) & (sc[FAR + "_frac"] >= MIN_FRACTION) & sc[k].notna() & sc[FAR].notna()].date
        a, b = phase(monthly(sc, k, both)[0], py), phase(monthly(sc, FAR, both)[0], py)
        for cls in (k, FAR):
            s_m, n_m = monthly(sc, cls, both)
            med += [{"pollen_year": py, "series": "matched dates", "compared_with": FAR if cls == k else k, "class": cls, "month": m, "dates": int(n_m[m]),
                     "monthly_median_evi": float(s_m[m]) if m in s_m.index else None} for m in allm if m in n_m.index]
        if not a or not b:
            continue
        sh = (allm.index(a["greenup_month_midpoint"]) - allm.index(b["greenup_month_midpoint"])) if a["greenup_month_midpoint"] and b["greenup_month_midpoint"] else None
        matched.append({"pollen_year": py, "class": k, "label": LABEL[k], "matched_dates": len(both), "usable_months": a["n_months"],
                        "near_interval": f'{a["last_usable_month_below"]} -> {a["greenup_month_midpoint"]}', "near_amplitude": a["amplitude"],
                        "far_interval": f'{b["last_usable_month_below"]} -> {b["greenup_month_midpoint"]}', "far_amplitude": b["amplitude"],
                        "greenup_shift_months_vs_far": sh})

tab = pd.DataFrame(rows); tab.to_csv(OUT / "table_s5_with_crossing_intervals.csv", index=False)
mt = pd.DataFrame(matched); mt.to_csv(OUT / "nearfield_matched_dates.csv", index=False)
pd.DataFrame(med).to_csv(OUT / "nearfield_monthly_medians.csv", index=False)   # a month without a median had fewer than two usable dates

# cross-check against the phase table of the notebook: every row must be found and equal
nb = pd.read_csv(NF / "s2_nearfield_phase.csv")
chk = tab.merge(nb, on=["pollen_year", "class"], how="outer", suffixes=("", "_nb"), indicator=True, validate="one_to_one")
same = (chk._merge == "both").all() and all((chk[c] == chk[c + "_nb"]).all() for c in ("month_min", "greenup_month_midpoint", "month_max")) \
    and bool((chk.amplitude - chk.amplitude_nb).abs().max() < 0.0015)

pd.set_option("display.width", 220)
print("Phase of each series, with the crossing interval (Table S5):")
print(tab[["pollen_year", "label", "n_months", "month_min", "last_usable_month_below", "greenup_month_midpoint",
           "months_without_two_dates_in_interval", "month_max", "amplitude", "greenup_shift_months_vs_far"]].to_string(index=False))
print("\nMatched-date test (near-field class against the 5-10 km grass on the same image dates):")
print(mt.to_string(index=False))
print(f"\nCheck against the notebook table: {len(chk)} series, all matched and equal: {same}")
print(f"Amplitudes: {tab.amplitude.min():.3f} to {tab.amplitude.max():.3f} EVI (all positive: {bool((tab.amplitude > 0).all())})")
print(f"Earliest shift against the 5-10 km grass: table {int(tab.greenup_shift_months_vs_far.min())}, matched dates {int(mt.greenup_shift_months_vs_far.min())} month(s)")
if not same:
    raise RuntimeError("step 7 does not reproduce the phase table of the notebook")
