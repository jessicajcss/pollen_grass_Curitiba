# -*- coding: utf-8 -*-
"""
STEP 2 · When does the grass around Curitiba green up, peak and dry out?
========================================================================

What this step answers
    For the grass-dominated 250 m MODIS pixels within 10 km of each sampler, in every pollen year (1 July to 30 June)
    from 2000/01 to 2023/24: the dates of green-up, the two 75% dates, the peak, senescence and dormancy, their
    24-year medians, the dates of the three campaign years, and four tests of the detection rules.

Input (in data/earth_engine_outputs/environmental_context/, written by notebooks/Phase1_environmental_context.ipynb)
    mod13q1_evi_UFPR_grass_buf_10km_2000_2024.csv   mean EVI of the grass pixels within 10 km of the Hirst site
    mod13q1_evi_HC_grass_buf_10km_2000_2024.csv     the same around the Hospital de Clinicas (Durham site)
    phenology_metrics_mod13q1.csv                   the dates computed by the notebook (used here as a check)
    (UFPR = Centro Politecnico, the Hirst site; HC = Hospital de Clinicas, the Durham site)

Outputs (in results/step2/)
    cycles_by_pollen_year.csv     every detected cycle with its dates
    medians_and_campaign_years.csv
    rule_tests.csv                how many first cycles each test moved
    smoothing_window_sensitivity.csv   medians and campaign-year dates with smoothing windows of 5, 7 and 9 composites
    check_against_notebook.csv    cycles matched with the notebook and dates that differ (the step stops if any differs)

How to run
    python steps/step2_greenness_phenology.py

Rules (manuscript Methods; Supplementary Text S4)
    Smoothing: Savitzky-Golay filter, window of 7 composites, polynomial order 2 (Savitzky and Golay, 1964).
    Cycles: stretches between successive minima of the smoothed curve. Amplitude = maximum minus the lower bounding minimum (the base).
    A cycle is kept when its amplitude reaches 0.05 EVI, 35% of the range of that pollen year and 3 times the residual noise,
    its maximum lies inside the stretch and at least 3 composites stand at or above half the amplitude.
    Dates (MCD12Q2 definitions, Gray et al., 2022): first composite at 15% (green-up), 50%, 75% and 90% of the amplitude on the
    rising limb; the peak; the last composite at 90% (senescence, Rojo et al., 2022), 50% and 15% (dormancy) on the falling limb.
    75% of the maximum: first composite on the rising limb at which the curve reaches 75% of the cycle maximum,
    the rule of Khwarahm et al. (2017) for grass flowering.
    A composite with fewer than 10 valid grass pixels is set to missing. A pollen year is analysed when its series starts by
    15 August and ends after 15 May. Each composite is dated by the first day of its 16-day window.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
EE = ROOT / "data" / "earth_engine_outputs" / "environmental_context"
OUT = ROOT / "results" / "step2"
OUT.mkdir(parents=True, exist_ok=True)

MIN_PIX = 10          # composites with fewer valid grass pixels are missing
SNR_MIN = 3.0         # amplitude must exceed 3 x residual noise
SITES = {"UFPR": "Centro Politecnico (Hirst site)", "HC": "Hospital de Clinicas (Durham site)"}
CAMPAIGN_YEARS = ["2017/18", "2018/19", "2023/24"]


def pollen_year(ts):
    """A pollen year runs from 1 July to 30 June: 15 Sep 2023 belongs to 2023/24."""
    ts = pd.Timestamp(ts)
    y = ts.year if ts.month >= 7 else ts.year - 1
    return f"{y}/{str(y + 1)[-2:]}"


def days_since_1_july(dates):
    """Day of the pollen year (0 = 1 July), so that medians can be taken across years."""
    s = pd.to_datetime(pd.Series(list(dates)))
    y0 = s.apply(lambda x: x.year if x.month >= 7 else x.year - 1)
    return (s - pd.to_datetime(y0.astype(str) + "-07-01")).dt.days


def as_date(day):
    return (pd.Timestamp("2001-07-01") + pd.Timedelta(days=int(day))).strftime("%d %b")


def cycles(df, window=7, poly=2, min_amp=0.05, min_amp_frac=0.35, min_len_50=3, base="common"):
    """Detect the greenness cycles of one pollen year and read their dates.
    base="common": one base (the lower bounding minimum) for both limbs, the rule of the paper.
    base="per_limb": each limb measured from its own minimum, as in MCD12Q2 (a test)."""
    d = df.dropna(subset=["evi"]).sort_values("date").reset_index(drop=True)
    if len(d) < window + 2:
        return []
    y = signal.savgol_filter(d["evi"].values, window, poly)      # smoothed curve
    t = d["date"].values
    full_range = float(y.max() - y.min())
    noise = float(np.std(d["evi"].values - y))                   # residual noise of the year
    minima = signal.argrelmin(y, order=3)[0]
    bounds = [0, *minima, len(y) - 1]
    out = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        seg = y[a:b + 1]
        if len(seg) < 5:
            continue
        pk = int(np.argmax(seg))
        if base == "common":
            bL = bR = seg.min()
            amp = seg[pk] - seg.min()
        else:
            bL, bR = seg[:pk + 1].min(), seg[pk:].min()
            amp = seg[pk] - bL
        if amp < max(min_amp, min_amp_frac * full_range, SNR_MIN * noise):
            continue
        if pk in (0, len(seg) - 1):
            continue
        if int((seg >= seg.min() + 0.5 * (seg[pk] - seg.min())).sum()) < min_len_50:
            continue
        ampL, ampR = seg[pk] - bL, seg[pk] - bR

        def rising(frac):
            idx = np.where(seg[:pk + 1] >= bL + frac * ampL)[0]
            return str(t[a + idx[0]])[:10] if len(idx) else None

        def falling(frac):
            idx = np.where(seg[pk:] >= bR + frac * ampR)[0]
            return str(t[a + pk + idx[-1]])[:10] if len(idx) else None

        idx_max = np.where(seg[:pk + 1] >= 0.75 * seg[pk])[0]       # 75% of the maximum (Khwarahm et al., 2017)
        out.append({"cycle_start": str(t[a])[:10], "cycle_end": str(t[b])[:10],
                    "greenup_15": rising(.15), "midgreenup_50": rising(.5), "pct75_of_amplitude": rising(.75),
                    "maturity_90": rising(.9), "peak": str(t[a + pk])[:10], "senescence_90": falling(.9),
                    "midgreendown_50": falling(.5), "dormancy_15": falling(.15),
                    "pct75_of_maximum": str(t[a + idx_max[0]])[:10],
                    "base": round(float(min(bL, bR)), 3), "maximum": round(float(seg[pk]), 3),
                    "base_over_maximum": round(float(min(bL, bR) / seg[pk]), 3),
                    "amplitude": round(float(amp), 3), "residual_sd": round(noise, 4)})
    return out


def by_pollen_year(df, **kw):
    d = df.dropna(subset=["evi"]).copy()
    d["pollen_year"] = d.date.apply(pollen_year)
    rows = []
    for py, seg in d.groupby("pollen_year"):
        y0 = int(py[:4])
        if seg.date.min() > pd.Timestamp(y0, 8, 15) or seg.date.max() < pd.Timestamp(y0 + 1, 5, 15):
            continue
        for c in cycles(seg, **kw):
            rows.append({"pollen_year": py, **c})
    return pd.DataFrame(rows)


def load(site):
    df = pd.read_csv(EE / f"mod13q1_evi_{site}_grass_buf_10km_2000_2024.csv", parse_dates=["date"])
    if df.date.duplicated().any():
        raise RuntimeError(f"{site}: duplicated composite dates in the EVI series")
    if not np.isfinite(pd.to_numeric(df.evi, errors="coerce").dropna()).all():
        raise RuntimeError(f"{site}: non-finite EVI values")
    df.loc[pd.to_numeric(df.n_pix, errors="coerce").fillna(0) < MIN_PIX, "evi"] = np.nan
    return df


def regular_grid(df):
    """Test 3: put the series on the regular 16-day MODIS grid and fill single missing composites by linear interpolation."""
    grid = [pd.Timestamp(y, 1, 1) + pd.Timedelta(days=16 * i) for y in range(2000, 2025) for i in range(23)]
    grid = pd.DataFrame({"date": [g for g in grid if pd.Timestamp("2000-02-18") <= g <= df.date.max()]})
    g = grid.merge(df[["date", "evi"]], on="date", how="left")
    g["evi"] = g.evi.interpolate(limit=2, limit_area="inside")
    return g


DATE_COLS = ["greenup_15", "midgreenup_50", "pct75_of_amplitude", "maturity_90", "peak", "senescence_90",
             "midgreendown_50", "dormancy_15", "pct75_of_maximum"]
all_cycles, summary, tests, smooth = [], [], [], []
for site, label in SITES.items():
    series = load(site)
    cyc = by_pollen_year(series).assign(site=site)
    all_cycles.append(cyc)
    first = cyc.sort_values("cycle_start").drop_duplicates("pollen_year")   # first cycle of each pollen year
    med = {c: as_date(np.median(days_since_1_july(first[c]))) for c in DATE_COLS}
    summary.append({"site": label, "what": "median of 24 pollen years", **med,
                    "base_over_maximum": f"{first.base_over_maximum.median():.3f} "
                                         f"(range {first.base_over_maximum.min():.3f}-{first.base_over_maximum.max():.3f})"})
    for py in CAMPAIGN_YEARS:
        r = first[first.pollen_year == py].iloc[0]
        summary.append({"site": label, "what": f"campaign year {py}",
                        **{c: pd.Timestamp(r[c]).strftime("%d %b %Y") for c in DATE_COLS},
                        "base_over_maximum": f"{r.base_over_maximum:.2f}"})
    later = cyc.groupby("pollen_year").size()
    print(f"{label}: {len(first)} pollen years; years with a later cycle: {', '.join(later[later > 1].index)}")

    # tests of the rules (Supplementary Text S4): how many first cycles moved?
    base_dates = first.set_index("pollen_year")
    for name, alt in (("separate base for each limb (MCD12Q2)", by_pollen_year(series, base="per_limb")),
                      ("amplitude floor of 0.10 EVI", by_pollen_year(series, min_amp=0.10)),
                      ("regular 16-day grid with interpolation", by_pollen_year(regular_grid(series))),
                      ("smoothing window of 5 composites", by_pollen_year(series, window=5)),
                      ("smoothing window of 9 composites", by_pollen_year(series, window=9))):
        alt_first = alt.sort_values("cycle_start").drop_duplicates("pollen_year").set_index("pollen_year")
        common = base_dates.index.intersection(alt_first.index)
        row = {"site": label, "test": name, "first_cycles_compared": len(common),
               "first_cycles_lost": len(base_dates.index.difference(alt_first.index))}
        for c in ("greenup_15", "pct75_of_amplitude", "peak"):
            moved = (pd.to_datetime(alt_first.loc[common, c]) != pd.to_datetime(base_dates.loc[common, c]))
            row[f"{c}_moved"] = int(moved.sum())
            row[f"{c}_median_changed"] = as_date(np.median(days_since_1_july(alt_first[c]))) != med[c]
        tests.append(row)
    # smoothing-window sensitivity: medians and campaign-year dates with 5, 7 and 9 composites
    for w in (5, 7, 9):
        f = by_pollen_year(series, window=w).sort_values("cycle_start").drop_duplicates("pollen_year").set_index("pollen_year")
        row = {"site": label, "window_composites": w, "window_days": 16 * w,
               **{f"median_{c}": as_date(np.median(days_since_1_july(f[c]))) for c in ("greenup_15", "pct75_of_maximum", "pct75_of_amplitude", "peak")}}
        for py in CAMPAIGN_YEARS:
            row[f"{py}_greenup_15"] = pd.Timestamp(f.loc[py, "greenup_15"]).strftime("%d %b %Y")
            row[f"{py}_peak"] = pd.Timestamp(f.loc[py, "peak"]).strftime("%d %b %Y")
        smooth.append(row)

cyc = pd.concat(all_cycles, ignore_index=True)
cyc.to_csv(OUT / "cycles_by_pollen_year.csv", index=False)
summ = pd.DataFrame(summary)
summ.to_csv(OUT / "medians_and_campaign_years.csv", index=False)
tst = pd.DataFrame(tests)
tst.to_csv(OUT / "rule_tests.csv", index=False)
smo = pd.DataFrame(smooth)
smo.to_csv(OUT / "smoothing_window_sensitivity.csv", index=False)

pd.set_option("display.width", 220)
print("\nMedians and campaign years (first cycle of each pollen year):")
print(summ[["site", "what", "greenup_15", "pct75_of_maximum", "pct75_of_amplitude", "peak", "senescence_90",
            "dormancy_15", "base_over_maximum"]].to_string(index=False))
print("\nTests of the rules:")
print(tst.to_string(index=False))
print("\nSmoothing-window sensitivity (7 composites is the window of the paper):")
print(smo.to_string(index=False))

# ------------------------------------------------------------------------------------------------------------------
# Check against the dates written by the Earth Engine notebook.
# This check repeats the notebook's algorithm on the same input series. Agreement shows that the two implementations
# compute the same dates. It is not an independent validation of the dates against flowering or field observations.
# A disagreement stops the step with an error, so run_all.py records the step as FAILED.
# ------------------------------------------------------------------------------------------------------------------
nb = pd.read_csv(EE / "phenology_metrics_mod13q1.csv")
nb = nb[(nb["mask"] == "grass") & (nb.ring == "buf_10km")]
# the notebook column onset_75pct_Khwarahm holds the date at 75% of the AMPLITUDE (Khwarahm et al. used 75% of the maximum)
nb = nb.rename(columns={"onset_75pct_Khwarahm": "pct75_of_amplitude"})
KEYS = ["site", "pollen_year", "cycle_start"]
COLS = ("greenup_15", "pct75_of_amplitude", "peak", "senescence_90", "dormancy_15")
problems = []
if set(cyc.site) != set(SITES) or set(nb.site) != set(SITES):
    problems.append(f"sites differ: here {sorted(set(cyc.site))}, notebook {sorted(set(nb.site))}, expected {sorted(SITES)}")
for name, tab in (("this step", cyc), ("the notebook", nb)):
    dup = int(tab.duplicated(KEYS).sum())
    if dup:
        problems.append(f"{dup} duplicated (site, pollen year, cycle start) keys in {name}")
m = cyc.merge(nb, on=KEYS, how="outer", suffixes=("", "_nb"), indicator=True)
unmatched = m[m["_merge"] != "both"]
both = m[m["_merge"] == "both"]
differ = {}
for c in COLS:
    a, b = pd.to_datetime(both[c], errors="coerce"), pd.to_datetime(both[c + "_nb"], errors="coerce")
    # a date missing on both sides counts as agreement; a date missing on one side only counts as a difference
    differ[c] = int((~((a == b) | (a.isna() & b.isna()))).sum())
    one_sided = int((a.isna() ^ b.isna()).sum())
    if one_sided:
        problems.append(f"{c}: {one_sided} cycles with a date on one side only")
if len(both) == 0:
    problems.append("no cycle matched between this step and the notebook")
if len(unmatched):
    problems.append(f"{len(unmatched)} cycles found on one side only")
if any(differ.values()):
    problems.append(f"dates differ: {differ}")
if not (len(cyc) == len(nb) == len(both)):
    problems.append(f"cycle counts differ: here {len(cyc)}, notebook {len(nb)}, matched {len(both)}")
print(f"\nCheck against the notebook: {len(both)} cycles matched, {int((m['_merge'] == 'left_only').sum())} only here, "
      f"{int((m['_merge'] == 'right_only').sum())} only in the notebook; dates that differ per metric: {differ}")
pd.DataFrame([{"cycles_here": len(cyc), "cycles_notebook": len(nb), "cycles_matched": len(both), **{f"differ_{c}": n for c, n in differ.items()},
               "identical": not problems}]).to_csv(OUT / "check_against_notebook.csv", index=False)
if problems:
    if len(unmatched):
        print(unmatched[KEYS + ["_merge"]].to_string(index=False))
    raise RuntimeError("step 2 does not reproduce the notebook dates: " + "; ".join(problems))
print("Identical: True (same algorithm, same inputs; not an independent ecological validation)")
