# -*- coding: utf-8 -*-
"""
STEP 5 · Monthly hospital admissions for asthma of Curitiba residents, August 2023 to July 2024
===============================================================================================

What this step answers
    The number of asthma admissions in each month, the rate per 100,000 residents and its exact 95% interval, and the
    months with the most and the fewest admissions. It also places the month of most admissions next to the month of the
    largest reported monthly mean grass pollen concentration. The comparison is descriptive: the twelve monthly values of
    one annual cycle were not used to estimate an association, because one cycle cannot separate pollen from shared
    seasonality and other triggers. The intervals are exact Poisson intervals of each monthly count. They describe the
    count, not sampling error of a population survey. Counts are admissions, not persons.

Input
    data/health/asthma_admissions_curitiba_monthly_2023_2024.csv
        Monthly counts (an aggregate; the row-level file stays at the Federal University of Parana). They were extracted
        from the SIH/SUS reduced AIH files with health_extraction/SIH_curitiba_extraction_r28.R (see that script).
    data/pollen/poaceae_hirst_2023_2024_monthly_means.csv

Output (in results/step5/)
    admissions_rates.csv

How to run
    python steps/step5_hospital_admissions.py

Definitions (manuscript Methods)
    Outcome: principal diagnosis of asthma (ICD-10 J45) or status asthmaticus (J46) (World Health Organization, 2016).
    Rate per 100,000 = 100,000 x admissions / population, with the 2022 Census population of 1,773,718 (IBGE, 2022).
    Exact 95% interval of a count: Garwood (1936).
    SIH/SUS counts publicly funded admissions only (Bittencourt et al., 2006).
"""
from pathlib import Path
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "step5"
OUT.mkdir(parents=True, exist_ok=True)
POPULATION = 1_773_718          # Curitiba, 2022 Census (IBGE)

adm = pd.read_csv(ROOT / "data" / "health" / "asthma_admissions_curitiba_monthly_2023_2024.csv")
# checks on the aggregate: twelve distinct consecutive months (August 2023 to July 2024) and whole, non-negative counts
EXPECTED_MONTHS = [str(m) for m in pd.period_range("2023-08", "2024-07", freq="M")]
if list(adm.year_month) != EXPECTED_MONTHS:
    raise RuntimeError(f"admissions file: expected the twelve months {EXPECTED_MONTHS[0]} to {EXPECTED_MONTHS[-1]} once each and in order, "
                       f"found {list(adm.year_month)}")
_n = pd.to_numeric(adm.admissions_J45_J46, errors="coerce")
if _n.isna().any() or (_n < 0).any() or (_n != _n.round()).any():
    raise RuntimeError("admissions file: counts must be whole, non-negative numbers")
adm["admissions_J45_J46"] = _n.astype(int)
n = adm.admissions_J45_J46
lo = pd.Series(stats.chi2.ppf(0.025, 2 * n.clip(lower=1)) / 2, index=n.index).where(n > 0, 0.0)   # the exact lower limit of a zero count is 0
hi = stats.chi2.ppf(0.975, 2 * n + 2) / 2
adm["rate_per_100k"] = (1e5 * n / POPULATION).round(2)
adm["exact95_low"] = (1e5 * lo / POPULATION).round(2)
adm["exact95_high"] = (1e5 * hi / POPULATION).round(2)
adm.drop(columns="source").to_csv(OUT / "admissions_rates.csv", index=False)

print(adm.drop(columns="source").to_string(index=False))
top, low = adm.loc[n.idxmax()], adm.loc[n.idxmin()]
print(f"\nTotal: {n.sum()} asthma admissions")
print(f"Most:   {top.year_month}, {top.admissions_J45_J46} admissions, {top.rate_per_100k:.1f} per 100,000 (95% CI {top.exact95_low:.1f}-{top.exact95_high:.1f})")
print(f"Fewest: {low.year_month}, {low.admissions_J45_J46} admissions, {low.rate_per_100k:.1f} per 100,000 (95% CI {low.exact95_low:.1f}-{low.exact95_high:.1f})")

pol = pd.read_csv(ROOT / "data" / "pollen" / "poaceae_hirst_2023_2024_monthly_means.csv")
p = pol.loc[pol.mean_grains_m3.idxmax()]
print(f"Largest reported monthly mean Poaceae concentration: {p.month_name} {p.year}, {p.mean_grains_m3} grains m-3")
