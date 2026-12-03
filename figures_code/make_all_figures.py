# -*- coding: utf-8 -*-
"""Draw every figure of the manuscript (1-5) and of the Supplement (S1-S10) from the files in data/.
Output: results/figures/ (PNG, PDF and SVG of each figure).
How to run (from the repository folder):  python figures_code/make_all_figures.py
Figure 2 is laid out as HTML and photographed by a headless browser, so it needs the Python package playwright and its Chromium
(python -m playwright install chromium). If they are missing, Figure 2 is skipped and the others are drawn."""
import os, sys, subprocess, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CODE = ROOT / "figures_code"; D = ROOT / "data"; M = D / "maps"; J = D / "figures" / "figure_data.json"
OUT = ROOT / "results" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
env = dict(os.environ, NEARFIELD_DIR=str(D / "earth_engine_outputs" / "near_field"))

JOBS = [
    ("Figure 1", ["make_figure1_study_area.py", M / "natural_earth", M / "ibge_pr", M / "rasters",
                  M / "municipal_tables" / "table_s1_areas_by_code.csv", M / "municipal_tables" / "table_s1_groups_all_years.csv",
                  D / "stations" / "inmet_83842_monthly_1980_2021.csv", J, OUT]),
    ("Figure 2", ["make_figure2_analytical_design.py", OUT]),
    ("Figure 3", ["make_figure3_three_campaigns.py", J, OUT]),
    ("Figure 4", ["make_figure4_landscape_change.py", J, M / "rasters", M / "municipal_tables" / "table_s1_groups_all_years.csv", OUT]),
    ("Figure 5", ["make_figure5_pollen_and_admissions.py", OUT]),
    ("Figure S1", ["make_figureS1_sites.py", M / "rasters", M / "august_images", OUT]),
    ("Figures S2-S10", ["make_supplementary_figures_S2_S10.py", J, OUT, "all", D / "figures" / "roni_1980_2025.csv"]),
]
failed = []
for name, args in JOBS:
    print(f"--> {name} ...", flush=True)
    r = subprocess.run([sys.executable, str(CODE / args[0]), *map(str, args[1:])], cwd=CODE, env=env, capture_output=True, text=True)
    if r.returncode == 0:
        print(f"    done")
    else:
        failed.append(name); print(f"    FAILED (last lines below)\n" + "\n".join(r.stderr.strip().splitlines()[-4:]))
print(f"\nFigures written to {OUT}" + (f"; failed: {', '.join(failed)}" if failed else "; all figures drawn"))
