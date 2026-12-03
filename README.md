# Airborne grass pollen in Curitiba: code and data to reproduce the study

This folder holds the code, the data and a step-by-step guide behind the manuscript *Airborne grass pollen seasonality in subtropical Curitiba, Brazil* (Godoi et al.) and its Supplement. The archived inputs permit reproduction of the reported summaries: the numbers listed in `expected_values.csv`, the tables and the figures. Rebuilding the source observations and the satellite, station and hospital datasets has separate requirements, given below.

The repository is at <https://github.com/jessicajcss/pollen_grass_Curitiba>.

**New to the subject?** Open `TUTORIAL.html` in any web browser. It explains every idea of the study in short chapters, with pictures and worked examples, and tells you which file does what.

---

## Three ways to use this folder

| You want to… | Time | You need | Do this |
|---|---|---|---|
| **Understand** the study | 10 min to 2 h | a web browser | open `TUTORIAL.html` |
| **Check** the numbers and redraw every figure | a few minutes on a laptop (approximate) | Python 3.10 or newer | steps 1 to 4 below |
| **Rebuild** the satellite and station tables from the archives | a few hours | a Google account with Earth Engine access | open the notebooks in `notebooks/` in Google Colab |
| **Rebuild** the hospital counts | a few hours, several GB of downloads | R 4.1 or newer | `health_extraction/SIH_curitiba_extraction_r28.R` |

The notebooks read and write a Google Drive folder named `curitiba_grass_pollen`. If yours has another name, change it at the top of each notebook (`DD`, `ROOT` or `BASE`). Each notebook opens with a cell that says what it does and how to run it.

## Check the numbers

1. Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/).
2. Open a terminal in this folder and install the packages:
   ```
   pip install -r requirements.txt
   ```
3. Run every step and compare the results with the paper:
   ```
   python run_all.py
   ```
   The run starts clean: it removes the outputs of earlier runs, runs steps 1 to 9 and gives each a status (`OK`, `FAILED` or `SKIPPED`). A table then compares each number of `expected_values.csv` with the value recomputed in this run. A number is read only when its step ended `OK`, so an old file cannot pass as a new result. `OK` means the code reproduced the printed number from the archived inputs. It checks the arithmetic of the reported summaries, not the assumptions behind them. The command returns exit code 0 only when every step ran and every number matched. `python run_all.py --partial` accepts steps whose input files are absent and labels the run PARTIAL.

   The run writes `results/CHECKS.csv` (the comparison) and `results/MANIFEST.json` (status and duration of each step, SHA-256 of every input, output and code file and of every file of this folder, Python and package versions). `python tests/test_fresh_run_gate.py` tests the gate itself with five damaged copies of this folder.
4. Draw every figure (manuscript Figures 1 to 5, Supplementary Figures S1 to S10):
   ```
   python figures_code/make_all_figures.py
   ```
   The figures appear in `results/figures/`. Figure 2 is laid out as a web page and photographed by a headless browser, so it also needs `python -m playwright install chromium`.

The numbers were reproduced and the figures drawn with Python 3.13.18, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1, matplotlib 3.11.2 and Pillow 12.3.0, with the Liberation Sans font. `requirements-lock.txt` pins these versions, and `requirements.txt` gives the oldest versions expected to work. Other versions or fonts can move a few pixels in a figure.

## What is in each folder

```
pollen_grass_Curitiba/
├── README.md                  this file
├── TUTORIAL.html              the guide: concepts, methods, worked examples, glossary
├── run_all.py                 runs steps 1–9 afresh and checks the results against the paper
├── expected_values.csv        the numbers printed in the paper that run_all.py checks, with where each is printed
├── requirements.txt           Python packages (oldest versions expected to work)
├── requirements-lock.txt      the exact versions used
├── tests/                     tests of the fresh-run gate of run_all.py
├── steps/                     the local analyses, one question each (no internet needed)
│   ├── step1_pollen_counts.py          grains counted, conversion factor, exact intervals, month comparisons (highest three, and highest against the other months)
│   ├── step2_greenness_phenology.py    green-up, 75% dates, peak, senescence; tests of the rules
│   ├── step3_land_cover_change.py      grass and urban shares around the samplers, 1985–2024
│   ├── step4_station_83842.py          weather of the campaign years at INMET station 83842
│   ├── step5_hospital_admissions.py    monthly asthma admissions, rates and exact intervals
│   ├── step6_table_s2_stations.py      Supplementary Table S2 (night temperature, Curitiba against nearby stations); hot days at station A807
│   ├── step7_nearfield_phase.py        near-field green-up months, their intervals and the matched-date test (Table S5)
│   ├── step8_air_quality_and_figure_data.py   SISAM calendar and month coverage; figure data checked against steps 2, 3 and 5
│   └── step9_native_grid_and_tropomi_support.py   land cover on the native grid; TROPOMI image support; images of Figure S1b–d
├── figures_code/              one script per figure, plus shared style and map helpers
│   └── make_all_figures.py             draws all of them
├── notebooks/                 Google Colab notebooks that read the satellite and station archives
├── health_extraction/         the R script that counted the hospital admissions in the national database
├── data/                      every input the local steps and the figures need (see the table below)
├── LICENSE                    licence of the code (MIT)
├── LICENSE-DATA.md            licence of the authors' tables, figure data, results and texts (CC BY 4.0)
├── licences/                  licences of the fonts embedded in TUTORIAL.html
└── results/                   created when you run the code
```

## Which file produces which part of the paper

| Part of the paper | Produced by | Reads |
|---|---|---|
| Equation 1, the 1.54% coverage, the monthly intervals and tests, Table S3 notes | `steps/step1_pollen_counts.py` | `data/pollen/` |
| Greenness dates (Results, Figure 3D, Figures S3–S4, Table S4, Text S4 tests) | `steps/step2_greenness_phenology.py` | `data/earth_engine_outputs/environmental_context/` |
| Land-cover change (Results, Figure 4, Table S4) | `steps/step3_land_cover_change.py` | same |
| Weather of 1981–1982 at the station (Results, Text S2) | `steps/step4_station_83842.py` | `data/stations/`, `data/figures/figure_data.json` |
| Monthly admissions (Results, Figure 5) | `steps/step5_hospital_admissions.py` | `data/health/` |
| Table S2; sensitivity test of the completeness rule (Text S2); days behind the A807 hot-day counts (Results, Text S4); ERA5-Land minus A807 under both completeness rules (Figure S7, Text S4) | `steps/step6_table_s2_stations.py` | `data/stations/inmet_daily_all_stations.csv`, `data/stations/inmet_daily_all_stations_hours_on_air_temperature.csv`, `data/earth_engine_outputs/environmental_context/era5land_monthly_anomalies_vs_1991_2020.csv` |
| Table S5 with crossing intervals; near field on matched image dates, with the dates in common and the monthly medians of each series (Text S4). The step repeats the phase table of the notebook, stops if a row differs, and gives no green-up month to a series without a positive amplitude | `steps/step7_nearfield_phase.py` | `data/earth_engine_outputs/near_field/` |
| SISAM air-quality calendar and month coverage (Results, Text S4); agreement of the figure data with steps 2, 3 and 5 | `steps/step8_air_quality_and_figure_data.py` | `data/figures/figure_data.json` |
| Ring tables against pixel-area sums on the native grid, ring by ring and year by year; TROPOMI valid Level-3 images per grid cell and month, and the months marked in Figure S9; products of Figure S1b–d (Results, Text S4) | `steps/step9_native_grid_and_tropomi_support.py` | `data/earth_engine_outputs/native_grid_check/`, `data/earth_engine_outputs/environmental_context/`, `data/figures/figure_data.json` |
| Table S1 (municipal land cover) | `notebooks/Land_cover_rasters_and_Table_S1_colab.ipynb` | Earth Engine |
| All environmental tables in `data/earth_engine_outputs/environmental_context/` | `notebooks/Phase1_environmental_context.ipynb` (version 2.4) | Earth Engine, INMET, SISAM |
| Near-field greenness (Figure S10, Table S5) | `notebooks/Sentinel2_nearfield_greenness_colab_r29.ipynb` | Earth Engine |
| Map layers of Figures 1, 4 and S1 | `notebooks/Map_layers_export_colab.ipynb`, `MapBiomas10m_export_colab.ipynb`, `Land_cover_rasters_and_Table_S1_colab.ipynb` | Earth Engine |
| August images of Figure S1b–d (the notebook lists the candidate dates; the image of each campaign was chosen by eye among the cloud-free ones, as Supplementary Text S4 describes) | `notebooks/FigS1_period_imagery_colab.ipynb` | Earth Engine |
| Daily station file for Table S2, with the valid hours counted on each variable | `notebooks/INMET_stations_colab.ipynb` | INMET yearly files |
| Tables of `data/earth_engine_outputs/native_grid_check/`: land-cover areas on the native grid of the collection, TROPOMI valid Level-3 images per grid cell, image identifiers of Figure S1b–d (Text S4) | `notebooks/Land_cover_native_grid_check_colab.ipynb` | Earth Engine |
| Hospital admission counts | `health_extraction/SIH_curitiba_extraction_r28.R` | DATASUS |
| Every figure | `figures_code/make_all_figures.py` | `data/` |

## The data

| Folder | Content | Source |
|---|---|---|
| `data/pollen/` | monthly means of the 2023–2024 Hirst campaign; 2018 monthly means read from Figure 20 of Camargo (2019), with the daily maxima reported there; 1981–1982 half-month deposition read from Figure 6 of Azevedo Junior (2024), which adapts Rosário Filho (1983) | campaign records and the cited reports |
| `data/health/` | monthly counts of asthma admissions (ICD-10 J45 or J46) of Curitiba residents, August 2023 to July 2024 | SIH/SUS (DATASUS, n.d.), extracted on 2 December 2026 |
| `data/earth_engine_outputs/` | the tables written by the Earth Engine notebooks: environmental context, near field and the native-grid check | MapBiomas, MODIS, Sentinel-2, ERA5-Land, CHIRPS, RONI, GIMMS, TROPOMI, SISAM |
| `data/stations/` | daily record of INMET station 83842 (1980–2021) and its monthly table; daily values of INMET automatic stations A807, B806, A819 and A874 (a daily value needs 20 of the 24 hourly values of its own variable), the same file with the hours counted on air temperature (the rule of the environmental-context notebook for station A807; sensitivity test), and the inventory, station headers and provenance log of the notebook run | INMET (n.d.-a, n.d.-b) |
| `data/maps/` | outlines (Natural Earth; IBGE municipal mesh 2024), land-cover rasters, August images and municipal class tables used by the maps | see `data/maps/natural_earth/README_natural_earth.md` and the notebooks |
| `data/figures/` | `figure_data.json` (a fixed copy of every series drawn in the figures; step 8 compares it with the outputs of steps 2, 3 and 5, step 9 compares its TROPOMI series with the support table, and its SHA-256 goes into `results/MANIFEST.json`) and the RONI series 1980–2025 | built from the tables above |

**Not included.** Row-level hospital records are not distributed. Only monthly aggregates are shared, in accordance with institutional data-governance requirements and applicable data-protection law. The daily pollen sheets of the Hirst campaigns and the original table of the 1981–1982 survey are not part of this folder.

## Licences and citation

| Material | Licence |
|---|---|
| Code: `run_all.py`, `steps/`, `figures_code/`, `tests/`, `notebooks/`, `health_extraction/` | MIT License (`LICENSE`) |
| The authors' tables, figure data, results and texts: `data/pollen/`, `data/health/`, `data/earth_engine_outputs/`, `data/figures/`, `expected_values.csv`, `results/`, `README.md`, `TUTORIAL.html` | Creative Commons Attribution 4.0 International (`LICENSE-DATA.md`) |
| Source datasets and the files copied or cut from them: `data/maps/`, `data/stations/` | The terms of each provider (MapBiomas, NASA LP DAAC, Copernicus/ESA, ECMWF, CHIRPS, NOAA, INMET, IBGE, DATASUS). Natural Earth data are in the public domain |
| Fonts embedded in `TUTORIAL.html` (Lexend, Caveat) | SIL Open Font License 1.1 (texts in `licences/`) |

Cite the manuscript and this repository when you use this material.
