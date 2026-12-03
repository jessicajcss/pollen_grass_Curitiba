# -*- coding: utf-8 -*-
"""
STEP 3 · How much grass-dominated land was left around the samplers, 1985-2024?
================================================================================

What this step answers
    The share of grassland, pasture and mosaic of uses (the grass-dominated classes) and of urban area inside rings of
    1, 2, 5, 10 and 25 km around each sampler and in the 10-25 km annulus, in 1985 and 2024; the decline; the part of the
    decline that happened before 2000; the same without mosaic of uses; and the largest class transitions within 5 km.

Inputs (in data/earth_engine_outputs/environmental_context/, written by notebooks/Phase1_environmental_context.ipynb)
    mapbiomas_fractions_<site>_<ring>.csv           yearly class areas (ha) in each ring, MapBiomas Collection 11, 30 m
    mapbiomas_transitions_<site>_5km_1985_2024.csv  hectares that moved from one class to another within 5 km
    (CP_rooftop_2018_2324 = Hirst site at the Centro Politecnico; HC_terrace_1981_82 = Durham site at the Hospital de Clinicas)

Outputs (in results/step3/)
    grass_and_urban_shares.csv, largest_transitions_5km.csv

How to run
    python steps/step3_land_cover_change.py

Definitions (manuscript Methods; Supplementary Text S4)
    Grass-dominated classes: MapBiomas grassland (12), pasture (15) and mosaic of uses (21); urban area: class 24.
    Rings: Earth Engine buffers drawn within 1 m of the true circle (Google, n.d.-a).
    Decline (%) = 100 x (share 1985 - share 2024) / share 1985.
    Share of the loss before 2000 (%) = 100 x (share 1985 - share 2000) / (share 1985 - share 2024).
    Sources: Souza et al. (2020); MapBiomas (2026a, 2026b).
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EE = ROOT / "data" / "earth_engine_outputs" / "environmental_context"
OUT = ROOT / "results" / "step3"
OUT.mkdir(parents=True, exist_ok=True)

SITES = {"CP_rooftop_2018_2324": "Centro Politecnico (Hirst site)", "HC_terrace_1981_82": "Hospital de Clinicas (Durham site)"}
RINGS = ["buf_1km", "buf_2km", "buf_5km", "buf_10km", "buf_25km", "ann_10_25km"]

rows = []
for code, label in SITES.items():
    for ring in RINGS:
        f = EE / f"mapbiomas_fractions_{code}_{ring}.csv"
        d = pd.read_csv(f)
        # checks on the input: one row per year 1985-2024, a constant ring area, and class areas that add up to the ring area
        if list(d.year) != list(range(1985, 2025)):
            raise RuntimeError(f"{f.name}: expected one row for each year 1985-2024")
        if (d.total_ha.max() - d.total_ha.min()) > 1e-6 * d.total_ha.max():
            raise RuntimeError(f"{f.name}: the ring area changes between years")
        class_sum = d[[c for c in d.columns if c.startswith("class_") and c.endswith("_ha")]].sum(axis=1)
        if ((class_sum - d.total_ha).abs() > 0.001 * d.total_ha).any():
            raise RuntimeError(f"{f.name}: class areas do not add up to the ring area within 0.1%")
        if (d.herbaceous_12_15_21 - d.grassland_12 - d.pasture_15 - d.mosaic_21).abs().max() > 0.01:
            raise RuntimeError(f"{f.name}: grass-dominated area differs from the sum of classes 12, 15 and 21")
        d = d.set_index("year")
        for name, col in (("grassland + pasture + mosaic of uses", "herbaceous_12_15_21"),
                          ("grassland + pasture (without mosaic of uses)", "herbaceous_12_15"),
                          ("urban area", "urban_24")):
            share = 100 * d[col] / d["total_ha"]
            s85, s00, s24 = share.loc[1985], share.loc[2000], share.loc[2024]
            loss = s85 - s24
            rows.append({"site": label, "ring": ring, "ring_area_ha": round(d.loc[2024, "total_ha"]),
                         "classes": name, "share_1985_pct": round(s85, 2), "share_2000_pct": round(s00, 2),
                         "share_2024_pct": round(s24, 2),
                         "decline_pct": round(100 * loss / s85, 1) if name != "urban area" and s85 > 0 else None,
                         "share_of_loss_before_2000_pct": round(100 * (s85 - s00) / loss, 1) if name != "urban area" and loss > 0 else None})
tab = pd.DataFrame(rows)
tab.to_csv(OUT / "grass_and_urban_shares.csv", index=False)

pd.set_option("display.width", 220)
show = tab[tab.ring.isin(["buf_5km", "buf_10km", "ann_10_25km"])]
print("Shares of the land in each ring (%):")
print(show.drop(columns=["share_2000_pct"]).to_string(index=False))

trans = []
for code, label in SITES.items():
    t = pd.read_csv(EE / f"mapbiomas_transitions_{code}_5km_1985_2024.csv")
    if t.duplicated(["from_code", "to_code"]).any() or not (t.area_ha >= 0).all():
        raise RuntimeError(f"transitions of {code}: duplicated class pairs or negative areas")
    ring_ha = pd.read_csv(EE / f"mapbiomas_fractions_{code}_buf_5km.csv").total_ha.iloc[0]
    if abs(t.area_ha.sum() - ring_ha) > 0.001 * ring_ha:
        raise RuntimeError(f"transitions of {code}: areas add up to {t.area_ha.sum():.1f} ha, the 5 km ring has {ring_ha:.1f} ha")
    changed = t[t.from_code != t.to_code]
    trans.append(changed.sort_values("area_ha", ascending=False).head(8).assign(site=label))
    print(f"\n{label}, 5 km ring: {changed.area_ha.sum():.0f} ha changed class between 1985 and 2024; largest transitions:")
    print(changed.sort_values("area_ha", ascending=False).head(3)[["from", "to", "area_ha"]].round(0).to_string(index=False))
pd.concat(trans).to_csv(OUT / "largest_transitions_5km.csv", index=False)
