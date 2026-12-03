# %% [markdown]
# # INMET_stations_colab
# ### The four INMET automatic stations of Supplementary Text S2 and Table S2
#
# **What it does.** Opens the yearly "Dados Históricos" zip files of INMET (INMET, n.d.-b) and keeps A807 (Curitiba), B806 (Colombo), A819 (Castro) and A874 (São Mateus do Sul). Hourly values become daily values when at least 20 of the 24 UTC hours of **that variable** are valid, daily values become monthly and annual values, and the notebook writes the daily file read by `steps/step6_table_s2_stations.py` (Supplementary Table S2) together with a table of how many station-days each variable loses when its own hours are counted.
#
# **How to run.** Google Colab with the yearly zip files in Google Drive; *Runtime → Run all*. No Earth Engine is needed.

# %% [markdown]
# ## 0 · Setup, parameters and provenance log

# %%
import os, io, re, csv, json, glob, time, zipfile, shutil, datetime as dt, unicodedata
import numpy as np, pandas as pd

YEARS = list(range(2003, 2027))                  # PARAMETER: the years to use (A807 starts in 2003); a year without a zip in ZIP_DIR is skipped and listed
INMET_CODES = ("A807", "B806", "A819", "A874")   # PARAMETER: Curitiba and the three comparator stations of Text S2
DOWNLOAD_MISSING = False                         # PARAMETER: True fetches a missing <year>.zip from the INMET portal into ZIP_DIR (100–300 MB each)
URL = "https://portal.inmet.gov.br/uploads/dadoshistoricos/{year}.zip"  # VERIFIED on https://portal.inmet.gov.br/dadoshistoricos; used only when DOWNLOAD_MISSING
INMET_MIN_HOURS = 20                             # PARAMETER: valid hours per UTC day for a daily value
INMET_MIN_DAYS = 25                              # PARAMETER: valid days per month for a monthly value
MIN_DAYS_YEAR = 330                              # PARAMETER: valid days per calendar year for an annual Tmin mean
SENSITIVITY_RULES = [330, 300, 200, 1]           # PARAMETER: alternative minimum days per year for table_s2_sensitivity.csv (1 = any year with data)
ZIP_DIR = None  # PARAMETER: folder with the yearly zips; None = MyDrive/curitiba_grass_pollen/raw/inmet in Colab, ./inmet_zips locally

IN_COLAB = "google.colab" in str(get_ipython()) if "get_ipython" in dir() else False
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive", force_remount=False)
    ROOT = "/content/drive/MyDrive/curitiba_grass_pollen/inmet_colab"   # PARAMETER: output folder in your Drive
    ZIP_DIR = ZIP_DIR or "/content/drive/MyDrive/curitiba_grass_pollen/raw/inmet"   # the zips stay where they are and are read in place
else:
    ROOT = os.path.abspath("inmet_colab_outputs")                # PARAMETER: local output folder
    ZIP_DIR = ZIP_DIR or os.path.abspath("inmet_zips")
for sub in ("derived", "raw_station_csv"):
    os.makedirs(os.path.join(ROOT, sub), exist_ok=True)
os.makedirs(ZIP_DIR, exist_ok=True)
zips_present = sorted(os.path.basename(z) for z in glob.glob(os.path.join(ZIP_DIR, "*.zip")) + glob.glob(os.path.join(ZIP_DIR, "*.ZIP")))
print("outputs ->", ROOT); print("zips in", ZIP_DIR, "->", len(zips_present), "files:", ", ".join(zips_present) or "none")
PROV = os.path.join(ROOT, "provenance_log.csv")

def log_provenance(path, source, identifier, params, status_tag):
    new = not os.path.exists(PROV)
    with open(PROV, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new: w.writerow(["written_utc", "file", "source", "identifier", "parameters", "status"])
        w.writerow([dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), os.path.relpath(path, ROOT), source, identifier, json.dumps(params, ensure_ascii=False, default=str), status_tag])

def save_df(df, name, source, identifier, params, status):
    p = os.path.join(ROOT, "derived", name); df.to_csv(p, index=False, encoding="utf-8"); log_provenance(p, source, identifier, params, status); print("wrote", p, df.shape); return p


# %% [markdown]
# ## 1 · Open each yearly zip in Drive and keep the four stations
#
# The service's zips hold one CSV per station per year, named `INMET_<region>_<UF>_<code>_<name>_<dates>.CSV`. A member is kept
# when its name contains `_<code>_` for one of `INMET_CODES`; it is written to `raw_station_csv/<year>/` (a few hundred kB per
# station-year) so that the raw data of Text S2 stay with the outputs. The zips are read in place and never changed. A year whose
# folder in `raw_station_csv/` already holds files is skipped (delete the folder to re-extract it). A year without a zip is
# listed; with `DOWNLOAD_MISSING = True` it is fetched from the INMET portal into `ZIP_DIR` first (the download is checked to be
# a zip, because the portal answers an HTML page for a missing year, and retried three times).

# %%
def download(url, dest, tries=3, chunk=1 << 20):
    import requests
    for k in range(1, tries + 1):
        try:
            with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "Mozilla/5.0 (research notebook)"}) as r:
                r.raise_for_status()
                with open(dest, "wb") as fh:
                    for part in r.iter_content(chunk_size=chunk):
                        if part: fh.write(part)
            with open(dest, "rb") as fh: magic = fh.read(4)
            if magic[:2] != b"PK": raise ValueError(f"not a zip (first bytes {magic!r}); the portal probably answered with an HTML page")
            return os.path.getsize(dest)
        except Exception as exc:
            print(f"  attempt {k}/{tries} failed for {url}: {exc}"); time.sleep(5 * k)
    return None

def zip_for(year):
    for name in (f"{year}.zip", f"{year}.ZIP"):
        p = os.path.join(ZIP_DIR, name)
        if os.path.exists(p): return p
    return None

inventory = []
for year in YEARS:
    ydir = os.path.join(ROOT, "raw_station_csv", str(year))
    if os.path.isdir(ydir) and (glob.glob(os.path.join(ydir, "*.CSV")) + glob.glob(os.path.join(ydir, "*.csv"))):
        files = sorted(os.listdir(ydir)); inventory.append({"year": year, "zip": "", "zip_MB": np.nan, "members": np.nan, "station_files": len(files), "matched": "; ".join(files), "note": "already extracted (skipped)"}); continue
    zp = zip_for(year)
    if zp is None and DOWNLOAD_MISSING:
        zp = os.path.join(ZIP_DIR, f"{year}.zip"); print(f"{year}: downloading", URL.format(year=year))
        if download(URL.format(year=year), zp) is None: zp = None
    if zp is None:
        inventory.append({"year": year, "zip": "", "zip_MB": np.nan, "members": np.nan, "station_files": 0, "matched": "", "note": f"no {year}.zip in ZIP_DIR"}); continue
    try:
        with zipfile.ZipFile(zp) as z:
            names = z.namelist(); hits = [n for n in names if n.upper().endswith(".CSV") and any(f"_{c}_" in os.path.basename(n).upper() for c in INMET_CODES)]
            os.makedirs(ydir, exist_ok=True)
            for n in hits:
                with open(os.path.join(ydir, os.path.basename(n)), "wb") as fh: fh.write(z.read(n))
        inventory.append({"year": year, "zip": os.path.basename(zp), "zip_MB": round(os.path.getsize(zp) / 2**20, 1), "members": len(names), "station_files": len(hits), "matched": "; ".join(os.path.basename(h) for h in hits), "note": ""})
        print(f"{year}: {len(names)} members, {len(hits)} station files kept")
    except zipfile.BadZipFile as exc:
        inventory.append({"year": year, "zip": os.path.basename(zp), "zip_MB": round(os.path.getsize(zp) / 2**20, 1), "members": np.nan, "station_files": 0, "matched": "", "note": f"bad zip: {exc}"})
inv = pd.DataFrame(inventory); display(inv) if "display" in dir() else print(inv.to_string())
save_df(inv, "inmet_zip_inventory.csv", "INMET Dados Históricos (yearly zips in Drive)", ZIP_DIR, {"years": YEARS, "codes": INMET_CODES}, "FILE (INMET)")
missing = inv[inv.station_files < len(INMET_CODES)][["year", "station_files", "note"]]
if len(missing): print("years with fewer than four station files (no zip, a station not yet founded, or a gap in the service):"); print(missing.to_string(index=False))

# %% [markdown]
# ## 2 · Hourly → daily → monthly → annual, Table S2, and the completeness rule
#
# A daily value of a variable needs `INMET_MIN_HOURS` valid hours **of that variable** in the UTC day: air temperature for the
# daily mean, the hourly maximum for the daily maximum, the hourly minimum for the daily minimum, rainfall for the daily sum and
# relative humidity for its mean. `inmet_hours_per_variable.csv` counts, per station, the days that the hours of air temperature
# alone would have accepted and the hours of the variable reject. A monthly value needs `INMET_MIN_DAYS` days and an annual mean
# `MIN_DAYS_YEAR` days. Daily Tmin is the minimum of the hourly "temperatura mínima na hora anterior".
#
# Table S2. The two stations of a pair are compared on the days both reported a daily Tmin. The difference is Curitiba minus the
# comparator, averaged over the common days of each year with at least `MIN_DAYS_YEAR` such days, then over the years; the SD is
# that of the annual differences (`table_s2_common_days.csv`). `table_s2_recomputed.csv` and `table_s2_sensitivity.csv` keep the
# contrast of annual means computed separately for each station, for the minimum numbers of days per year in `SENSITIVITY_RULES`.

# %%
INMET_VARS = {"precip_mm": ["PRECIPITACAO TOTAL"], "t2m": ["TEMPERATURA DO AR - BULBO SECO", "TEMPERATURA DO AR, BULBO SECO"],
              "tmax_h": ["TEMPERATURA MAXIMA NA HORA ANT"], "tmin_h": ["TEMPERATURA MINIMA NA HORA ANT"], "rh_pct": ["UMIDADE RELATIVA DO AR, HORARIA", "UMIDADE RELATIVA DO AR HORARIA"]}
def _norm(s): return "".join(ch for ch in unicodedata.normalize("NFKD", str(s)) if not unicodedata.combining(ch)).upper().strip()

def parse_inmet_hourly(raw_bytes, source_name=""):
    """One station-year file of the Dados Históricos service -> (hourly DataFrame in UTC, metadata dict); both layouts (2000–2018 and 2019+)."""
    lines = raw_bytes.decode("latin-1").splitlines()
    hdr = next((i for i, ln in enumerate(lines[:25]) if ln.count(";") >= 10), None)
    if hdr is None: raise ValueError(f"{source_name}: no header line")
    meta = {}
    for ln in lines[:hdr]:
        k, _, v = ln.partition(":;")
        if _: meta[_norm(k)] = v.strip()
    def _num(key):
        v = next((meta[k] for k in meta if key in k), None)
        try: return float(str(v).replace(",", "."))
        except (TypeError, ValueError): return None
    meta_out = {"station_code": next((meta[k] for k in meta if "CODIGO" in k), None), "station_name": next((meta[k] for k in meta if "ESTACAO" in k), None),
                "lat": _num("LATITUDE"), "lon": _num("LONGITUDE"), "alt_m": _num("ALTITUDE"), "founded": next((meta[k] for k in meta if "FUNDACAO" in k), None), "source": source_name}
    raw = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), sep=";", dtype=str, keep_default_na=False, engine="python")
    raw = raw.loc[:, [c for c in raw.columns if not str(c).startswith("Unnamed")]]; cols = list(raw.columns)
    date = pd.to_datetime(raw[cols[0]].str.strip().str.replace("/", "-", regex=False), format="%Y-%m-%d", errors="coerce")
    hour = pd.to_numeric(raw[cols[1]].str.extract(r"(\d{1,2})")[0], errors="coerce")
    out = pd.DataFrame({"datetime_utc": date + pd.to_timedelta(hour, unit="h")})
    for std, keys in INMET_VARS.items():
        col = next((c for c in cols[2:] if any(k in _norm(c) for k in keys)), None)
        if col is not None:
            v = pd.to_numeric(raw[col].str.strip().str.replace(",", ".", regex=False), errors="coerce"); out[std] = v.mask(v <= -9999)
    out["station_code"] = meta_out["station_code"]
    return out.dropna(subset=["datetime_utc"]).reset_index(drop=True), meta_out

HOURLY_OF = {"t2m": "t2m", "tmax": "tmax_h", "tmin": "tmin_h", "precip_mm": "precip_mm", "rh_pct": "rh_pct"}   # daily variable -> hourly column
def daily_from_hourly(h):
    """Daily values with the valid hours counted on each variable; n_hours (air temperature) is kept for reference."""
    g = h.groupby(["station_code", h.datetime_utc.dt.floor("D")])
    d = pd.DataFrame({"n_hours": g["t2m"].count(), "t2m": g["t2m"].mean(), "tmax": g["tmax_h"].max(), "tmin": g["tmin_h"].min(), "precip_mm": g["precip_mm"].sum(min_count=1), "rh_pct": g["rh_pct"].mean()})
    for v, hv in HOURLY_OF.items():
        d["n_hours_" + v] = g[hv].count()
        d.loc[d["n_hours_" + v] < INMET_MIN_HOURS, v] = np.nan
    return d.rename_axis(["station_code", "date"]).reset_index()

hourly, metas = [], []
for f in sorted(glob.glob(os.path.join(ROOT, "raw_station_csv", "*", "*.[Cc][Ss][Vv]"))):
    try:
        df, meta = parse_inmet_hourly(open(f, "rb").read(), os.path.relpath(f, ROOT)); meta["year"] = int(os.path.basename(os.path.dirname(f))); hourly.append(df); metas.append(meta)
    except Exception as exc:
        print("not parsed:", f, "->", exc)
assert hourly, "no station files found; run section 1 first"
h = pd.concat(hourly, ignore_index=True).drop_duplicates(["station_code", "datetime_utc"]).sort_values(["station_code", "datetime_utc"])
meta_df = pd.DataFrame(metas)[["station_code", "station_name", "year", "lat", "lon", "alt_m", "founded", "source"]].sort_values(["station_code", "year"])
save_df(meta_df, "inmet_station_metadata.csv", "INMET Dados Históricos (file headers)", ";".join(INMET_CODES), {}, "FILE (INMET)")
STATION_META = {}
for code, grp in meta_df.groupby("station_code"):
    last = grp.dropna(subset=["lat"]).iloc[-1] if grp.lat.notna().any() else grp.iloc[-1]
    STATION_META[code] = {"name": last.station_name, "lat": last.lat, "lon": last.lon, "alt_m": last.alt_m, "founded": last.founded,
                          "coordinate_sets_in_headers": int(grp[["lat", "lon", "alt_m"]].drop_duplicates().shape[0])}
print(pd.DataFrame(STATION_META).T.to_string())
print("NOTE: the headers carry rounded coordinates (A807 -25.43, -49.26/-49.27). The paper uses the INMET catalogue position of 83842/A807, -25.4486111, -49.2305555, 923.5 m (Fritzsons et al., 2023).")

d = daily_from_hourly(h); d["year"] = d.date.dt.year; d["month"] = d.date.dt.month
save_df(d, "inmet_daily_all_stations.csv", "INMET Dados Históricos (yearly zips)", ";".join(INMET_CODES), {"min_hours": INMET_MIN_HOURS, "hours_counted_on": "each variable"}, "FILE (INMET)")
# how many station-days does each variable lose when its own hours are counted, instead of the hours of air temperature?
hv = []
for code, grp in d.groupby("station_code"):
    by_t = grp.n_hours >= INMET_MIN_HOURS
    for v in HOURLY_OF:
        own = grp["n_hours_" + v] >= INMET_MIN_HOURS
        hv.append({"station_code": code, "variable": v, "days_with_20h_air_temperature": int(by_t.sum()), "days_with_20h_of_the_variable": int(own.sum()),
                   "accepted_on_air_temperature_but_not_on_the_variable": int((by_t & ~own).sum()), "accepted_on_the_variable_only": int((~by_t & own).sum())})
hv = pd.DataFrame(hv); print(hv.to_string(index=False))
save_df(hv, "inmet_hours_per_variable.csv", "derived", "section 2", {"min_hours": INMET_MIN_HOURS}, "DERIVED")
m = d.groupby(["station_code", "year", "month"]).agg(n_days=("t2m", "count"), n_days_tmax=("tmax", "count"), n_days_tmin=("tmin", "count"), n_days_precip=("precip_mm", "count"), n_days_rh=("rh_pct", "count"),
                                                     t2m=("t2m", "mean"), tmax=("tmax", "mean"), tmin=("tmin", "mean"), precip_mm=("precip_mm", "sum"), rh_pct=("rh_pct", "mean")).reset_index()
for v, n in (("t2m", "n_days"), ("tmax", "n_days_tmax"), ("tmin", "n_days_tmin"), ("precip_mm", "n_days_precip"), ("rh_pct", "n_days_rh")):
    m.loc[m[n] < INMET_MIN_DAYS, v] = np.nan
save_df(m, "inmet_monthly_by_station.csv", "derived", "section 2", {"min_days_month": INMET_MIN_DAYS}, "DERIVED")
a = d.groupby(["station_code", "year"]).agg(n_days=("tmin", "count"), tmin_mean=("tmin", "mean"), t2m_mean=("t2m", "mean"), tmax_mean=("tmax", "mean")).reset_index()
a["complete"] = a.n_days >= MIN_DAYS_YEAR
save_df(a, "inmet_annual_by_station.csv", "derived", "section 2", {"min_days_year": MIN_DAYS_YEAR}, "DERIVED")
comp = a.pivot(index="station_code", columns="year", values="n_days").fillna(0).astype(int)
save_df(comp.reset_index(), "inmet_completeness_station_year.csv", "derived", "section 2", {"value": "valid days of Tmin per calendar year"}, "DERIVED")
print(comp.to_string())

def contrasts(a, min_days):
    cur = a[(a.station_code == "A807") & (a.n_days >= min_days)].set_index("year"); rows = []
    for code in INMET_CODES[1:]:
        c = a[(a.station_code == code) & (a.n_days >= min_days)].set_index("year"); yrs = sorted(set(cur.index) & set(c.index))
        diff = (cur.loc[yrs, "tmin_mean"] - c.loc[yrs, "tmin_mean"]) if yrs else pd.Series(dtype=float)
        rows.append({"comparator": code, "name": STATION_META.get(code, {}).get("name"), "min_days_year": min_days, "overlapping years": f"{yrs[0]}–{yrs[-1]}" if yrs else "none", "n_years": len(yrs),
                     "years": ",".join(map(str, yrs)), "mean ΔTmin Curitiba − comparator (°C)": round(diff.mean(), 2) if len(yrs) else np.nan,
                     "SD of the annual differences (°C)": round(diff.std(ddof=1), 2) if len(yrs) > 1 else np.nan,
                     "altitude Curitiba − comparator (m)": (STATION_META.get("A807", {}).get("alt_m") or np.nan) - (STATION_META.get(code, {}).get("alt_m") or np.nan)})
    return pd.DataFrame(rows)
def contrasts_common_days(d, min_days):
    """Table S2: Curitiba minus the comparator on the days both stations have a daily Tmin; years with at least min_days such days."""
    w = d.pivot_table(index="date", columns="station_code", values="tmin"); rows = []
    for code in INMET_CODES[1:]:
        if code not in w.columns: continue
        both = w[["A807", code]].dropna(); g = (both["A807"] - both[code]).groupby(both.index.year); n = g.size(); diff = g.mean()[n >= min_days]
        rows.append({"comparator": code, "name": STATION_META.get(code, {}).get("name"), "min_common_days": min_days, "n_years": len(diff), "years": ",".join(map(str, diff.index)),
                     "mean ΔTmin Curitiba − comparator (°C)": round(diff.mean(), 2) if len(diff) else np.nan, "SD of the annual differences (°C)": round(diff.std(ddof=1), 2) if len(diff) > 1 else np.nan,
                     "min (°C)": round(diff.min(), 2) if len(diff) else np.nan, "max (°C)": round(diff.max(), 2) if len(diff) else np.nan,
                     "common days per year": f"{int(n[n >= min_days].min())}–{int(n[n >= min_days].max())}" if len(diff) else ""})
    return pd.DataFrame(rows)
t2c = contrasts_common_days(d, MIN_DAYS_YEAR); print(t2c.to_string(index=False))
save_df(t2c, "table_s2_common_days.csv", "derived", "section 2", {"rule": "mean daily Tmin difference on common days; years with at least min_days common days", "min_days_year": MIN_DAYS_YEAR}, "DERIVED")
t2 = contrasts(a, MIN_DAYS_YEAR); print(t2.drop(columns=["years"]).to_string(index=False))
save_df(t2, "table_s2_recomputed.csv", "derived", "section 2", {"rule": "annual mean of daily Tmin; complete years only; paired differences over the overlap", "min_days_year": MIN_DAYS_YEAR}, "DERIVED")
sens = pd.concat([contrasts(a, r) for r in SENSITIVITY_RULES], ignore_index=True)
save_df(sens, "table_s2_sensitivity.csv", "derived", "section 2", {"rules_min_days_year": SENSITIVITY_RULES}, "DERIVED")
print(sens.drop(columns=["years", "name"]).to_string(index=False))
pre = d[(d.station_code == "A807") & d.month.isin([6, 7, 8])].groupby("year").agg(n_days=("t2m", "count"), t2m_JJA=("t2m", "mean"), tmin_JJA=("tmin", "mean")).reset_index()
pre = pre[pre.n_days >= 80]; save_df(pre, "inmet_A807_preseason_JJA_by_year.csv", "derived", "section 2", {"months": [6, 7, 8], "min_days": 80}, "DERIVED")

