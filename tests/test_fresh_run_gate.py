# -*- coding: utf-8 -*-
"""
Tests of the fresh-run gate of run_all.py
=========================================

run_all.py must never report a number that this run did not compute. These five scenarios copy the repository to a
temporary folder, damage the copy in one way and check the status and the exit code that run_all.py returns.

    A  no input data, but an old step-1 output is present      -> every step SKIPPED, every number NOT RUN, exit code 1
    B  no input data and no results folder                     -> the same, without a crash
    C  one date changed in the notebook table read by step 2   -> step 2 FAILED, step 8 SKIPPED, exit code 1
    D  one printed value changed in expected_values.csv        -> that number DIFFERENT, exit code 1
    E  the health file absent                                  -> exit code 1; with --partial, exit code 0 and a PARTIAL label

How to run (from the repository folder; a complete run of run_all.py must have been made once, for scenario A):
    python tests/test_fresh_run_gate.py
"""
import shutil, subprocess, sys, tempfile
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def copy_repo(dst, data=True):
    dst.mkdir(parents=True)
    for name in ("run_all.py", "expected_values.csv"):
        shutil.copy(ROOT / name, dst / name)
    shutil.copytree(ROOT / "steps", dst / "steps")
    if data:
        shutil.copytree(ROOT / "data", dst / "data", ignore=shutil.ignore_patterns("maps"))


def run(folder, *args):
    r = subprocess.run([sys.executable, "run_all.py", *args], cwd=folder, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


results = []
def expect(name, condition):
    results.append((name, bool(condition)))
    print(("PASS  " if condition else "FAIL  ") + name)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)

    a = tmp / "A"; copy_repo(a, data=False)
    if (ROOT / "results" / "step1").is_dir():
        shutil.copytree(ROOT / "results" / "step1", a / "results" / "step1")
    code, out = run(a)
    expect("A  stale step-1 output, no inputs: exit code 1, nothing reported as reproduced",
           code == 1 and "0 of " in out and "Steps: 0 OK, 0 FAILED" in out and "SKIPPED" in out and not any((a / "results" / "step1").glob("*.csv")))

    b = tmp / "B"; copy_repo(b, data=False)
    code, out = run(b)
    expect("B  empty folder: exit code 1, no crash, CHECKS.csv and MANIFEST.json written",
           code == 1 and "Traceback" not in out and (b / "results" / "CHECKS.csv").is_file() and (b / "results" / "MANIFEST.json").is_file())

    c = tmp / "C"; copy_repo(c)
    f = c / "data" / "earth_engine_outputs" / "environmental_context" / "phenology_metrics_mod13q1.csv"
    d = pd.read_csv(f); i = d[(d["mask"] == "grass") & (d.ring == "buf_10km")].index[3]
    d.loc[i, "peak"] = str((pd.Timestamp(d.loc[i, "peak"]) + pd.Timedelta(days=16)).date()); d.to_csv(f, index=False)
    code, out = run(c)
    expect("C  one notebook date changed: step 2 FAILED, step 8 SKIPPED, exit code 1",
           code == 1 and "FAILED  step2" in out and "SKIPPED step8" in out)

    dd = tmp / "D"; copy_repo(dd)
    e = pd.read_csv(dd / "expected_values.csv", dtype=str, keep_default_na=False)
    e.loc[e.id == "s5_total", "printed"] = "598"; e.to_csv(dd / "expected_values.csv", index=False)
    code, out = run(dd)
    expect("D  one printed value changed: 1 different, exit code 1", code == 1 and "1 different" in out)

    ee = tmp / "E"; copy_repo(ee); shutil.move(str(ee / "data" / "health"), str(ee / "data" / "health_absent"))
    code1, out1 = run(ee); code2, out2 = run(ee, "--partial")
    expect("E  health file absent: exit code 1; with --partial exit code 0 and the PARTIAL label",
           code1 == 1 and code2 == 0 and "RESULT: PARTIAL" in out2 and "SKIPPED step5" in out2)

print(f"\n{sum(ok for _, ok in results)} of {len(results)} gate tests passed")
sys.exit(0 if all(ok for _, ok in results) else 1)
