#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Reclassify existing E1 cells under alternative asynchronous-irregular gates.

No simulations are run.  The script reads the frozen per-cell tables and
applies the base, loose, strict and single-criterion gates used in paper A.
"""
import argparse
import json
import time
from pathlib import Path

import polars as pl

ROOT = Path("/home/DATA/ConnetAnalys/AIC")
E1 = ROOT / "experiments" / "AIC-E1-analysis-20261101"
E1F = ROOT / "experiments" / "AIC-E1-followups-analysis-20261101"

SCENARIOS = {
    "base": dict(rate_lo=1.0, rate_hi=20.0, ff_hi=2.0, cv_lo=0.8, cv_hi=1.2),
    "loose": dict(rate_lo=1.0, rate_hi=30.0, ff_hi=3.0, cv_lo=0.7, cv_hi=1.3),
    "strict": dict(rate_lo=2.0, rate_hi=15.0, ff_hi=1.5, cv_lo=0.85, cv_hi=1.15),
    "rate_only": dict(rate_lo=1.0, rate_hi=20.0, ff_hi=1e9, cv_lo=0.0, cv_hi=1e9),
    "cv_only": dict(rate_lo=0.0, rate_hi=1e9, ff_hi=1e9, cv_lo=0.8, cv_hi=1.2),
    "ff_only": dict(rate_lo=0.0, rate_hi=1e9, ff_hi=2.0, cv_lo=0.0, cv_hi=1e9),
}


def classify(df: pl.DataFrame, s: dict) -> pl.Series:
    return (
        (df["mean_rate_hz"] >= s["rate_lo"])
        & (df["mean_rate_hz"] <= s["rate_hi"])
        & (df["fano_factor_10ms"] < s["ff_hi"])
        & (df["cv_isi_median"] >= s["cv_lo"])
        & (df["cv_isi_median"] <= s["cv_hi"])
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "experiments" / "AIC-A-supp-20261202" / "gate_sensitivity"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ladder = pl.read_csv(E1 / "cell_table.csv")
    phase = pl.read_csv(E1F / "exp1_cells.csv")
    coverage = pl.read_csv(E1F / "exp2_cells.csv")
    regions = pl.read_csv(E1F / "exp3_cells.csv")

    rows = []
    for name, df in [("ladder", ladder), ("phase", phase),
                     ("coverage", coverage), ("regions", regions)]:
        for scen, s in SCENARIOS.items():
            c = classify(df, s)
            if name == "ladder":
                full = df.filter(pl.col("config") == "Cabc_bal033")
                reduced = df.filter(pl.col("config") != "Cabc_bal033")
                rows.append(dict(table=name, scenario=scen,
                                 n_ai=int(classify(full, s).sum()), n_total=full.height,
                                 group="full", n_reduced_ai=int(classify(reduced, s).sum()),
                                 n_reduced=reduced.height))
            elif name == "phase":
                d = df.with_columns(c.alias("x"))
                cells = d.group_by(["bal", "r_med"]).agg(pl.col("x").sum().alias("n"))
                rows.append(dict(table=name, scenario=scen,
                                 n_ai=int(c.sum()), n_total=df.height,
                                 group="cells_ge_1_of_3", n_reduced_ai=int((cells["n"] > 0).sum()),
                                 n_reduced=cells.height))
            elif name == "coverage":
                rows.append(dict(table=name, scenario=scen,
                                 n_ai=int(c.sum()), n_total=df.height,
                                 group="all", n_reduced_ai=None, n_reduced=None))
            else:
                rows.append(dict(table=name, scenario=scen,
                                 n_ai=int(c.sum()), n_total=df.height,
                                 group="all", n_reduced_ai=None, n_reduced=None))

    df = pl.DataFrame(rows)
    df.write_csv(out / "summary.csv")
    manifest = dict(
        run_id=out.name,
        entry="gate_sensitivity",
        status="completed",
        started_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        command=["gate_sensitivity.py", "--out", str(out)],
        parameters={"scenarios": SCENARIOS},
        outputs=["summary.csv"],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(df)


if __name__ == "__main__":
    main()
