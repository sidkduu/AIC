#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Threshold-crossing positive control for the criticality assay in paper A.

The main positive control (criticality_positive_control.py) uses avalanches
separated by empty bins.  The connectome-constrained analysis instead uses
threshold-crossing avalanches under sustained background drive.  This script
generates a branching process with immigration, applies the same median
threshold and avalanche extraction, and asks whether the assay recovers the
known branching ratio and a power-law size distribution at sigma = 1.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import dynamics_criticality as dc
import criticality_positive_control as cpc


def binned_with_immigration(sigma, n_avalanches, seed, max_steps, bin_ms, immigration):
    """Branching avalanches plus Poisson background in every 3 ms bin."""
    t_ms = cpc.sim_raster(sigma, n_avalanches, seed, max_steps, bin_ms)
    T_ms = float(t_ms.max() + bin_ms) if len(t_ms) else bin_ms
    act = dc.bin_activity(t_ms, T_ms, bin_ms, 0.0)
    rng = np.random.default_rng(seed + 777)
    return act + rng.poisson(immigration, size=len(act))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0.8, 0.9, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-avalanches", type=int, default=3000)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--bin-ms", type=float, default=3.0)
    ap.add_argument("--immigration", type=float, default=1.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    rows = []
    t0 = time.time()
    for sigma in args.sigmas:
        for seed in args.seeds:
            act = binned_with_immigration(
                sigma, args.n_avalanches, seed, args.max_steps,
                args.bin_ms, args.immigration,
            )
            thr = float(np.quantile(act, 0.5))
            sizes, durations = dc.avalanches(act, thr)
            fit = dc.plfit(sizes, min_tail=50) if len(sizes) >= 200 else dict(insufficient=True)
            br = dc.branching_sigma(act, np.zeros(len(act), dtype=bool), 100, 0)
            rows.append(dict(
                sigma=sigma, seed=seed, n_avalanches=len(sizes),
                threshold=thr, mean_activity=float(np.mean(act)),
                alpha=fit.get("alpha"), xmin=fit.get("xmin"),
                n_tail=fit.get("n_tail"), verdict=fit.get("verdict", "insufficient"),
                p_exp=fit.get("p_exp"), p_lognorm=fit.get("p_lognorm"),
                sigma_fit=br["sigma"], r2=br["r2"], shuffle_q95=br["shuffle_q95"],
            ))
            print(rows[-1], flush=True)

    df = pl.DataFrame(rows)
    df.write_csv(out / "summary.csv")
    agg = (df.group_by("sigma").agg(
        pl.len().alias("n_runs"),
        (pl.col("verdict") == "PL_favored").sum().alias("n_pl_favored"),
        pl.col("alpha").mean().alias("alpha_mean"),
        pl.col("sigma_fit").mean().alias("sigma_fit_mean"),
        pl.col("sigma_fit").std().alias("sigma_fit_sd"),
        pl.col("n_tail").mean().alias("n_tail_mean"),
    ).sort("sigma"))
    agg.write_csv(out / "summary_by_sigma.csv")
    manifest = dict(
        run_id=out.name,
        entry="criticality_threshold_positive_control",
        status="completed",
        started_at=started,
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        command=["criticality_threshold_positive_control.py", "--out", str(out)],
        parameters=vars(args),
        wall_time_s=round(time.time() - t0, 2),
        outputs=["summary.csv", "summary_by_sigma.csv"],
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(agg)


if __name__ == "__main__":
    main()
