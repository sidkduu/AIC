#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Positive control for the avalanche / branching assay used in E1-criticality.

Generates synthetic branching-process rasters with a known branching ratio sigma,
runs the same binning, avalanche extraction, plfit and branching_sigma functions
used for the connectome-constrained network, and asks whether the assay recovers
criticality at sigma = 1 but not at sigma < 1.

This validates the assay itself; it does not simulate the LIF network.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import dynamics_criticality as dc


def sim_raster(sigma, n_avalanches, seed, max_steps, bin_ms):
    """Galton-Watson branching process; one spike per active unit per time step."""
    rng = np.random.default_rng(seed)
    times = []
    t = 0.0
    for _ in range(n_avalanches):
        active = 1
        step = 0
        while active > 0 and step < max_steps:
            times.extend([t + step * bin_ms] * active)
            active = int(rng.poisson(sigma * active))
            step += 1
        t += (step + 1) * bin_ms
    return np.asarray(times, dtype=float)


def sim_activity(sigma, T, h, seed):
    """A_{t+1} ~ Poisson(sigma A_t + h); h sustains activity."""
    rng = np.random.default_rng(seed)
    a = np.zeros(T, dtype=float)
    a[0] = 10.0
    for t in range(1, T):
        a[t] = rng.poisson(min(sigma * a[t - 1] + h, 1e9))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0.8, 0.9, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--n-avalanches", type=int, default=3000)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--bin-ms", type=float, default=3.0)
    ap.add_argument("--T", type=float, default=4300.0)
    ap.add_argument("--h", type=float, default=0.1)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    rows = []
    t0 = time.time()
    for sigma in args.sigmas:
        for seed in args.seeds:
            t_ms = sim_raster(sigma, args.n_avalanches, seed,
                              args.max_steps, args.bin_ms)
            T_an = float(t_ms.max() + args.bin_ms) if len(t_ms) else args.bin_ms
            act = dc.bin_activity(t_ms, T_an, args.bin_ms, 0.0)
            sizes, _ = dc.avalanches(act, 0.0)
            fit = dc.plfit(sizes, min_tail=50) if len(sizes) >= 200 else dict(insufficient=True)
            a = sim_activity(sigma, int(args.T), args.h, seed + 1000)
            br = dc.branching_sigma(a[300:], n_shuffle=100, seed=0)
            rows.append(dict(
                sigma=sigma, seed=seed, n_avalanches=len(sizes),
                mean_size=float(np.mean(sizes)) if len(sizes) else np.nan,
                max_size=float(np.max(sizes)) if len(sizes) else np.nan,
                alpha=fit.get("alpha"), xmin=fit.get("xmin"), n_tail=fit.get("n_tail"),
                verdict=fit.get("verdict", "insufficient"),
                p_exp=fit.get("p_exp"), p_lognorm=fit.get("p_lognorm"),
                sigma_fit=br["sigma"], r2=br["r2"], shuffle_q95=br["shuffle_q95"]))
            print(rows[-1], flush=True)

    df = pl.DataFrame(rows)
    df.write_csv(out / "summary.csv")
    agg = (df.group_by("sigma").agg(
        pl.len().alias("n_runs"),
        (pl.col("verdict") == "PL_favored").sum().alias("n_pl_favored"),
        pl.col("alpha").mean().alias("alpha_mean"),
        pl.col("sigma_fit").mean().alias("sigma_fit_mean"),
        pl.col("sigma_fit").std().alias("sigma_fit_sd"),
        pl.col("n_tail").mean().alias("n_tail_mean"))
        .sort("sigma"))
    agg.write_csv(out / "summary_by_sigma.csv")
    manifest = dict(
        run_id=out.name, entry="criticality_positive_control", status="completed",
        started_at=started, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        command=["criticality_positive_control.py", "--out", str(out)],
        parameters=vars(args), wall_time_s=round(time.time() - t0, 2),
        outputs=["summary.csv", "summary_by_sigma.csv"])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    print(agg)


if __name__ == "__main__":
    main()
