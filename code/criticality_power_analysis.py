#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Detection power of the threshold-avalanche assay at the biological sample size.

The main positive controls (criticality_positive_control.py and
criticality_threshold_positive_control.py) use 3,000 synthetic avalanches per
run, with several hundred tail observations.  The connectome-constrained runs
contain only ~310-360 avalanches (median tail ~90).  This script asks whether
the same assay would still detect a known critical branching process when the
synthetic raster is subsampled to the biological sample size.

Design:
  * generate the threshold-crossing branching raster (immigration = 1) exactly
    as in criticality_threshold_positive_control.py;
  * extract avalanche sizes with the same median threshold;
  * for each target number of avalanches, draw random subsets (without
    replacement) and run the unchanged dc.plfit();
  * report the fraction of draws classified PL_favored, PL_rejected or
    inconclusive, and the fitted alpha / tail size.

This is a power/sensitivity analysis of the assay, not a new biological run.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import dynamics_criticality as dc
import criticality_threshold_positive_control as ctp

TARGETS_DEFAULT = [100, 200, 300, 330, 350, 500, 1000, 2000, 3000]
DRAWS_PER_SEED = 3


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigmas", nargs="+", type=float, default=[0.8, 0.9, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=list(range(20)))
    ap.add_argument("--n-avalanches", type=int, default=3000)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--bin-ms", type=float, default=3.0)
    ap.add_argument("--immigration", type=float, default=1.0)
    ap.add_argument("--targets", nargs="+", type=int, default=TARGETS_DEFAULT)
    ap.add_argument("--draws", type=int, default=DRAWS_PER_SEED)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")
    t0 = time.time()

    draws = []
    for sigma in args.sigmas:
        for seed in args.seeds:
            act = ctp.binned_with_immigration(
                sigma, args.n_avalanches, seed, args.max_steps,
                args.bin_ms, args.immigration,
            )
            thr = float(np.quantile(act, 0.5))
            sizes, _ = dc.avalanches(act, thr)
            n_source = len(sizes)
            for n_target in args.targets:
                if n_source < n_target:
                    draws.append(dict(
                        sigma=sigma, seed=seed, n_target=n_target,
                        n_source=n_source, draw=-1, n_avalanches=None,
                        n_tail=None, alpha=None, verdict="insufficient_source",
                        p_exp=None, p_lognorm=None,
                    ))
                    continue
                for d in range(args.draws):
                    rng = np.random.default_rng(
                        seed * 100_000 + n_target * 100 + d
                    )
                    idx = rng.choice(n_source, size=n_target, replace=False)
                    fit = dc.plfit(sizes[idx], min_tail=50)
                    draws.append(dict(
                        sigma=sigma, seed=seed, n_target=n_target,
                        n_source=n_source, draw=d,
                        n_avalanches=n_target,
                        n_tail=fit.get("n_tail"),
                        alpha=fit.get("alpha"),
                        verdict=fit.get("verdict", "insufficient"),
                        p_exp=fit.get("p_exp"),
                        p_lognorm=fit.get("p_lognorm"),
                    ))
            print(f"sigma={sigma} seed={seed} n_source={n_source}", flush=True)

    df = pl.DataFrame(draws)
    df.write_csv(out / "draws.csv")

    rows = []
    for (sigma, n_target) in sorted({(r["sigma"], r["n_target"]) for r in draws}):
        sub = [r for r in draws
               if r["sigma"] == sigma and r["n_target"] == n_target]
        fitted = [r for r in sub if r["verdict"] not in
                  ("insufficient_source", "insufficient")]
        n_fav = sum(r["verdict"] == "PL_favored" for r in fitted)
        n_rej = sum(r["verdict"] == "PL_rejected" for r in fitted)
        n_inc = sum(r["verdict"] == "inconclusive" for r in fitted)
        alphas = [r["alpha"] for r in fitted if r["alpha"] is not None]
        tails = [r["n_tail"] for r in fitted if r["n_tail"] is not None]
        rows.append(dict(
            sigma=sigma, n_target=n_target, n_draws=len(sub),
            n_fitted=len(fitted), n_pl_favored=n_fav, n_rejected=n_rej,
            n_inconclusive=n_inc,
            power_pl=round(n_fav / len(fitted), 4) if fitted else None,
            alpha_mean=round(float(np.mean(alphas)), 4) if alphas else None,
            n_tail_median=float(np.median(tails)) if tails else None,
        ))
    agg = pl.DataFrame(rows).sort(["sigma", "n_target"])
    agg.write_csv(out / "summary.csv")

    manifest = dict(
        run_id=out.name,
        entry="criticality_power_analysis",
        status="completed",
        started_at=started,
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        command=["criticality_power_analysis.py", "--out", str(out)],
        parameters=vars(args),
        wall_time_s=round(time.time() - t0, 2),
        outputs=["summary.csv", "draws.csv"],
        note=("Subsampling analysis of the threshold-crossing positive control. "
              "It estimates assay detection probability at the biological "
              "sample size; it is not a new biological experiment."),
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(agg)


if __name__ == "__main__":
    main()
