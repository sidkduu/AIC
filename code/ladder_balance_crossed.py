#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Run the reduced E1 ladder at the anchor balance (bal_bg=0.33).

The original ladder ran reduced configurations without balanced inhibition and
only added bal=0.33 in the full Cabc configuration.  This script crosses every
reduced configuration with bal=0.33, so that the "conjunction" claim is not
confounded with the background balance knob.
"""
import argparse

import polars as pl

import dynamics_l3 as dl3


REDUCED = ("Ca", "Cb", "Cc", "Cab", "Cac", "Cabc")


def main():
    import run_runtime as rt
    import dataset_adapter as da

    ap = argparse.ArgumentParser()
    rt.add_run_args(ap)
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--configs", nargs="+", default=list(REDUCED), choices=list(dl3.CONFIGS))
    ap.add_argument("--bal", type=float, default=0.33)
    args = ap.parse_args()

    def execute(run, _):
        nodes, edges = da.load_connectome(run, args.dataset)
        p = dict(dl3.P3, out_dir=str(run.out))
        configs = {name: dict(dl3.CONFIGS[name], bal_bg=args.bal) for name in args.configs}
        run.write_json("ladder_bal_configs.json", dict(configs=configs, bal=args.bal))
        rows = []
        for seed in args.seeds:
            ps = dict(p, seed=seed)
            for name, cfg in configs.items():
                stats = dl3.run_config(name, cfg, nodes, edges, ps)
                stats["seed"] = seed
                rows.append(dl3.stats_row(stats))
        run.write_csv("l3_summary.csv", pl.DataFrame(rows))
        run.write_json("l3_summary.json", rows)

    rt.run_main(args, "ladder_balance_crossed", execute)


if __name__ == "__main__":
    main()
