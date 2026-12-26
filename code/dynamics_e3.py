#!/usr/bin/env python
import argparse

import numpy as np
import polars as pl

import dataset_adapter as da
import dynamics_stim_response as dsr
import run_runtime as rt


def intervals(rows, group_columns, metrics):
    output = []
    keys = sorted({tuple(row[k] for k in group_columns) for row in rows})
    for key in keys:
        selected = [r for r in rows if tuple(r[k] for k in group_columns) == key]
        for metric in metrics:
            x = np.array([r[metric] for r in selected], dtype=float)
            x = x[np.isfinite(x)]
            mean = float(x.mean()) if len(x) else np.nan
            ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
            row = dict(zip(group_columns, key))
            row.update(metric=metric, n_seeds=len(selected), n_valid=len(x),
                       effect_mean=mean, effect_ci95_low=mean - ci, effect_ci95_high=mean + ci)
            output.append(row)
    return output


def main():
    ap = argparse.ArgumentParser(description="BANC/MCNS/FAFB 统一 schema 的 E3 配对传播验证")
    rt.add_run_args(ap)
    ap.add_argument("--r-stim", type=float, required=True)
    ap.add_argument("--r-e", type=float, default=dsr.P_ST["r_e"])
    ap.add_argument("--f-mult", type=float, default=dsr.P_ST["f_mult"])
    ap.add_argument("--bal", type=float, default=dsr.P_ST["bal"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()

    def execute(run, _):
        audit = da.audit_dataset(run, args.dataset)
        run.write_json("comparability.json", audit)
        run.write_json("incomparable_items.json", audit["incomparable_items"])
        run.write_json("analysis_gates.json", {
            k: dsr.P_ST[k] for k in ("resp_min_excess", "first_passage_bin_ms",
                                      "first_passage_min_spikes", "first_passage_consecutive_bins",
                                      "recovery_bin_ms", "recovery_rel_tol", "recovery_sustain_ms",
                                      "recovery_noise_floor_hz")})
        if not audit["comparable"]:
            raise rt.Incomparable(f"核心 schema 不可比: {audit['missing']}")
        if args.r_stim <= 0 or args.r_e <= 0 or args.f_mult <= 0:
            raise ValueError("r-stim、r-e 和 f-mult 必须为正")
        if audit["schema"]["regions"]["present"] and not audit["schema"]["regions"]["missing_columns"]:
            _, _, dsr.REGION_NODES = da.load_connectome(run, args.dataset, regions=True)
        else:
            dsr.REGION_NODES = None
        dsr.OUT = run.out
        rows, region_rows, effect_rows = [], [], []
        for seed in args.seeds:
            nodes, graphs, qc = dsr.build_graphs(run, args.dataset, seed)
            run.write_json(f"build_qc_s{seed}.json", qc)
            stim_idx, stim_ids = dsr.pick_stim(nodes)
            if not len(stim_idx):
                raise rt.Incomparable(f"{args.dataset} 感觉传入刺激池为空")
            run.write_csv(f"stim_ids_s{seed}.csv", pl.DataFrame({
                "neuron_idx": stim_idx, "root_id": stim_ids, "seed": seed}))
            p = dict(dsr.P_ST, sim_seed=20240 + seed, r_e=args.r_e,
                     f_mult=args.f_mult, bal=args.bal)
            reference, real = None, None
            for tag, (nd, ed) in graphs.items():
                res = dsr.run_one(tag, nd, ed, stim_idx, args.r_stim, p, reference)
                if tag.startswith("REAL"):
                    real = res
                    reference = {k: res["baseline_qc"][k] for k in ("rate", "cv", "ff")}
                    continue
                effect_rows.extend(dsr.collect_effect_rows(real, res, seed, args.dataset))
                for window in ("early", "late"):
                    a, b = real["windows"][window], res["windows"][window]
                    rows.append(dict(dataset=args.dataset, seed=seed, graph=tag, window=window,
                                     real_excess=a["excess_total"], rg_excess=b["excess_total"],
                                     effect_excess=a["excess_total"] - b["excess_total"],
                                     real_responders=a["n_responders"], rg_responders=b["n_responders"],
                                     effect_responders=a["n_responders"] - b["n_responders"],
                                     real_is_ai=real["baseline_qc"]["is_ai"],
                                     rg_is_ai=res["baseline_qc"]["is_ai"]))
                    for ra in a["regions"]:
                        if ra["view"] == "neuropil" and ra["region"] == "not_comparable":
                            continue
                        rb = next(r for r in b["regions"]
                                  if r["view"] == ra["view"] and r["region"] == ra["region"])
                        region_rows.append(dict(
                            dataset=args.dataset, seed=seed, graph=tag, window=window,
                            view=ra["view"], region=ra["region"],
                            effect_paired_excess=ra["paired_excess"] - rb["paired_excess"],
                            effect_delta_rate=ra["paired_delta_rate"] - rb["paired_delta_rate"],
                            effect_responders=ra["n_responders"] - rb["n_responders"],
                            effect_enrichment=ra["enrichment"] - rb["enrichment"],
                            comparison_level="super_class_fallback" if ra["view"] == "super_class" else "region"))
        run.write_csv("e3_effects.csv", pl.DataFrame(rows))
        run.write_csv("e3_effect_intervals.csv", pl.DataFrame(
            intervals(rows, ["dataset", "window"], ["effect_excess", "effect_responders"])))
        run.write_csv("e3_region_effects.csv", pl.DataFrame(region_rows))
        run.write_csv("e3_region_effect_intervals.csv", pl.DataFrame(
            intervals(region_rows, ["dataset", "view", "region", "window"],
                      ["effect_paired_excess", "effect_delta_rate", "effect_responders"])))
        run.write_csv("paired_effects_by_seed.csv", pl.DataFrame(effect_rows))
        run.write_csv("effect_summary.csv", pl.DataFrame(dsr.effect_intervals(effect_rows)))
    rt.run_main(args, "dynamics_e3", execute)


if __name__ == "__main__":
    main()
