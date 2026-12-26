#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dynamics_l3_experiments.py — L3 后续三实验（D23 阶梯 L3 层扩展）

实验 1（--exp 1）：AI 态区间扫描。以 Cabc_bal033 为锚点，bal × r_e 网格，
  固定 f=8（锚点探针选定值），回答"AI 是一个点还是一个区域"，及边界病态分类。
实验 2（--exp 2）：弱剪枝全图 t100（102,466 神经元）能否实现 AI 态；
  先 500ms 快速验证 → 探针重新标定 → 主仿真 + bal 微调 {0.30,0.33,0.36}。
实验 3（--exp 3）：子图（MB_CA / EB+FB / AL）封闭口径 vs 边界口径的 AI 态检验。

AI 判定（本文件统一）：1 ≤ 均率 ≤ 20 Hz 且 FF(10ms) < 2 且 CV(ISI) 中位 ∈ [0.8, 1.2]。
边界病态分类：rate<1=静默 / rate>20=爆发 / FF≥2=同步（节拍器）/ CV<0.8=规则（漂移主导）/ CV>1.2=阵发。

产物（仅 experiments/<run-id>/）：
  l3_exp1_phase_diagram.csv / l3_exp1_point_*.json
  l3_exp2_t100_*.json（探针+主仿真+bal 微调）/ l3_exp2_raster_sample.csv
  l3_exp3_subgraphs.csv / l3_exp3_{region}_{mode}.json / l3_exp3_raster_{region}_{mode}.csv

用法：
  .venv/bin/python scripts/dynamics_l3_experiments.py --exp 1
  .venv/bin/python scripts/dynamics_l3_experiments.py --exp 2
  .venv/bin/python scripts/dynamics_l3_experiments.py --exp 3
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import dynamics_model as dm
import dynamics_l3 as dl3
import run_runtime as rt

OUT = None

# ---- 实验参数 ----
EXP1 = dict(
    bal_grid=(0.25, 0.30, 0.33, 0.36, 0.40),
    re_grid=(2000.0, 4000.0, 6000.0),
    f_mult=8.0,                 # 锚点 Cabc_bal033 探针选定值
    base_cfg=dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True),
)
EXP2 = dict(
    edges_csv="analysis/pruned_t100/whole_brain_edges.csv",
    nodes_csv="analysis/pruned_t100/active_neurons.csv",
    anchor=dict(bal=0.33, r_med=4000.0, f_mult=8.0),
    probe_rates=(2000.0, 4000.0, 6000.0),
    probe_fmult=(4.0, 8.0),
    bal_finetune=(0.30, 0.33, 0.36),
    quick_T=500.0,              # ms 快速验证
    cfg=dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True),
)
EXP3 = dict(
    regions={"MB_CA": ["MB_CA_L", "MB_CA_R"], "CX_EBFB": ["EB", "FB"], "AL": ["AL_L", "AL_R"]},
    sub_edges="analysis/subgraphs/subgraph_edges.csv",
    sub_nodes="analysis/subgraphs/subgraph_nodes.csv",
    bal=0.33,
    probe_rates=(1000.0, 2000.0, 4000.0, 8000.0),
    probe_fmult=(4.0, 8.0),
    boundary_kappa=1.0,   # r_bg_i = r_base × (1 + kappa × 外部输入突触比)，上限 8×
    boundary_cap=8.0,
    cfg=dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True),
)


def ai_verdict(stats):
    """实验统一 AI 判定 + 病态分类。"""
    r, ff, cv = stats["mean_rate_hz"], stats["fano_factor_10ms"], stats["cv_isi_median"]
    is_ai = bool(1.0 <= r <= 20.0 and ff < 2.0 and 0.8 <= cv <= 1.2)
    if not np.isfinite([r, ff, cv]).all():
        path = "inconclusive(指标不足)"
    elif r < 1.0:
        path = "silent(静默)"
    elif r > 20.0:
        path = "hyper(爆发)"
    elif ff >= 2.0:
        path = "synchronous(同步/节拍器)"
    elif cv < 0.8:
        path = "regular(规则/漂移主导)"
    elif cv > 1.2:
        path = "bursty(阵发)"
    else:
        path = "AI"
    return is_ai, path


def quick_stats(t_ms, idx, nodes, T_an, pc):
    s = dl3.config_stats(t_ms, idx, nodes, T_an, pc, dl3.P3)
    is_ai, path = ai_verdict(s)
    s["ai_exp"] = dict(is_ai=is_ai, pathology=path)
    return s


def fixed_run(net, r_med, f_mult, hetero_bg, rng, T_main, T_discard):
    """固定背景参数跑主仿真（跳过探针），返回 (stats, t_ms, idx)。"""
    net.reset_state()
    net.set_bg(r_med, hetero_bg, rng, dl3.P3["sigma_ln_bg"])
    t0 = time.time()
    t_ms, idx, pc = net.run(T_main, f_mult * net.w_syn, rng, record=True)
    wall = time.time() - t0
    keep = t_ms >= T_discard
    t_an, idx_an = t_ms[keep], idx[keep]
    pc_an = pc[int(round(T_discard / net.dt)):]
    stats = quick_stats(t_an, idx_an, CURRENT_NODES, T_main - T_discard, pc_an)
    stats["wall_time_s"] = round(wall, 1)
    return stats, t_an, idx_an


CURRENT_NODES = None  # fixed_run 内使用（由调用方设置）


def probe_tune(net, hetero_bg, rng, rates, fmults, label):
    """探针网格选背景参数（目标均率几何中点，区间 [1,20]）。"""
    lo, hi = dl3.P3["target_rate_lo"], dl3.P3["target_rate_hi"]
    target = np.sqrt(lo * hi)
    best, best_score, log = None, np.inf, []
    for f in fmults:
        for r_med in rates:
            net.reset_state()
            net.set_bg(r_med, hetero_bg, rng, dl3.P3["sigma_ln_bg"])
            _, _, pc = net.run(dl3.P3["T_discard"] + 300.0, f * net.w_syn, rng, record=False)
            tail = pc[int(round(dl3.P3["T_discard"] / net.dt)):]
            rate = float(tail.sum() / (net.n * (len(tail) * net.dt / 1000.0)))
            log.append(dict(r_med=r_med, f_mult=f, mean_rate_hz=rate))
            print(f"[{label}:probe] r={r_med:.0f} f={f:.0f} -> {rate:.2f} Hz", flush=True)
            if rate >= hi * 3:
                break
            score = abs(np.log10(max(rate, 1e-9) / target)) + (0.0 if lo <= rate <= hi else 1.0)
            if score < best_score:
                best, best_score = (r_med, f), score
    return best, log


# ============================== 实验 1：AI 相图 ==============================


def exp1(run, seeds):
    global CURRENT_NODES
    import dataset_adapter as da
    nodes, edges = da.load_connectome(run, "FAFB")
    CURRENT_NODES = nodes
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        p3 = dict(dl3.P3, seed=seed)
        for bal in EXP1["bal_grid"]:
            cfg = dict(EXP1["base_cfg"], bal_bg=bal)
            net = dl3.L3Net(nodes, edges, cfg, p3)
            for r_med in EXP1["re_grid"]:
                stats, _, _ = fixed_run(net, r_med, EXP1["f_mult"], cfg["hetero_bg"], rng,
                                        dl3.P3["T_main"], dl3.P3["T_discard"])
                tag = f"s{seed}_bal{bal}_re{int(r_med)}"
                stats.update(config=tag, seed=seed, bal=bal, r_med=r_med, f_mult=EXP1["f_mult"])
                (OUT / f"l3_exp1_point_{tag}.json").write_text(
                    json.dumps(stats, indent=2, ensure_ascii=False))
                rows.append(dict(
                    seed=seed, bal=bal, r_med=r_med, mean_rate_hz=stats["mean_rate_hz"],
                    rate_E_hz=stats["rate_E_hz"], rate_I_hz=stats["rate_I_hz"],
                    cv_isi_median=stats["cv_isi_median"], fano_factor_10ms=stats["fano_factor_10ms"],
                    welch_peak_hz=stats["welch_peak_hz"], welch_prom=stats["welch_prom"],
                    is_ai=stats["ai_exp"]["is_ai"], pathology=stats["ai_exp"]["pathology"]))
    run.write_csv("l3_exp1_phase_diagram.csv", pl.DataFrame(rows))


# ============================== 实验 2：t100 弱剪枝全图 ==============================


def exp2(run, seeds):
    global CURRENT_NODES
    p_t100 = dict(dm.P, edges_csv=str(run.input_file(EXP2["edges_csv"])),
                  nodes_csv=str(run.input_file(EXP2["nodes_csv"])),
                  ei_csv=str(run.input_file("analysis/dale/neuron_ei.csv")))
    nodes, edges = dm.load_t500(p_t100)
    CURRENT_NODES = nodes
    summaries = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        p3 = dict(dl3.P3, seed=seed)
        a = EXP2["anchor"]
        net = dl3.L3Net(nodes, edges, dict(EXP2["cfg"], bal_bg=a["bal"]), p3)
        net.reset_state()
        net.set_bg(a["r_med"], True, rng, dl3.P3["sigma_ln_bg"])
        _, _, pc = net.run(EXP2["quick_T"], a["f_mult"] * net.w_syn, rng, record=False)
        tail = pc[int(round(dl3.P3["T_discard"] / net.dt)):]
        qrate = float(tail.sum() / (net.n * (len(tail) * net.dt / 1000.0))) if len(tail) else 0.0
        (r_med, f), plog = probe_tune(net, True, rng, EXP2["probe_rates"], EXP2["probe_fmult"],
                                      f"exp2_s{seed}")
        out = dict(seed=seed, quick_check=dict(T_ms=EXP2["quick_T"], mean_rate_hz=qrate),
                   probe_log=plog, selected=dict(r_med=r_med, f_mult=f), bal_finetune=[])
        for bal in EXP2["bal_finetune"]:
            net = dl3.L3Net(nodes, edges, dict(EXP2["cfg"], bal_bg=bal), p3)
            stats, t_an, idx_an = fixed_run(net, r_med, f, True, rng,
                                            dl3.P3["T_main"], dl3.P3["T_discard"])
            tag = f"s{seed}_bal{bal}"
            stats.update(config=f"t100_{tag}", seed=seed, bal=bal, r_med=r_med, f_mult=f,
                         n_neurons=net.n, nnz=net.nnz)
            (OUT / f"l3_exp2_t100_{tag}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
            out["bal_finetune"].append(dict(
                seed=seed, bal=bal, mean_rate_hz=stats["mean_rate_hz"],
                rate_E_hz=stats["rate_E_hz"], rate_I_hz=stats["rate_I_hz"],
                cv_isi_median=stats["cv_isi_median"], fano_factor_10ms=stats["fano_factor_10ms"],
                welch_peak_hz=stats["welch_peak_hz"], welch_prom=stats["welch_prom"],
                is_ai=stats["ai_exp"]["is_ai"], pathology=stats["ai_exp"]["pathology"],
                wall_time_s=stats["wall_time_s"]))
            if abs(bal - a["bal"]) < 1e-9:
                sm = idx_an < dl3.P3["raster_sample_max_idx"]
                pl.DataFrame({"time_ms": t_an[sm], "neuron_idx": idx_an[sm]}).write_csv(
                    OUT / f"l3_exp2_raster_sample_s{seed}.csv")
        summaries.append(out)
    run.write_json("l3_exp2_summary.json", dict(runs=summaries))


# ============================== 实验 3：子图 AI 态 ==============================


def load_region_graph(all_nodes, all_edges, sn, region_neuropils):
    in_reg = (sn.filter(pl.col("neuropil").is_in(region_neuropils))
              .group_by("root_id").agg(pl.col("in_syn").sum().alias("in_reg")))
    in_tot = sn.group_by("root_id").agg(pl.col("in_syn").sum().alias("in_tot"))
    memb = in_reg.join(in_tot, on="root_id", how="left").with_columns(
        (pl.col("in_reg") / pl.col("in_tot")).alias("frac_in_region"))
    ids = set(memb["root_id"].to_list())
    nodes = all_nodes.filter(pl.col("root_id").is_in(ids)).drop("idx").join(
        memb, on="root_id", how="left").with_columns(
        pl.col("frac_in_region").fill_null(0.0).fill_nan(0.0)).with_row_index("idx")
    e = all_edges.filter(pl.col("pre_root_id").is_in(ids) & pl.col("post_root_id").is_in(ids))
    return nodes, e


def exp3_seed(run, seed):
    global CURRENT_NODES
    import dataset_adapter as da
    all_nodes, all_edges, sn = da.load_connectome(run, "FAFB", regions=True)
    rng = np.random.default_rng(seed)
    p3 = dict(dl3.P3, seed=seed)
    rows = []
    for region, nps in EXP3["regions"].items():
        nodes, edges = load_region_graph(all_nodes, all_edges, sn, nps)
        CURRENT_NODES = nodes
        n_in = float(nodes["frac_in_region"].mean())
        print(f"[exp3:{region}] nodes={nodes.height} edges={edges.height} "
              f"mean_frac_in_region={n_in:.2f}", flush=True)
        for mode in ("closed", "boundary"):
            cfg = dict(EXP3["cfg"], bal_bg=EXP3["bal"])
            net = dl3.L3Net(nodes, edges, cfg, p3)
            # 边界口径：背景按输入侧外部突触比放大（在 set_bg 后乘系数）
            def set_bg_mode(r_med):
                net.set_bg(r_med, cfg["hetero_bg"], rng, dl3.P3["sigma_ln_bg"])
                if mode == "boundary":
                    f = nodes["frac_in_region"].to_numpy()
                    f = np.clip(f, 1.0 / EXP3["boundary_cap"], 1.0)
                    scale = 1.0 + EXP3["boundary_kappa"] * (1.0 - f) / f
                    net.bg_rate_vec = net.bg_rate_vec * np.minimum(scale, EXP3["boundary_cap"])
            # 探针
            lo, hi = dl3.P3["target_rate_lo"], dl3.P3["target_rate_hi"]
            target = np.sqrt(lo * hi)
            best, best_score, plog = None, np.inf, []
            for fm in EXP3["probe_fmult"]:
                for r_med in EXP3["probe_rates"]:
                    net.reset_state(); set_bg_mode(r_med)
                    _, _, pc = net.run(dl3.P3["T_discard"] + 300.0, fm * net.w_syn, rng, record=False)
                    tail = pc[int(round(dl3.P3["T_discard"] / net.dt)):]
                    rate = float(tail.sum() / (net.n * (len(tail) * net.dt / 1000.0)))
                    plog.append(dict(r_med=r_med, f_mult=fm, mean_rate_hz=rate))
                    print(f"[exp3:{region}:{mode}] r={r_med:.0f} f={fm:.0f} -> {rate:.2f} Hz", flush=True)
                    if rate >= hi * 3:
                        break
                    score = abs(np.log10(max(rate, 1e-9) / target)) + (0.0 if lo <= rate <= hi else 1.0)
                    if score < best_score:
                        best, best_score = (r_med, fm), score
            r_med, fm = best
            # 主仿真
            net.reset_state(); set_bg_mode(r_med)
            t0 = time.time()
            t_ms, idx, pc = net.run(dl3.P3["T_main"], fm * net.w_syn, rng, record=True)
            wall = time.time() - t0
            keep = t_ms >= dl3.P3["T_discard"]
            t_an, idx_an = t_ms[keep], idx[keep]
            pc_an = pc[int(round(dl3.P3["T_discard"] / net.dt)):]
            stats = quick_stats(t_an, idx_an, nodes, dl3.P3["T_main"] - dl3.P3["T_discard"], pc_an)
            tag = f"s{seed}_{region}_{mode}"
            stats.update(config=tag, seed=seed, region=region, mode=mode,
                         n_neurons=net.n, n_edges=net.nnz,
                         mean_frac_in_region=n_in, bg=dict(r_med=r_med, f_mult=fm),
                         probe_log=plog, wall_time_s=round(wall, 1))
            (OUT / f"l3_exp3_{tag}.json").write_text(
                json.dumps(stats, indent=2, ensure_ascii=False))
            pl.DataFrame({"time_ms": t_an, "neuron_idx": idx_an}).write_csv(
                OUT / f"l3_exp3_raster_{tag}.csv")
            rows.append(dict(seed=seed, region=region, mode=mode, n_neurons=net.n, n_edges=net.nnz,
                             mean_frac_in_region=round(n_in, 3), r_med=r_med, f_mult=fm,
                             mean_rate_hz=stats["mean_rate_hz"], rate_E_hz=stats["rate_E_hz"],
                             rate_I_hz=stats["rate_I_hz"], cv_isi_median=stats["cv_isi_median"],
                             fano_factor_10ms=stats["fano_factor_10ms"],
                             welch_peak_hz=stats["welch_peak_hz"], welch_prom=stats["welch_prom"],
                             is_ai=stats["ai_exp"]["is_ai"], pathology=stats["ai_exp"]["pathology"]))
            print(f"[exp3:{region}:{mode}] rate={stats['mean_rate_hz']:.2f} "
                  f"CV={stats['cv_isi_median']:.2f} FF={stats['fano_factor_10ms']:.2f} "
                  f"-> {stats['ai_exp']['pathology']}", flush=True)
    df = pl.DataFrame(rows)
    df.write_csv(OUT / f"l3_exp3_subgraphs_s{seed}.csv")
    print(df)


def exp3(run, seeds):
    for seed in seeds:
        exp3_seed(run, seed)


def main():
    global OUT
    import run_runtime as rt
    ap = argparse.ArgumentParser()
    rt.add_run_args(ap)
    ap.add_argument("--exp", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    def execute(run, _):
        global OUT
        if args.dataset != "FAFB":
            raise ValueError("该 E1 扩展入口仅接受 FAFB；跨数据集请使用 dynamics_e3.py")
        OUT = run.out
        {1: exp1, 2: exp2, 3: exp3}[args.exp](run, args.seeds)
    rt.run_main(args, "dynamics_l3_experiments", execute)


if __name__ == "__main__":
    main()
