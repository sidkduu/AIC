#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""带 Dale 符号的 L0/L1 模型与 L3 共享脉冲统计。

所有输入由统一 dataset adapter 从显式只读 input-root 加载；输出由 run runtime
限定到本论文 experiments/<run-id>。旧 L2 流程及其实验结果不作为入口或对照。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import scipy.sparse.csgraph as csg

# ============================== 参数（集中管理） ==============================

P = dict(
    edges_csv=None,
    nodes_csv=None,
    ei_csv=None,
    out_dir=None,

    # ---- 权重口径：w = sign × f(syn_count)，f = identity(raw) 或 log1p(log) ----
    weight_variants=("raw", "log"),

    # ---- L0 线性谱 ----
    l0_k=200,               # 最大模特征值个数（不收敛时降级 50）
    l0_k_fallback=50,
    l0_ncv=800,             # ARPACK Lanczos 向量数（大 ncv 换收敛速度）

    # ---- L1 速率模型：tau_m dx/dt = -x + g_gain * W phi(x) + I_ext ----
    l1_tau_m=20.0,          # ms，与 LIF 膜时间常数一致（Shiu: t_mbr=20ms）
    l1_dt=1.0,              # ms，RK4 步长
    l1_T=2000.0,            # ms 总时长（100 个膜时间常数）
    l1_rho_targets=(0.95, 1.05),  # 增益归一化目标谱半径（亚临界 / 超临界对照；超临界仅 tanh）
    l1_stim_t0=500.0,       # ms 刺激开始
    l1_stim_dur=100.0,      # ms 刺激持续
    l1_stim_amp=1.0,        # 外驱幅度（x 动态范围量级）
    l1_stim_n=100,          # 刺激神经元数
    l1_resp_thr=0.05,       # 响应判定阈值 |x|（基线为 0）
    l1_n_traj=100,          # 轨迹抽样神经元数（按 super_class 分层）
    l1_seed=0,

    # ---- L2 均一 LIF（Shiu et al. 2024, Nature 634:210-219，官方仓库 model.py 参数表） ----
    # 来源: https://github.com/philshiu/Drosophila_brain_model/blob/main/model.py
    lif_v0=-52.0,           # mV 静息电位   (Kakaria & de Bivort 2017)
    lif_vrst=-52.0,         # mV 复位电位   (同上)
    lif_vth=-45.0,          # mV 阈值       (同上)
    lif_tmbr=20.0,          # ms 膜时间常数 (同上：C*R = .002uF * 10Mohm)
    lif_tau_syn=5.0,        # ms 突触电流指数衰减 (Jürgensen et al. 2021)
    lif_trfc=2.2,           # ms 不应期     (Lazar et al. 2021, eLife.62362)
    lif_tdly=1.8,           # ms 突触延迟   (Paul et al. 2015)
    lif_wsyn=0.275,         # mV/突触 每突触权重（Shiu 唯一自由参数）
    lif_dt=0.1,             # ms 积分步长（Brian2 默认；线性精确积分）
    lif_T_probe=300.0,      # ms 调参探针时长
    lif_T_main=1300.0,      # ms 正式仿真（前 300ms 弃去，分析 1000ms）
    lif_T_discard=300.0,    # ms 弃去的初始瞬态（背景驱动从静息起振 ~150ms 才稳态）
    # 背景 Poisson 驱动调参网格（r_bg Hz × 权重倍数 f_bg，w_bg = f_bg * w_syn，作用于 g）
    lif_bg_rates=(200.0, 1000.0, 3000.0),
    lif_bg_fmult=(1.0, 4.0, 8.0),
    lif_target_rate_lo=1.0,   # Hz 生理区间下限
    lif_target_rate_hi=20.0,  # Hz 生理区间上限
    lif_seed=0,
)

# ============================== 数据加载 ==============================


def load_t500(p=P):
    """加载 t500 核心图 + Dale 符号，返回节点表与 pair 级带符号边表。

    边权约定：w = sign_physio(pre) × syn_count（源文件已 pair 级，无自突触）。
    调质(sign=0)与缺注解神经元的出边权重为 0：保留在表中，建矩阵时剔除
    （与 Shiu 一致：仅 ±1 进入快速权重；调质全为 GPCR 慢调制，见 DALE 报告 §2.3）。
    """
    edges = pl.read_csv(
        p["edges_csv"],
        schema_overrides={"pre_root_id": pl.Utf8, "post_root_id": pl.Utf8},
        columns=["pre_root_id", "post_root_id", "syn_count"],
    )
    nodes = pl.read_csv(p["nodes_csv"], schema_overrides={"root_id": pl.Utf8})
    ei = pl.read_csv(p["ei_csv"], schema_overrides={"pre_root_id": pl.Utf8}).select(
        ["pre_root_id", "sign_physio", "nt_type"]
    )

    # 节点顺序固定为 active_neurons.csv 行序，idx = 行号
    nodes = nodes.with_row_index("idx")
    nodes = nodes.join(
        ei, left_on="root_id", right_on="pre_root_id", how="left"
    ).with_columns(pl.col("sign_physio").fill_null(0))  # 23 个无注解神经元 → 0

    edges = edges.join(
        ei.select(["pre_root_id", "sign_physio"]), on="pre_root_id", how="left"
    ).with_columns(pl.col("sign_physio").fill_null(0))

    return nodes, edges


def build_W(nodes, edges, variant="raw"):
    """构造 CSR 邻接矩阵 W[post, pre] = sign × f(syn_count)。剔除 sign=0 的边。"""
    id2idx = {r: i for i, r in enumerate(nodes["root_id"].to_list())}
    sign = edges["sign_physio"].to_numpy()
    cnt = edges["syn_count"].to_numpy().astype(np.float64)
    keep = sign != 0
    pre = [r for r, k in zip(edges["pre_root_id"].to_list(), keep) if k]
    post = [r for r, k in zip(edges["post_root_id"].to_list(), keep) if k]
    f = (lambda c: c) if variant == "raw" else np.log1p
    w = sign[keep].astype(np.float64) * f(cnt[keep])
    rows = np.fromiter((id2idx[r] for r in post), dtype=np.int32, count=len(post))
    cols = np.fromiter((id2idx[r] for r in pre), dtype=np.int32, count=len(pre))
    n = nodes.height
    W = sp.csr_matrix((w, (rows, cols)), shape=(n, n))
    W.sum_duplicates()
    return W


def qc_W(W, name):
    assert W.shape[0] == W.shape[1], "W 非方阵"
    assert np.isfinite(W.data).all(), f"{name} 含非有限值"
    return dict(variant=name, n=int(W.shape[0]), nnz=int(W.nnz),
                w_min=float(W.data.min()), w_max=float(W.data.max()))


# ============================== L0 线性谱 ==============================


def run_L0(nodes, edges, p=P):
    out = Path(p["out_dir"])
    results, spectra = {}, []

    for variant in p["weight_variants"]:
        t0 = time.time()
        W = build_W(nodes, edges, variant)
        qc = qc_W(W, variant)
        # 行和（每神经元净输入权重，E/I 平衡检验）
        rs = np.asarray(W.sum(axis=1)).ravel()
        qc.update(
            row_sum_mean=float(rs.mean()), row_sum_std=float(rs.std()),
            row_sum_q05=float(np.quantile(rs, 0.05)),
            row_sum_q50=float(np.quantile(rs, 0.50)),
            row_sum_q95=float(np.quantile(rs, 0.95)),
            row_sum_frac_neg=float((rs < 0).mean()),
        )

        # 前 k 个最大模特征值（ARPACK；非对称 → 复特征值）
        k = p["l0_k"]
        ncv = min(W.shape[0], p["l0_ncv"])
        try:
            vals = sla.eigs(W, k=k, which="LM", ncv=ncv, return_eigenvectors=False)
            converged, k_used = True, k
        except sla.ArpackNoConvergence as e:
            vals = np.asarray(e.eigenvalues)
            converged = False
            if len(vals) < p["l0_k_fallback"]:
                vals = sla.eigs(W, k=p["l0_k_fallback"], which="LM",
                                ncv=min(W.shape[0], 6 * p["l0_k_fallback"]),
                                return_eigenvectors=False)
            k_used = len(vals)
        order = np.argsort(-np.abs(vals))
        vals = vals[order]
        qc.update(
            eigs_converged=bool(converged), k_used=int(k_used),
            spectral_radius=float(np.abs(vals[0])),
            max_real=float(vals.real.max()),
            n_real_part_gt1=int((vals.real > 1.0).sum()),
            eig_wall_s=round(time.time() - t0, 1),
        )
        results[variant] = qc
        spectra.append(pl.DataFrame({
            "variant": variant, "rank": np.arange(1, len(vals) + 1),
            "real": vals.real, "imag": vals.imag, "abs": np.abs(vals),
        }))
        if variant == "raw":
            pl.DataFrame({"idx": np.arange(len(rs)), "row_sum_signed": rs}).write_csv(out / "row_sums.csv")
        print(f"[L0:{variant}] nnz={W.nnz} rho={qc['spectral_radius']:.3f} "
              f"maxRe={qc['max_real']:.3f} conv={converged} ({qc['eig_wall_s']}s)", flush=True)

    pl.concat(spectra).write_csv(out / "eigen_spectrum.csv")
    (out / "l0_stats.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    return results


# ============================== L1 速率模型 ==============================


def phi(x, kind):
    return np.tanh(x) if kind == "tanh" else np.maximum(x, 0.0)


def integrate(Wg, kind, p=P, stim=None, x0=None, record_idx=None, track_from=None):
    """RK4 积分 tau_m dx/dt = -x + Wg phi(x) + I。

    stim: (indices, t0, t1, amp) 或 None；x0: 初始向量（默认 0）；
    record_idx: 记录这些神经元的完整轨迹；
    track_from: 若给时间 ms，从该时刻起对全网络在线追踪 max|x| 与其时刻。
    返回 (t, rec, x_final, amp, t_peak)。
    """
    n = Wg.shape[0]
    dt, T, tau = p["l1_dt"], p["l1_T"], p["l1_tau_m"]
    steps = int(round(T / dt))
    x = np.zeros(n) if x0 is None else x0.copy()
    rec = np.zeros((steps, len(record_idx))) if record_idx is not None else None
    amp = np.zeros(n)
    t_peak = np.full(n, np.nan)
    I = np.zeros(n)

    def rhs(xx, II):
        return (-xx + Wg @ phi(xx, kind) + II) / tau

    for s in range(steps):
        t = s * dt
        I.fill(0.0)
        if stim is not None:
            idx, t0, t1, ampI = stim
            if t0 <= t < t1:
                I[idx] = ampI
        k1 = rhs(x, I)
        k2 = rhs(x + 0.5 * dt * k1, I)
        k3 = rhs(x + 0.5 * dt * k2, I)
        k4 = rhs(x + dt * k3, I)
        x += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        if rec is not None:
            rec[s] = x[record_idx]
        if track_from is not None and t >= track_from:
            m = np.abs(x) > amp
            amp[m] = np.abs(x[m])
            t_peak[m] = t
    if not np.isfinite(x).all():
        bad = int((~np.isfinite(x)).sum())
        print(f"  [warn] L1({kind}) 积分发散: {bad} 个非有限值（记录为 inf 上限）")
    return (np.arange(steps) * dt, rec, x, amp, t_peak)


def pick_stim_neurons(nodes, p=P):
    """刺激集（感觉/视叶输入节点）：优先真感觉传入（sensory & afferent），
    次选 visual_projection，最后按 total_syn 取 optic 顶部。返回 (idx, pool_name)。"""
    aff = nodes.filter((pl.col("super_class") == "sensory") & (pl.col("flow") == "afferent"))
    pool = "sensory_afferent"
    if aff.height < 20:
        aff = nodes.filter(pl.col("super_class") == "visual_projection")
        pool = "visual_projection"
    if aff.height < 20:
        aff = nodes.filter(pl.col("super_class") == "optic")
        pool = "optic_top_by_syn"
    aff = aff.sort("total_syn", descending=True)
    return aff["idx"].to_numpy()[: p["l1_stim_n"]], pool


def pick_traj_neurons(nodes, p=P):
    """按 super_class 比例分层抽 l1_n_traj 个神经元。"""
    rng = np.random.default_rng(p["l1_seed"])
    counts = nodes.group_by("super_class").len()
    total = nodes.height
    picks = []
    for row in counts.iter_rows(named=True):
        k = max(1, int(round(p["l1_n_traj"] * row["len"] / total)))
        pool = nodes.filter(pl.col("super_class") == row["super_class"])["idx"].to_numpy()
        picks.append(rng.choice(pool, size=min(k, len(pool)), replace=False))
    idx = np.concatenate(picks)
    return idx[: p["l1_n_traj"]] if len(idx) > p["l1_n_traj"] else idx


def run_L1(nodes, edges, p=P):
    out = Path(p["out_dir"])
    l0 = json.loads((out / "l0_stats.json").read_text())
    stim_idx, stim_pool = pick_stim_neurons(nodes, p)
    traj_idx = pick_traj_neurons(nodes, p)
    stim = (stim_idx, p["l1_stim_t0"], p["l1_stim_t0"] + p["l1_stim_dur"], p["l1_stim_amp"])
    rng = np.random.default_rng(p["l1_seed"] + 7)

    # 传播深度的图距离在 raw 拓扑上算（两变体同拓扑，仅权重不同）。
    # 注意 W[post,pre] 约定 → 有向最短路须用转置（pre→post 方向）。
    W0 = build_W(nodes, edges, "raw")
    dist_mat = csg.shortest_path((W0.T != 0).astype(np.int8), directed=True, indices=stim_idx)
    dist_all = dist_mat.min(axis=0)

    # 增益档：(标签, 增益)。rho* 档按谱半径归一；re1.05 档按 maxRe 归一 ——
    # 谱由复特征值主导（rho >> maxRe），稳定性边界由 maxRe(gW)=1 决定，
    # rho1.05 档仍亚临界，re1.05 才是真超临界对照。
    fp_rows, resp_rows = [], []
    for variant in p["weight_variants"]:
        W = build_W(nodes, edges, variant)
        rho, max_re = l0[variant]["spectral_radius"], l0[variant]["max_real"]
        gain_steps = [(f"rho{rho_t}", rho_t / rho) for rho_t in p["l1_rho_targets"]]
        gain_steps.append(("re1.05", 1.05 / max_re))
        for kind in ("tanh", "thlin"):
            for label, g in gain_steps:
                if kind == "thlin" and g * max_re > 1.0:
                    continue  # thlin 无饱和，超临界必爆炸，无对照意义
                Wg = W * g
                # --- 原点不动点稳定性：小扰动衰减?（与 L0 谱判据 maxRe(gW)<1 对照） ---
                x0 = 1e-3 * rng.standard_normal(W.shape[0])
                _, _, x_fin, _, _ = integrate(Wg, kind, p, x0=x0)
                drift = float(np.abs(x_fin).max())
                fp_rows.append(dict(
                    variant=variant, phi=kind, gain_label=label, gain=g,
                    l0_maxReal_gW=float(max_re * g),
                    l0_predict_stable=bool(max_re * g < 1.0),
                    max_abs_x_after_2s=drift,
                    origin_stable_numeric=bool(drift < 1e-3),
                ))
                # --- 感觉刺激实验：传播深度 / 峰值延迟（全网络在线统计） ---
                t, rec, _, amp, t_peak = integrate(
                    Wg, kind, p, stim=stim, record_idx=traj_idx,
                    track_from=p["l1_stim_t0"])
                tag = f"{kind}_{variant}_{label}"
                tf = pl.DataFrame(rec, schema=[f"n{i}" for i in traj_idx])
                tf.insert_column(0, pl.Series("time_ms", t))
                tf.write_csv(out / f"rate_sim_traj_{tag}.csv")

                resp = amp > p["l1_resp_thr"]
                nonstim = np.ones(W.shape[0], bool)
                nonstim[stim_idx] = False
                resp_ns = resp & nonstim
                lat = t_peak - p["l1_stim_t0"]
                resp_rows.append(dict(
                    variant=variant, phi=kind, gain_label=label, tag=tag,
                    stim_pool=stim_pool, n_stim=len(stim_idx),
                    n_responders_nonstim=int(resp_ns.sum()),
                    frac_responders_nonstim=float(resp_ns.mean()),
                    amp_median_responders=float(np.median(amp[resp_ns])) if resp_ns.any() else np.nan,
                    peak_latency_ms_median=float(np.median(lat[resp_ns])) if resp_ns.any() else np.nan,
                    peak_latency_ms_q95=float(np.quantile(lat[resp_ns], 0.95)) if resp_ns.any() else np.nan,
                    propagation_depth_median=float(np.median(dist_all[resp_ns])) if resp_ns.any() else np.nan,
                    propagation_depth_max=float(np.max(dist_all[resp_ns])) if resp_ns.any() else np.nan,
                ))
                print(f"[L1:{tag}] drift={drift:.2e} (pred_stable={max_re*g<1:.0f}) "
                      f"resp={resp_ns.sum()} lat_med={np.median(lat[resp_ns]) if resp_ns.any() else float('nan'):.0f}ms",
                      flush=True)

    pl.DataFrame(fp_rows).write_csv(out / "rate_sim_fixedpoint.csv")
    pl.DataFrame(resp_rows).write_csv(out / "rate_sim_response_summary.csv")
    nodes.filter(pl.col("idx").is_in(traj_idx.tolist())).write_csv(out / "rate_sim_traj_neurons.csv")
    return fp_rows, resp_rows


# ============================== 脉冲统计 ==============================


def lif_stats_from_raster(t_ms, idx, nodes, T_analyze_ms, pop_counts, p=P):
    n = nodes.height
    counts = np.bincount(idx, minlength=n)
    rates = counts / (T_analyze_ms / 1000.0)
    sign = nodes["sign_physio"].to_numpy()
    # CV(ISI)：每神经元 ≥5 脉冲
    order = np.argsort(idx, kind="stable")
    t_sorted, idx_sorted = t_ms[order], idx[order]
    bounds = np.concatenate([[0], np.cumsum(np.bincount(idx_sorted, minlength=n))])
    cvs = []
    for i in range(n):
        b0, b1 = bounds[i], bounds[i + 1]
        if b1 - b0 >= 5:
            isi = np.diff(t_sorted[b0:b1])
            if isi.mean() > 0:
                cvs.append(isi.std() / isi.mean())
    cvs = np.array(cvs)
    # 同步性：10ms bin 群体脉冲计数 Fano factor（AI 态 ≈1，同步爆发 >>1）
    binw = int(round(10.0 / p["lif_dt"]))
    nb = len(pop_counts) // binw
    pc = pop_counts[: nb * binw].reshape(nb, binw).sum(axis=1).astype(np.float64)
    ff = float(pc.var() / pc.mean()) if pc.mean() > 0 else float("nan")
    stats = dict(
        n_neurons=n, n_spikes=int(len(t_ms)), T_analyze_ms=T_analyze_ms,
        mean_rate_hz=float(rates.mean()),
        median_rate_hz=float(np.median(rates)),
        frac_active=float((rates > 0).mean()),
        rate_E_hz=float(rates[sign == 1].mean()) if (sign == 1).any() else float("nan"),
        rate_I_hz=float(rates[sign == -1].mean()) if (sign == -1).any() else float("nan"),
        cv_isi_median=float(np.median(cvs)) if len(cvs) else float("nan"),
        cv_isi_q05=float(np.quantile(cvs, 0.05)) if len(cvs) else float("nan"),
        cv_isi_q95=float(np.quantile(cvs, 0.95)) if len(cvs) else float("nan"),
        n_cv_neurons=len(cvs),
        fano_factor_10ms=ff,
    )
    return stats, rates


# ============================== main ==============================


def main():
    import run_runtime as rt
    import dataset_adapter as da
    ap = argparse.ArgumentParser()
    rt.add_run_args(ap)
    ap.add_argument("--stages", nargs="+", default=["L0", "L1"], choices=["L0", "L1"])
    args = ap.parse_args()

    def execute(run, _):
        nodes, edges = da.load_connectome(run, args.dataset)
        p = dict(P, out_dir=str(run.out))
        run.write_json("input_qc.json", dict(
            n_nodes=nodes.height, n_edges=edges.height,
            n_edges_zero_sign=int((edges["sign_physio"] == 0).sum()),
            node_sign_dist=nodes.group_by("sign_physio").len().sort("sign_physio").to_dicts(),
            edge_sign_dist=edges.group_by("sign_physio").len().sort("sign_physio").to_dicts()))
        run.write_csv("nodes.csv", nodes)
        if "L0" in args.stages:
            run_L0(nodes, edges, p)
        if "L1" in args.stages:
            run_L1(nodes, edges, p)
    rt.run_main(args, "dynamics_model", execute)


if __name__ == "__main__":
    main()
