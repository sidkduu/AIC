#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dynamics_criticality.py — 连接组网络临界性测量（L3 AI 区域上缘是否近临界？）

问题：AI 区域上缘贴近静默相变线（bal 0.36 活 / 0.40 死）。若网络近临界，应在
bal≈0.36–0.39 附近看到雪崩幂律 + 分支系数 σ≈1 + 扰动响应（磁化率）峰。

设计（t500 核心图，Cabc 全异质 + 平衡背景，引擎=dynamics_l3.L3Net）：
  扫描：bal ∈ {0.30,0.33,0.36,0.38,0.395} × r_e ∈ {4000,6000} Hz，f=8，10 点；
  每点、每种子独立运行同随机流的未扰动基线与扰动轨迹；磁化率使用逐窗配对差。
  雪崩与分支系数仅使用未扰动轨迹，另输出早晚窗效应区间和 AI 联合字段。

口径与陷阱（详见报告 §方法）：
  * 雪崩定义：全网络 30k 神经元 + 持续背景驱动下，3ms 箱几乎永不为空，经典
    "空箱分割"退化为单雪崩 → 采用阈值法（Poil 2012 口径）：A_t > θ 的连续箱为一个
    雪崩，θ=群体活动中位数，size=Σ(A−θ)，duration=箱数。θ 敏感性以 40/60 分位复核。
  * 幂律检验（Clauset 口径，防"看起来像"）：KS 选 xmin + 离散 MLE 指数 +
    Vuong LLR 对照指数分布与对数正态 + 拟合区间 R²。只有 LLR 同时胜过两个备选
    才报"幂律可信"。crackling 关系：<S>(T) 指数 vs (α_T−1)/(α_S−1)。
  * 分支系数 σ：A_{t+1} = σ·A_t + h 回归（截距吸收外驱；剔除扰动窗），
    箱序 shuffle 对照（100 次，期望 ≈0）。
  * 磁化率：扰动后 200ms 超基线脉冲数（扣 200 个注入脉冲），10 次平均。

用法：.venv/bin/python scripts/dynamics_criticality.py [--quick]

产物仅写入 experiments/<run-id>/：雪崩表、逐点指标、多种子汇总、
早晚窗效应及种子区间；不含旧 C0 或任何外部派生结果。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import dynamics_model as dm
import dynamics_l3 as dl3

P_CR = dict(
    out_dir=None,
    bal_grid=(0.30, 0.33, 0.36, 0.38, 0.395),
    re_grid=(4000.0, 6000.0),
    f_mult=8.0,
    base_cfg=dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True),
    T_main=4300.0, T_discard=300.0,   # 4s 分析窗（雪崩样本量）
    bin_ms=3.0,            # 主分箱（2/4ms 做稳健性）
    bin_ms_robust=(2.0, 4.0),
    thr_pct=50.0,          # 雪崩阈值 = 群体活动分位数（40/60 复核）
    thr_pct_robust=(40.0, 60.0),
    pert_n=200,            # 每次扰动强制放电神经元数（50 太弱无法测响应）
    pert_times_ms=tuple(range(500, 4200, 400)),  # 10 次（分析窗内，间隔 400ms）
    pert_window_ms=200.0,
    pl_min_tail=50,        # 幂律尾样本下限
    pl_min_avalanches=200, # 雪崩数下限（不足则标注样本不足）
    n_shuffle=100,         # σ 回归的 shuffle 对照次数
    seed=0,
)


# ============================== 幂律拟合（Clauset 口径） ==============================


def plfit(x, min_tail=50):
    """离散数据的幂律拟合：KS 选 xmin，MLE 指数，Vuong LLR 对照指数/对数正态。

    返回 dict(xmin, alpha, ks, n_tail, r2_loglog, llr_exp, p_exp, llr_lnorm, p_lnorm,
    plausible)。plausible = LLR 同时显著/不显著地偏向幂律（p<0.1 时按 LLR 符号，
    p≥0.1 视为平局均不算否决——报告呈现全部数字由读者判断）。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x) & (x >= 1)]
    n_all = len(x)
    if n_all < min_tail * 2:
        return dict(insufficient=True, n=n_all)
    ux = np.unique(x)
    best = None
    for xmin in ux[:-1]:
        tail = x[x >= xmin]
        n = len(tail)
        if n < min_tail:
            continue
        alpha = 1.0 + n / np.sum(np.log(tail / (xmin - 0.5)))
        # KS：经验 CDF vs 连续幂律 CDF（(xmin-0.5) 修正的离散近似）
        xs = np.sort(tail)
        ecdf = np.arange(1, n + 1) / n
        ccdf = 1.0 - (xs / (xmin - 0.5)) ** (1 - alpha)
        ccdf = np.clip(ccdf, 0, 1)
        ks = np.max(np.abs(ecdf - ccdf))
        if best is None or ks < best["ks"]:
            best = dict(xmin=float(xmin), alpha=float(alpha), ks=float(ks), n_tail=n)
    if best is None:
        return dict(insufficient=True, n=n_all)
    xmin = best["xmin"]
    tail = x[x >= xmin]
    n = len(tail)
    # 逐点 loglik：幂律（连续近似，离散修正分母）
    a = best["alpha"]
    li_pl = np.log((a - 1) / (xmin - 0.5) * (tail / (xmin - 0.5)) ** (-a))
    # 指数分布 MLE（loc = xmin-0.5）
    lam = 1.0 / (tail.mean() - (xmin - 0.5))
    li_exp = np.log(lam) - lam * (tail - (xmin - 0.5))
    # 对数正态 MLE（平移后取 log）
    z = np.log(tail - (xmin - 1.0))  # 离散：x-(xmin-1) ≥ 1
    mu, sig = z.mean(), z.std(ddof=0)
    li_ln = -0.5 * ((z - mu) / sig) ** 2 - np.log(sig * np.sqrt(2 * np.pi)) - z

    def vuong(li_a, li_b):
        d = li_a - li_b  # 逐点对数似然差
        llr = float(np.sum(d))
        sd = float(np.std(d, ddof=1)) * np.sqrt(n)
        p = float(2 * (1 - _norm_cdf(abs(llr / sd)))) if sd > 0 else 1.0
        return llr, p

    llr_e, p_e = vuong(li_pl, li_exp)
    llr_l, p_l = vuong(li_pl, li_ln)
    # 三档判定（Clauset 诚实口径）：显著胜过两个备选 → PL favored；
    # 显著输给任一 → rejected；其余（统计上分不出）→ inconclusive
    if llr_e > 0 and p_e < 0.1 and llr_l > 0 and p_l < 0.1:
        verdict = "PL_favored"
    elif (llr_e < 0 and p_e < 0.1) or (llr_l < 0 and p_l < 0.1):
        verdict = "PL_rejected"
    else:
        verdict = "inconclusive"
    # log-log R²（拟合区间内，等比分箱直方图）
    hists, edges = np.histogram(np.log10(tail), bins=min(12, max(4, n // 30)))
    cen = (edges[:-1] + edges[1:]) / 2
    m = hists > 0
    if m.sum() >= 3:
        slope, intercept, r, _, _ = _linreg(cen[m], np.log10(hists[m]))
        r2 = float(r ** 2)
    else:
        slope, r2 = np.nan, np.nan
    return dict(insufficient=False, n_all=n_all, xmin=xmin, alpha=a, ks=best["ks"],
                n_tail=n, r2_loglog=r2, llr_exp=llr_e, p_exp=p_e,
                llr_lognorm=llr_l, p_lognorm=p_l, verdict=verdict)


def _norm_cdf(x):
    from math import erf
    return 0.5 * (1 + erf(x / np.sqrt(2)))


def _linreg(x, y):
    from scipy.stats import linregress
    r = linregress(x, y)
    return r.slope, r.intercept, r.rvalue, r.pvalue, r.stderr


# ============================== 雪崩 / 分支系数 / 磁化率 ==============================


def bin_activity(t_ms, T_an, bin_ms, t0):
    nb = int(T_an // bin_ms)
    bins = np.floor((t_ms - t0) / bin_ms).astype(int)
    bins = bins[(bins >= 0) & (bins < nb)]
    return np.bincount(bins, minlength=nb).astype(float)


def avalanches(act, thr):
    """阈值法：A>θ 的连续箱；size=Σ(A−θ)，duration=箱数。"""
    above = act > thr
    sizes, durs = [], []
    i, n = 0, len(act)
    while i < n:
        if above[i]:
            j = i
            s = 0.0
            while j < n and above[j]:
                s += act[j] - thr
                j += 1
            sizes.append(s)
            durs.append(j - i)
            i = j
        else:
            i += 1
    return np.array(sizes), np.array(durs)


def branching_sigma(act, exclude_mask=None, n_shuffle=100, seed=0):
    """A_{t+1} = σ A_t + h 回归；shuffle 箱序对照。exclude_mask: 剔除扰动窗（前后箱都剔）。"""
    if exclude_mask is not None:
        m = ~(exclude_mask[:-1] | exclude_mask[1:])
        x, y = act[:-1][m], act[1:][m]
    else:
        x, y = act[:-1], act[1:]
    slope, intercept, r, _, _ = _linreg(x, y)
    rng = np.random.default_rng(seed)
    sh = []
    for _ in range(n_shuffle):
        xp = rng.permutation(x)
        sh.append(_linreg(xp, y)[0])
    sh = np.array(sh)
    return dict(sigma=float(slope), intercept=float(intercept), r2=float(r ** 2),
                shuffle_mean=float(sh.mean()), shuffle_std=float(sh.std()),
                shuffle_q95=float(np.quantile(np.abs(sh), 0.95)))


def susceptibility(t_base, t_pert, pert_times, pert_window_ms, T_an, n_pert_neurons):
    half = pert_window_ms / 2.0
    early, late = [], []
    for tp in pert_times:
        for target, a, b in ((early, 0.0, half), (late, half, pert_window_ms)):
            ms = (t_pert >= tp + a) & (t_pert < tp + b)
            mb = (t_base >= tp + a) & (t_base < tp + b)
            injected = n_pert_neurons if a == 0.0 else 0
            target.append(float(ms.sum() - mb.sum() - injected))
    early, late = np.asarray(early), np.asarray(late)

    def summary(x):
        ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        return dict(effect_mean=float(x.mean()), effect_ci95_low=float(x.mean() - ci),
                    effect_ci95_high=float(x.mean() + ci), effect_std=float(x.std()),
                    gain_mean=float(x.mean() / n_pert_neurons), n_trials=len(x))
    return dict(design="independent_unperturbed_paired_baseline",
                early_window_ms=[0.0, half], late_window_ms=[half, pert_window_ms],
                early=summary(early), late=summary(late),
                resp_mean=float(np.concatenate([early, late]).mean()),
                gain_mean=float((early.mean() + late.mean()) / (2 * n_pert_neurons)),
                n_trials=len(early))


# ============================== 单点流程 ==============================


def run_point(tag, cfg, r_med, f_mult, nodes, p=P_CR):
    import zlib
    seed = p["seed"] + zlib.crc32(tag.encode()) % 10000
    p3 = dict(dl3.P3, seed=p["seed"])
    net = dl3.L3Net(nodes, EDGES, cfg, p3)
    rng_p = np.random.default_rng(p["seed"] + 777)
    perturb = {}
    pert_n = min(p["pert_n"], net.n)
    for tp in p["pert_times_ms"]:
        s = int(round(tp / net.dt))
        perturb[s] = rng_p.choice(net.n, size=pert_n, replace=False)
    t0 = time.time()
    net.reset_state()
    net.set_bg(r_med, cfg["hetero_bg"], np.random.default_rng(seed), p3["sigma_ln_bg"])
    t_ms, idx, pc = net.run(p["T_main"], f_mult * net.w_syn,
                            np.random.default_rng(seed + 1), record=True)
    net.reset_state()
    net.set_bg(r_med, cfg["hetero_bg"], np.random.default_rng(seed), p3["sigma_ln_bg"])
    t_pert, _, _ = net.run(p["T_main"], f_mult * net.w_syn,
                           np.random.default_rng(seed + 1), record=True, perturb=perturb)
    wall = time.time() - t0
    keep = t_ms >= p["T_discard"]
    t_an, idx_an = t_ms[keep], idx[keep]
    T_an = p["T_main"] - p["T_discard"]
    pc_an = pc[int(round(p["T_discard"] / net.dt)):]
    ai_stats = dl3.config_stats(t_an, idx_an, nodes, T_an, pc_an, p3)

    res = dict(config=tag, seed=p["seed"], bal=cfg.get("bal_bg", 0.0),
               r_med=r_med, f_mult=f_mult, n_neurons=net.n,
               mean_rate_hz=ai_stats["mean_rate_hz"], cv_isi_median=ai_stats["cv_isi_median"],
               fano_factor_10ms=ai_stats["fano_factor_10ms"],
               is_ai=ai_stats["ai_state"]["is_ai"], ai_state=ai_stats["ai_state"],
               welch_peak_hz=ai_stats["welch_peak_hz"], welch_prom=ai_stats["welch_prom"],
               wall_time_s=round(wall, 1))
    act = bin_activity(t_an, T_an, p["bin_ms"], p["T_discard"])
    thr = np.quantile(act, p["thr_pct"] / 100.0)
    sizes, durs = avalanches(act, thr)
    res.update(n_avalanches=len(sizes), bin_ms=p["bin_ms"], thr_pct=p["thr_pct"],
               thr_value=float(thr))
    if len(sizes) >= p["pl_min_avalanches"]:
        fs = plfit(sizes, p["pl_min_tail"])
        fd = plfit(durs.astype(float), p["pl_min_tail"])
        res["pl_size"] = fs
        res["pl_dur"] = fd
        # crackling：<S>(T) 指数 vs 预测
        if not fs.get("insufficient") and not fd.get("insufficient"):
            ud = np.unique(durs)
            ms = np.array([sizes[durs == d].mean() for d in ud])
            m2 = ud >= 2
            if m2.sum() >= 3:
                g_meas, _, r_g, _, _ = _linreg(np.log10(ud[m2]), np.log10(ms[m2]))
                g_pred = (fd["alpha"] - 1) / (fs["alpha"] - 1) if fs["alpha"] > 1 else np.nan
                res["crackling"] = dict(gamma_meas=float(g_meas), gamma_pred=float(g_pred),
                                        r2=float(r_g ** 2))
        pl.DataFrame({"size": sizes, "duration_bins": durs}).write_csv(
            Path(p["out_dir"]) / f"avalanches_{tag}.csv")
        # 阈值/分箱稳健性（只存指数）
        rob = {}
        for bm in p["bin_ms_robust"]:
            a2 = bin_activity(t_an, T_an, bm, p["T_discard"])
            for tp_ in (p["thr_pct"],) + p["thr_pct_robust"]:
                t2 = np.quantile(a2, tp_ / 100.0)
                s2, d2 = avalanches(a2, t2)
                if len(s2) >= p["pl_min_avalanches"]:
                    f2 = plfit(s2, p["pl_min_tail"])
                    if not f2.get("insufficient"):
                        rob[f"bin{bm}_thr{tp_}"] = dict(alpha_size=f2["alpha"],
                                                        verdict=f2["verdict"],
                                                        n_av=len(s2))
        res["robustness"] = rob
    else:
        res["pl_size"] = dict(insufficient=True, n=len(sizes))

    # --- 分支系数（剔除扰动窗；3ms 与 10ms 两个分箱） ---
    excl = np.zeros(len(act), dtype=bool)
    for tp in p["pert_times_ms"]:
        b0 = int((tp - p["T_discard"]) / p["bin_ms"])
        b1 = int((tp - p["T_discard"] + p["pert_window_ms"]) / p["bin_ms"])
        excl[b0:b1] = True
    res["branching"] = branching_sigma(act, excl, p["n_shuffle"], p["seed"])
    act10 = bin_activity(t_an, T_an, 10.0, p["T_discard"])
    excl10 = np.zeros(len(act10), dtype=bool)
    for tp in p["pert_times_ms"]:
        b0 = int((tp - p["T_discard"]) / 10.0)
        b1 = int((tp - p["T_discard"] + p["pert_window_ms"]) / 10.0)
        excl10[b0:b1] = True
    res["branching_10ms"] = branching_sigma(act10, excl10, p["n_shuffle"], p["seed"])
    # 雪崩级联分支比：σ_av = mean(后续箱超额 / 首箱超额)（时长≥2 的雪崩）
    if len(sizes) >= p["pl_min_avalanches"]:
        ratios = []
        above = act > thr
        i, nn = 0, len(act)
        while i < nn:
            if above[i]:
                j = i
                while j < nn and above[j]:
                    j += 1
                if j - i >= 2:
                    first = act[i] - thr
                    rest = float(np.sum(act[i + 1:j] - thr))
                    if first > 0:
                        ratios.append(rest / first)
                i = j
            else:
                i += 1
        if ratios:
            res["sigma_avalanche"] = dict(mean=float(np.mean(ratios)),
                                          median=float(np.median(ratios)), n=len(ratios))

    res["susceptibility"] = susceptibility(t_an, t_pert, p["pert_times_ms"],
                                           p["pert_window_ms"], T_an, pert_n)
    g = res["susceptibility"]["gain_mean"]
    res["sigma_susc"] = float(g / (1.0 + g)) if g > 0 else float("nan")
    (Path(p["out_dir"]) / f"crit_point_{tag}.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False))
    print(f"[{tag}] rate={res['mean_rate_hz']:.2f}Hz n_av={len(sizes)} "
          f"alpha_S={res.get('pl_size',{}).get('alpha', float('nan'))} "
          f"sigma={res['branching']['sigma']:.3f} resp={res['susceptibility']['resp_mean']:.0f}",
          flush=True)
    return res


EDGES = None


def main():
    global EDGES
    import run_runtime as rt
    import dataset_adapter as da
    ap = argparse.ArgumentParser()
    rt.add_run_args(ap)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--null", choices=["deg"], default=None,
                    help="run the same assay on a degree-preserving random graph")
    args = ap.parse_args()

    def execute(run, _):
        global EDGES
        nodes, real_edges = da.load_connectome(run, args.dataset)
        results = []
        bals = (0.33,) if args.quick else P_CR["bal_grid"]
        rates = (4000.0,) if args.quick else P_CR["re_grid"]
        for seed in args.seeds:
            if args.null == "deg":
                import dynamics_l3_ablation as ab
                real_eff = ab.effective_edges(real_edges)
                EDGES, qc = ab.build_rg_deg(real_eff, seed)
                ab.graph_acceptance(nodes, real_eff, EDGES, qc, kind="deg")
            else:
                EDGES = real_edges
            p = dict(P_CR, out_dir=str(run.out), seed=seed)
            for bal in bals:
                for r_med in rates:
                    cfg = dict(P_CR["base_cfg"], bal_bg=bal)
                    tag = f"s{seed}_bal{bal}_re{int(r_med)}" + ("_rgdeg" if args.null else "")
                    results.append(run_point(tag, cfg, r_med, P_CR["f_mult"], nodes, p))
        rows = []
        for r in results:
            fs = r.get("pl_size", {})
            rows.append(dict(
                config=r["config"], seed=r["seed"], bal=r["bal"], r_med=r["r_med"],
                mean_rate_hz=r["mean_rate_hz"], cv_isi_median=r["cv_isi_median"],
                fano_factor_10ms=r["fano_factor_10ms"], is_ai=r["is_ai"],
                n_avalanches=r["n_avalanches"], alpha_size=fs.get("alpha"),
                alpha_size_r2=fs.get("r2_loglog"), pl_verdict=fs.get("verdict"),
                llr_exp=fs.get("llr_exp"), llr_lognorm=fs.get("llr_lognorm"),
                sigma=r["branching"]["sigma"], sigma_r2=r["branching"]["r2"],
                sigma_shuffle_q95=r["branching"]["shuffle_q95"],
                resp_mean=r["susceptibility"]["resp_mean"],
                early_effect=r["susceptibility"]["early"]["effect_mean"],
                early_ci95_low=r["susceptibility"]["early"]["effect_ci95_low"],
                early_ci95_high=r["susceptibility"]["early"]["effect_ci95_high"],
                late_effect=r["susceptibility"]["late"]["effect_mean"],
                late_ci95_low=r["susceptibility"]["late"]["effect_ci95_low"],
                late_ci95_high=r["susceptibility"]["late"]["effect_ci95_high"],
                gain=r["susceptibility"]["gain_mean"]))
        run.write_csv("crit_summary.csv", pl.DataFrame(rows))
        run.write_json("crit_summary.json", results)
        seed_effects = []
        for bal in bals:
            for r_med in rates:
                selected = [r for r in results if r["bal"] == bal and r["r_med"] == r_med]
                for window in ("early", "late"):
                    x = np.array([r["susceptibility"][window]["effect_mean"] for r in selected])
                    ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
                    seed_effects.append(dict(bal=bal, r_med=r_med, window=window,
                                             n_seeds=len(x), effect_mean=float(x.mean()),
                                             effect_ci95_low=float(x.mean() - ci),
                                             effect_ci95_high=float(x.mean() + ci)))
        run.write_csv("crit_seed_effects.csv", pl.DataFrame(seed_effects))
    rt.run_main(args, "dynamics_criticality", execute)


if __name__ == "__main__":
    main()
