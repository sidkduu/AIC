#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dynamics_l3.py — L3 细胞型异质参数 + 递质特异突触动力学（D23 阶梯 L3 层）

目标：在保持生理发放率的前提下，用异质性把网络从 L2 的同步群发态推向 AI 态
（FF→1~2，CV(ISI)→~1，群体率谱无明显峰）。

相对 L2（scripts/dynamics_model.py，Shiu 2024 均一参数）的模型改动：
1. 递质特异突触通道（每神经元每递质一个 g 变量，各自时间常数）：
     ACH  τ_syn = 2 ms   nAChR 快衰减（Lee & O'Dowd 1999, J Neurosci：胆碱能 mEPSC 衰减 τ≈2ms）
     GABA τ_syn = 5 ms   Rdl 快 IPSC（Su & O'Dowd 2003, J Neurosci：Kenyon 细胞快 IPSC）
     GLUT τ_syn = 20 ms  GluClα 抑制性（Cully et al. 1996：GluCl 衰减 17–40ms，取保守下端）
   调质（DA/SER/OCT）仍为 0 权重（GPCR 慢调制，不入快通道，DALE 报告 §2.3）。
2. E/I 分层膜时间常数：τ_m(E)=20ms（Shiu/Kakaria & de Bivort 2017），
   τ_m(I)=10ms（快放电中间神经元建模惯例；果蝇 LN 膜时间常数亦偏快）。
3. 基线兴奋性异质：每神经元背景 Poisson 率 r_bg[i] ~ LogNormal(ln r_med, σ_ln)
   （异质兴奋性去同步：Mejias & Longtin 2014；Landau et al. 2016）。
4. 突触延迟异质：每边延迟 ~ U{0.5,...,4.0} ms（0.5ms 分箱共 8 箱），
   替代 L2 的固定 1.8ms（Paul et al. 2015 为均值锚点）。

分层配置（全部在本次 run 独立运行，不引用旧 L2 或旧 REAL 结果）：
  Ca  = 递质通道 + E/I τ_m 异质
  Cb  = 基线兴奋性异质
  Cc  = 延迟异质
  Cab = Ca+Cb ; Cac = Ca+Cc ; Cabc = 全部

每配置流程：背景调参探针（300ms × 网格，目标均率几何中点 ~7.7Hz）→ 主仿真
1.3s（弃前 300ms，分析 1000ms）→ 指标（率 E/I 分列 / CV(ISI) / FF(10ms) / Welch 谱峰）。

用法：
  .venv/bin/python scripts/dynamics_l3.py                 # 全部配置
  .venv/bin/python scripts/dynamics_l3.py --configs Ca Cb # 指定配置
  .venv/bin/python scripts/dynamics_l3.py --probe-only    # 只调参

产物仅写入 experiments/<run-id>/；Welch 为附加指标，不参与 AI 判定。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp
from scipy.signal import welch

import dynamics_model as dm  # 复用 L0-L2 的加载/建矩阵（load_t500 等）

# ============================== 参数（集中管理） ==============================

P3 = dict(
    out_dir=None,

    # ---- 递质特异突触时间常数（ms；文献来源见文件头）----
    tau_syn=dict(ACH=2.0, GABA=5.0, GLUT=20.0),
    # ---- E/I 分层膜时间常数（ms）----
    tau_m_E=20.0,
    tau_m_I=10.0,
    # ---- 基线兴奋性异质：r_bg[i] ~ LogNormal(ln r_med, sigma_ln) ----
    sigma_ln_bg=0.5,
    # ---- 延迟异质：每边 ~ U{0.5,...,4.0}ms（0.5ms 分箱）----
    delay_bins_ms=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0),
    delay_homog_ms=1.8,  # 均一锚点（L2 口径，Paul et al. 2015）

    # ---- 平衡背景驱动（Cabc_bal）：抑制性 Poisson 进入 GABA 通道 ----
    # r_inh = bg_inh_ratio × r_bg[i]，w_inh = -w_bg
    # （van Vreeswijk & Sompolinsky 1996 平衡态口径：零均值得涨落主导放电 → CV→1）
    bg_inh_ratio=1.0,

    # ---- 调参网格（探针 300ms/点）----
    probe_rates=(500.0, 1000.0, 2000.0, 4000.0),  # r_med (Hz)
    probe_fmult=(2.0, 4.0, 8.0),                   # w_bg = f × w_syn
    target_rate_lo=1.0,
    target_rate_hi=20.0,

    # ---- 主仿真 ----
    T_main=1300.0,       # ms（弃前 300ms，分析 1000ms）
    T_discard=300.0,
    raster_sample_max_idx=3000,  # raster 抽样：idx < 此值

    # ---- AI 态判定阈值 ----
    ai_ff_max=2.0,        # Fano factor(10ms) 上限
    ai_cv_lo=0.8,         # CV(ISI) 中位区间
    ai_cv_hi=1.2,

    seed=0,
)

CONFIGS = {
    "Ca":   dict(channels=True,  ei_taum=True,  hetero_bg=False, hetero_delay=False, bal_bg=False),
    "Cb":   dict(channels=False, ei_taum=False, hetero_bg=True,  hetero_delay=False, bal_bg=False),
    "Cc":   dict(channels=False, ei_taum=False, hetero_bg=False, hetero_delay=True,  bal_bg=False),
    "Cab":  dict(channels=True,  ei_taum=True,  hetero_bg=True,  hetero_delay=False, bal_bg=False),
    "Cac":  dict(channels=True,  ei_taum=True,  hetero_bg=False, hetero_delay=True,  bal_bg=False),
    "Cabc": dict(channels=True,  ei_taum=True,  hetero_bg=True,  hetero_delay=True,  bal_bg=False),
    # 全异质 + 平衡背景（E/I Poisson 等率反向）：涨落主导放电，针对残余 CV 过低
    # bal_bg = 抑制/兴奋背景率比。ratio=1.0 净抑制（GABA 通道 τ 更大）→ 静默（阴性对照）
    "Cabc_bal": dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True, bal_bg=1.0),
    # ratio=0.5：净正均值 + 大涨落（σ/μ 最大化），目标 CV→1
    # 注意：每 kick 的 v 面积 = w×τ_syn → 面积平衡点在 r_i/r_e = τ_ACH/τ_GABA = 0.4；
    # ratio≥0.4 净抑制（bal=1.0/0.5 静默即此机制，见报告）；ratio=0.33 ≈ 83% 电流补偿。
    "Cabc_bal05": dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True, bal_bg=0.5),
    "Cabc_bal033": dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True, bal_bg=0.33),
}

# ============================== L3 网络 ==============================


class L3Net:
    """递质通道化 + 异质 τ_m/基线/延迟 的向量化 LIF 网络。

    dv/dt = (v0 - v + Σ_ch g_ch)/τ_m[i] ; dg_ch/dt = -g_ch/τ_ch
    突触前脉冲按递质进入对应通道、按边延迟分箱送达；v>vth 放电，
    复位 v=vrst 且所有 g_ch=0（Shiu reset 规则的多通道推广），不应期 v,g 冻结。
    线性精确积分（与 Brian2 method='linear' 等价的离散更新，多通道推广）。
    """

    def __init__(self, nodes, edges, cfg, p=P3):
        lp = dm.P  # L2 底层 Shiu 参数（v0/vth/trfc/wsyn/dt）
        self.dt = lp["lif_dt"]
        self.v0, self.vth, self.vrst = lp["lif_v0"], lp["lif_vth"], lp["lif_vrst"]
        self.rfc_steps = int(round(lp["lif_trfc"] / self.dt))
        self.n = nodes.height
        self.w_syn = lp["lif_wsyn"]

        sign = nodes["sign_physio"].to_numpy()
        # ---- 膜时间常数向量 ----
        if cfg["ei_taum"]:
            self.tau_m = np.where(sign == -1, p["tau_m_I"], p["tau_m_E"]).astype(float)
        else:
            self.tau_m = np.full(self.n, lp["lif_tmbr"], dtype=float)
        self.em = np.exp(-self.dt / self.tau_m)

        # ---- 通道（递质）与延迟分箱 ----
        # 递质是突触前神经元属性（Dale's law）：由 nodes 的 nt_type 映射到边
        nt_node = nodes["nt_type"].fill_null("unknown").to_numpy()
        if cfg["channels"]:
            code_of_nt = {"ACH": 0, "GABA": 1, "GLUT": 2}
            node_chan = np.array([code_of_nt.get(x, 0) for x in nt_node], dtype=np.int64)
            self.tau_ch = np.array([p["tau_syn"]["ACH"], p["tau_syn"]["GABA"], p["tau_syn"]["GLUT"]])
        else:
            node_chan = np.zeros(self.n, dtype=np.int64)
            self.tau_ch = np.array([lp["lif_tau_syn"]])  # 均一 5ms（Shiu tau）
        self.n_ch = len(self.tau_ch)

        rng_d = np.random.default_rng(p["seed"] + 11)
        if cfg["hetero_delay"]:
            bins = np.array(p["delay_bins_ms"])
            dly = rng_d.choice(bins, size=edges.height)
        else:
            dly = np.full(edges.height, p["delay_homog_ms"])
        dstep_all = np.round(dly / self.dt).astype(int)

        # W[post,pre] 按 (通道, 延迟箱) 拆分；总 nnz 不变
        id2idx = {r: i for i, r in enumerate(nodes["root_id"].to_list())}
        keep = edges["sign_physio"].to_numpy() != 0
        rows = np.fromiter((id2idx[r] for r, k in zip(edges["post_root_id"].to_list(), keep) if k),
                           dtype=np.int32, count=int(keep.sum()))
        cols = np.fromiter((id2idx[r] for r, k in zip(edges["pre_root_id"].to_list(), keep) if k),
                           dtype=np.int32, count=int(keep.sum()))
        w_all = (edges["sign_physio"].to_numpy()[keep].astype(float)
                 * edges["syn_count"].to_numpy()[keep].astype(float) * self.w_syn)
        ch_k = node_chan[cols]  # 边的通道 = 突触前神经元的递质通道
        ds_k = dstep_all[keep]
        self.mats = {}  # (ch, delay_steps) -> CSR
        for ch in range(self.n_ch):
            for ds in np.unique(ds_k[ch_k == ch]) if (ch_k == ch).any() else []:
                m = (ch_k == ch) & (ds_k == ds)
                self.mats[(ch, int(ds))] = sp.csr_matrix(
                    (w_all[m], (rows[m], cols[m])), shape=(self.n, self.n))
        self.max_delay = max(ds for _, ds in self.mats)
        self.nnz = int(sum(M.nnz for M in self.mats.values()))
        # 平衡背景：抑制 kicks 入 GABA 通道（无通道化时入 ch0，负权）
        # bal_bg = 抑制/兴奋背景率比（0 = 关闭）
        self.bal_ratio = float(cfg.get("bal_bg", 0.0))
        self.bal_bg = self.bal_ratio > 0.0
        self.inh_ch = 1 if self.n_ch > 1 else 0

        # 通道精确卷积系数 cg[i,ch]；τ_ch==τ_m[i] 时取极限 (dt/τ)e^{-dt/τ}
        self.et_ch = np.exp(-self.dt / self.tau_ch)
        self.cg = np.zeros((self.n, self.n_ch))
        for ch in range(self.n_ch):
            tc = self.tau_ch[ch]
            same = np.abs(self.tau_m - tc) < 1e-12
            denom = np.where(same, 1.0, tc - self.tau_m)
            cg = (self.et_ch[ch] - self.em) * tc / denom
            cg[same] = (self.dt / tc) * np.exp(-self.dt / tc)
            self.cg[:, ch] = cg

        # 状态
        self.v = np.full(self.n, self.v0)
        self.g = np.zeros((self.n, self.n_ch))
        self.rfc = np.zeros(self.n, dtype=np.int32)
        # 脉冲历史环形队列：buf[(bpos - ds) % L] = ds 步前发出的脉冲向量
        self.L = self.max_delay + 1
        self.buf = [None] * self.L
        self.bpos = 0
        self.bg_rate_vec = np.zeros(self.n)

    def reset_state(self):
        self.v.fill(self.v0)
        self.g.fill(0.0)
        self.rfc.fill(0)
        for i in range(self.L):
            self.buf[i] = None
        self.bpos = 0

    def set_bg(self, r_med_hz, hetero, rng, sigma_ln):
        if hetero:
            self.bg_rate_vec = np.exp(rng.normal(np.log(r_med_hz), sigma_ln, size=self.n))
        else:
            self.bg_rate_vec = np.full(self.n, float(r_med_hz))

    def run(self, T_ms, bg_w_mv, rng, record=True, sample_max_idx=None, perturb=None,
            force_idx=None, force_rate_hz=0.0):
        """背景 Poisson 激励进入通道 0（ACH 样快通道）。返回 (t_ms, idx, pop_counts)。

        perturb: 可选 dict {步号: 神经元索引数组}，在该步强制这些神经元放电
        （走正常复位/延迟路径），用于扰动响应（磁化率）实验。
        force_idx/force_rate_hz: 可选，对这些神经元以独立 Poisson 率强制放电
        （Shiu 式钳制激活协议，10–200 Hz）。"""
        steps = int(round(T_ms / self.dt))
        pbg = self.bg_rate_vec * self.dt / 1000.0
        do_bg = bool((self.bg_rate_vec > 0).any())
        spk_t, spk_i = [], []
        pop_counts = np.zeros(steps, dtype=np.int32)
        free = np.ones(self.n, dtype=bool)
        deliver = np.zeros(self.n_ch)
        gcol = np.zeros(self.n)
        for s in range(steps):
            # 1) 历史脉冲按各自延迟送达各通道
            g_add = [None] * self.n_ch
            for (ch, ds), M in self.mats.items():
                vec = self.buf[(self.bpos - ds) % self.L]
                if vec is not None:
                    d = M @ vec
                    if g_add[ch] is None:
                        g_add[ch] = d
                    else:
                        g_add[ch] += d
            # 2) 背景 Poisson（每神经元独立率）；平衡配置再加抑制性 Poisson
            if do_bg:
                bg = bg_w_mv * rng.poisson(pbg)
                g_add[0] = bg if g_add[0] is None else g_add[0] + bg
                if self.bal_bg:
                    bgi = -bg_w_mv * rng.poisson(pbg * self.bal_ratio)
                    g_add[self.inh_ch] = bgi if g_add[self.inh_ch] is None \
                        else g_add[self.inh_ch] + bgi
            # 3) 非不应期神经元精确线性更新（逐通道）
            np.equal(self.rfc, 0, out=free)
            v_new = self.v0 + (self.v - self.v0) * self.em
            for ch in range(self.n_ch):
                g_new_ch = self.g[:, ch] * self.et_ch[ch]
                if g_add[ch] is not None:
                    g_new_ch[free] += g_add[ch][free]
                v_new += g_new_ch * self.cg[:, ch]
                self.g[free, ch] = g_new_ch[free]
            self.v[free] = v_new[free]
            self.rfc[self.rfc > 0] -= 1
            # 4) 阈值检测、复位（v=vrst，全部 g_ch=0）、入队列
            fired = (self.v > self.vth) & free
            if force_idx is not None:
                ff = rng.random(len(force_idx)) < (force_rate_hz * self.dt / 1000.0)
                if ff.any():
                    fired = fired.copy()
                    fired[np.asarray(force_idx)[ff]] = True
            if perturb and s in perturb:
                fired = fired.copy()
                fired[perturb[s]] = True  # 强制放电（含不应期神经元）
            if fired.any():
                self.v[fired] = self.vrst
                self.g[fired, :] = 0.0
                self.rfc[fired] = self.rfc_steps
                self.buf[self.bpos] = fired.astype(np.float64)
                if record:
                    idx = np.flatnonzero(fired)
                    if sample_max_idx is not None:
                        idx = idx[idx < sample_max_idx]
                    if idx.size:
                        spk_t.append(np.full(idx.shape, s, dtype=np.int32))
                        spk_i.append(idx.astype(np.int32))
                pop_counts[s] = int(fired.sum())
            else:
                self.buf[self.bpos] = None
            self.bpos = (self.bpos + 1) % self.L
        if record and spk_t:
            return np.concatenate(spk_t) * self.dt, np.concatenate(spk_i), pop_counts
        return np.empty(0), np.empty(0, dtype=np.int32), pop_counts


# ============================== 指标 ==============================


def welch_metrics(pop_counts, dt):
    """群体率 Welch 谱：主峰频率 + 峰 prominence（峰/中带中位功率，1–200Hz）。"""
    x = pop_counts.astype(float)
    if x.mean() == 0:
        return dict(welch_peak_hz=float("nan"), welch_prom=float("nan"))
    f, ps = welch(x, fs=1000.0 / dt, nperseg=min(4096, len(x)))
    band = (f >= 1) & (f <= 200)
    fb, pb = f[band], ps[band]
    k = int(np.argmax(pb))
    prom = float(pb[k] / np.median(pb)) if np.median(pb) > 0 else float("nan")
    return dict(welch_peak_hz=float(fb[k]), welch_prom=prom)


def config_stats(t_ms, idx, nodes, T_an, pop_counts, p=P3):
    stats, rates = dm.lif_stats_from_raster(t_ms, idx, nodes, T_an, pop_counts, dm.P)
    stats.update(welch_metrics(pop_counts, dm.P["lif_dt"]))
    ai = dict(
        rate_in_physio=bool(1.0 <= stats["mean_rate_hz"] <= 20.0),
        irregular=bool(0.8 <= stats["cv_isi_median"] <= 1.2)
        if stats["n_cv_neurons"] else False,
        asynchronous=bool(stats["fano_factor_10ms"] < 2.0)
        if np.isfinite(stats["fano_factor_10ms"]) else False,
    )
    ai["is_ai"] = bool(ai["rate_in_physio"] and ai["irregular"] and ai["asynchronous"])
    stats["ai_state"] = ai
    return stats


# ============================== 单配置流程 ==============================


def run_config(name, cfg, nodes, edges, p=P3, probe_only=False):
    out = Path(p["out_dir"])
    rng = np.random.default_rng(p["seed"])
    net = L3Net(nodes, edges, cfg, p)
    print(f"[{name}] mats={len(net.mats)} nnz={net.nnz} n_ch={net.n_ch} "
          f"max_delay={net.max_delay} steps", flush=True)

    # ---- 调参探针 ----
    tuning = []
    lo, hi = p["target_rate_lo"], p["target_rate_hi"]
    target = np.sqrt(lo * hi)
    best, best_score = None, np.inf
    for f in p["probe_fmult"]:
        for r_med in p["probe_rates"]:
            net.reset_state()
            net.set_bg(r_med, cfg["hetero_bg"], rng, p["sigma_ln_bg"])
            t0 = time.time()
            _, _, pc = net.run(p["T_discard"] + 300.0, f * net.w_syn, rng, record=False)
            # 只用后 300ms 估计稳态率（弃掉与主仿真相同的瞬态窗）
            tail = pc[int(round(p["T_discard"] / net.dt)):]
            rate = float(tail.sum() / (net.n * (len(tail) * net.dt / 1000.0)))
            tuning.append(dict(r_med=r_med, f_mult=f, mean_rate_hz=rate,
                               wall_s=round(time.time() - t0, 1)))
            print(f"[{name}:probe] r_med={r_med:.0f} f={f:.0f} -> {rate:.2f} Hz", flush=True)
            if rate >= hi * 3:
                break
            score = abs(np.log10(max(rate, 1e-9) / target)) + (0.0 if lo <= rate <= hi else 1.0)
            if score < best_score:
                best, best_score = (r_med, f), score
    if probe_only:
        return dict(config=name, tuning=tuning), None

    r_med, f = best
    print(f"[{name}] 选定背景: r_med={r_med} Hz, f={f} (w_bg={f*net.w_syn:.3f} mV)", flush=True)

    # ---- 主仿真（全量记录脉冲；raster 抽样仅在写文件时过滤） ----
    net.reset_state()
    net.set_bg(r_med, cfg["hetero_bg"], rng, p["sigma_ln_bg"])
    t0 = time.time()
    t_ms, idx, pc = net.run(p["T_main"], f * net.w_syn, rng, record=True)
    wall = time.time() - t0
    print(f"[{name}:main] spikes={len(t_ms)} wall={wall:.0f}s", flush=True)

    # 分析窗统计
    keep = t_ms >= p["T_discard"]
    t_an, idx_an = t_ms[keep], idx[keep]
    T_an = p["T_main"] - p["T_discard"]
    pc_an = pc[int(round(p["T_discard"] / net.dt)):]
    stats = config_stats(t_an, idx_an, nodes, T_an, pc_an, p)
    stats.update(config=name, seed=p["seed"], **{k: cfg[k] for k in cfg},
                 bg_r_med_hz=r_med, bg_f_mult=f, bg_w_mv=f * net.w_syn,
                 wall_time_s=round(wall, 1), tuning_log=tuning)
    (out / f"l3_stats_{name}_s{p['seed']}.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False))

    # raster 抽样（idx < 3000）
    sm = idx_an < p["raster_sample_max_idx"]
    pl.DataFrame({"time_ms": t_an[sm], "neuron_idx": idx_an[sm]}).write_csv(
        out / f"l3_raster_sample_{name}_s{p['seed']}.csv")
    return stats


def stats_row(stats):
    a = stats["ai_state"]
    return dict(config=stats["config"], seed=stats.get("seed", 0),
                mean_rate_hz=stats["mean_rate_hz"],
                rate_E_hz=stats["rate_E_hz"], rate_I_hz=stats["rate_I_hz"],
                cv_isi_median=stats["cv_isi_median"],
                fano_factor_10ms=stats["fano_factor_10ms"],
                welch_peak_hz=stats["welch_peak_hz"], welch_prom=stats["welch_prom"],
                is_ai=bool(a["rate_in_physio"] and a["irregular"] and a["asynchronous"]))


# ============================== main ==============================


def main():
    import run_runtime as rt
    import dataset_adapter as da
    ap = argparse.ArgumentParser()
    rt.add_run_args(ap)
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--probe-only", action="store_true")
    args = ap.parse_args()

    def execute(run, _):
        nodes, edges = da.load_connectome(run, args.dataset)
        p = dict(P3, out_dir=str(run.out))
        run.write_json("l3_configs.json", dict(
            params={k: v for k, v in P3.items() if k != "out_dir"},
            seeds=args.seeds, configs=CONFIGS,
            sources=dict(
                tau_syn_ACH="Lee & O'Dowd 1999 J Neurosci (nAChR mEPSC decay ~2ms)",
                tau_syn_GABA="Su & O'Dowd 2003 J Neurosci (Rdl fast IPSC)",
                tau_syn_GLUT="Cully et al. 1996 (GluCl decay 17-40ms, 20ms)",
                tau_m_E="Shiu 2024 / Kakaria & de Bivort 2017 (20ms)",
                tau_m_I="Fast interneuron membrane time constant (10ms)",
                hetero_bg="Mejias & Longtin 2014; Landau et al. 2016",
                delay_homog="Paul et al. 2015 (1.8ms)",
                lif_base="Shiu et al. 2024 Nature model.py")))
        if args.probe_only:
            all_tuning = []
            for name in args.configs:
                meta, _ = run_config(name, CONFIGS[name], nodes, edges, p, probe_only=True)
                all_tuning.append(meta)
            run.write_json("l3_tuning.json", all_tuning)
            return
        rows = []
        for seed in args.seeds:
            ps = dict(p, seed=seed)
            for name in args.configs:
                stats = run_config(name, CONFIGS[name], nodes, edges, ps)
                stats["seed"] = seed
                rows.append(stats_row(stats))
        run.write_csv("l3_summary.csv", pl.DataFrame(rows))
        run.write_json("l3_summary.json", rows)
    rt.run_main(args, "dynamics_l3", execute)


if __name__ == "__main__":
    main()
