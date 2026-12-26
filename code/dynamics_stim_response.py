#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dynamics_stim_response.py — 真实图 vs RG-deg 刺激响应传播对照实验
（消融报告 §4.3 建议的下一步：连接组特异性的战场在响应态而非基线态）。

协议（每张图独立三段仿真，状态连续）：
  基线 0–1000ms（bg r_e=4000 全神经元，AI 态 Cabc_bal033/f=8）
  脉冲 1000–1100ms（刺激群叠加额外 Poisson 驱动 r_stim，Shiu 式计算激活）
  恢复 1100–2100ms（撤刺激，测传播/衰减/恢复）
同一刺激群（sensory & afferent 按 total_syn 前 100，98% 胆碱能）与同一刺激随机
流跨图复用（同种子），消除刺激噪声差。

基线 QC：REAL 与每个 RG 都必须满足 AI；RG 另对照同 run、同 seed 的 REAL，
率容差 15%，CV/FF 容差 20%。任一 seed 失败即 completed_incomparable，且不写效应。
每张图的刺激与零刺激协议在同一调用中重新运行，禁止复用 raster/control。

核心指标全部由逐神经元 stim-control 计算：区域首达/响应/富集、图距离层、
响应者与 top-1%/参与率稀疏性、区域离散度、衰减和恢复；刺激神经元从响应中排除。
逐 run 保存刺激 root_id 与 neuron_idx。

用法：
  .venv/bin/python scripts/dynamics_stim_response.py --pre        # 强度预实验（REAL 3 档）
  .venv/bin/python scripts/dynamics_stim_response.py --run        # 主实验（REAL + RG-deg×2）
  .venv/bin/python scripts/dynamics_stim_response.py --run --bonus  # 加 RG-topo/RG-sign 各 1 种子

产物仅写入 experiments/<run-id>/，包含本次新生成的刺激/零刺激 raster、
配对早晚窗指标、逐图 QC、summary 和 manifest。
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl

import dynamics_model as dm
import dynamics_l3 as dl3
import dynamics_l3_ablation as ab
import run_runtime as rt

OUT = None
REGION_NODES = None

P_ST = dict(
    bal=0.33, r_e=4000.0, f_mult=8.0,
    cfg=dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True),
    T_base=1000.0, T_pulse=100.0, T_post=1000.0,
    stim_pool=dict(super_class="sensory", flow="afferent", top_n=100),
    r_stim_grid=(25.0, 50.0, 100.0),   # 预实验档（Shiu 式钳制激活率，其论文用 10–200 Hz）
    r_stim=None,
    qc_tol=(0.15, 0.20, 0.20),
    resp_min_excess=5,
    first_passage_bin_ms=10.0,
    first_passage_min_spikes=3,
    first_passage_consecutive_bins=2,
    recovery_bin_ms=50.0,
    recovery_rel_tol=0.10,
    recovery_sustain_ms=150.0,
    recovery_noise_floor_hz=0.05,
    sim_seed=20240,
)


def pick_stim(nodes, p=P_ST):
    sp = p["stim_pool"]
    sel = (nodes.filter((pl.col("super_class") == sp["super_class"]) & (pl.col("flow") == sp["flow"]))
           .sort("total_syn", descending=True).head(sp["top_n"]))
    return sel["idx"].to_numpy(), sel["root_id"].to_list()


def primary_neuropil(nodes):
    if REGION_NODES is None:
        return np.full(nodes.height, "not_comparable")
    prim = (REGION_NODES.sort("frac_in_subgraph", descending=True)
            .group_by("root_id").first().select(["root_id", "neuropil"]))
    j = nodes.join(prim, on="root_id", how="left")
    return j["neuropil"].fill_null("not_comparable").to_numpy()


def run_protocol(net, stim_idx, r_stim, p=P_ST, phases_record=(True, True, True)):
    """三段仿真（状态连续）。返回拼合 raster (t, idx, phase)。
    脉冲段协议：Shiu 式钳制激活——刺激群按独立 Poisson 率 r_stim 强制放电。"""
    rng = np.random.default_rng(p["sim_seed"])  # 同种子跨图 → 相同背景/刺激随机流
    w = p["f_mult"] * net.w_syn
    net.reset_state()
    net.set_bg(p["r_e"], p["cfg"]["hetero_bg"], rng, dl3.P3["sigma_ln_bg"])
    out_t, out_i, out_ph = [], [], []
    # 基线
    t, i, _ = net.run(p["T_base"], w, rng, record=phases_record[0])
    out_t.append(t); out_i.append(i); out_ph.append(np.zeros(len(t), dtype=np.int8))
    # 脉冲（钳制激活刺激群）
    t, i, _ = net.run(p["T_pulse"], w, rng, record=phases_record[1],
                      force_idx=stim_idx, force_rate_hz=r_stim)
    out_t.append(t + p["T_base"]); out_i.append(i); out_ph.append(np.ones(len(t), dtype=np.int8))
    # 恢复
    t, i, _ = net.run(p["T_post"], w, rng, record=phases_record[2])
    out_t.append(t + p["T_base"] + p["T_pulse"]); out_i.append(i)
    out_ph.append(np.full(len(t), 2, dtype=np.int8))
    return np.concatenate(out_t), np.concatenate(out_i), np.concatenate(out_ph)


def _paired_series(t, idx, tc, ic, tp, duration, n, binw):
    nb = int(duration / binw)
    ms = (t >= tp) & (t < tp + duration)
    mc = (tc >= tp) & (tc < tp + duration)
    bs = np.floor((t[ms] - tp) / binw).astype(int)
    bc = np.floor((tc[mc] - tp) / binw).astype(int)
    delta = (np.bincount(bs, minlength=nb)[:nb].astype(float)
             - np.bincount(bc, minlength=nb)[:nb])
    return np.arange(nb) * binw + binw, delta / (n * binw / 1000.0)


def _fit_decay(lags, drate):
    from scipy.stats import linregress
    m = (lags >= 20) & (lags <= 320) & (drate > 0)
    if m.sum() < 4:
        return float("nan")
    slope, _, _, _, _ = linregress(lags[m], np.log(drate[m]))
    return float(-1.0 / slope) if slope < 0 else float("nan")


def _first_passage(lags, delta_rate, n, start, end, p):
    binw = p["first_passage_bin_ms"]
    counts = delta_rate * n * binw / 1000.0
    in_window = (lags > start) & (lags <= end)
    above = in_window & (counts >= p["first_passage_min_spikes"])
    consecutive = p["first_passage_consecutive_bins"]
    for k in range(len(above) - consecutive + 1):
        if above[k:k + consecutive].all():
            return float(lags[k])
    return None


def _paired_recovery(lags, delta_rate, baseline_rate, p):
    tolerance = max(p["recovery_rel_tol"] * abs(baseline_rate), p["recovery_noise_floor_hz"])
    sustained = int(round(p["recovery_sustain_ms"] / p["recovery_bin_ms"]))
    for k in range(len(delta_rate) - sustained + 1):
        if np.all(np.abs(delta_rate[k:k + sustained]) <= tolerance):
            return float(lags[k])
    return float("nan")


def _graph_distances(nodes, edges, stim_idx):
    import scipy.sparse as sp
    import scipy.sparse.csgraph as csg
    id2idx = {r: i for i, r in enumerate(nodes["root_id"].to_list())}
    rows = np.fromiter((id2idx[x] for x in edges["post_root_id"]), dtype=np.int32)
    cols = np.fromiter((id2idx[x] for x in edges["pre_root_id"]), dtype=np.int32)
    a = sp.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)),
                      shape=(nodes.height, nodes.height))
    dist = csg.shortest_path(a.T, directed=True, indices=stim_idx).min(axis=0)
    dist[stim_idx] = 0
    return dist


# ============================== main ==============================


def build_graphs(run, dataset, seed, bonus=False, nulls=None):
    import dataset_adapter as da
    nodes, edges_all = da.load_connectome(run, dataset)
    edges = ab.effective_edges(edges_all)
    pairs = list(zip(edges["pre_root_id"].to_list(), edges["post_root_id"].to_list()))
    if any(a == b for a, b in pairs) or len(pairs) != len(set(pairs)):
        raise ValueError("REAL 含自环或重复对，E2 拒绝继续")
    if nulls is None:
        nulls = ("deg", "topo", "sign") if bonus else ("deg",)
    nulls = tuple(nulls)
    unknown = set(nulls) - {"deg", "str", "topo", "sign"}
    if unknown:
        raise ValueError(f"未知零模型: {sorted(unknown)}")
    graphs = {f"REAL_s{seed}": (nodes, edges)}
    qc = {"REAL": dict(self_loops=0, duplicate_pairs=0, n_edges=edges.height)}
    if "deg" in nulls:
        rg, q = ab.build_rg_deg(edges, seed)
        qc["RG-deg"] = ab.graph_acceptance(nodes, edges, rg, q, kind="deg")
        graphs[f"RG-deg_s{seed}"] = (nodes, rg)
    if "str" in nulls:
        rg, q = ab.build_rg_str(edges, seed)
        qc["RG-str"] = ab.graph_acceptance(nodes, edges, rg, q, kind="str")
        graphs[f"RG-str_s{seed}"] = (nodes, rg)
    if "topo" in nulls:
        rg, q = ab.build_rg_topo(edges, seed)
        qc["RG-topo"] = ab.graph_acceptance(nodes, edges, rg, q, kind="topo")
        graphs[f"RG-topo_s{seed}"] = (nodes, rg)
    if "sign" in nulls:
        ns, rg, q = ab.build_rg_sign(nodes, edges, seed)
        graphs[f"RG-sign_s{seed}"] = (ns, rg.filter(pl.col("sign_physio") != 0))
    return nodes, graphs, qc


def paired_response(tag, t, idx, tc, ic, nodes, edges, stim_idx, p, baseline_rate=0.0):
    n = nodes.height
    tp = p["T_base"] + p["T_pulse"]
    sc = nodes["super_class"].fill_null("not_comparable").to_numpy()
    pn = primary_neuropil(nodes)
    dist = _graph_distances(nodes, edges, stim_idx)
    eligible = np.ones(n, dtype=bool)
    eligible[stim_idx] = False
    result = dict(config=tag, windows={}, analysis_gates={
        k: p[k] for k in ("resp_min_excess", "first_passage_bin_ms",
                          "first_passage_min_spikes", "first_passage_consecutive_bins",
                          "recovery_bin_ms", "recovery_rel_tol", "recovery_sustain_ms",
                          "recovery_noise_floor_hz")})
    for name, a, b in (("early", 0.0, min(200.0, p["T_post"])),
                       ("late", min(200.0, p["T_post"]), p["T_post"])):
        ms = (t >= tp + a) & (t < tp + b)
        mc = (tc >= tp + a) & (tc < tp + b)
        ex = (np.bincount(idx[ms], minlength=n).astype(float)
              - np.bincount(ic[mc], minlength=n).astype(float))
        ex[stim_idx] = 0.0
        positive = np.maximum(ex, 0.0)
        total = positive.sum()
        responders = (ex >= p["resp_min_excess"]) & eligible
        regions = []
        for view, arr in (("super_class", sc), ("neuropil", pn)):
            for reg in np.unique(arr):
                mask = arr == reg
                series_mask = mask.copy()
                series_mask[stim_idx] = False
                ms_reg = np.isin(idx, np.flatnonzero(series_mask))
                mc_reg = np.isin(ic, np.flatnonzero(series_mask))
                lags, series = _paired_series(t[ms_reg], idx[ms_reg], tc[mc_reg], ic[mc_reg],
                                              tp, p["T_post"], max(1, int(series_mask.sum())),
                                              p["first_passage_bin_ms"])
                first = _first_passage(lags, series, max(1, int(series_mask.sum())), a, b, p)
                eligible_region = eligible & mask
                frac = responders[mask].sum() / max(1, eligible_region.sum())
                global_frac = responders.sum() / max(1, eligible.sum())
                enrichment = (frac / global_frac) if global_frac > 0 else np.nan
                regions.append(dict(view=view, region=str(reg), n_neurons=int(mask.sum()),
                                    paired_delta_rate=float(ex[mask].sum() / mask.sum() / ((b - a) / 1000.0)),
                                    paired_excess=float(ex[mask].sum()),
                                    n_responders=int(responders[mask].sum()),
                                    frac_responders=float(frac), enrichment=float(enrichment),
                                    first_passage_ms=first))
        layers = []
        for d in [0, 1, 2, 3, 4, "5+", "inf"]:
            if d == "5+":
                mask = np.isfinite(dist) & (dist >= 5)
            elif d == "inf":
                mask = np.isinf(dist)
            else:
                mask = dist == d
            layers.append(dict(dist=d, n=int(mask.sum()),
                               paired_excess_per_neuron=float(ex[mask].mean()) if mask.any() else np.nan,
                               n_responders=int(responders[mask].sum())))
        layer_node_total = sum(layer["n"] for layer in layers)
        if layer_node_total != n:
            raise RuntimeError(f"图距离层节点不守恒: {layer_node_total} != {n}")
        sc_delta = np.array([r["paired_delta_rate"] for r in regions
                             if r["view"] == "super_class"])
        specificity = float(sc_delta.std() / abs(sc_delta.mean())) if len(sc_delta) and sc_delta.mean() != 0 else np.nan
        result["windows"][name] = dict(
            start_ms=a, end_ms=b, excess_total=float(total),
            n_responders=int(responders.sum()),
            frac_responders=float(responders.sum() / max(1, eligible.sum())),
            top1pct_share=float(np.sort(positive)[-max(1, n // 100):].sum() / total)
            if total > 0 else np.nan,
            participation_ratio=float(total ** 2 / (positive ** 2).sum())
            if total > 0 and (positive ** 2).sum() > 0 else np.nan,
            specificity_cv=specificity, regions=regions, layers=layers,
            layer_node_total=layer_node_total, layer_partition_valid=True)
    lags20, delta20 = _paired_series(t, idx, tc, ic, tp, p["T_post"], n, 20.0)
    lags50, delta50 = _paired_series(t, idx, tc, ic, tp, p["T_post"], n, p["recovery_bin_ms"])
    post = result["windows"]["early"] if p["T_post"] <= 200 else None
    if post is None:
        a, b = 0.0, p["T_post"]
        ms = (t >= tp) & (t < tp + b)
        mc = (tc >= tp) & (tc < tp + b)
        ex = (np.bincount(idx[ms], minlength=n).astype(float)
              - np.bincount(ic[mc], minlength=n).astype(float))
        ex[stim_idx] = 0.0
        responders = (ex >= p["resp_min_excess"]) & eligible
        positive = np.maximum(ex, 0.0)
        total = positive.sum()
        n_responders = int(responders.sum())
        frac_responders = float(responders.sum() / max(1, eligible.sum()))
        top1 = float(np.sort(positive)[-max(1, n // 100):].sum() / total) if total > 0 else np.nan
        participation = float(total ** 2 / (positive ** 2).sum()) if total > 0 and (positive ** 2).sum() > 0 else np.nan
        excess = float(total)
    else:
        n_responders, top1, excess = post["n_responders"], post["top1pct_share"], post["excess_total"]
        frac_responders = post["frac_responders"]
        participation = post["participation_ratio"]
    result.update(n_responders=n_responders, frac_responders=frac_responders,
                  participation_ratio=participation, top1pct_share=top1, excess_total=excess,
                  specificity_cv=result["windows"]["early"]["specificity_cv"],
                  decay_tau_ms=_fit_decay(lags20, delta20),
                  recovery_ms=_paired_recovery(lags50, delta50, baseline_rate, p))
    result["reach"] = {c: int(sum(r["n_responders"] for r in result["windows"]["early"]["regions"]
                                  if r["view"] == "super_class" and r["region"] == c))
                       for c in ("descending", "motor")}
    return result


def _numeric(value):
    return float(value) if value is not None else np.nan


def collect_effect_rows(real, rg, seed, dataset=None):
    rows = []

    def add(scope, window, metric, a, b, view="", region="", distance=""):
        av, bv = _numeric(a), _numeric(b)
        row = dict(graph=rg["config"].rsplit("_s", 1)[0], source_config=rg["config"],
                   seed=seed, scope=scope, window=window,
                   view=view, region=region, distance=str(distance), metric=metric,
                   real_value=av, rg_value=bv, effect=av - bv)
        if dataset is not None:
            row["dataset"] = dataset
        rows.append(row)

    global_metrics = ("excess_total", "n_responders", "frac_responders", "top1pct_share",
                      "participation_ratio", "specificity_cv")
    region_metrics = ("paired_excess", "paired_delta_rate", "n_responders", "frac_responders",
                      "enrichment", "first_passage_ms")
    for window in ("early", "late"):
        a, b = real["windows"][window], rg["windows"][window]
        for metric in global_metrics:
            add("global", window, metric, a[metric], b[metric])
        for ra in a["regions"]:
            rb = next(r for r in b["regions"] if r["view"] == ra["view"] and r["region"] == ra["region"])
            for metric in region_metrics:
                add("region", window, metric, ra[metric], rb[metric], ra["view"], ra["region"])
        for la in a["layers"]:
            lb = next(r for r in b["layers"] if r["dist"] == la["dist"])
            for metric in ("paired_excess_per_neuron", "n_responders"):
                add("distance", window, metric, la[metric], lb[metric], distance=la["dist"])
    for metric in global_metrics + ("decay_tau_ms", "recovery_ms"):
        add("global", "post", metric, real[metric], rg[metric])
    for metric in ("descending", "motor"):
        add("global", "post", f"reach_{metric}", real["reach"][metric], rg["reach"][metric])
    return rows


def effect_intervals(rows):
    output = []
    group = ["graph", "scope", "window", "view", "region", "distance", "metric"]
    if any("dataset" in row for row in rows):
        group.insert(0, "dataset")
    keys = sorted({tuple(row[k] for k in group) for row in rows})
    for key in keys:
        selected = [row for row in rows if tuple(row[k] for k in group) == key]
        x = np.array([row["effect"] for row in selected], dtype=float)
        x = x[np.isfinite(x)]
        mean = float(x.mean()) if len(x) else np.nan
        ci = 1.96 * x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
        row = dict(zip(group, key))
        row.update(n_seeds=len(selected), n_valid=len(x), effect_mean=mean,
                   effect_ci95_low=mean - ci, effect_ci95_high=mean + ci)
        output.append(row)
    return output


def run_one(tag, nodes, edges, stim_idx, r_stim, p, reference=None):
    cfg = dict(p["cfg"], bal_bg=p["bal"])
    net = dl3.L3Net(nodes, edges, cfg, dict(dl3.P3, seed=p["sim_seed"]))
    t0 = time.time()
    t, idx, ph = run_protocol(net, stim_idx, r_stim, p)
    net = dl3.L3Net(nodes, edges, cfg, dict(dl3.P3, seed=p["sim_seed"]))
    tc, ic, phc = run_protocol(net, stim_idx, 0.0, p)
    wall = time.time() - t0
    tb_an = (p["T_base"] - 300.0) / 1000.0
    if tb_an <= 0:
        raise ValueError("基线必须长于 300ms 瞬态窗")
    mb = (t >= 300) & (t < p["T_base"])
    mc = (tc >= 300) & (tc < p["T_base"])
    t_b, i_b = t[mb], idx[mb]
    paired_baseline = bool(np.array_equal(t_b, tc[mc]) and np.array_equal(i_b, ic[mc]))
    if not paired_baseline:
        raise rt.Incomparable(f"{tag} 刺激与零刺激背景脉冲序列不一致")
    rate = len(t_b) / (nodes.height * tb_an)
    nb = int(round((p["T_base"] - 300.0) / dm.P["lif_dt"]))
    steps_b = np.floor((t_b - 300.0) / dm.P["lif_dt"]).astype(int)
    pc_b = np.bincount(steps_b, minlength=nb)[:nb]
    st, _ = dm.lif_stats_from_raster(t_b, i_b, nodes, p["T_base"] - 300.0, pc_b, dm.P)
    cv_b, ff_b = st["cv_isi_median"], st["fano_factor_10ms"]
    is_ai = bool(1 <= rate <= 20 and ff_b < 2 and 0.8 <= cv_b <= 1.2)
    if reference is None:
        ok = bool(np.isfinite([rate, cv_b, ff_b]).all() and is_ai)
        expected = dict(rate=rate, cv=cv_b, ff=ff_b)
    else:
        expected = reference
        ok = bool(is_ai
                  and abs(rate - expected["rate"]) / max(expected["rate"], 1e-9) <= p["qc_tol"][0]
                  and abs(cv_b - expected["cv"]) / max(expected["cv"], 1e-9) <= p["qc_tol"][1]
                  and abs(ff_b - expected["ff"]) / max(expected["ff"], 1e-9) <= p["qc_tol"][2])
    if not ok:
        raise rt.Incomparable(f"{tag} AI/基线硬门失败: AI={is_ai}, "
                              f"rate/CV/FF={(rate, cv_b, ff_b)}, REAL={expected}")
    res = paired_response(tag, t, idx, tc, ic, nodes, edges, stim_idx, p, baseline_rate=rate)
    res.update(bal=p["bal"], r_e=p["r_e"], r_stim=r_stim, rate_base=rate,
               stim_indices=stim_idx.tolist(),
               stim_root_ids=nodes["root_id"].to_numpy()[stim_idx].tolist(),
               baseline_qc=dict(rate=rate, expected=expected, cv=cv_b, ff=ff_b,
                                is_ai=is_ai, paired_baseline=paired_baseline, passed=bool(ok)),
               wall_time_s=round(wall, 1))
    (OUT / f"run_{tag}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    pl.DataFrame({"time_ms": t, "neuron_idx": idx, "phase": ph}).write_csv(
        OUT / f"run_{tag}_raster.csv")
    pl.DataFrame({"time_ms": tc, "neuron_idx": ic, "phase": phc}).write_csv(
        OUT / f"control_{tag}_raster.csv")
    return res


def main():
    global OUT, REGION_NODES
    import run_runtime as rt
    import dataset_adapter as da
    ap = argparse.ArgumentParser()
    rt.add_run_args(ap)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pre", action="store_true")
    mode.add_argument("--run", action="store_true")
    ap.add_argument("--bonus", action="store_true")
    ap.add_argument("--nulls", default=None,
                    help="逗号分隔的零模型列表：deg,str,topo,sign；默认由 --bonus 决定")
    ap.add_argument("--r-stim", type=float)
    ap.add_argument("--r-e", type=float, default=P_ST["r_e"])
    ap.add_argument("--f-mult", type=float, default=P_ST["f_mult"])
    ap.add_argument("--bal", type=float, default=P_ST["bal"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()

    def execute(run, _):
        global OUT, REGION_NODES
        OUT = run.out
        comparability = da.audit_dataset(run, args.dataset)
        run.write_json("comparability.json", comparability)
        run.write_json("incomparable_items.json", comparability["incomparable_items"])
        run.write_json("analysis_gates.json", {
            k: P_ST[k] for k in ("resp_min_excess", "first_passage_bin_ms",
                                  "first_passage_min_spikes", "first_passage_consecutive_bins",
                                  "recovery_bin_ms", "recovery_rel_tol", "recovery_sustain_ms",
                                  "recovery_noise_floor_hz")})
        if not comparability["comparable"]:
            raise rt.Incomparable(f"核心 schema 不可比: {comparability['missing']}")
        if comparability["schema"]["regions"]["present"] and not comparability["schema"]["regions"]["missing_columns"]:
            _, _, REGION_NODES = da.load_connectome(run, args.dataset, regions=True)
        else:
            REGION_NODES = None
        nulls = (tuple(x.strip() for x in args.nulls.split(",") if x.strip())
                 if args.nulls else
                 (("deg", "topo", "sign") if args.bonus else ("deg",)))
        all_results = []
        graph_qc = {}
        for seed in args.seeds:
            nodes, graphs, qc = build_graphs(run, args.dataset, seed,
                                             bonus=args.bonus, nulls=nulls)
            graph_qc[str(seed)] = qc
            stim_idx, stim_ids = pick_stim(nodes)
            if len(stim_idx) == 0:
                raise rt.Incomparable("刺激池为空，无法执行 E2")
            run.write_csv(f"stim_ids_s{seed}.csv", pl.DataFrame({
                "neuron_idx": stim_idx, "root_id": stim_ids, "seed": seed}))
            p = dict(P_ST, sim_seed=20240 + seed, r_e=args.r_e,
                     f_mult=args.f_mult, bal=args.bal)
            real_tag = f"REAL_s{seed}"
            if args.pre:
                if seed != args.seeds[0]:
                    continue
                rows = []
                for r_stim in P_ST["r_stim_grid"]:
                    cfg = dict(p["cfg"], bal_bg=p["bal"])
                    net = dl3.L3Net(nodes, graphs[real_tag][1], cfg, dict(dl3.P3, seed=seed))
                    t, idx, _ = run_protocol(net, stim_idx, r_stim, p)
                    tb = p["T_base"]
                    pulse = (t >= tb) & (t < tb + p["T_pulse"])
                    stim_spikes = np.isin(idx[pulse], stim_idx).sum()
                    r_group = stim_spikes / (len(stim_idx) * p["T_pulse"] / 1000.0)
                    r_all_pulse = pulse.sum() / (nodes.height * p["T_pulse"] / 1000.0)
                    base = (t >= 300) & (t < tb)
                    r_all_base = base.sum() / (nodes.height * (tb - 300) / 1000.0)
                    rows.append(dict(r_stim=r_stim, stim_group_rate=r_group,
                                     pop_rate_pulse=r_all_pulse, pop_rate_base=r_all_base,
                                     fold=float(r_all_pulse / max(r_all_base, 1e-9))))
                run.write_csv("pre_intensity.csv", pl.DataFrame(rows))
                continue
            if args.r_stim is None or args.r_stim <= 0:
                raise ValueError("--run 必须显式提供正的 --r-stim")
            reference = None
            seed_results = {}
            for tag, (nd, ed) in graphs.items():
                res = run_one(tag, nd, ed, stim_idx, args.r_stim, p, reference=reference)
                if tag == real_tag:
                    reference = {k: res["baseline_qc"][k] for k in ("rate", "cv", "ff")}
                seed_results[tag] = res
                all_results.append(res)
        run.write_json("build_qc.json", graph_qc)
        if args.run:
            rows = []
            for res in all_results:
                row = dict(config=res["config"], mean_rate_base=res["rate_base"],
                           cv_isi_median=res["baseline_qc"]["cv"],
                           fano_factor_10ms=res["baseline_qc"]["ff"],
                           is_ai=res["baseline_qc"]["is_ai"],
                           n_responders=res["n_responders"], top1pct_share=res["top1pct_share"],
                           specificity_cv=res["specificity_cv"], decay_tau_ms=res["decay_tau_ms"],
                           recovery_ms=res["recovery_ms"], excess_total=res["excess_total"])
                row["stim_root_ids"] = ";".join(res["stim_root_ids"])
                for window in ("early", "late"):
                    for key, value in res["windows"][window].items():
                        if np.isscalar(value) or value is None:
                            row[f"{window}_{key}"] = value
                rows.append(row)
            run.write_csv("summary.csv", pl.DataFrame(rows))
            run.write_json("baseline_qc.json", {r["config"]: r["baseline_qc"] for r in all_results})
            deltas = []
            for res in all_results:
                if res["config"].startswith("REAL"):
                    continue
                seed = int(res["config"].rsplit("_s", 1)[1])
                real = next(r for r in all_results if r["config"] == f"REAL_s{seed}")
                deltas.extend(collect_effect_rows(real, res, seed))
            run.write_csv("paired_effects_by_seed.csv", pl.DataFrame(deltas))
            run.write_csv("effect_summary.csv", pl.DataFrame(effect_intervals(deltas)))
    rt.run_main(args, "dynamics_stim_response", execute)


if __name__ == "__main__":
    main()
