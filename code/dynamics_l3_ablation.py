#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
dynamics_l3_ablation.py — 随机图消融对照：AI 区域是否为连接组拓扑特异性质？

审稿级问题：Cabc 配置的 AI 态会不会在"任何 E/I 随机网络 + 同样参数"下也出现？

对照图（基于 t500 核心图 30,397 神经元；只取 sign≠0 的有效边 = 动力学实际看到的网络）：
  RG-deg   度数保持随机图：保持逐节点出/入度、突触前符号和出边权重重排；
           最终图必须无自环、无重复对，任一硬 QC 失败即中止。
  RG-topo  拓扑洗权重：真实拓扑不变，syn_count 在全部边上随机重洗 → 破坏局部权重结构。
  RG-sign  符号洗：真实拓扑+权重不变，神经元 nt_type 随机重排（保持 ACH/GABA/GLUT/调质
           全局计数）→ 破坏递质/Dale 的解剖分配（E/I τ_m 与通道随新符号走）。
  REAL     真实图（对照基线，参数与 dynamics_l3_experiments exp1 同协议）。

实验：每图 × bal ∈ {0.30, 0.33, 0.36} × r_e=4000（f=8，Cabc 全异质配置），
对照图各 2 个独立随机种子（重连/重洗 + 仿真流）；锚点非 AI 的 (图,bal) 补 r_e∈{2000,6000}。
AI 判定（与 exp1 一致）：率∈[1,20]Hz ∧ FF<2 ∧ CV∈[0.8,1.2]。

用法：.venv/bin/python scripts/dynamics_l3_ablation.py [--build-only]

产物仅写入 experiments/<run-id>/；REAL 与各对照图全部在本次 run 独立运行。
"""

import argparse
import json
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np
import polars as pl

import dynamics_model as dm
import dynamics_l3 as dl3
import dynamics_l3_experiments as dexp

OUT = None

P_AB = dict(
    seeds=(0, 1),
    bal_grid=(0.30, 0.33, 0.36),
    r_anchor=4000.0,
    r_probe=(2000.0, 6000.0),
    f_mult=8.0,
    T_main=1300.0,
    T_discard=300.0,
    cfg=dict(channels=True, ei_taum=True, hetero_bg=True, hetero_delay=True),
)

# ============================== 对照图构建 ==============================


def effective_edges(edges):
    """只保留 sign≠0 的有效边（动力学实际网络）。"""
    return edges.filter(pl.col("sign_physio") != 0)


def build_rg_deg(edges, seed, max_restarts=200):
    rng = np.random.default_rng(seed)
    pre = edges["pre_root_id"].to_numpy()
    post = edges["post_root_id"].to_numpy()
    sign = edges["sign_physio"].to_numpy()
    n_edges = len(pre)
    if n_edges == 0:
        raise ValueError("RG-deg 不接受空图")
    repairs = 0
    for restart in range(max_restarts):
        tgt = rng.permutation(post)
        pair_set = set(zip(pre.tolist(), tgt.tolist()))
        for _ in range(200):
            bad = list(np.flatnonzero(pre == tgt))
            seen = set()
            bad += [i for i, pair in enumerate(zip(pre.tolist(), tgt.tolist()))
                    if pair in seen or seen.add(pair)]
            if not bad:
                df = pl.DataFrame({"pre_root_id": pre, "post_root_id": tgt,
                                   "syn_count": edges["syn_count"].to_numpy(),
                                   "sign_physio": sign})
                qc = dict(n_edges_in=n_edges, n_edges_out=n_edges,
                          self_loops_remaining=0, duplicate_pairs_remaining=0,
                          repairs=repairs, restarts=restart,
                          sign_counts=df.group_by("sign_physio").len().sort("sign_physio").to_dicts())
                return df, qc
            changed = False
            for i in bad:
                for _try in range(100):
                    j = int(rng.integers(0, n_edges))
                    if j == i:
                        continue
                    new_t, old_t = tgt[j], tgt[i]
                    if new_t == pre[i] or old_t == pre[j]:
                        continue
                    if (pre[i], new_t) in pair_set or (pre[j], old_t) in pair_set:
                        continue
                    pair_set.discard((pre[i], tgt[i]))
                    pair_set.discard((pre[j], tgt[j]))
                    tgt[i], tgt[j] = new_t, old_t
                    pair_set.add((pre[i], tgt[i]))
                    pair_set.add((pre[j], tgt[j]))
                    repairs += 1
                    changed = True
                    break
            if not changed:
                break
    raise RuntimeError(f"RG-deg 在 {max_restarts} 次重启后仍无法消除自环/重复对；禁止继续实验")


def build_rg_topo(edges, seed):
    """真实拓扑，syn_count 全局重洗。"""
    rng = np.random.default_rng(seed)
    df = edges.with_columns(pl.Series("syn_count", rng.permutation(edges["syn_count"].to_numpy())))
    qc = dict(n_edges=df.height, weight_corr_with_real=None)  # 相关由构建保证为 ~0
    return df, qc


def build_rg_sign(nodes, edges, seed):
    """神经元 nt_type 随机重排（保持全局计数），重算节点与边的 sign。"""
    rng = np.random.default_rng(seed)
    nt = nodes["nt_type"].fill_null("unknown").to_numpy()
    nt_perm = rng.permutation(nt)
    map_sign = {"ACH": 1, "GABA": -1, "GLUT": -1}
    sign_new = np.array([map_sign.get(x, 0) for x in nt_perm], dtype=np.int64)
    nodes_new = nodes.with_columns(
        pl.Series("nt_type", nt_perm), pl.Series("sign_physio", sign_new))
    sign_of = dict(zip(nodes["root_id"].to_list(), sign_new))
    edges_new = edges.with_columns(
        pl.Series("sign_physio", np.array([sign_of[r] for r in edges["pre_root_id"].to_list()])))
    qc = dict(node_sign_counts=nodes_new.group_by("sign_physio").len().sort("sign_physio").to_dicts(),
              edge_sign_counts=edges_new.group_by("sign_physio").len().sort("sign_physio").to_dicts())
    return nodes_new, edges_new, qc


def build_rg_str(edges, seed, max_partner_tries=2000):
    """Strength-preserving null: weight-stratified target permutation.

    Keeps each edge's presynaptic neuron, weight and sign; permutes postsynaptic
    targets within each syn_count stratum, then repairs self-loops/duplicate pairs
    by same-stratum swaps. Preserves per-node in/out degree and in/out strength,
    presynaptic sign and the edge-weight multiset.
    """
    rng = np.random.default_rng(seed)
    pre = edges["pre_root_id"].to_numpy()
    post = edges["post_root_id"].to_numpy()
    weight = edges["syn_count"].to_numpy()
    sign = edges["sign_physio"].to_numpy()
    n_edges = len(pre)
    if n_edges == 0:
        raise ValueError("RG-str 不接受空图")
    order = np.argsort(weight, kind="stable")
    ws = weight[order]
    bounds = np.flatnonzero(np.r_[True, ws[1:] != ws[:-1], True])
    gid = np.empty(n_edges, dtype=np.int64)
    members = []
    for g, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        idx = order[a:b]
        gid[idx] = g
        members.append(idx)
    tgt = post.copy()
    for idx in members:
        if len(idx) > 2:
            tgt[idx] = rng.permutation(post[idx])
    counts = Counter(zip(pre.tolist(), tgt.tolist()))
    bad = deque([i for i in range(n_edges)
                 if pre[i] == tgt[i] or counts[(pre[i], tgt[i])] > 1])
    in_bad = set(bad)
    repairs = 0
    deferred = set()
    while bad:
        i = bad.popleft()
        in_bad.discard(i)
        if pre[i] != tgt[i] and counts[(pre[i], tgt[i])] <= 1:
            continue
        if len(members[gid[i]]) <= 2:
            deferred.add(i)
            continue
        group = members[gid[i]]
        fixed = False
        for _ in range(max_partner_tries):
            j = int(group[rng.integers(0, len(group))])
            if j == i:
                continue
            old_i = (pre[i], tgt[i])
            old_j = (pre[j], tgt[j])
            new_i = (pre[i], tgt[j])
            new_j = (pre[j], tgt[i])
            if new_i[0] == new_i[1] or new_j[0] == new_j[1]:
                continue
            if new_i == new_j or (new_i == old_j and new_j == old_i):
                continue
            removed = Counter([old_i, old_j])
            if counts[new_i] - removed.get(new_i, 0) > 0:
                continue
            if counts[new_j] - removed.get(new_j, 0) > 0:
                continue
            counts[old_i] -= 1
            counts[old_j] -= 1
            if counts[old_i] == 0:
                del counts[old_i]
            if counts[old_j] == 0:
                del counts[old_j]
            tgt[i], tgt[j] = tgt[j], tgt[i]
            counts[new_i] += 1
            counts[new_j] += 1
            repairs += 1
            for k in (i, j):
                if pre[k] == tgt[k] or counts[(pre[k], tgt[k])] > 1:
                    if k not in in_bad:
                        bad.append(k)
                        in_bad.add(k)
            fixed = True
            break
        if not fixed:
            raise RuntimeError(
                f"RG-str 无法修复边 {i}（weight={weight[i]}，组大小={len(group)}）；禁止继续实验")
    remaining_bad = [i for i in deferred
                     if pre[i] == tgt[i] or counts[(pre[i], tgt[i])] > 1]
    if remaining_bad:
        raise RuntimeError(
            f"RG-str 单元素权重组仍有 {len(remaining_bad)} 条坏边；禁止继续实验")
    df = pl.DataFrame({
        "pre_root_id": pre,
        "post_root_id": tgt,
        "syn_count": weight,
        "sign_physio": sign,
    })
    qc = dict(n_edges_in=n_edges, n_edges_out=n_edges,
              weight_strata=len(members),
              singleton_strata=sum(len(m) == 1 for m in members),
              repairs=repairs, deferred_singletons=len(deferred),
              self_loops_remaining=0, duplicate_pairs_remaining=0,
              sign_counts=df.group_by("sign_physio").len().sort("sign_physio").to_dicts())
    return df, qc


def strength_qc(edges_real, edges_rg, nodes=None):
    """Compare per-node in/out degree and in/out strength, plus outgoing weights."""
    def profile(e):
        out = e.group_by("pre_root_id").agg(
            pl.len().alias("out_deg"),
            pl.col("syn_count").sum().alias("out_str"),
            pl.col("syn_count").sort().alias("out_weights"))
        inc = e.group_by("post_root_id").agg(
            pl.len().alias("in_deg"),
            pl.col("syn_count").sum().alias("in_str"))
        return out, inc

    o1, i1 = profile(edges_real)
    o2, i2 = profile(edges_rg)
    if nodes is not None:
        ids = nodes.select("root_id")
        o1 = ids.join(o1, left_on="root_id", right_on="pre_root_id", how="left")
        o2 = ids.join(o2, left_on="root_id", right_on="pre_root_id", how="left")
        i1 = ids.join(i1, left_on="root_id", right_on="post_root_id", how="left")
        i2 = ids.join(i2, left_on="root_id", right_on="post_root_id", how="left")
        o1, o2 = o1.fill_null(0).sort("root_id"), o2.fill_null(0).sort("root_id")
        i1, i2 = i1.fill_null(0).sort("root_id"), i2.fill_null(0).sort("root_id")
        out_deg = np.array_equal(o1["out_deg"].to_numpy(), o2["out_deg"].to_numpy())
        in_deg = np.array_equal(i1["in_deg"].to_numpy(), i2["in_deg"].to_numpy())
        out_str = np.array_equal(o1["out_str"].to_numpy(), o2["out_str"].to_numpy())
        in_str = np.array_equal(i1["in_str"].to_numpy(), i2["in_str"].to_numpy())
        out_w = all((a or []) == (b or []) for a, b in
                    zip(o1["out_weights"].to_list(), o2["out_weights"].to_list()))
    else:
        oj = o1.join(o2, on="pre_root_id", how="full")
        ij = i1.join(i2, on="post_root_id", how="full")
        out_deg = bool((oj["out_deg"].fill_null(0) == oj["out_deg_right"].fill_null(0)).all())
        in_deg = bool((ij["in_deg"].fill_null(0) == ij["in_deg_right"].fill_null(0)).all())
        out_str = bool((oj["out_str"].fill_null(0) == oj["out_str_right"].fill_null(0)).all())
        in_str = bool((ij["in_str"].fill_null(0) == ij["in_str_right"].fill_null(0)).all())
        out_w = None
    return dict(out_degree_identical=bool(out_deg), in_degree_identical=bool(in_deg),
                out_strength_identical=bool(out_str), in_strength_identical=bool(in_str),
                per_node_weights_identical=out_w)


def topology_qc(edges_real, edges_rg):
    """RG-topo keeps the real binary topology and sign; only weights move."""
    topo_ok = (np.array_equal(edges_real["pre_root_id"].to_numpy(), edges_rg["pre_root_id"].to_numpy())
               and np.array_equal(edges_real["post_root_id"].to_numpy(), edges_rg["post_root_id"].to_numpy()))
    sign_ok = np.array_equal(edges_real["sign_physio"].to_numpy(), edges_rg["sign_physio"].to_numpy())
    weight_ok = bool(sorted(edges_real["syn_count"].to_list()) == sorted(edges_rg["syn_count"].to_list()))
    return dict(topology_identical=bool(topo_ok), per_edge_sign_identical=bool(sign_ok),
                weight_multiset_identical=weight_ok)


def degree_qc(edges_real, edges_rg, nodes=None):
    def profile(e):
        out = e.group_by("pre_root_id").agg(
            pl.len().alias("out"), pl.col("sign_physio").first().alias("sign"),
            pl.col("syn_count").sort().alias("weights"))
        inc = e.group_by("post_root_id").agg(pl.len().alias("in"))
        return out, inc
    o1, i1 = profile(edges_real)
    o2, i2 = profile(edges_rg)
    if nodes is not None:
        ids = nodes.select("root_id")
        o1 = ids.join(o1, left_on="root_id", right_on="pre_root_id", how="left")
        o2 = ids.join(o2, left_on="root_id", right_on="pre_root_id", how="left")
        i1 = ids.join(i1, left_on="root_id", right_on="post_root_id", how="left")
        i2 = ids.join(i2, left_on="root_id", right_on="post_root_id", how="left")
        o1 = o1.fill_null(0).sort("root_id")
        o2 = o2.fill_null(0).sort("root_id")
        i1 = i1.fill_null(0).sort("root_id")
        i2 = i2.fill_null(0).sort("root_id")
        out_ok = np.array_equal(o1["out"].to_numpy(), o2["out"].to_numpy())
        in_ok = np.array_equal(i1["in"].to_numpy(), i2["in"].to_numpy())
        sign_ok = np.array_equal(o1["sign"].to_numpy(), o2["sign"].to_numpy())
        weights_ok = all(a == b for a, b in zip(o1["weights"].to_list(), o2["weights"].to_list()))
    else:
        out_join = o1.join(o2, on="pre_root_id", how="full")
        in_join = i1.join(i2, on="post_root_id", how="full")
        out_ok = bool((out_join["out"].fill_null(0) == out_join["out_right"].fill_null(0)).all())
        in_ok = bool((in_join["in"].fill_null(0) == in_join["in_right"].fill_null(0)).all())
        sign_join = o1.join(o2.select("pre_root_id", "sign"), on="pre_root_id", how="full")
        sign_ok = bool((sign_join["sign"] == sign_join["sign_right"]).all())
        weights_ok = None
    return dict(out_degree_identical=bool(out_ok), in_degree_identical=bool(in_ok),
                per_node_sign_identical=bool(sign_ok), per_node_weights_identical=weights_ok)


def graph_acceptance(nodes, real, rg, qc, kind="deg"):
    pairs = list(zip(rg["pre_root_id"].to_list(), rg["post_root_id"].to_list()))
    node_sign = dict(zip(nodes["root_id"].to_list(), nodes["sign_physio"].to_list()))
    sign_consistent = all(node_sign[pre] == sign for pre, sign in
                          zip(rg["pre_root_id"].to_list(), rg["sign_physio"].to_list()))
    hard = dict(self_loops=sum(a == b for a, b in pairs),
                duplicate_pairs=len(pairs) - len(set(pairs)),
                finite_positive_weights=bool(np.isfinite(rg["syn_count"].to_numpy()).all()
                                             and (rg["syn_count"] > 0).all()),
                node_sign_consistent=sign_consistent,
                edge_count_identical=real.height == rg.height)
    if kind == "deg":
        hard.update(degree_qc(real, rg, nodes))
    elif kind == "str":
        hard.update(degree_qc(real, rg, nodes))
        hard.update(strength_qc(real, rg, nodes))
    elif kind == "topo":
        hard.update(topology_qc(real, rg))
    else:
        raise ValueError(f"未知的零模型类型: {kind}")
    passed = (hard["self_loops"] == 0 and hard["duplicate_pairs"] == 0
              and all(v is True for k, v in hard.items()
                      if k not in ("self_loops", "duplicate_pairs")))
    result = dict(passed=bool(passed), builder=qc, hard_gates=hard)
    if not passed:
        raise RuntimeError(f"RG-{kind} 强制验收失败: {result}")
    return result


# ============================== 单点运行 ==============================


def run_one(tag, nodes, edges, bal, r_med, seed):
    cfg = dict(P_AB["cfg"], bal_bg=bal)
    net = dl3.L3Net(nodes, edges, cfg, dl3.P3)
    rng = np.random.default_rng(dl3.P3["seed"] + seed * 131 + 7)
    net.reset_state()
    net.set_bg(r_med, cfg["hetero_bg"], rng, dl3.P3["sigma_ln_bg"])
    t0 = time.time()
    t_ms, idx, pc = net.run(P_AB["T_main"], P_AB["f_mult"] * net.w_syn, rng, record=True)
    wall = time.time() - t0
    keep = t_ms >= P_AB["T_discard"]
    t_an, idx_an = t_ms[keep], idx[keep]
    pc_an = pc[int(round(P_AB["T_discard"] / net.dt)):]
    stats = dl3.config_stats(t_an, idx_an, nodes, P_AB["T_main"] - P_AB["T_discard"], pc_an, dl3.P3)
    is_ai, path = dexp.ai_verdict(stats)
    stats.update(config=tag, bal=bal, r_med=r_med, seed=seed,
                 ai_exp=dict(is_ai=is_ai, pathology=path), wall_time_s=round(wall, 1))
    (OUT / f"run_{tag}.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"[{tag}] rate={stats['mean_rate_hz']:.2f} CV={stats['cv_isi_median']:.2f} "
          f"FF={stats['fano_factor_10ms']:.2f} -> {path}", flush=True)
    return stats


def row_of(stats, graph, seed):
    return dict(graph=graph, seed=seed, bal=stats["bal"], r_med=stats["r_med"],
                mean_rate_hz=stats["mean_rate_hz"], rate_E_hz=stats["rate_E_hz"],
                rate_I_hz=stats["rate_I_hz"], cv_isi_median=stats["cv_isi_median"],
                fano_factor_10ms=stats["fano_factor_10ms"],
                welch_peak_hz=stats["welch_peak_hz"], welch_prom=stats["welch_prom"],
                is_ai=stats["ai_exp"]["is_ai"], pathology=stats["ai_exp"]["pathology"])


def main():
    global OUT
    import run_runtime as rt
    import dataset_adapter as da
    ap = argparse.ArgumentParser()
    rt.add_run_args(ap)
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
    args = ap.parse_args()

    def execute(run, _):
        global OUT
        OUT = run.out
        nodes, edges_all = da.load_connectome(run, args.dataset)
        edges = effective_edges(edges_all)
        pairs = list(zip(edges["pre_root_id"].to_list(), edges["post_root_id"].to_list()))
        if any(a == b for a, b in pairs) or len(pairs) != len(set(pairs)):
            raise ValueError("REAL 含自环或重复对，E2 拒绝继续")
        qc = {"REAL": dict(n_edges=edges.height, self_loops=0, duplicate_pairs=0)}
        graphs = {("REAL", seed): (nodes, edges) for seed in args.seeds}
        for seed in args.seeds:
            rg, q = build_rg_deg(edges, seed)
            qc[f"RG-deg_s{seed}"] = graph_acceptance(nodes, edges, rg, q)
            graphs[("RG-deg", seed)] = (nodes, rg)
            rg, q = build_rg_topo(edges, seed)
            qc[f"RG-topo_s{seed}"] = q
            graphs[("RG-topo", seed)] = (nodes, rg)
            ns, rg, q = build_rg_sign(nodes, edges, seed)
            qc[f"RG-sign_s{seed}"] = q
            graphs[("RG-sign", seed)] = (ns, rg.filter(pl.col("sign_physio") != 0))
        run.write_json("build_qc.json", qc)
        if args.build_only:
            return
        rows = []
        for (gname, seed), (nd, ed) in graphs.items():
            for bal in P_AB["bal_grid"]:
                tag = f"{gname}_s{seed}_bal{bal}_re4000"
                stats = run_one(tag, nd, ed, bal, P_AB["r_anchor"], seed)
                rows.append(row_of(stats, gname, seed))
                if not stats["ai_exp"]["is_ai"]:
                    for r2 in P_AB["r_probe"]:
                        tag2 = f"{gname}_s{seed}_bal{bal}_re{int(r2)}"
                        s2 = run_one(tag2, nd, ed, bal, r2, seed)
                        rows.append(row_of(s2, gname, seed))
        run.write_csv("ablation_summary.csv", pl.DataFrame(rows))
    rt.run_main(args, "dynamics_l3_ablation", execute)


if __name__ == "__main__":
    main()
