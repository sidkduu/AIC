#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build the unpruned Flywire v783 input root (all connected neurons).

Raw data are read-only under /home/DATASET/FAFB-v783. Outputs are written to
AIC/inputs/FAFB-v783-full with the same minimal node/edge schema used for
BANC and MCNS:

  nodes.csv : root_id, flow, super_class, total_syn, sign_physio, nt_type
  edges.csv : pair-level rebuilt connectome (syn_count >= 5, Princeton release)

Usage:
  python build_full_flywire_inputs.py --output-root inputs/FAFB-v783-full
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import polars as pl

RAW = Path("/home/DATASET/FAFB-v783")
ROOT = Path(__file__).resolve().parents[2]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", type=Path, required=True)
    args = ap.parse_args()
    out = args.output_root.resolve()
    if out.exists():
        raise SystemExit(f"refusing to overwrite existing input root: {out}")
    out.mkdir(parents=True)

    edges_src = RAW / "analysis/edges/connections_rebuilt.csv"
    node_src = RAW / "data/node_df.csv"
    ei_src = RAW / "analysis/dale/neuron_ei.csv"
    nst_src = RAW / "neuropil_synapse_table.csv"

    edges = pl.read_csv(
        edges_src,
        schema_overrides={"pre_root_id": pl.Utf8, "post_root_id": pl.Utf8},
        columns=["pre_root_id", "post_root_id", "syn_count"],
    )
    connected = pl.concat([
        edges.select(pl.col("pre_root_id").alias("root_id")),
        edges.select(pl.col("post_root_id").alias("root_id")),
    ]).unique()["root_id"]
    node = pl.read_csv(node_src, schema_overrides={"root_id": pl.Utf8})
    node = node.join(connected.to_frame("root_id"), on="root_id", how="inner")

    ei = pl.read_csv(ei_src, schema_overrides={"pre_root_id": pl.Utf8}).select(
        pl.col("pre_root_id").alias("root_id"), "sign_physio", "nt_type"
    )
    nst = pl.read_csv(
        nst_src,
        schema_overrides={"root_id": pl.Utf8},
        columns=["root_id", "input synapses", "output synapses"],
    ).select(
        "root_id",
        (pl.col("input synapses") + pl.col("output synapses")).alias("total_syn"),
    )
    # Fallback total_syn for neurons absent from the neuropil synapse table:
    # use incoming plus outgoing synapse counts from the rebuilt pair edge list.
    src_tot = edges.group_by(pl.col("pre_root_id").alias("root_id")).agg(
        pl.col("syn_count").sum().alias("out_syn")
    )
    dst_tot = edges.group_by(pl.col("post_root_id").alias("root_id")).agg(
        pl.col("syn_count").sum().alias("in_syn")
    )
    fallback = src_tot.join(dst_tot, on="root_id", how="full", coalesce=True).select(
        "root_id",
        (pl.col("out_syn").fill_null(0) + pl.col("in_syn").fill_null(0)).alias("total_syn_fb"),
    )

    nodes = (
        node.select("root_id", "flow", "super_class")
        .join(ei, on="root_id", how="left")
        .join(nst, on="root_id", how="left")
        .join(fallback, on="root_id", how="left")
        .with_columns(
            pl.coalesce(["total_syn", "total_syn_fb"]).fill_null(0).cast(pl.Int64).alias("total_syn"),
            pl.col("sign_physio").fill_null(0).cast(pl.Int8),
            pl.col("nt_type").fill_null("unknown"),
        )
        .select("root_id", "flow", "super_class", "total_syn", "sign_physio", "nt_type")
        .sort("root_id")
    )

    nodes.write_csv(out / "nodes.csv")
    shutil.copyfile(edges_src, out / "edges.csv")

    manifest = dict(
        dataset="FAFB-full",
        version="Flywire v783 unpruned whole-brain graph (all connected nodes; pair-level syn_count >= 5)",
        source_edges=str(edges_src),
        source_nodes=str(node_src),
        source_dale=str(ei_src),
        source_synapse_table=str(nst_src),
        nodes=int(nodes.height),
        edges=int(edges.height),
        total_synapses=int(edges["syn_count"].sum()),
        node_sign_counts={str(k): int(v) for k, v in
                          nodes.group_by("sign_physio").len().iter_rows()},
        output_files=dict(
            nodes=dict(bytes=(out / "nodes.csv").stat().st_size,
                       sha256=sha256(out / "nodes.csv")),
            edges=dict(bytes=(out / "edges.csv").stat().st_size,
                       sha256=sha256(out / "edges.csv")),
        ),
    )
    (out / "input_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: manifest[k] for k in ("nodes", "edges", "total_synapses")}, indent=2))


if __name__ == "__main__":
    main()
