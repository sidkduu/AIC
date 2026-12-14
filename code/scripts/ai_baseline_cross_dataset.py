#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Extract REAL and RG-deg asynchronous-irregular baseline QC from E2b/E3/E3b runs.

The original version read only runs that saved ``baseline_qc``.  A run that
failed the joint AI + baseline-match gate raised before the run JSON was
written, so it disappeared from the summary.  The ``incomparable.json`` file
records the same gate decision, including the AI verdict and the rate/CV/FF
values.  This version parses those records as well, so the denominator is the
number of attempted runs, not the number that passed the match gate.

It also includes the Flywire E2b RG-deg baseline checks, which were previously
omitted, and can read the source workspace directly.
"""
import argparse
import json
import re
import time
from pathlib import Path

import polars as pl

REASON_RE = re.compile(
    r"AI=(True|False), rate/CV/FF=\(([^)]*)\)"
)


def parse_incomparable(path: Path):
    """Parse the rate/CV/FF and AI verdict from an incomparable reason."""
    try:
        reason = json.loads(path.read_text(encoding="utf-8")).get("reason", "")
    except Exception:
        return {}
    m = REASON_RE.search(reason)
    if not m:
        return {"status": "incomparable_unparsed", "reason": reason}
    vals = [float(x) for x in m.group(2).split(",")]
    return dict(
        status="incomparable",
        is_ai=m.group(1) == "True",
        passed=False,
        rate=vals[0] if len(vals) > 0 else None,
        cv=vals[1] if len(vals) > 1 else None,
        ff=vals[2] if len(vals) > 2 else None,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--source-experiments",
        default="/home/DATA/ConnetAnalys/RAC/experiments",
        help="Workspace that holds the E2b/E3/E3b run directories (pass the RAC "
        "workspace explicitly to re-extract from the sibling project).",
    )
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.source_experiments)
    started = time.strftime("%Y-%m-%dT%H:%M:%S")

    sources = [
        ("E3", "BANC", "RAC-E3-main-BANC-20261101-s*"),
        ("E3", "MCNS", "RAC-E3-main-MCNS-20261101-s*"),
        ("E3b", "BANC", "RAC-E3b-main-BANC-20261101-s*"),
        ("E3b", "MCNS", "RAC-E3b-main-MCNS-20261101-s*"),
        ("E2b", "Flywire", "RAC-E2b-main-20261101-s*"),
    ]

    rows = []
    for stage, dataset, pattern in sources:
        for d in sorted(root.glob(pattern)):
            try:
                seed = int(d.name.rsplit("-s", 1)[1])
            except ValueError:
                continue
            for graph, prefix in (("REAL", "run_REAL_s"), ("RG-deg", "run_RG-deg_s")):
                p = d / f"{prefix}{seed}.json"
                base = dict(stage=stage, dataset=dataset, seed=seed, graph=graph)
                if p.exists():
                    q = json.load(open(p, encoding="utf-8")).get("baseline_qc", {})
                    rows.append(dict(
                        **base, status="run_json",
                        rate=q.get("rate"), cv=q.get("cv"), ff=q.get("ff"),
                        is_ai=q.get("is_ai"), passed=q.get("passed"),
                    ))
                elif (d / "incomparable.json").exists():
                    rows.append(dict(**base, **parse_incomparable(d / "incomparable.json")))
                else:
                    rows.append(dict(**base, status="not_attempted",
                                     rate=None, cv=None, ff=None,
                                     is_ai=None, passed=None))

    df = pl.DataFrame(rows)
    df.write_csv(out / "summary.csv")
    agg = (df.group_by(["stage", "dataset", "graph"]).agg(
        pl.col("status").filter(pl.col("status") != "not_attempted").len().alias("n_attempted"),
        pl.col("is_ai").fill_null(False).sum().alias("n_ai"),
        pl.col("passed").fill_null(False).sum().alias("n_passed"),
        (pl.col("status") == "incomparable").sum().alias("n_match_failed"),
        (pl.col("status") == "not_attempted").sum().alias("n_not_attempted"),
    ).sort(["stage", "dataset", "graph"]))
    agg.write_csv(out / "summary_by_group.csv")

    manifest = dict(
        run_id=out.name,
        entry="ai_baseline_cross_dataset",
        status="completed",
        started_at=started,
        finished_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
        command=["ai_baseline_cross_dataset.py", "--out", str(out),
                 "--source-experiments", str(root)],
        parameters={"source_experiments": str(root)},
        outputs=["summary.csv", "summary_by_group.csv"],
        note=("The AI denominator is the number of attempted runs. Runs that "
              "failed the baseline-match gate are parsed from incomparable.json "
              "and keep their recorded AI verdict."),
    )
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    print(agg)


if __name__ == "__main__":
    main()
