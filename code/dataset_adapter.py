import polars as pl

REQUIRED_NODE_COLUMNS = ("root_id", "flow", "super_class", "total_syn", "sign_physio", "nt_type")
REQUIRED_EDGE_COLUMNS = ("pre_root_id", "post_root_id", "syn_count", "sign_physio")
REGION_COLUMNS = ("root_id", "neuropil", "in_syn", "frac_in_subgraph")


def paths_for(dataset):
    if dataset == "FAFB":
        return dict(
            edges="analysis/pruned_t500/whole_brain_edges.csv",
            nodes="analysis/pruned_t500/active_neurons.csv",
            ei="analysis/dale/neuron_ei.csv",
            regions="analysis/subgraphs/subgraph_nodes.csv",
        )
    return dict(edges="edges.csv", nodes="nodes.csv", ei=None, regions="regions.csv")


def audit_dataset(run, dataset):
    paths = paths_for(dataset)
    if dataset == "FAFB":
        required = dict(nodes=["root_id", "flow", "super_class", "total_syn"],
                        edges=["pre_root_id", "post_root_id", "syn_count"],
                        ei=["pre_root_id", "sign_physio", "nt_type"],
                        regions=list(REGION_COLUMNS))
    else:
        required = dict(nodes=list(REQUIRED_NODE_COLUMNS),
                        edges=["pre_root_id", "post_root_id", "syn_count"],
                        regions=list(REGION_COLUMNS))
    schema = {}
    core_missing = []
    for name, wanted in required.items():
        relative = paths.get(name)
        path = run.input_file(relative, required=False) if relative else None
        columns = pl.read_csv(path, n_rows=0).columns if path else []
        absent = [c for c in wanted if c not in columns]
        schema[name] = dict(path=relative, present=path is not None,
                            required=wanted, columns=columns, missing_columns=absent)
        if name != "regions" and (path is None or absent):
            core_missing.append(f"{name}:{','.join(absent) if absent else 'file'}")
    required_regions = ["AL", "MB_CA", "EB/FB"]
    region_status = {name: False for name in required_regions}
    region_counts = {}
    if schema["regions"]["present"] and not schema["regions"]["missing_columns"]:
        r = pl.read_csv(run.input_file(paths["regions"]), columns=["root_id", "neuropil"])
        counts = r.group_by("neuropil").len()
        region_counts = {str(row["neuropil"]): row["len"] for row in counts.iter_rows(named=True)}
        if dataset == "FAFB":
            region_status = dict(AL=any(x in region_counts for x in ("AL_L", "AL_R")),
                                 MB_CA=any(x in region_counts for x in ("MB_CA_L", "MB_CA_R")),
                                 **{"EB/FB": all(x in region_counts for x in ("EB", "FB"))})
        else:
            region_status = {name: name in region_counts for name in required_regions}
    super_classes = []
    if schema["nodes"]["present"] and "super_class" in schema["nodes"]["columns"]:
        sc = pl.read_csv(run.input_file(paths["nodes"]), columns=["super_class"])
        counts = sc.group_by("super_class").len()
        super_classes = [dict(super_class=str(row["super_class"]), n=row["len"])
                         for row in counts.iter_rows(named=True)]
    items = [dict(scope="schema", item=x, comparable=False, reason="core schema missing")
             for x in core_missing]
    items += [dict(scope="region", item=name, comparable=False,
                   reason="preferred region missing; use super_class fallback")
              for name, ok in region_status.items() if not ok]
    region_ok = all(region_status.values())
    comparable = not core_missing and bool(super_classes)
    return dict(dataset=dataset, comparable=comparable,
                missing=core_missing + [x["item"] for x in items if x["scope"] == "region"],
                schema=schema,
                required_schema=dict(nodes=list(REQUIRED_NODE_COLUMNS),
                                     edges=list(REQUIRED_EDGE_COLUMNS),
                                     regions=list(REGION_COLUMNS)),
                preferred_regions=required_regions, region_comparable=region_status,
                region_counts=region_counts,
                analysis_levels=dict(preferred_regions=region_ok,
                                     super_class_fallback=bool(super_classes)),
                super_class_fallback=dict(available=bool(super_classes), classes=super_classes),
                incomparable_items=items)


def load_connectome(run, dataset="FAFB", regions=False):
    paths = paths_for(dataset)
    ep = run.input_file(paths["edges"])
    np_ = run.input_file(paths["nodes"])
    nodes = pl.read_csv(np_, schema_overrides={"root_id": pl.Utf8})
    edges = pl.read_csv(ep, schema_overrides={"pre_root_id": pl.Utf8, "post_root_id": pl.Utf8},
                        columns=["pre_root_id", "post_root_id", "syn_count"])
    if dataset == "FAFB":
        ei = pl.read_csv(run.input_file(paths["ei"]),
                         schema_overrides={"pre_root_id": pl.Utf8}).select(
            ["pre_root_id", "sign_physio", "nt_type"])
        nodes = nodes.join(ei, left_on="root_id", right_on="pre_root_id", how="left")
    else:
        missing = [c for c in REQUIRED_NODE_COLUMNS if c not in nodes.columns]
        if missing:
            raise ValueError(f"{dataset} 节点 schema 缺失，不可比: {missing}")
        ei = nodes.select(pl.col("root_id").alias("pre_root_id"), "sign_physio", "nt_type")
    for col in REQUIRED_NODE_COLUMNS:
        if col not in nodes.columns:
            raise ValueError(f"节点 schema 缺失: {col}")
    if nodes["root_id"].n_unique() != nodes.height:
        raise ValueError("节点 root_id 不唯一")
    nodes = nodes.with_columns(pl.col("sign_physio").fill_null(0),
                               pl.col("nt_type").fill_null("unknown")).with_row_index("idx")
    edges = edges.join(ei.select(["pre_root_id", "sign_physio"]), on="pre_root_id", how="left")
    edges = edges.with_columns(pl.col("sign_physio").fill_null(0))
    ids = set(nodes["root_id"].to_list())
    unknown = (set(edges["pre_root_id"].to_list()) | set(edges["post_root_id"].to_list())) - ids
    if unknown:
        raise ValueError(f"边端点缺少节点注解: {len(unknown)}")
    if not regions:
        return nodes, edges
    rp = paths["regions"]
    if rp is None:
        raise ValueError(f"{dataset} 缺少脑区映射，不可比")
    region_nodes = pl.read_csv(run.input_file(rp), schema_overrides={"root_id": pl.Utf8})
    missing = [c for c in REGION_COLUMNS if c not in region_nodes.columns]
    if missing:
        raise ValueError(f"脑区 schema 缺失，不可比: {missing}")
    return nodes, edges, region_nodes
