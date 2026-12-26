#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build frozen BANC/MCNS input roots for AIC E3.

Implements docs/RAC-E3-input-freeze-20261101.md. Raw data are read-only; outputs are
AIC-generated nodes.csv / edges.csv / input_manifest.json under inputs/.

Usage:
  python build_e3_inputs.py --dataset BANC  --output-root inputs/BANC-v888
  python build_e3_inputs.py --dataset MCNS --output-root inputs/MCNS-v1.0
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]
BANC_DIR = Path('/home/DATASET/bancData/compiled_data/banc_888')
MCNS_DIR = Path('/home/DATASET/MCNS/flat-connectome')

RAW = {
    'BANC': dict(
        meta=BANC_DIR / 'banc_888_meta.feather',
        edges=BANC_DIR / 'banc_888_edgelist_simple_v3.feather',
        nt=BANC_DIR / 'banc_888_neurotransmitter_prediction_v2.csv',
        version='BANC v888, edgelist v3 (synapses size >= 10)',
    ),
    'MCNS': dict(
        meta=MCNS_DIR / 'body-annotations-male-cns-v1.0-minconf-0.5.feather',
        edges=MCNS_DIR / 'connectome-weights-male-cns-v1.0-minconf-0.5-significant-only.feather',
        nt=MCNS_DIR / 'body-neurotransmitters-male-cns-v1.0.feather',
        version='MaleCNS v1.0, significant-only (minconf 0.5)',
    ),
}

BANC_MAP = {
    'optic_lobe_intrinsic': 'optic',
    'central_brain_intrinsic': 'central',
    'ventral_nerve_cord_intrinsic': 'vnc_intrinsic',
    'sensory_ascending': 'sensory',
    'sensory_descending': 'sensory',
}

MCNS_MAP = {
    'ol_intrinsic': 'optic',
    'cb_intrinsic': 'central',
    'vnc_intrinsic': 'vnc_intrinsic',
    'ascending_neuron': 'ascending',
    'efferent_ascending': 'ascending',
    'descending_neuron': 'descending',
    'descending_neuron_tbc': 'descending',
    'efferent_descending': 'descending',
    'vnc_motor': 'motor',
    'cb_motor': 'motor',
    'vnc_efferent': 'motor',
    'cb_efferent': 'motor',
    'visual_projection': 'visual_projection',
    'visual_projection_tbc': 'visual_projection',
    'visual_centrifugal': 'visual_centrifugal',
    'cb_endocrine': 'endocrine',
    'vnc_endocrine': 'endocrine',
    'ENS': 'ENS',
    'vnc_tbc': 'vnc_tbc',
}

NT_RULES = {
    'acetylcholine': ('ACH', 1), 'ach': ('ACH', 1),
    'gaba': ('GABA', -1),
    'glutamate': ('GLUT', -1), 'glut': ('GLUT', -1),
    'histamine': ('HIST', 0),
    'dopamine': ('DA', 0),
    'octopamine': ('OCT', 0),
    'serotonin': ('SER', 0),
    'tyramine': ('TYR', 0),
}


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def map_nt(value):
    if value is None:
        return 'unknown', 0
    key = str(value).strip().lower()
    return NT_RULES.get(key, ('unknown', 0))


def harmonize_banc(sc):
    if sc is None:
        return None
    if sc in BANC_MAP:
        return BANC_MAP[sc]
    if sc.endswith('_sensory') or 'sensory' in sc:
        return 'sensory'
    return sc


def harmonize_mcns(sc):
    if sc is None:
        return None
    if sc in MCNS_MAP:
        return MCNS_MAP[sc]
    if 'sensory' in sc:
        return 'sensory'
    if 'intrinsic' in sc:
        return 'vnc_intrinsic'
    if 'endocrine' in sc:
        return 'endocrine'
    if 'motor' in sc or 'efferent' in sc:
        return 'motor'
    return sc


def flow_for(sc):
    if sc == 'sensory' or sc == 'ascending':
        return 'afferent'
    if sc in ('descending', 'motor', 'endocrine'):
        return 'efferent'
    return 'intrinsic'


def pair_duplicate_count(edges):
    return int(edges.height - edges.select(['pre_root_id', 'post_root_id']).unique().height)


def sign_counts(frame, col):
    return {str(r[col]): int(r['len']) for r in
            frame.group_by(col).len().sort(col).iter_rows(named=True)}


def build_banc(out_root):
    raw = RAW['BANC']
    meta = pl.read_ipc(raw['meta'], columns=['banc_888_id', 'root_id', 'super_class',
                                             'flow', 'status', 'proofread'])
    keep = meta.filter(
        pl.col('super_class').is_not_null()
        & ~pl.col('super_class').is_in(['glia', 'not_a_neuron', 'trachea'])
    ).unique(subset=['banc_888_id'], keep='first').drop('root_id')
    if keep['banc_888_id'].n_unique() != keep.height:
        raise RuntimeError('BANC node key not unique after filter')
    edges = pl.read_ipc(raw['edges'], columns=['pre', 'post', 'count']).rename(
        {'pre': 'pre_root_id', 'post': 'post_root_id', 'count': 'syn_count'})
    ids = keep.select('banc_888_id')
    edges = edges.join(ids.rename({'banc_888_id': 'pre_root_id'}), on='pre_root_id', how='semi')
    edges = edges.join(ids.rename({'banc_888_id': 'post_root_id'}), on='post_root_id', how='semi')
    n_before = edges.height
    selfloops = int((edges['pre_root_id'] == edges['post_root_id']).sum())
    edges = edges.filter(pl.col('pre_root_id') != pl.col('post_root_id'))
    dups = pair_duplicate_count(edges)
    if dups:
        raise RuntimeError(f'BANC duplicate pairs: {dups}')

    nt = pl.read_csv(raw['nt'], columns=['root_id', 'neurotransmitter_predicted'])
    nt = nt.with_columns(pl.col('root_id').cast(pl.Utf8)).unique(subset=['root_id'], keep='first')
    nodes = keep.rename({'banc_888_id': 'root_id'}).join(
        nt.rename({'root_id': 'root_id', 'neurotransmitter_predicted': 'raw_nt'}),
        on='root_id', how='left')
    nodes = nodes.with_columns(
        pl.col('super_class').map_elements(harmonize_banc, return_dtype=pl.Utf8).alias('super_class'),
        pl.col('flow').alias('original_flow'),
    )
    nodes = nodes.with_columns(
        pl.col('super_class').map_elements(flow_for, return_dtype=pl.Utf8).alias('flow'),
        pl.col('super_class').map_elements(harmonize_banc, return_dtype=pl.Utf8).alias('original_super_class'),
    )
    # original_super_class must be the native label: rebuild explicitly
    native = keep.rename({'banc_888_id': 'root_id'}).select(
        ['root_id', pl.col('super_class').alias('original_super_class')])
    nodes = nodes.drop('original_super_class').join(native, on='root_id', how='left')
    nodes = nodes.with_columns([
        pl.col('raw_nt').map_elements(lambda x: map_nt(x)[0], return_dtype=pl.Utf8).alias('nt_type'),
        pl.col('raw_nt').map_elements(lambda x: map_nt(x)[1], return_dtype=pl.Int64).alias('sign_physio'),
    ])

    out_s = edges.group_by('pre_root_id').agg(pl.col('syn_count').sum().alias('out_syn'))
    in_s = edges.group_by('post_root_id').agg(pl.col('syn_count').sum().alias('in_syn'))
    nodes = nodes.join(out_s, left_on='root_id', right_on='pre_root_id', how='left')
    nodes = nodes.join(in_s, left_on='root_id', right_on='post_root_id', how='left')
    nodes = nodes.with_columns(
        (pl.col('out_syn').fill_null(0) + pl.col('in_syn').fill_null(0)).alias('total_syn')
    ).drop(['out_syn', 'in_syn'])
    edges = edges.join(
        nodes.select(['root_id', 'sign_physio']).rename({'root_id': 'pre_root_id'}),
        on='pre_root_id', how='left').with_columns(pl.col('sign_physio').fill_null(0))
    return nodes, edges, dict(n_before=n_before, selfloops=selfloops, dups=dups)


def build_mcns(out_root):
    raw = RAW['MCNS']
    ann = pl.read_ipc(raw['meta'], columns=['bodyId', 'superclass', 'class', 'subclass',
                                            'status', 'somaSide', 'somaNeuromere'])
    keep = ann.filter(pl.col('superclass').is_not_null()).unique(subset=['bodyId'], keep='first')
    if keep['bodyId'].n_unique() != keep.height:
        raise RuntimeError('MCNS node key not unique')
    edges = pl.read_ipc(raw['edges'], columns=['body_pre', 'body_post', 'weight']).rename(
        {'body_pre': 'pre_root_id', 'body_post': 'post_root_id', 'weight': 'syn_count'})
    ids = keep.select('bodyId')
    edges = edges.join(ids.rename({'bodyId': 'pre_root_id'}), on='pre_root_id', how='semi')
    edges = edges.join(ids.rename({'bodyId': 'post_root_id'}), on='post_root_id', how='semi')
    n_before = edges.height
    selfloops = int((edges['pre_root_id'] == edges['post_root_id']).sum())
    edges = edges.filter(pl.col('pre_root_id') != pl.col('post_root_id'))
    dups = pair_duplicate_count(edges)
    if dups:
        raise RuntimeError(f'MCNS duplicate pairs: {dups}')

    nt = pl.read_ipc(raw['nt'], columns=['body', 'consensus_nt']).unique(subset=['body'], keep='first')
    nodes = keep.rename({'bodyId': 'root_id'}).join(
        nt.rename({'body': 'root_id', 'consensus_nt': 'raw_nt'}), on='root_id', how='left')
    nodes = nodes.with_columns(
        pl.col('superclass').alias('original_super_class'),
        pl.col('superclass').map_elements(harmonize_mcns, return_dtype=pl.Utf8).alias('super_class'),
    )
    nodes = nodes.with_columns(
        pl.col('super_class').map_elements(flow_for, return_dtype=pl.Utf8).alias('flow'),
        pl.lit(None, dtype=pl.Utf8).alias('original_flow'),
        pl.col('raw_nt').map_elements(lambda x: map_nt(x)[0], return_dtype=pl.Utf8).alias('nt_type'),
        pl.col('raw_nt').map_elements(lambda x: map_nt(x)[1], return_dtype=pl.Int64).alias('sign_physio'),
    )
    out_s = edges.group_by('pre_root_id').agg(pl.col('syn_count').sum().alias('out_syn'))
    in_s = edges.group_by('post_root_id').agg(pl.col('syn_count').sum().alias('in_syn'))
    nodes = nodes.join(out_s, left_on='root_id', right_on='pre_root_id', how='left')
    nodes = nodes.join(in_s, left_on='root_id', right_on='post_root_id', how='left')
    nodes = nodes.with_columns(
        (pl.col('out_syn').fill_null(0) + pl.col('in_syn').fill_null(0)).alias('total_syn')
    ).drop(['out_syn', 'in_syn'])
    edges = edges.join(
        nodes.select(['root_id', 'sign_physio']).rename({'root_id': 'pre_root_id'}),
        on='pre_root_id', how='left').with_columns(pl.col('sign_physio').fill_null(0))
    return nodes, edges, dict(n_before=n_before, selfloops=selfloops, dups=dups)


def finish(dataset, out_root, nodes, edges, qc):
    out_root = Path(out_root)
    if out_root.exists():
        sys.exit(f'refusing to overwrite {out_root}')
    out_root.mkdir(parents=True)

    nodes = nodes.with_columns(
        pl.col('sign_physio').fill_null(0).cast(pl.Int64),
        pl.col('nt_type').fill_null('unknown'),
    ).select(['root_id', 'flow', 'super_class', 'total_syn', 'sign_physio',
              'nt_type', 'original_super_class', 'original_flow', 'raw_nt']).sort('root_id')
    edges = edges.select(['pre_root_id', 'post_root_id', 'syn_count', 'sign_physio'])
    if (nodes['root_id'].n_unique() != nodes.height or nodes['root_id'].null_count()):
        raise RuntimeError('node IDs not unique/non-null')
    nodes.write_csv(out_root / 'nodes.csv')
    edges.write_csv(out_root / 'edges.csv')

    eff = edges.filter(pl.col('sign_physio') != 0)
    manifest = dict(
        dataset=dataset,
        version=RAW[dataset]['version'],
        builder=dict(path=str(Path(__file__).relative_to(ROOT)),
                     sha256=sha256(Path(__file__))),
        raw_files=[dict(path=str(p), bytes=p.stat().st_size, sha256=sha256(p))
                   for p in (RAW[dataset]['meta'], RAW[dataset]['edges'], RAW[dataset]['nt'])],
        output_files=dict(
            nodes=dict(path='nodes.csv', bytes=(out_root / 'nodes.csv').stat().st_size,
                       sha256=sha256(out_root / 'nodes.csv')),
            edges=dict(path='edges.csv', bytes=(out_root / 'edges.csv').stat().st_size,
                       sha256=sha256(out_root / 'edges.csv')),
        ),
        nodes=int(nodes.height), edges=int(edges.height),
        edges_in_filtered_source=int(qc['n_before']),
        dropped_self_loops=int(qc['selfloops']),
        duplicate_pairs=int(qc['dups']),
        effective_edges=int(eff.height),
        total_synapses=int(edges['syn_count'].sum()),
        node_sign_counts=sign_counts(nodes, 'sign_physio'),
        edge_sign_counts=sign_counts(edges, 'sign_physio'),
        missing_nt=int(nodes.filter(pl.col('raw_nt').is_null()).height),
        nt_counts={str(r['nt_type']): int(r['len']) for r in
                   nodes.group_by('nt_type').len().sort('len', descending=True).iter_rows(named=True)},
        super_class_counts={str(r['super_class']): int(r['len']) for r in
                            nodes.group_by('super_class').len().sort('len', descending=True).iter_rows(named=True)},
        flow_counts={str(r['flow']): int(r['len']) for r in
                     nodes.group_by('flow').len().sort('flow').iter_rows(named=True)},
        regions=dict(present=False,
                     reason='AL, MB_CA and EB/FB are not defined at this level; super_class fallback'),
        harmonization=dict(banc=BANC_MAP, mcns=MCNS_MAP,
                           nt={k: {'nt_type': v[0], 'sign': v[1]} for k, v in NT_RULES.items()},
                           flow='sensory/ascending=afferent; descending/motor/endocrine=efferent; else intrinsic'),
    )
    (out_root / 'input_manifest.json').write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({k: manifest[k] for k in
                      ('dataset', 'nodes', 'edges', 'effective_edges', 'dropped_self_loops',
                       'duplicate_pairs', 'node_sign_counts', 'edge_sign_counts')}, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', required=True, choices=['BANC', 'MCNS'])
    ap.add_argument('--output-root', required=True, type=Path)
    args = ap.parse_args()
    if args.dataset == 'BANC':
        nodes, edges, qc = build_banc(args.output_root)
    else:
        nodes, edges, qc = build_mcns(args.output_root)
    finish(args.dataset, args.output_root, nodes, edges, qc)


if __name__ == '__main__':
    main()
