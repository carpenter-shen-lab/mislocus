"""Command line: score a feature table on every axis and compare it with the paper.

    mislocus evaluate --features 'my/{batch}.parquet' --name my-model [--backend gpu] [--out results/]
    mislocus paper                      # the paper's values
    mislocus settings                   # the paper's settings
"""
from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def main(argv=None) -> int:
    import mislocus as ml
    ap = argparse.ArgumentParser(prog='mislocus', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', help='dataset folder (default MISLOCUS_DATA)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ev = sub.add_parser('evaluate', help='score per-batch features and evaluate every axis')
    ev.add_argument('--features', required=True, help="path pattern with {batch}, one parquet per batch")
    ev.add_argument('--name', default='my-features')
    ev.add_argument('--batches', nargs='+', default=ml.BATCHES)
    ev.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    ev.add_argument('--prepare', action='store_true', help='apply the paper embedding recipe first (mislocus.prepare)')
    ev.add_argument('--expert', help='localization_labels.csv from labels/expert/derive_expert_labels.py')
    ev.add_argument('--out', type=Path, default=Path('mislocus-results'))
    sub.add_parser('paper', help="print the paper's values")
    sub.add_parser('settings', help="list the paper's settings")
    a = ap.parse_args(argv)
    ds = ml.load(a.data)
    if a.cmd == 'settings':
        print(ds.settings.to_string(index=False)); return 0
    if a.cmd == 'paper':
        print(ml.paper_results(ds).to_string(index=False)); return 0
    feats = {b: pl.read_parquet(a.features.format(batch=b)) for b in a.batches}
    if a.prepare:
        feats = {b: ml.prepare(f) for b, f in feats.items()}
    scores = ml.score(feats, name=a.name, backend=a.backend, ds=ds)
    res = ml.evaluate(scores, ds, expert=a.expert)
    a.out.mkdir(parents=True, exist_ok=True)
    res.to_csv(a.out / 'evaluation.csv', index=False)
    cmp = ml.compare(res, ml.paper_results(ds))
    cmp.to_csv(a.out / 'comparison.csv', index=False)
    print(cmp.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
