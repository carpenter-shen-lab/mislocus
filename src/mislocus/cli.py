"""Command line: download data, score a feature table on every axis and compare it with the paper.

    mislocus download [--dest PATH] [--features SETTING ...] [--all-features] [--crops BATCH ...] [--all-crops]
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
    ap.add_argument('--data', help='dataset folder (default MISLOCUS_DATA or ~/.cache/mislocus/data)')
    sub = ap.add_subparsers(dest='cmd', required=True)
    dl = sub.add_parser('download', help='download the MisLocus dataset from Hugging Face')
    dl.add_argument('--dest', type=Path, default=None, help='destination folder (default MISLOCUS_DATA or ~/.cache/mislocus/data)')
    dl.add_argument('--features', nargs='+', metavar='SETTING', help='also download features for these settings or feature directories')
    dl.add_argument('--all-features', action='store_true', help='also download all feature tables')
    dl.add_argument('--crops', nargs='+', metavar='BATCH', help='also download single-cell crops for these batches')
    dl.add_argument('--all-crops', action='store_true', help='also download all single-cell crops')
    dl.add_argument('--repo-id', default=ml.HF_REPO, help='Hugging Face dataset repository id')
    dl.add_argument('--revision', default=None, help='Override the pinned MisLocus revision or the default branch of a custom repo')
    ev = sub.add_parser('evaluate', help='score per-batch features and evaluate every axis')
    ev.add_argument('--features', required=True, help="path pattern with {batch}, one parquet per batch")
    ev.add_argument('--name', default='my-features')
    ev.add_argument('--batches', nargs='+', default=ml.BATCHES)
    ev.add_argument('--backend', choices=['cpu', 'gpu'], default='cpu')
    ev.add_argument('--prepare', action='store_true', help="apply embedding normalization/QC (add --decorrelate for the paper's correlation filter)")
    ev.add_argument('--decorrelate', action='store_true', help='also run single-pass correlation filtering when --prepare is set, matching the paper embedding recipe')
    ev.add_argument('--expert', help='localization_labels.csv from labels/expert/derive_expert_labels.py')
    ev.add_argument('--out', type=Path, default=Path('mislocus-results'))
    sub.add_parser('paper', help="print the paper's values")
    sub.add_parser('settings', help="list the paper's settings")
    a = ap.parse_args(argv)
    if a.cmd == 'download':
        dest = a.dest if a.dest is not None else a.data
        features = True if a.all_features else (a.features or False)
        crops = True if a.all_crops else (a.crops or False)
        out = ml.download(dest, features=features, crops=crops, repo_id=a.repo_id, revision=a.revision)
        print(out)
        return 0
    ds = ml.load(a.data)
    if a.cmd == 'settings':
        print(ds.settings.to_string(index=False)); return 0
    if a.cmd == 'paper':
        print(ml.paper_results(ds).to_string(index=False)); return 0
    feats = {b: pl.read_parquet(a.features.format(batch=b)) for b in a.batches}
    if a.prepare:
        feats = {b: ml.prepare(f, decorrelate=a.decorrelate) for b, f in feats.items()}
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
