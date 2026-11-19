"""MisLocus: benchmark a protein-localization representation on missense variants.

    import mislocus as ml
    ds = ml.load()                                   # the dataset folder (MISLOCUS_DATA)
    feats = ml.embed(ds, my_model_fn, crops='crops/') # optional: your model -> per-cell features
    scores = ml.score(feats, name='my-model')        # axes 1, 2, 6 per batch (XGBoost, retrieval, HPA)
    res = ml.evaluate(scores, ds)                    # every axis, next to the paper's settings
    ml.compare(res, ml.paper_results(ds))            # your row in the paper's tables
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .data import BATCHES, Dataset, crops, heldout_split, load, standard_metadata  # noqa: F401
from .features import prepare  # noqa: F401

__version__ = '0.1.0'
TASKS = ('xgb', 'pa')


class Scores(dict):
    """{'xgb': (scores, controls), 'pa': (scores, controls), 'hpa': (display, query_ap)} of one setting; lists are per batch."""
    name: str = 'features'


def embed(ds: Dataset, model_fn, crops: str | Path, *, batches=BATCHES, batch_size: int = 512, prefix: str = 'emb_') -> dict[str, pl.DataFrame]:
    """Run ``model_fn`` (float32 array (n, 4, 128, 128), channels DNA/AGP/Mito/GFP -> (n, d) array) over the crops of each batch
    (made by ``scripts/make_crops.py``). Crops are uint16; ``model_fn`` gets them as float32 and does its own scaling.
    Returns {batch: per-cell table: crop metadata, the well's variant/role metadata (manifest/wells.parquet), emb_0..}."""
    from .data import crops as iter_crops
    out = {}
    for b in batches:
        parts = []
        for meta, img in iter_crops(crops, b):
            vecs = [np.asarray(model_fn(np.asarray(img[i:i + batch_size], dtype=np.float32))) for i in range(0, len(img), batch_size)]
            v = np.concatenate(vecs).astype(np.float32)
            meta = meta.rename({c: f'Metadata_{c}' for c in meta.columns if not c.startswith('Metadata_')})   # e.g. nucleus centre
            parts.append(meta.hstack(pl.DataFrame(v, schema=[f'{prefix}{j}' for j in range(v.shape[1])])))
        wells = ds.wells.filter(pl.col('Metadata_Batch') == b).drop('n_cells_cellprofiler')
        cells = pl.concat(parts, how='diagonal_relaxed').join(wells, on=['Metadata_Plate', 'Metadata_Well'], how='inner')
        out[b] = standard_metadata(cells, b)
    return out


def score(features: dict[str, pl.DataFrame], *, name: str = 'features', columns: list[str] | None = None, tasks=('xgb', 'pa', 'hpa'),
          backend: str = 'cpu', hpa_annotation: pl.DataFrame | None = None, ds: Dataset | None = None, workers: int = 2) -> Scores:
    """Score per-batch features ({batch: table}) on the per-batch axes. Feature columns default to every non-Metadata column.
    XGBoost on GPU needs ``backend='gpu'`` and one GPU UUID in CUDA_VISIBLE_DEVICES; CPU gives near-identical but not
    bit-identical classifier scores (the paper used GPU)."""
    from . import detect, hpa, retrieve
    out = Scores()
    out.name = name
    for task in [t for t in tasks if t in TASKS]:
        s, c = [], []
        for b, frame in features.items():
            frame = standard_metadata(frame, b)
            cols = columns or [x for x in frame.columns if not x.startswith('Metadata_')]
            r = detect.score_xgb(frame, {'-': cols}, backend=backend, model=name) if task == 'xgb' else \
                retrieve.score_pa(frame, {'-': cols}, model=name, workers=workers)
            s.append(r['scores']); c.append(r['controls'])
        out[task] = (s, c)
    if 'hpa' in tasks:
        ann = hpa_annotation if hpa_annotation is not None else ds.hpa_annotation()
        pooled = pl.concat([standard_metadata(f, b) for b, f in features.items()], how='diagonal_relaxed')
        cols = columns or [x for x in pooled.columns if not x.startswith('Metadata_')]
        r = hpa.score_hpa(pooled, {'-': cols}, ann, workers=workers)['-']
        disp = r['scores'].filter(pl.col('measured_gene_count') >= 3).to_pandas()
        out['hpa'] = (disp, r['query_ap'])
    return out


def paper_scores(ds: Dataset, setting: str) -> Scores:
    """Released scores of one paper setting, in the form ``score`` returns."""
    s = Scores()
    s.name = setting
    for task in TASKS:
        if task in ds.registry[setting]['scores']:
            s[task] = ds.scores(setting, task)
    if 'hpa' in ds.registry[setting]['scores']:
        s['hpa'] = ds.hpa_scores(setting)
    return s


def evaluate(scores: Scores | list[Scores] | None = None, ds: Dataset | None = None, *, with_paper: bool = True,
             expert: str | Path | None = None) -> pd.DataFrame:
    """Every axis for your setting(s), evaluated with the paper's settings as one family: the paper's variant cohort, shared
    gene-bootstrap draws and BH across settings. Returns one row per setting and task. ``with_paper=False`` evaluates only
    your settings (BH over them alone)."""
    from . import axes as E, hpa
    ds = ds or load()
    mine = [] if scores is None else ([scores] if isinstance(scores, Scores) else list(scores))
    family = ([paper_scores(ds, s) for s in ds.paper_settings()] if with_paper else []) + mine
    rng = np.random.default_rng(0)
    rows = []
    for task in TASKS:
        sc = {f.name: f[task][0] for f in family if task in f}
        ct = {f.name: f[task][1] for f in family if task in f}
        rows.append(E.task_axes(task, sc, ct, mask=ds.cohort(task), annotations=ds.alleles, expert=ds.expert(expert),
                                blinded=ds.blinded, rng=rng))
    res = pd.concat(rows, ignore_index=True)
    h = pd.DataFrame([{'setting': f.name, **hpa.summarize(*f['hpa'])} for f in family if 'hpa' in f])
    res = res.merge(h, on='setting', how='left') if len(h) else res
    res.insert(1, 'paper', res.setting.isin(ds.paper_settings()) if with_paper else False)
    return res


def paper_results(ds: Dataset | None = None) -> pd.DataFrame:
    """The paper's values for its 23 settings (results/paper_results.parquet), one row per setting and task."""
    ds = ds or load()
    return pd.read_parquet(ds.root / 'results/paper_results.parquet')


def compare(res: pd.DataFrame, paper: pd.DataFrame | None = None, metrics=('score_gm', 'hit_rate_gm', 'control_rate', 'expert_AUROC',
            'clinvar_w', 'predictors_mean', 'blinded_AUROC', 'hpa_mean')) -> pd.DataFrame:
    """Your settings next to the paper's (paper values from ``paper``, default ``paper_results``), ranked per task and metric."""
    from .compare import table
    return table(res, paper if paper is not None else paper_results(), list(metrics))
