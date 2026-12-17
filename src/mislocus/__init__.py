"""MisLocus: benchmark a protein-localization representation on missense variants.

    import mislocus as ml
    ds = ml.load()                                   # the dataset folder (MISLOCUS_DATA)
    feats = ml.embed(ds, my_model_fn, crops='crops/') # optional: your model -> per-cell features
    scores = ml.score(feats, name='my-model')        # detection, retrieval, and HPA localization per batch
    res = ml.evaluate(scores, ds)                    # every axis, next to the paper's settings
    ml.compare(res, ml.paper_results(ds))            # your row in the paper's tables
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .data import BATCHES, HF_REPO, HF_REVISION, Dataset, crops, download, load, standard_metadata, training_split  # noqa: F401
from .features import prepare  # noqa: F401

__version__ = '1.0.2'
TASKS = ('xgb', 'pa')


class Scores(dict):
    """{'xgb': (scores, controls), 'pa': (scores, controls), 'hpa': (display, query_ap)} of one setting; lists are per batch."""
    name: str = 'features'
    match: str | None = None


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
          match: str | None = None, backend: str = 'cpu', ds: Dataset | None = None, workers: int = 2) -> Scores:
    """Score per-batch features ({batch: table}). Feature columns default to every non-Metadata column.
    ``match`` ('gfp', 'gfp_size' or '4ch') scores the intensity-matched comparisons of the confound protocol (no HPA).
    XGBoost on GPU needs ``backend='gpu'`` and one GPU UUID in CUDA_VISIBLE_DEVICES (the paper used GPU; CPU is near-identical)."""
    from . import detect, hpa, matching, retrieve
    ds = ds or load()
    out = Scores()
    out.name, out.match = name, match
    matcher = matching.Matcher(match) if match else None
    for task in [t for t in tasks if t in TASKS]:
        s, c = [], []
        for b, frame in features.items():
            frame = standard_metadata(frame, b)
            cols = columns or [x for x in frame.columns if not x.startswith('Metadata_')]
            if matcher:
                frame = matching.attach_intensity(frame, ds.intensity(b))
            r = detect.score_xgb(frame, {'-': cols}, backend=backend, model=name, matcher=matcher) if task == 'xgb' else \
                retrieve.score_pa(frame, {'-': cols}, model=name, workers=workers, matcher=matcher)
            s.append(r['scores']); c.append(r['controls'])
        out[task] = (s, c)
    if 'hpa' in tasks and not match:
        frames = [standard_metadata(f, b) for b, f in features.items()]
        if columns is None:
            common = set.intersection(*({x for x in f.columns if not x.startswith('Metadata_')} for f in frames)) if frames else set()
            cols = sorted(common)
            if not cols:
                raise ValueError('no common feature columns across batches for HPA scoring')
        else:
            cols = list(columns)
        pooled = pl.concat([f.select([c for c in f.columns if c.startswith('Metadata_')] + cols) for f in frames], how='diagonal_relaxed')
        r = hpa.score_hpa(pooled, {'-': cols}, ds.hpa_annotation(), workers=workers)['-']
        out['hpa'] = (r['scores'].filter(pl.col('measured_gene_count') >= 3).to_pandas(), r['query_ap'])
    return out


def paper_scores(ds: Dataset, setting: str, match: str | None = None) -> Scores:
    """Released scores of one paper setting (``match``: its intensity-matched scores), in the form ``score`` returns."""
    s = Scores()
    s.name, s.match = setting, match
    for task in TASKS:
        if match:
            s[task] = ds.confound_scores(setting, task, match)
        elif task in ds.registry[setting]['scores']:
            s[task] = ds.scores(setting, task)
    if not match and 'hpa' in ds.registry[setting]['scores']:
        s['hpa'] = ds.hpa_scores(setting)
    return s


CONFOUND_SETTINGS = ['sc-ft-vit', 'sc-ft-mae', 'sc-frozen-3ch-vit', 'sc-frozen-3ch-mae', 'morphem-all', 'morphem-gfp', 'cytoself',
                     'cellprofiler-all', 'cellprofiler-gfp']   # the paper's nine confound-controlled settings
CONFOUND_REPORT = {'gfp': 't3-gfp', 'gfp_size': 't3-gfp_size', '4ch': 't3-4ch'}


def evaluate(scores=None, ds: Dataset | None = None, *, protocol: str = 'standard', with_paper: bool = True,
             pairs: list[tuple[str, str]] = (), expert: str | Path | None = None) -> pd.DataFrame:
    """Evaluate your setting(s) under one of the paper's three protocols, together with the paper's settings.

    * ``standard``: every axis on the held-out T4 plate (one row per setting and task); ``scores`` = Scores or a list.
    * ``heldout_genes``: XGBoost score on all, held-out and seen genes, and for each (retrained, reference) name in ``pairs`` the
      paired differences and held-out minus seen; ``scores`` = Scores (your retrained and reference settings) or a list.
    * ``confound``: every axis under each intensity-matching mode; ``scores`` = {mode: Scores} from ``score(..., match=mode)``.
    ``with_paper=False`` leaves the paper's settings out (BH and the shared cohort then cover your settings only)."""
    ds = ds or load()
    if protocol == 'standard':
        return _standard(scores, ds, with_paper, expert)
    if protocol == 'heldout_genes':
        return _heldout(scores, ds, with_paper, pairs)
    if protocol == 'confound':
        return _confound(scores or {}, ds, with_paper, expert)
    raise ValueError("protocol must be 'standard', 'heldout_genes' or 'confound'")


def _standard(scores, ds, with_paper, expert):
    from . import axes as E, hpa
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


HELDOUT_PAPER = ['sc-ft-vit', 'sc-ft-vit-heldout', 'sc-frozen-4ch-vit', 'sc-frozen-3ch-vit', 'sc-ft-mae', 'sc-ft-mae-heldout',
                 'sc-frozen-4ch-mae', 'sc-frozen-3ch-mae', 'cytoself', 'cytoself-heldout']
HELDOUT_PAIRS = [('sc-ft-vit-heldout', 'sc-ft-vit'), ('sc-ft-vit-heldout', 'sc-frozen-4ch-vit'), ('sc-ft-mae-heldout', 'sc-ft-mae'),
                 ('sc-ft-mae-heldout', 'sc-frozen-4ch-mae'), ('cytoself-heldout', 'cytoself')]


def _variant_scores(f: Scores, ds: Dataset) -> pd.DataFrame:
    from . import hits as H
    s, c = f['xgb']
    tag = lambda x: x.with_columns(representation=pl.lit(f.name), channel=pl.lit('-'))  # noqa: E731
    a = H.hit_cohorts([tag(x) for x in s], [tag(x) for x in c], 'xgb', [(f.name, '-')], mask=ds.cohort('xgb'))['allele_summary']
    return a.filter(pl.col('cohort') == 'any_available').select('allele', pl.col('mean_score').alias('score')).to_pandas()


def _heldout(scores, ds, with_paper, pairs):
    from . import axes as E
    mine = [] if scores is None else ([scores] if isinstance(scores, Scores) else list(scores))
    family = ([paper_scores(ds, s) for s in HELDOUT_PAPER] if with_paper else []) + mine
    res = E.heldout_genes({f.name: _variant_scores(f, ds) for f in family}, set(ds.heldout_genes),
                          list(pairs) + (HELDOUT_PAIRS if with_paper else []))
    paper = HELDOUT_PAPER + [f'{a} - {b}' for a, b in HELDOUT_PAIRS]
    res.insert(1, 'paper', res.setting.isin(paper) if with_paper else False)
    return res


def _confound(scores: dict, ds, with_paper, expert):
    from . import axes as E
    rows = []
    for mode, report in CONFOUND_REPORT.items():
        family = ([paper_scores(ds, s, mode) for s in CONFOUND_SETTINGS] if with_paper else []) + \
            ([scores[mode]] if mode in scores else [])
        if not family:
            continue
        for task in TASKS:
            mask = pl.read_parquet(ds.root / f'results/reports/{report}/{task}/shared_mask.parquet')   # variants matched in every paper setting
            r = E.task_axes(task, {f.name: f[task][0] for f in family}, {f.name: f[task][1] for f in family}, mask=mask,
                            annotations=ds.alleles, expert=ds.expert(expert))
            rows.append(r.assign(match=mode))
    res = pd.concat(rows, ignore_index=True)
    res.insert(1, 'paper', res.setting.isin(CONFOUND_SETTINGS) if with_paper else False)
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
