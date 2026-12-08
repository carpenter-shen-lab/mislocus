"""Detection (Axis 1), unsupervised retrieval (phenotypic activity, PA): cosine mAP of a variant's site profiles against its gene's reference.

Same numerics as the paper: per-site (FOV) medians of cells; positives = the variant's sites on other plates, negatives = the
same gene's reference (disease_wt) sites on the same plate; queries = the variant's T4 sites that have such references;
mAP_norm with a 10,000-draw permutation null (seed 42) and BH over the batch's variants (copairs 0.5.4). Null: each NC/PC
control well against the other wells of its allele on the platemap (leave one well out, 1,000 draws); per-channel threshold
= linear p95 of the null mAP_norm. Batch hit: mAP_norm > threshold and BH q < 0.05. The paper floors per-variant PA at 0 in tables.
"""
from __future__ import annotations

from contextlib import contextmanager
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import polars as pl

MIN_CELLS = 50
REF = 'Metadata_reference_index'


@contextmanager
def bounded_threads(workers: int):
    """Cap copairs' thread pool and duckdb threads (scheduling only; values are written by index)."""
    from multiprocessing.pool import ThreadPool
    import duckdb
    from copairs import compute, matching
    pool, connect = compute.ThreadPool, matching.duckdb.connect
    compute.ThreadPool = lambda size, *a, **k: ThreadPool(min(size, workers), *a, **k)
    duckdb.connect = lambda database=':memory:', *a, config=None, **k: connect(database, *a, config={'threads': workers, **(config or {})}, **k)
    try:
        yield
    finally:
        compute.ThreadPool, duckdb.connect = pool, connect


def mean_average_precision(*args, **kwargs):
    from copairs import map as copairs_map
    with TemporaryDirectory(prefix='copairs-') as cache:
        return copairs_map.mean_average_precision(*args, cache_dir=cache, **kwargs)


def site_medians(df: pl.DataFrame, group: list[str], columns: list[str]) -> pl.DataFrame:
    meta = [c for c in df.columns if c.startswith('Metadata_') and c not in group]
    return (df.group_by(group, maintain_order=True)
            .agg([pl.col(c).median().alias(c) for c in columns] + [pl.col(c).first().alias(c) for c in meta]).sort(group))


def _run_map(pool_pl: pl.DataFrame, columns: list[str], null_size: int, seed: int, workers: int, observe=None) -> pd.DataFrame:
    from copairs.map import average_precision
    from copairs.matching import assign_reference_index
    neg_sameby = ['Metadata_Plate', 'Metadata_symbol']
    if pool_pl.is_empty():
        return pd.DataFrame()
    pool = assign_reference_index(pool_pl.to_pandas(), condition="Metadata_node_type == 'disease_wt'", reference_col=REF, default_value=-1)
    meta = [c for c in pool.columns if c not in columns]
    x = pool[columns].to_numpy().astype(np.float32)
    query = (pool[REF] == -1) & pool['Metadata_Plate'].str.endswith('T4')
    refs = pd.MultiIndex.from_frame(pool.loc[pool[REF] != -1, neg_sameby])
    query &= pd.MultiIndex.from_frame(pool[neg_sameby]).isin(refs)
    if not query.any():
        return pd.DataFrame()
    norms = np.linalg.norm(x, axis=1)
    if not np.isfinite(x).all() or not np.isfinite(norms).all() or (norms <= 0).any():
        raise ValueError('cosine retrieval needs finite profiles with positive norms')
    ap = average_precision(pool[meta], x, pos_sameby=['Metadata_gene_allele', REF], pos_diffby=['Metadata_Plate'],
                           neg_sameby=neg_sameby, neg_diffby=['Metadata_node_type', REF], progress_bar=False)
    ap = ap.loc[query.reindex(ap.index)]
    if ((ap['n_pos_pairs'] <= 0) | (ap['n_total_pairs'] <= ap['n_pos_pairs'])).any() or \
            not np.isfinite(ap[['average_precision', 'normalized_average_precision']].to_numpy()).all():
        raise ValueError('unsupported PA queries')
    if observe is not None:
        observe(ap)
    with bounded_threads(workers):
        m = mean_average_precision(ap, sameby=['Metadata_gene_allele'], null_size=null_size, threshold=.05, seed=seed,
                                   max_workers=workers, progress_bar=False)
    return m.rename(columns={'mean_average_precision': 'mAP_vs_ref', 'mean_normalized_average_precision': 'mAP_vs_ref_norm',
                             'p_value': 'p_value_vs_ref', 'corrected_p_value': 'corrected_p_value_vs_ref',
                             'below_p': 'below_p_vs_ref', 'below_corrected_p': 'below_corrected_p_vs_ref'}).drop(columns=['indices'], errors='ignore')


def map_vs_ref(df: pl.DataFrame, alleles: list[str], columns: list[str], null_size: int, seed: int = 42, workers: int = 2,
               observe=None) -> pl.DataFrame:
    """mAP of each allele's site medians against its gene's same-batch reference sites."""
    var = df.filter(pl.col('Metadata_gene_allele').is_in(alleles) & (pl.col('Metadata_node_type') == 'allele'))
    paired = set(var['Metadata_symbol'].unique().to_list()) & set(df.filter(pl.col('Metadata_node_type') == 'disease_wt')['Metadata_symbol'].unique().to_list())
    var = var.filter(pl.col('Metadata_symbol').is_in(list(paired)))
    ref = df.filter((pl.col('Metadata_node_type') == 'disease_wt') & pl.col('Metadata_symbol').is_in(sorted(paired)))
    if var.is_empty() or ref.is_empty():
        return pl.DataFrame()
    pool = pl.concat([site_medians(var, ['Metadata_gene_allele', 'Metadata_Plate', 'Metadata_ImageNumber'], columns),
                      site_medians(ref, ['Metadata_symbol', 'Metadata_Plate', 'Metadata_ImageNumber'], columns)], how='diagonal')
    return pl.from_pandas(_run_map(pool, columns, null_size, seed, workers, observe))


def scored_alleles(df: pl.DataFrame) -> list[str]:
    var = df.filter((pl.col('Metadata_node_type') == 'allele') & pl.col('Metadata_Control').is_in(['Exp', 'cPC']))
    return var.group_by('Metadata_gene_allele').len().filter(pl.col('len') >= MIN_CELLS)['Metadata_gene_allele'].to_list()


def loo_groups(df: pl.DataFrame) -> list[tuple[str, str, list[str], str]]:
    """(allele, platemap, wells, NC/PC) control groups with >= 3 wells of >= 50 cells."""
    ctrl = (df.lazy().filter(pl.col('Metadata_Control').is_in(['NC', 'PC']))
            .group_by('Metadata_gene_allele', 'Metadata_plate_map_name', 'Metadata_well_position', 'Metadata_Control', maintain_order=True)
            .agg(n=pl.len()).filter(pl.col('n') >= MIN_CELLS)
            .sort('Metadata_gene_allele', 'Metadata_plate_map_name', 'Metadata_Control', 'Metadata_well_position').collect())
    out = []
    for (allele, platemap, category), grp in ctrl.group_by('Metadata_gene_allele', 'Metadata_plate_map_name', 'Metadata_Control', maintain_order=True):
        wells = sorted(grp['Metadata_well_position'].to_list())
        if len(wells) >= 3:
            out.append((str(allele), str(platemap), wells, str(category)))
    return out


def loo_pool(df: pl.DataFrame, allele: str, platemap: str, well: str, others: list[str]) -> tuple[str, pl.DataFrame]:
    loo_id = f'loo__{allele}__{platemap}__{well}'
    base = (pl.col('Metadata_gene_allele') == allele) & (pl.col('Metadata_plate_map_name') == platemap) & pl.col('Metadata_Control').is_in(['NC', 'PC'])
    var = df.filter(base & (pl.col('Metadata_well_position') == well)).with_columns(
        Metadata_node_type=pl.lit('allele'), Metadata_symbol=pl.lit(loo_id), Metadata_gene_allele=pl.lit(loo_id))
    ref = df.filter(base & pl.col('Metadata_well_position').is_in(others)).with_columns(
        Metadata_node_type=pl.lit('disease_wt'), Metadata_symbol=pl.lit(loo_id), Metadata_gene_allele=pl.lit(allele))
    return loo_id, pl.concat([var, ref])


def control_null(df: pl.DataFrame, channel: str, columns: list[str], workers: int = 2, matcher=None) -> pl.DataFrame:
    from .matching import match_per_plate, supports_t4_query
    rows = []
    for allele, platemap, wells, category in loo_groups(df):
        for well in wells:
            loo_id, pool = loo_pool(df, allele, platemap, well, [w for w in wells if w != well])
            if pool.height < 2:
                continue
            if matcher is not None:   # each pseudo pair matched per plate
                pool = match_per_plate(matcher, pool.filter(pl.col('Metadata_node_type') == 'disease_wt'),
                                       pool.filter(pl.col('Metadata_node_type') == 'allele'))
                if not supports_t4_query(pool) or pool.height < 2:
                    continue
            r = map_vs_ref(pool, [loo_id], columns, 1000, 42, workers)
            if not r.is_empty():
                rows.append(r.with_columns(channel=pl.lit(channel), pair_id=pl.lit(loo_id), allele=pl.lit(allele),
                                           platemap=pl.lit(platemap), well_var=pl.lit(well), category=pl.lit(category)))
    return pl.concat(rows, how='diagonal') if rows else pl.DataFrame()


def matched_frame(frame: pl.DataFrame, alleles: list[str], matcher) -> pl.DataFrame:
    """Each variant's matched cells with an allele-specific copy of its matched reference cells (private symbol gene::allele)."""
    from .matching import match_per_plate, supports_t4_query
    variants = frame.filter(pl.col('Metadata_gene_allele').is_in(alleles) & (pl.col('Metadata_node_type') == 'allele'))
    references = frame.filter(pl.col('Metadata_node_type') == 'disease_wt')
    parts = []
    for allele in sorted(variants['Metadata_gene_allele'].unique().to_list()):
        var = variants.filter(pl.col('Metadata_gene_allele') == allele)
        gene = var['Metadata_symbol'].unique().to_list()[0]
        kept = match_per_plate(matcher, references.filter(pl.col('Metadata_symbol') == gene), var)
        if supports_t4_query(kept):
            parts.append(kept.with_columns(Metadata_symbol=pl.lit(f'{gene}::{allele}')))
    if not parts:
        raise ValueError('intensity matching left no variant/reference comparison')
    return pl.concat(parts, how='vertical')


def score_pa(frame: pl.DataFrame, channels: dict[str, list[str]], *, model: str = 'features', workers: int = 2,
             matcher=None) -> dict[str, pl.DataFrame]:
    """Score one batch. Returns scores (one row per variant and channel) and controls (the LOO null). ``matcher``: as score_xgb."""
    if frame['Metadata_Batch'].n_unique() != 1:
        raise ValueError('score one batch at a time')
    batch = frame['Metadata_Batch'][0]
    alleles = scored_alleles(frame)
    scores, controls = [], []
    experimental = frame if matcher is None else matched_frame(frame, alleles, matcher)
    for channel, columns in channels.items():
        result = map_vs_ref(experimental, alleles, columns, 10000, 42, workers)
        null = control_null(frame, channel, columns, workers, matcher)
        if result.is_empty() or null.is_empty():
            raise ValueError(f'{channel}: no supported variant queries or control null')
        threshold = float(null['mAP_vs_ref_norm'].quantile(.95, 'linear'))
        result = result.with_columns(channel=pl.lit(channel), batch=pl.lit(batch), representation=pl.lit(model),
                                     null_threshold_p95=pl.lit(threshold), is_hit=pl.col('mAP_vs_ref_norm') > threshold)
        scores.append(result.with_columns((pl.col('is_hit') & pl.col('below_corrected_p_vs_ref')).alias('reporting_hit')))
        controls.append(null.with_columns(batch=pl.lit(batch), representation=pl.lit(model)))
    return {'scores': pl.concat(scores, how='diagonal_relaxed'), 'controls': pl.concat(controls, how='diagonal_relaxed')}
