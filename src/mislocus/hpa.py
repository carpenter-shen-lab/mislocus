"""Reference localization (Axis 3): do the reference (wild-type) proteins' profiles retrieve proteins with the same Human
Protein Atlas location? Per gene, the median of its T4 reference cells; multilabel cosine AP (copairs) with HPA locations of
reliability >= 1; 10,000-draw null (seed 42), BH per channel; locations with >= 3 measured genes are shown, with per-location
normalized mAP floored at 0. Summary: mean over shown locations with a gene-bootstrap 95% CI (2,000 draws, seed 0) and the
number of locations with q < 0.05."""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from .retrieve import bounded_threads, mean_average_precision

SPERM_TAIL = ('End-piece', 'Mid-piece', 'Principal-piece')


def hpa_labels(table: pl.DataFrame, reliability: float = 1.0) -> dict[str, list[str]]:
    locations = [c for c in table.columns if c not in ('Gene', 'Gene name')]
    labels = {r['Gene name']: [loc for loc in locations if (r[loc] or 0) >= reliability] for r in table.iter_rows(named=True) if r['Gene name']}
    return {g: v for g, v in labels.items() if v}


def score_hpa(frame: pl.DataFrame, channels: dict[str, list[str]], annotation: pl.DataFrame, *, workers: int = 2) -> dict:
    """Score pooled reference cells of all batches. Returns {channel: {'scores', 'query_ap'}} with scores per location."""
    from copairs.map.multilabel import average_precision as ap_multilabel
    labels = hpa_labels(annotation)
    locations = [c for c in annotation.columns if c not in ('Gene', 'Gene name')]
    selected = frame.filter((pl.col('Metadata_node_type') == 'disease_wt') & pl.col('Metadata_Plate').str.ends_with('T4')
                            & pl.col('Metadata_symbol').is_in(list(labels)))
    out = {}
    for channel, columns in channels.items():
        pool = selected.group_by('Metadata_symbol').agg(pl.col(columns).median()).sort('Metadata_symbol')
        x = pool.select(columns).to_numpy().astype(np.float32)
        if not np.isfinite(x).all() or (np.linalg.norm(x, axis=1) <= 0).any():
            raise ValueError('HPA retrieval needs finite nonzero gene profiles')
        meta = pool.select('Metadata_symbol').to_pandas()
        meta['Metadata_hpa_locations'] = meta['Metadata_symbol'].map(labels)
        with bounded_threads(workers):
            ap = ap_multilabel(meta, x, pos_sameby=['Metadata_hpa_locations'], pos_diffby=['Metadata_symbol'], neg_sameby=[],
                               neg_diffby=['Metadata_symbol', 'Metadata_hpa_locations'], multilabel_col='Metadata_hpa_locations', progress_bar=False)
            m = mean_average_precision(ap, sameby=['Metadata_hpa_locations'], null_size=10000, threshold=.05, seed=42,
                                       max_workers=workers, progress_bar=False)
        m = pl.from_pandas(m.drop(columns=['indices'], errors='ignore').rename(columns={
            'Metadata_hpa_locations': 'hpa_location', 'mean_average_precision': 'mAP_hpa', 'mean_normalized_average_precision': 'mAP_hpa_norm',
            'p_value': 'p_value_hpa', 'corrected_p_value': 'corrected_p_value_hpa', 'below_p': 'below_p_hpa',
            'below_corrected_p': 'below_corrected_p_hpa'})).with_columns(channel=pl.lit(channel))
        counts = {loc: sum(loc in labels[g] for g in pool['Metadata_symbol']) for loc in locations}
        m = m.with_columns(pl.col('hpa_location').replace_strict(counts, return_dtype=pl.Int64).alias('measured_gene_count'),
                           pl.col('mAP_hpa_norm').clip(lower_bound=0).alias('display_mAP_hpa_norm'))
        out[channel] = {'scores': m, 'query_ap': ap}
    return out


def summarize(display: pd.DataFrame, query_ap: pd.DataFrame, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """``display``: locations with >= 3 measured genes (hpa_location, display_mAP_hpa_norm, below_corrected_p_hpa).
    ``query_ap``: per (gene, location) query AP. Mean display score with gene-bootstrap CI; significant locations."""
    locs = sorted(display['hpa_location'])
    ref = query_ap[['Metadata_symbol', 'Metadata_hpa_locations', 'normalized_average_precision']].sort_values(
        ['Metadata_symbol', 'Metadata_hpa_locations'])
    ref = ref[ref['Metadata_hpa_locations'].isin(locs)].reset_index(drop=True)
    genes = sorted(ref['Metadata_symbol'].unique())
    g_idx = np.array([genes.index(g) for g in ref['Metadata_symbol']])
    onehot = np.zeros((len(ref), len(locs)))
    onehot[np.arange(len(ref)), [locs.index(loc) for loc in ref['Metadata_hpa_locations']]] = 1
    w = np.random.default_rng(seed).multinomial(len(genes), np.full(len(genes), 1 / len(genes)), size=n_boot).astype(float)[:, g_idx]
    apv = ref['normalized_average_precision'].to_numpy()

    def score(wq, den):
        with np.errstate(invalid='ignore', divide='ignore'):
            return np.nanmean(np.clip(((wq * apv) @ onehot) / den, 0, None), axis=-1)
    point = float(score(np.ones((1, len(ref))), np.ones((1, len(ref))) @ onehot)[0])
    b = score(w, w @ onehot)
    sig = display[display['below_corrected_p_hpa'].astype(bool)]
    sperm = display['hpa_location'].str.split('_').str[0].isin(SPERM_TAIL)
    return {'hpa_mean': point, 'hpa_lo': float(np.quantile(b, .025)), 'hpa_hi': float(np.quantile(b, .975)),
            'hpa_locations': len(display), 'hpa_significant': len(sig),
            'hpa_mean_no_sperm': float(display.loc[~sperm, 'display_mAP_hpa_norm'].mean())}
