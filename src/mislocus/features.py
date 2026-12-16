"""Prepare a new embedding for scoring, with the paper's recipe for learned embeddings (06_preprocess_profiles.py):

1. drop wells with fewer than 20 cells;
2. drop features with more than 100 missing cells, then cells with any missing feature;
3. per plate, RobustMAD: (x - median) / MAD (unscaled MAD, no epsilon);
4. drop features whose standard deviation is below 1e-6;
5. clip values to [-100, 100];
6. optionally remove correlated features (pycytominer correlation_threshold, single pass), as the paper did.

The released features of the paper's settings are already prepared; do not prepare them again.
"""
from __future__ import annotations

import numpy as np
import polars as pl


def prepare(frame: pl.DataFrame, *, min_cells_per_well: int = 20, nan_cells: int = 100, clip: float = 100.0,
            std_epsilon: float = 1e-6, decorrelate: bool = False) -> pl.DataFrame:
    """One batch of raw per-cell embeddings (Metadata_* columns + feature columns) -> prepared features.

    ``decorrelate=False`` (default) runs well/feature QC, RobustMAD normalization, and clipping only;
    ``decorrelate=True`` also applies the paper's single-pass correlation filtering (``pipeline/06_preprocess_profiles.py``).
    """
    meta = [c for c in frame.columns if c.startswith('Metadata_')]
    well = 'Metadata_Well' if 'Metadata_Well' in frame.columns else 'Metadata_well_position'
    frame = frame.filter(pl.len().over('Metadata_Plate', well) >= min_cells_per_well)
    feats = [c for c in frame.columns if c not in meta]
    nulls = frame.select(pl.col(feats).is_null() | pl.col(feats).is_nan()).sum().row(0, named=True)
    feats = [c for c in feats if nulls[c] <= nan_cells]
    frame = frame.select(meta + feats).filter(~pl.any_horizontal(pl.col(feats).is_null() | pl.col(feats).is_nan()))
    med = pl.col(feats).median().over('Metadata_Plate')
    mad = (pl.col(feats) - pl.col(feats).median()).abs().median().over('Metadata_Plate')
    frame = frame.with_columns(((pl.col(feats) - med) / mad))
    std = frame.select(pl.col(feats).std()).row(0, named=True)
    feats = [c for c in feats if std[c] is not None and np.isfinite(std[c]) and std[c] >= std_epsilon]
    frame = frame.select(meta + [pl.col(c).clip(-clip, clip) for c in feats])
    if decorrelate:
        from pycytominer.operations import correlation_threshold
        drop = correlation_threshold(frame.select(feats).to_pandas(), features=feats)
        frame = frame.drop(drop)
    return frame


def check(frame: pl.DataFrame) -> list[str]:
    """Feature columns of a per-cell table, after checking they are finite (raises otherwise)."""
    feats = [c for c in frame.columns if not c.startswith('Metadata_')]
    if not feats:
        raise ValueError('no feature columns (everything not starting with Metadata_ is a feature)')
    bad = [c for c, ok in frame.select(pl.col(feats).is_finite().all()).row(0, named=True).items() if not ok]
    if bad:
        raise ValueError(f'non-finite values in {len(bad)} features, e.g. {bad[:3]}; run mislocus.prepare first')
    return feats
