"""Confound control: compare reference and variant cells of similar protein (GFP) intensity.

Matching only selects cells; features are never changed. Within each comparison unit (XGBoost: the training cells and the
test cells of every fold, separately; retrieval: each variant and its reference on each plate, and each control well against
its sibling wells) cells are kept inside the overlap of the reference and variant intensity quantile windows (0.25-0.75, else
0.10-0.90), with at least 20 cells per side and at most 3:1 imbalance (seeded subsampling). Modes, as in the paper:

* ``gfp``: match on plate-normalized mean GFP intensity;
* ``gfp_size``: control, keep as many cells as ``gfp`` keeps but drawn at random (separates intensity from cell loss);
* ``4ch``: match jointly on all four channel intensities.
A change that appears under ``gfp`` but not under ``gfp_size`` reflects intensity.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

KEY = ['Metadata_Plate', 'Metadata_well_position', 'Metadata_ImageNumber', 'Metadata_ObjectNumber']
PREFIX = '_intensity_'
CH = 'Cells_Intensity_MeanIntensity_'
MODES = {'gfp': ([CH + 'GFP'], ((.25, .75), (.10, .90)), False),
         'gfp_size': ([CH + 'GFP'], ((.25, .75), (.10, .90)), True),
         '4ch': ([CH + c for c in ('GFP', 'DNA', 'AGP', 'Mito')], ((.10, .90),), False)}


def _match(df: pl.DataFrame, cols, cascade, min_cells, max_ratio):
    """Joint quantile-overlap box across ``cols`` (Label 1 = reference, 0 = variant); first cascade window that works."""
    ref_all, var_all = df['Label'] == 1, df['Label'] == 0
    if int(ref_all.sum()) < min_cells or int(var_all.sum()) < min_cells:
        return None
    ref, var = df.filter(ref_all), df.filter(var_all)
    for step, (lo, hi) in enumerate(cascade):
        masks, ok = [], True
        for c in cols:
            rl, rh = np.nanquantile(ref[c].to_numpy(), [lo, hi])
            vl, vh = np.nanquantile(var[c].to_numpy(), [lo, hi])
            low, high = max(rl, vl), min(rh, vh)
            if low >= high:
                ok = False
                break
            x = df[c].to_numpy()
            masks.append((x >= low) & (x <= high))
        if not ok:
            continue
        m = df.filter(pl.Series(np.logical_and.reduce(masks)))
        nr, nv = int((m['Label'] == 1).sum()), int((m['Label'] == 0).sum())
        if nr < min_cells or nv < min_cells:
            continue
        if nr > nv * max_ratio:
            nr = int(nv * max_ratio)
            m = pl.concat([m.filter(pl.col('Label') == 1).sample(n=nr, seed=42), m.filter(pl.col('Label') == 0)])
        elif nv > nr * max_ratio:
            nv = int(nr * max_ratio)
            m = pl.concat([m.filter(pl.col('Label') == 1), m.filter(pl.col('Label') == 0).sample(n=nv, seed=42)])
        return m, nr, nv
    return None


@dataclass(frozen=True)
class Matcher:
    mode: str
    min_cells: int = 20
    max_ratio: float = 3.0
    seed: int = 42

    def keep_mask(self, df: pl.DataFrame) -> np.ndarray | None:
        """Boolean keep mask over ``df`` rows (``Label`` 1 = reference, 0 = variant); None if no window works."""
        names, cascade, size_control = MODES[self.mode]
        cols = [PREFIX + c for c in names]
        missing = df.select(pl.any_horizontal([pl.col(c).is_null() | pl.col(c).is_nan() for c in cols])).to_series()
        work = df.select('Label', *cols).with_row_index('_row').filter(~missing)
        r = _match(work, cols, cascade, self.min_cells, self.max_ratio)
        if r is None:
            return None
        matched, nr, nv = r
        mask = np.zeros(df.height, dtype=bool)
        if size_control:   # as many cells as the intensity match keeps, drawn at random from the same eligible cells
            rng = np.random.default_rng(self.seed)
            labels, rows = work['Label'].to_numpy(), work['_row'].to_numpy()
            for label, n in [(1, nr), (0, nv)]:
                mask[rng.choice(rows[labels == label], size=n, replace=False)] = True
        else:
            mask[matched['_row'].to_numpy()] = True
        return mask

    def apply(self, df: pl.DataFrame) -> pl.DataFrame | None:
        mask = self.keep_mask(df)
        return None if mask is None else df.filter(pl.Series(mask))


def attach_intensity(frame: pl.DataFrame, intensity: pl.DataFrame) -> pl.DataFrame:
    """Add the per-cell intensities (``intensity/<batch>.parquet`` of the dataset) by physical cell identity, keeping row order."""
    cols = [c for c in intensity.columns if c.startswith(CH)]
    table = intensity.select(*KEY, *cols).rename({c: PREFIX + c for c in cols})
    table = table.with_columns(*(pl.col(k).cast(frame.schema[k]) for k in KEY))
    out = frame.join(table, on=KEY, how='left', maintain_order='left')
    if out.height != frame.height:
        raise ValueError('intensity join changed the number of cells')
    return out


def match_per_plate(matcher: Matcher, ref: pl.DataFrame, var: pl.DataFrame) -> pl.DataFrame | None:
    """Match ``var`` against ``ref`` separately on each plate of ``var``."""
    kept = []
    for plate in sorted(var['Metadata_Plate'].unique().to_list()):
        part = pl.concat([ref.filter(pl.col('Metadata_Plate') == plate).with_columns(Label=pl.lit(1, pl.Int32)),
                          var.filter(pl.col('Metadata_Plate') == plate).with_columns(Label=pl.lit(0, pl.Int32))], how='vertical')
        mask = matcher.keep_mask(part)
        if mask is not None:
            kept.append(part.filter(pl.Series(mask)).drop('Label'))
    return pl.concat(kept, how='vertical') if kept else None


def supports_t4_query(kept: pl.DataFrame | None) -> bool:
    """A matched comparison is scorable only if its variant kept cells on a T4 plate and on another plate."""
    plates = set() if kept is None else set(kept.filter(pl.col('Metadata_node_type') == 'allele')['Metadata_Plate'].unique().to_list())
    return any(p.endswith('T4') for p in plates) and len(plates) >= 2
