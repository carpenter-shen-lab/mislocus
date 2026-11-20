"""The MisLocus dataset: settings, per-cell features, released scores, variant cohort, labels, splits and crops.

The dataset folder is found through ``MISLOCUS_DATA`` (or ``load(path)``). Its layout is described in its README.md:
features/<representation>/<batch>.parquet with features/settings.yaml and columns.json, manifest/ (variants, wells, the
paper's variant cohort, held-out genes), labels/, hpa/, models/, results/scores/<task>/<setting>/.
"""
from __future__ import annotations

import json
import os
from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

BATCHES = ['2024_01_23_Batch_7', '2024_02_06_Batch_8', '2025_01_27_Batch_13', '2025_01_28_Batch_14', '2025_03_17_Batch_15',
           '2025_03_17_Batch_16']
# columns every per-cell feature table needs for scoring (CellProfiler tables use Metadata_Well for the well position)
METADATA = ['Metadata_Plate', 'Metadata_well_position', 'Metadata_plate_map_name', 'Metadata_symbol', 'Metadata_gene_allele',
            'Metadata_node_type', 'Metadata_Control', 'Metadata_ImageNumber']


class Dataset:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        if not (self.root / 'features/settings.yaml').is_file():
            raise FileNotFoundError(f'{self.root} is not a MisLocus dataset folder (no features/settings.yaml)')

    def __repr__(self):
        return f'Dataset({self.root}, {len(self.settings)} settings)'

    @cached_property
    def registry(self) -> dict:
        import yaml
        return {s['setting']: s for s in yaml.safe_load((self.root / 'features/settings.yaml').read_text())['settings']}

    @property
    def settings(self) -> pd.DataFrame:
        """One row per scored setting of the paper (``role`` main = the 23 settings of the main tables)."""
        return pd.DataFrame([{k: v[k] for k in ('setting', 'paper_name', 'group', 'role', 'model', 'input_channels', 'feature_channel')}
                             for v in self.registry.values()])

    def paper_settings(self) -> list[str]:
        return [s for s, v in self.registry.items() if v['role'] == 'main']

    @cached_property
    def _columns(self) -> dict:
        return json.loads((self.root / 'features/columns.json').read_text())

    def columns(self, setting: str, batch: str) -> list[str]:
        """The feature columns the paper scored for this setting and batch."""
        return self._columns[setting]['batches'][batch]

    def features(self, setting: str, batch: str, columns: str = 'setting') -> pl.DataFrame:
        """Per-cell table of one batch: metadata + the setting's columns (``columns='all'`` keeps every column)."""
        frame = pl.read_parquet(self.root / self.registry[setting]['features'].replace('<batch>', batch))
        frame = standard_metadata(frame, batch)
        if columns == 'setting':
            frame = frame.select([c for c in frame.columns if c.startswith('Metadata_')] + self.columns(setting, batch))
        return frame

    def scores(self, setting: str, task: str) -> tuple[list[pl.DataFrame], list[pl.DataFrame]]:
        """Released per-batch scores and controls of a paper setting (task xgb or pa)."""
        d = self.root / self.registry[setting]['scores'][task]
        return ([pl.read_parquet(d / b / 'scores.parquet') for b in BATCHES], [pl.read_parquet(d / b / 'controls.parquet') for b in BATCHES])

    def hpa_scores(self, setting: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """(display, query AP) of a paper setting's HPA retrieval."""
        d, ch = self.root / self.registry[setting]['scores']['hpa'], self.registry[setting]['feature_channel']
        display = pd.read_csv(d / 'display.csv')
        return display[display.channel == ch], pd.read_parquet(d / f'{ch}-query-ap.parquet')

    def intensity(self, batch: str) -> pl.DataFrame:
        """Per-cell plate-normalized channel intensities, for the confound-controlled (intensity-matched) evaluation."""
        return pl.read_parquet(self.root / f'intensity/{batch}.parquet')

    def confound_scores(self, setting: str, task: str, mode: str) -> tuple[list[pl.DataFrame], list[pl.DataFrame]]:
        """Released intensity-matched scores of the paper's nine confound settings (mode gfp, gfp_size or 4ch)."""
        d = self.root / 'results/scores-confound' / mode / task / setting
        return ([pl.read_parquet(d / b / 'scores.parquet') for b in BATCHES], [pl.read_parquet(d / b / 'controls.parquet') for b in BATCHES])

    def cohort(self, task: str) -> pl.DataFrame:
        """The paper's variant cohort for a task: (batch, allele) rows every setting is evaluated on."""
        return pl.read_parquet(self.root / f'manifest/cohort-{task}.parquet')

    @cached_property
    def alleles(self) -> pl.DataFrame:
        """Variant inventory with ClinVar and predictor annotations (gene_variant = allele id)."""
        return pl.read_parquet(self.root / 'manifest/alleles.parquet')

    @cached_property
    def wells(self) -> pl.DataFrame:
        return pl.read_parquet(self.root / 'manifest/wells.parquet')

    @cached_property
    def blinded(self) -> pd.DataFrame:
        """Rated held-out-gene variants and their majority-of-three blinded label (empty when the raters disagreed)."""
        return pd.read_csv(self.root / 'labels/blinded_majority.csv')

    def expert(self, path: str | Path | None = None) -> pd.DataFrame | None:
        """Lacoste et al. expert labels (column L0_author), derived locally by labels/expert/derive_expert_labels.py because the
        source table is copyrighted. ``path`` or ``MISLOCUS_EXPERT_LABELS`` points at its localization_labels.csv."""
        path = path or os.environ.get('MISLOCUS_EXPERT_LABELS')
        return pd.read_csv(path) if path else None

    @cached_property
    def heldout_genes(self) -> list[str]:
        """The 24 genes held out when retraining (162 variants), fixed before training."""
        return sorted(json.loads((self.root / 'manifest/heldout_genes.json').read_text())['split']['held_out_genes'])

    def hpa_annotation(self) -> pl.DataFrame:
        return pl.read_parquet(self.root / 'hpa/hpa_gene_localization.parquet')


def standard_metadata(frame: pl.DataFrame, batch: str | None = None) -> pl.DataFrame:
    """Add Metadata_Batch and Metadata_well_position where a table lacks them; check the scoring metadata."""
    if 'Metadata_Batch' not in frame.columns:
        if batch is None:
            raise ValueError('Metadata_Batch missing')
        frame = frame.with_columns(Metadata_Batch=pl.lit(batch))
    if 'Metadata_well_position' not in frame.columns and 'Metadata_Well' in frame.columns:
        frame = frame.with_columns(Metadata_well_position=pl.col('Metadata_Well'))
    missing = [c for c in METADATA if c not in frame.columns]
    if missing:
        raise ValueError(f'missing metadata columns: {missing}')
    return frame


def load(path: str | Path | None = None) -> Dataset:
    """Open the dataset folder (default ``MISLOCUS_DATA``)."""
    path = path or os.environ.get('MISLOCUS_DATA')
    if not path:
        raise ValueError('set MISLOCUS_DATA to the dataset folder or pass load(path)')
    return Dataset(path)


def training_split(ds: Dataset, protocol: str = 'standard') -> dict:
    """The cells a model may be trained on for its evaluation under ``protocol`` to be valid (the paper's split).

    All six batches. Plates by technical replicate (the end of ``Metadata_Plate``): train on T1 and T2, validate on T3. T4 is
    the test plate of every protocol and is never used. ``heldout_genes`` also leaves out every cell (reference and all
    variants) of the 24 held-out genes, the gene being the text before the first underscore of the allele. ``confound``
    re-scores the standard model on intensity-matched cells, so its split is the standard one."""
    if protocol not in ('standard', 'heldout_genes', 'confound'):
        raise ValueError("protocol must be 'standard', 'heldout_genes' or 'confound'")
    genes = json.loads((ds.root / 'manifest/heldout_genes.json').read_text())['split']['held_out_genes']
    return {'train': ['T1', 'T2'], 'val': ['T3'], 'test': ['T4'],
            'exclude_genes': sorted(genes) if protocol == 'heldout_genes' else []}


def crops(crop_dir: str | Path, batch: str, alleles: list[str] | None = None):
    """Yield (metadata, image) per variant folder of the crops made by scripts/make_crops.py: image is
    (n_cells, 4, 128, 128) in channel order DNA, AGP, Mito, GFP; metadata has one row per cell."""
    root = Path(crop_dir) / batch
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if alleles is not None and d.name not in alleles:
            continue
        meta = pl.read_parquet(d / 'metadata.parquet')
        img = np.stack([np.load(d / f'{c}.npy', mmap_mode='r') for c in ('dna', 'agp', 'mito', 'gfp')], axis=1)
        yield meta, img
