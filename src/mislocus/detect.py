"""Detection (Axis 1), supervised: one XGBoost classifier per variant/reference pair, trained on plates T1-T3, tested on T4.

Same numerics as the paper (protocol v2): pairs of >= 50 cells, folds that train on at least two of T1/T2/T3 (each at most once)
and test on T4, classifiers with >= 50 training and >= 10 test cells and class imbalance <= 100, allele score = mean T4 AUROC of
classifiers with training imbalance <= 5, per-channel threshold = nearest-rank p95 of the NC/PC control classifiers that pass the
same imbalance cap. Batch hit: score > threshold (the Sidak rule across batches is applied in ``hits``).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import polars as pl

XGB_PARAMS = {'objective': 'binary:logistic', 'n_estimators': 150, 'learning_rate': 0.05, 'tree_method': 'hist', 'n_jobs': 1, 'random_state': 0}
MIN_CELLS, MAX_IMBALANCE = 50, 5.0
TRAIN_REPLICATES = {'T1', 'T2', 'T3'}


@dataclass(frozen=True)
class Pair:
    pair_id: str
    gene: str
    allele_ref: str
    allele_var: str
    is_control: bool
    category: str


def _variant_pairs(frame: pl.DataFrame, control: str) -> list[Pair]:
    counts = (frame.filter((pl.col('Metadata_Control') == control) & pl.col('Metadata_node_type').is_in(['disease_wt', 'allele']))
              .group_by('Metadata_symbol', 'Metadata_gene_allele', 'Metadata_node_type').agg(n=pl.len()))
    pairs = []
    for gene in counts.filter(pl.col('Metadata_node_type') == 'disease_wt')['Metadata_symbol'].unique():
        ref = counts.filter((pl.col('Metadata_symbol') == gene) & (pl.col('Metadata_node_type') == 'disease_wt'))
        if ref['n'].sum() < MIN_CELLS:
            continue
        for row in counts.filter((pl.col('Metadata_symbol') == gene) & (pl.col('Metadata_node_type') == 'allele')).iter_rows(named=True):
            if row['n'] >= MIN_CELLS:
                allele = row['Metadata_gene_allele']
                pairs.append(Pair(f'{gene}__{allele}', gene, ref['Metadata_gene_allele'][0], allele, False, control))
    return pairs


def _control_pairs(frame: pl.DataFrame) -> list[Pair]:
    """Same-allele, different-well NC/PC pairs on one platemap: the null classifiers."""
    ctrl = (frame.filter(pl.col('Metadata_Control').is_in(['NC', 'PC']))
            .group_by('Metadata_gene_allele', 'Metadata_plate_map_name', 'Metadata_well_position', 'Metadata_Control')
            .agg(n=pl.len()).filter(pl.col('n') >= MIN_CELLS))
    pairs = []
    for (allele, platemap, category), grp in ctrl.group_by('Metadata_gene_allele', 'Metadata_plate_map_name', 'Metadata_Control'):
        for w1, w2 in combinations(sorted(grp['Metadata_well_position'].to_list()), 2):
            pairs.append(Pair(f'ctrl__{allele}__{platemap}__{w1}__{w2}', str(allele), f'{allele}_{w1}', f'{allele}_{w2}', True, str(category)))
    return pairs


def pair_cells(frame: pl.DataFrame, pair: Pair) -> pl.DataFrame:
    """Cells of one pair with Label 1 = reference (or first control well), 0 = variant (or second well)."""
    if not pair.is_control:
        ref = frame.filter((pl.col('Metadata_gene_allele') == pair.allele_ref) & (pl.col('Metadata_node_type') == 'disease_wt'))
        var = frame.filter((pl.col('Metadata_gene_allele') == pair.allele_var) & (pl.col('Metadata_node_type') == 'allele'))
    else:
        base = (pl.col('Metadata_gene_allele') == pair.gene) & (pl.col('Metadata_plate_map_name') == pair.pair_id.split('__')[2])
        ref = frame.filter(base & (pl.col('Metadata_well_position') == pair.allele_ref.rsplit('_', 1)[-1]))
        var = frame.filter(base & (pl.col('Metadata_well_position') == pair.allele_var.rsplit('_', 1)[-1]))
    return pl.concat([ref.with_columns(Label=pl.lit(1)), var.with_columns(Label=pl.lit(0))])


def t4_folds(cells: pl.DataFrame) -> list[tuple[int, list[str], list[str]]]:
    """(fold_id, train_plates, [test_plate]) leave-one-plate-out folds per platemap, kept if they test on T4 and train on
    at least two distinct T1/T2/T3 plates. Fold ids are assigned before filtering."""
    if cells['Metadata_Plate'].null_count() or not cells['Metadata_Plate'].str.contains(r'T[1-4]$').all():
        raise ValueError('plates must be named ...T1 to ...T4')
    maps = (cells.select('Metadata_Plate', 'Metadata_plate_map_name').unique()
            .group_by('Metadata_plate_map_name').agg(pl.col('Metadata_Plate').alias('plates')).sort('Metadata_plate_map_name'))
    folds, fold_id = [], 0
    for plates in maps['plates']:
        plates = sorted(plates)
        if len(plates) < 2:
            continue
        for i, test in enumerate(plates):
            train = [p for j, p in enumerate(plates) if j != i]
            reps = [p[-2:] for p in train]
            if test.endswith('T4') and len(reps) >= 2 and len(set(reps)) == len(reps) and set(reps) <= TRAIN_REPLICATES:
                folds.append((fold_id, train, [test]))
            fold_id += 1
    return folds


def select_device(backend: str) -> str:
    if backend == 'cpu':
        return 'cpu'
    import re
    import xgboost
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').strip()
    if backend != 'gpu' or not re.fullmatch(r'GPU-[\da-fA-F]{8}(?:-[\da-fA-F]{4}){3}-[\da-fA-F]{12}', visible):
        raise ValueError('backend gpu needs one full GPU UUID in CUDA_VISIBLE_DEVICES')
    if not xgboost.build_info().get('USE_CUDA', False):
        raise ValueError('this xgboost has no CUDA support')
    return 'cuda:0'


def fit_predict(train: pl.DataFrame, test: pl.DataFrame, columns: list[str], device: str):
    import xgboost
    from xgboost import XGBClassifier
    y = train['Label'].to_numpy()
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0 or max(n_pos, n_neg) / min(n_pos, n_neg) > 100:
        return None
    clf = XGBClassifier(**XGB_PARAMS, scale_pos_weight=n_neg / n_pos, device=device)
    clf.fit(train.select(columns).to_numpy().astype(np.float32), y)
    if json.loads(clf.get_booster().save_config())['learner']['generic_param']['device'] != device:
        raise RuntimeError(f'xgboost did not run on {device}')
    x = test.select(columns).to_numpy().astype(np.float32)
    pred = clf.predict_proba(x)[:, 1] if device == 'cpu' else clf.get_booster().predict(xgboost.DMatrix(x, nthread=1))
    return pred, test['Label'].to_numpy(), n_pos, n_neg


def classifier_metrics(pred, labels) -> dict:
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score, roc_auc_score
    if len(np.unique(labels)) < 2:
        return dict.fromkeys(['auroc', 'auprc', 'macro_f1', 'sensitivity', 'specificity', 'balanced_accuracy'], float('nan'))
    y_pred = (pred >= .5).astype(int)
    tp, fn = int(((y_pred == 1) & (labels == 1)).sum()), int(((y_pred == 0) & (labels == 1)).sum())
    tn, fp = int(((y_pred == 0) & (labels == 0)).sum()), int(((y_pred == 1) & (labels == 0)).sum())
    return {'auroc': roc_auc_score(labels, pred), 'auprc': average_precision_score(labels, pred),
            'macro_f1': f1_score(labels, y_pred, average='macro'), 'sensitivity': tp / max(tp + fn, 1),
            'specificity': tn / max(tn + fp, 1), 'balanced_accuracy': balanced_accuracy_score(labels, y_pred)}


def score_xgb(frame: pl.DataFrame, channels: dict[str, list[str]], *, backend: str = 'cpu', model: str = 'features',
              max_imbalance: float = MAX_IMBALANCE, matcher=None) -> dict[str, pl.DataFrame]:
    """Score one batch. ``channels`` maps a channel name to its feature columns. Returns scores, controls, classifier metrics.
    ``matcher`` (``matching.Matcher``; the frame needs intensities from ``matching.attach_intensity``) restricts every fold."""
    if frame['Metadata_Batch'].n_unique() != 1:
        raise ValueError('score one batch at a time')
    device = select_device(backend)
    pairs = _control_pairs(frame) + _variant_pairs(frame, 'Exp') + _variant_pairs(frame, 'cPC')
    rows = []
    for pair in pairs:
        cells = pair_cells(frame, pair)
        for fold_id, train_plates, test_plates in t4_folds(cells):
            train = cells.filter(pl.col('Metadata_Plate').is_in(train_plates))
            test = cells.filter(pl.col('Metadata_Plate').is_in(test_plates))
            if matcher is not None:   # confound control (matching.py)
                train, test = matcher.apply(train), matcher.apply(test)
                if train is None or test is None:
                    continue
            counts = train['Label'].value_counts()['count']
            if train.height < 50 or test.height < 10 or len(counts) != 2 or test['Label'].n_unique() != 2 or counts.max() / counts.min() > 100:
                continue
            for channel, columns in channels.items():
                out = fit_predict(train, test, columns, device)
                if out is None:
                    raise ValueError('classifier unavailable')
                pred, labels, n_pos, n_neg = out
                rows.append({'classifier_id': f'{pair.pair_id}__{channel}__fold{fold_id}', 'pair_id': pair.pair_id, 'gene': pair.gene,
                             'allele_var': pair.allele_var, 'channel': channel, 'fold_id': fold_id, 'is_control': pair.is_control,
                             'category': pair.category, 'imbalance_ratio': max(n_pos, n_neg) / max(min(n_pos, n_neg), 1),
                             'train_plates': ','.join(sorted(train_plates)), 'test_plates': ','.join(sorted(test_plates)),
                             'n_train_ref': n_pos, 'n_train_var': n_neg, 'n_test': test.height, **classifier_metrics(pred, labels)})
    metrics = pl.DataFrame(rows).with_columns(batch=pl.lit(frame['Metadata_Batch'][0]), representation=pl.lit(model))
    eligible = (pl.col('imbalance_ratio') <= max_imbalance) & pl.col('auroc').is_finite()
    controls = metrics.filter(pl.col('is_control') & eligible)
    if set(controls['channel']) != set(channels):
        raise ValueError('every channel needs completed NC/PC control classifiers')
    thresholds = dict(controls.group_by('channel').agg(pl.col('auroc').quantile(.95, 'nearest')).iter_rows())
    scores = (metrics.filter(~pl.col('is_control') & eligible)
              .group_by('pair_id', 'gene', 'allele_var', 'channel')
              .agg(auroc_mean=pl.col('auroc').mean(), auroc_std=pl.col('auroc').std(), auprc_mean=pl.col('auprc').mean(),
                   balanced_accuracy_mean=pl.col('balanced_accuracy').mean(), n_classifiers=pl.len())
              .with_columns(null_threshold=pl.col('channel').replace_strict(thresholds, return_dtype=pl.Float64))
              .with_columns(is_hit=pl.col('auroc_mean') > pl.col('null_threshold'))
              .sort('gene', 'allele_var', 'channel')
              .with_columns(pl.col('is_hit').alias('reporting_hit'), batch=pl.lit(frame['Metadata_Batch'][0]), representation=pl.lit(model)))
    return {'scores': scores, 'controls': controls, 'classifier_metrics': metrics}
