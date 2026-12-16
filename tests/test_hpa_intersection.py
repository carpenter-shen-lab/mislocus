"""Offline unit test for HPA pooling feature-column intersection in mislocus.score."""
from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

import mislocus as ml
from mislocus import data as mdata
from mislocus import hpa


def _batch_frame(plate: str, symbol: str, features: dict[str, list[float]]) -> pl.DataFrame:
    data = {
        'Metadata_Plate': [plate],
        'Metadata_well_position': ['A01'],
        'Metadata_plate_map_name': ['pm1'],
        'Metadata_symbol': [symbol],
        'Metadata_gene_allele': [symbol],
        'Metadata_node_type': ['disease_wt'],
        'Metadata_Control': [False],
        'Metadata_ImageNumber': [1],
    }
    data.update(features)
    return pl.DataFrame(data)


def test_hpa_uses_sorted_feature_intersection(monkeypatch):
    captured = {}
    sentinel_annotation = object()

    ds = mdata.Dataset.__new__(mdata.Dataset)
    monkeypatch.setattr(ds, 'hpa_annotation', lambda: sentinel_annotation)

    def fake_score_hpa(pooled, channels, annotation, *, workers=2):
        captured['pooled_columns'] = pooled.columns
        captured['channels'] = channels
        captured['annotation'] = annotation
        captured['workers'] = workers
        return {
            '-': {
                'scores': pl.DataFrame({'hpa_location': ['Nucleoplasm'], 'measured_gene_count': [5]}),
                'query_ap': pd.DataFrame({'Metadata_symbol': ['GENE1']}),
            }
        }

    monkeypatch.setattr(hpa, 'score_hpa', fake_score_hpa)

    features = {
        'Batch_A': _batch_frame('P1_T4', 'GENE1', {'f_z': [1.0], 'f_only_a': [2.0], 'f_a': [3.0], 'f_b': [4.0]}),
        'Batch_B': _batch_frame('P2_T4', 'GENE2', {'f_b': [5.0], 'f_only_b': [6.0], 'f_a': [7.0], 'f_z': [8.0]}),
    }
    out = ml.score(features, name='test-hpa', tasks=('hpa',), ds=ds, workers=1)

    assert captured['channels'] == {'-': ['f_a', 'f_b', 'f_z']}
    assert captured['annotation'] is sentinel_annotation
    assert captured['workers'] == 1
    assert [c for c in captured['pooled_columns'] if not c.startswith('Metadata_')] == ['f_a', 'f_b', 'f_z']
    assert 'hpa' in out and len(out['hpa'][0]) == 1

    disjoint = {
        'Batch_A': _batch_frame('P1_T4', 'GENE1', {'only_a': [1.0]}),
        'Batch_B': _batch_frame('P2_T4', 'GENE2', {'only_b': [2.0]}),
    }
    with pytest.raises(ValueError, match='no common feature columns'):
        ml.score(disjoint, tasks=('hpa',), ds=ds)
