"""Offline unit test for CLI evaluate --prepare and --decorrelate forwarding."""
from __future__ import annotations

import pandas as pd
import polars as pl
import pytest

import mislocus as ml
from mislocus import cli


@pytest.mark.parametrize(('extra_args', 'expected_decorrelate'), [
    ([], False),
    (['--decorrelate'], True),
])
def test_cli_evaluate_prepare_decorrelate(tmp_path, monkeypatch, extra_args, expected_decorrelate):
    prepare_calls = []
    dummy_ds = object()
    raw_frame = pl.DataFrame({'Metadata_Plate': ['P1_T4'], 'f0': [1.0]})

    monkeypatch.setattr(ml, 'load', lambda path=None: dummy_ds)
    monkeypatch.setattr(pl, 'read_parquet', lambda path: raw_frame)

    def fake_prepare(frame, **kwargs):
        prepare_calls.append((frame, kwargs))
        return frame

    monkeypatch.setattr(ml, 'prepare', fake_prepare)
    monkeypatch.setattr(ml, 'score', lambda feats, **kwargs: {'feats': feats})
    monkeypatch.setattr(ml, 'evaluate', lambda scores, ds, **kwargs: pd.DataFrame({'setting': ['m'], 'task': ['xgb']}))
    monkeypatch.setattr(ml, 'paper_results', lambda ds=None: pd.DataFrame({'setting': ['s'], 'task': ['xgb']}))
    monkeypatch.setattr(ml, 'compare', lambda res, paper=None: res)

    out_dir = tmp_path / 'out'
    rc = cli.main([
        'evaluate',
        '--features', str(tmp_path / '{batch}.parquet'),
        '--batches', 'Batch_A',
        '--prepare',
        *extra_args,
        '--out', str(out_dir),
    ])

    assert rc == 0
    assert len(prepare_calls) == 1
    assert prepare_calls[0][1] == {'decorrelate': expected_decorrelate}
    assert (out_dir / 'evaluation.csv').is_file()
    assert (out_dir / 'comparison.csv').is_file()
