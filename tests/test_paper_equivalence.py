"""V4: mislocus.evaluate on the released scores of the paper's 23 settings reproduces every value of results/paper_results.parquet
(the paper's tables) exactly: hit calls, counts, gene-macro scores and hit rates with CIs, control hit rates, expert-label,
ClinVar and predictor statistics with their q-values, the predictor bootstrap, HPA and the blinded held-out profile."""
import numpy as np
import pandas as pd


EXPERT_COLS = {
    'expert_AUROC',
    'expert_AUROC_hi',
    'expert_AUROC_lo',
    'expert_TP',
    'expert_pos',
    'expert_precision',
    'heldout_expert_AUROC',
}


def test_paper_settings_reproduce_paper_results(ds):
    import mislocus as ml
    expert = ds.expert()
    res = ml.evaluate(None, ds)
    paper = ml.paper_results(ds)
    assert EXPERT_COLS <= set(paper.columns)
    m = paper.merge(res, on=['setting', 'task'], suffixes=('_paper', ''), how='left')
    checked = 0
    for c in [c for c in paper.columns if c not in ('setting', 'paper_name', 'group', 'task', 'sources')]:
        if c in EXPERT_COLS and expert is None:
            continue
        p = m[c + '_paper'].astype(float).to_numpy()
        got = m[c].astype(float).to_numpy()
        have = ~np.isnan(p)
        assert not np.isnan(got[have]).any(), c
        assert np.allclose(got[have], p[have], rtol=0, atol=1e-12), (c, np.abs(got[have] - p[have]).max())
        checked += int(have.sum())
    assert checked >= (1990 if expert is None else 2000)
