"""Protocols 2 and 3 through the public API reproduce the paper's tables: the held-out-gene table (results/paper-intermediates/
mae-rows/heldout-t1-aligned.csv) and the confound-controlled table (results/reports/t3-*, printed as supp-track3)."""
import numpy as np
import pandas as pd
import polars as pl

PAPER_NAME = {'vit_ho4': 'sc-ft-vit-heldout', 'vit_s42': 'sc-ft-vit', 'vit_fz4': 'sc-frozen-4ch-vit', 'mae_ho4': 'sc-ft-mae-heldout',
              'mae_s42': 'sc-ft-mae', 'mae_fz4': 'sc-frozen-4ch-mae', 'cyto_ho43': 'cytoself-heldout', 'cyto_rel': 'cytoself'}


def test_heldout_genes_protocol(ds):
    import mislocus as ml
    res = ml.evaluate(None, ds, protocol='heldout_genes').drop_duplicates('setting').set_index('setting')
    ref = pd.read_csv(ds.root / 'results/paper-intermediates/mae-rows/heldout-t1-aligned.csv')
    n = 0
    for _, r in ref.iterrows():
        parts = r.model.split('-')
        if not all(p in PAPER_NAME for p in parts):
            continue
        key = ' - '.join(PAPER_NAME[p] for p in parts)
        for rc, gc in [('all_score', 'all'), ('all_lo', 'all_lo'), ('held_out_score', 'held_out'), ('held_out_hi', 'held_out_hi'),
                       ('seen_score', 'seen'), ('seen_lo', 'seen_lo'), ('did_score', 'held_out_minus_seen'), ('did_lo', 'did_lo')]:
            if pd.notna(r[rc]):
                assert abs(res.loc[key, gc] - r[rc]) < 1e-12, (key, rc)
                n += 1
    assert n >= 50


def test_confound_protocol(ds):
    import mislocus as ml
    res = ml.evaluate({}, ds, protocol='confound')
    n = 0
    for mode, report in ml.CONFOUND_REPORT.items():
        for task in ml.TASKS:
            summ = pl.read_parquet(ds.root / f'results/reports/{report}/{task}/allele_summary.parquet').filter(pl.col('cohort') == 'any_available')
            for s in ml.CONFOUND_SETTINGS:
                rep, ch = ds.registry[s]['unified_name'].split('/')
                ref = summ.filter((pl.col('representation') == rep) & (pl.col('channel') == ch))
                got = res[(res.setting == s) & (res.task == task) & (res.match == mode)].iloc[0]
                assert got['n'] == ref.height and got['hits'] == int(ref['hit'].sum()), (s, task, mode)
                n += 1
    assert n == 54
