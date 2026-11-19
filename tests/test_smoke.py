"""V6 smoke test (CPU, about a minute): score one batch of a released setting from its features with both per-batch axes and
check against the released scores. PA is exact on CPU. XGBoost was fitted on GPU for the paper; on CPU the classifier set,
folds and thresholds' inputs match and AUROCs agree closely, not bit for bit."""
import numpy as np
import polars as pl

BATCH = '2025_03_17_Batch_15'


def test_one_batch_cpu(ds):
    import mislocus as ml
    from mislocus import detect, retrieve
    setting = 'intensity-all'
    frame = ds.features(setting, BATCH)
    cols = ds.columns(setting, BATCH)
    ref_scores, _ = ds.scores(setting, 'pa')
    pa = retrieve.score_pa(frame, {'ALL': cols}, model='intensity_only')['scores'].sort('Metadata_gene_allele')
    ref = ref_scores[ml.BATCHES.index(BATCH)].sort('Metadata_gene_allele')
    assert pa['Metadata_gene_allele'].to_list() == ref['Metadata_gene_allele'].to_list()
    for c in ['mAP_vs_ref_norm', 'corrected_p_value_vs_ref', 'null_threshold_p95']:
        assert np.array_equal(pa[c].to_numpy(), ref[c].to_numpy()), c
    assert pa['reporting_hit'].to_list() == ref['reporting_hit'].to_list()
    xgb = detect.score_xgb(frame, {'ALL': cols}, backend='cpu', model='intensity_only')
    ref_x = ds.scores(setting, 'xgb')[0][ml.BATCHES.index(BATCH)].sort('pair_id')
    got = xgb['scores'].sort('pair_id')
    assert got['pair_id'].to_list() == ref_x['pair_id'].to_list()
    assert np.abs(got['auroc_mean'].to_numpy() - ref_x['auroc_mean'].to_numpy()).max() < 0.05
    assert np.corrcoef(got['auroc_mean'].to_numpy(), ref_x['auroc_mean'].to_numpy())[0, 1] > 0.99


def test_evaluate_runs_on_two_paper_settings(ds):
    import mislocus as ml
    from mislocus import axes as E
    out = []
    for task in ml.TASKS:
        sc = {s: ds.scores(s, task)[0] for s in ['cellprofiler-gfp', 'sc-ft-vit']}
        ct = {s: ds.scores(s, task)[1] for s in ['cellprofiler-gfp', 'sc-ft-vit']}
        out.append(E.task_axes(task, sc, ct, mask=ds.cohort(task), annotations=ds.alleles))
    res = pl.from_pandas(__import__('pandas').concat(out))
    paper = ml.paper_results(ds)
    for task in ml.TASKS:
        for s in ['cellprofiler-gfp', 'sc-ft-vit']:
            p = paper[(paper.setting == s) & (paper.task == task)].iloc[0]
            r = res.filter((pl.col('setting') == s) & (pl.col('task') == task)).row(0, named=True)
            assert r['hits'] == p['hits'] and abs(r['score_gm'] - p['score_gm']) < 1e-12
