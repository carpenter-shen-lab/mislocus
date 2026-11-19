"""Hit calls across batches (the paper's Sidak rule) and the control hit rate.

Batches come in biological pairs. A variant scored in k batches is a hit if, in any batch, its score exceeds that batch's
(1 - 0.05)^(1/k) percentile of the batch's controls (XGB: nearest rank of control AUROCs; PA: linear quantile of the LOO
null, plus the per-batch BH gate q < 0.05). The variant cohort of a family of settings is the set of (batch, variant) rows
with a finite score in every setting of the family ("shared mask"), so all settings are compared on the same variants.
"""
from __future__ import annotations

import polars as pl

SETTING = ['representation', 'channel']
KEY = SETTING + ['batch', 'allele']
PAIRS = {'pair_78': ('2024_01_23_Batch_7', '2024_02_06_Batch_8'), 'pair_1314': ('2025_01_27_Batch_13', '2025_01_28_Batch_14'),
         'pair_1516': ('2025_03_17_Batch_15', '2025_03_17_Batch_16')}
CONTROL = {'xgb': ('auroc', 'nearest', 'null_threshold'), 'pa': ('mAP_vs_ref_norm', 'linear', 'null_threshold_p95')}
COLUMNS = {'xgb': ('allele_var', 'auroc_mean', 'null_threshold'), 'pa': ('Metadata_gene_allele', 'mAP_vs_ref_norm', 'null_threshold_p95')}


def sidak(k: int, alpha: float = .05) -> float:
    return (1 - alpha) ** (1 / k)


def thresholds(controls: list[pl.DataFrame], task: str, percentiles: dict[int, float]) -> pl.DataFrame:
    column, method, _ = CONTROL[task]
    rows = pl.concat([c.select(*SETTING, 'batch', pl.col(column).cast(pl.Float64).alias('score')) for c in controls], how='vertical_relaxed')
    rows = rows.filter(pl.col('score').is_finite()) if task == 'xgb' else rows
    return pl.concat([rows.group_by(*SETTING, 'batch').agg(threshold_k=pl.col('score').quantile(q, method))
                      .with_columns(k=pl.lit(k, dtype=pl.Int64)) for k, q in sorted(percentiles.items())])


def batch_rows(scores: pl.DataFrame, task: str) -> pl.DataFrame:
    a, s, t = COLUMNS[task]
    rows = scores.with_columns(allele=pl.col(a), score=pl.col(s).cast(pl.Float64), threshold=pl.col(t).cast(pl.Float64))
    ok = pl.col('score').is_finite().fill_null(False) & pl.col('threshold').is_finite().fill_null(False)
    hit = pl.col('score') > pl.col('threshold')
    if task == 'pa':
        p = pl.col('corrected_p_value_vs_ref').cast(pl.Float64)
        ok &= (p.is_finite() & p.is_between(0, 1)).fill_null(False)
        hit &= p < .05
    return rows.with_columns(eligible=ok, reporting_hit=pl.when(ok).then(hit).otherwise(None), observed=pl.lit(True))


def hit_cohorts(scores: list[pl.DataFrame], controls: list[pl.DataFrame], task: str, settings: list[tuple[str, str]], *,
                mask: pl.DataFrame | None = None, pairs: dict = PAIRS, all_rule: str = 'all_retained_batches',
                alpha: float = .05) -> dict[str, pl.DataFrame]:
    """allele_summary (cohorts any_available, complete_pair_any, complete_pair_all) and denominators for a setting family.
    Score and control frames carry representation, channel and batch columns. ``mask`` (batch, allele) fixes the variant
    cohort, e.g. the paper's (``manifest/cohort-<task>.parquet``); every setting must have a valid score on every mask row.
    Without a mask the cohort is the rows valid in every setting of the family."""
    selected = pl.DataFrame(settings, schema=SETTING, orient='row')
    pair_of = {b: p for p, bs in pairs.items() for b in bs}
    rows = pl.concat([batch_rows(f, task) for f in scores], how='diagonal_relaxed').join(selected, on=SETTING, how='semi')
    if rows.select(KEY).is_duplicated().any():
        raise ValueError('duplicate setting/batch/allele rows')
    grid = selected.join(rows.select('batch', 'allele').unique(), how='cross')
    audit = grid.join(rows, on=KEY, how='left').with_columns(observed=pl.col('observed').fill_null(False),
                                                              eligible=pl.col('eligible').fill_null(False))
    audit = audit.with_columns(shared=pl.col('eligible').all().over('batch', 'allele'),
                               pair_name=pl.col('batch').replace_strict(pair_of, return_dtype=pl.String))
    if mask is not None:
        inside = audit.join(mask.select('batch', 'allele'), on=['batch', 'allele'], how='semi')
        missing = inside.filter(~pl.col('eligible'))
        if missing.height or inside.select('batch', 'allele').unique().height != mask.height:
            raise ValueError(f'{missing.height} (setting, batch, variant) rows of the cohort have no valid score, e.g. '
                             f'{missing.select(*SETTING, "batch", "allele").head(3).rows()}')
        shared = inside
    else:
        shared = audit.filter(pl.col('shared'))
    complete = shared.filter(pl.col('batch').n_unique().over(SETTING + ['allele', 'pair_name']) == 2)
    ks = set(shared.group_by(SETTING + ['allele']).agg(pl.col('batch').n_unique())['batch']) | {1}
    ks |= set(complete.group_by(SETTING + ['allele']).agg(pl.col('batch').n_unique())['batch'])
    th = thresholds(controls, task, {k: sidak(k, alpha) for k in ks})
    check = shared.select(*SETTING, 'batch', 'threshold').unique().join(th.filter(pl.col('k') == 1), on=[*SETTING, 'batch'], how='left')
    if check['threshold_k'].null_count() or check.filter(pl.col('threshold') != pl.col('threshold_k')).height:
        raise ValueError('control p95 does not reproduce the batch thresholds; wrong or incomplete controls')
    parts = []
    for cohort, data in [('any_available', shared), ('complete_pair_any', complete), ('complete_pair_all', complete)]:
        if cohort.endswith('_all'):
            agg = pl.col('reporting_hit').all()
        else:
            data = data.with_columns(k=pl.col('batch').n_unique().over(SETTING + ['allele']).cast(pl.Int64)).join(
                th, on=[*SETTING, 'batch', 'k'], how='left')
            batch_hit = pl.col('score') > pl.col('threshold_k')
            if task == 'pa':
                batch_hit &= pl.col('corrected_p_value_vs_ref') < .05
            data = data.with_columns(sidak_hit=batch_hit)
            agg = pl.col('sidak_hit').any()
        data = data.with_columns(pair_hit=agg.over(SETTING + ['allele', 'pair_name']))
        allele_hit = pl.col('pair_hit').all() if cohort.endswith('_all') and all_rule == 'all_retained_batches' else pl.col('pair_hit').any()
        parts.append(data.group_by(SETTING + ['allele']).agg(mean_score=pl.col('score').mean(), hit=allele_hit,
                                                              n_batches=pl.col('batch').n_unique()).with_columns(cohort=pl.lit(cohort)))
    alleles = pl.concat(parts).sort('cohort', *SETTING, 'allele')
    counts = alleles.group_by(['cohort', *SETTING]).agg(n_alleles=pl.len(), n_hits=pl.col('hit').sum())
    den = (selected.join(pl.DataFrame({'cohort': ['any_available', 'complete_pair_any', 'complete_pair_all']}), how='cross')
           .join(counts, on=['cohort', *SETTING], how='left').with_columns(pl.col('n_alleles', 'n_hits').fill_null(0))
           .with_columns(hit_fraction=pl.when(pl.col('n_alleles') > 0).then(pl.col('n_hits') / pl.col('n_alleles'))).sort('cohort', *SETTING))
    return {'allele_summary': alleles, 'denominators': den}


def control_units(controls: list[pl.DataFrame], task: str, pairs: dict = PAIRS) -> pl.DataFrame:
    """One row per control unit (same allele, platemap position and wells in both batches of a pair), setting and batch."""
    score, n_wells, prefix = (('auroc', 2, 'ctrl') if task == 'xgb' else ('mAP_vs_ref_norm', 1, 'loo'))
    pair_of = {b: p for p, bs in pairs.items() for b in bs}
    rows = pl.concat([c.select(*SETTING, 'batch', 'pair_id', pl.col(score).cast(pl.Float64).alias('score'),
                               *(['corrected_p_value_vs_ref'] if task == 'pa' else [])) for c in controls], how='vertical_relaxed')
    parts = pl.col('pair_id').str.split('__')
    rows = rows.with_columns(control_allele=parts.list.get(1), pair_name=pl.col('batch').replace_strict(pair_of, return_dtype=pl.String),
                             position=parts.list.get(2).str.extract(r'(P\d+)'),
                             wells=pl.concat_str([parts.list.get(3 + i) for i in range(n_wells)], separator='+'))
    rows = rows.with_columns(unit=pl.concat_str('pair_name', 'control_allele', 'position', 'wells', separator='|'),
                             gene=pl.col('control_allele').str.split('_').list.first())
    rows = rows.with_columns(gate=pl.col('corrected_p_value_vs_ref').cast(pl.Float64) < .05) if task == 'pa' else rows.with_columns(gate=pl.lit(True))
    return rows.filter(pl.col('score').is_finite()).select(*SETTING, 'batch', 'pair_name', 'unit', 'gene', 'score', 'gate').sort(*SETTING, 'batch', 'unit')


def control_hit_rate(controls: list[pl.DataFrame], task: str, settings: list[tuple[str, str]], alpha: float = .05) -> pl.DataFrame:
    """Share of paired control units (scored in both batches and every setting) called hits by the Sidak rule with k = 2."""
    units = control_units(controls, task)
    selected = pl.DataFrame(settings, schema=SETTING, orient='row')
    rows = units.join(selected, on=SETTING, how='semi').filter(pl.col('batch').n_unique().over(*SETTING, 'unit') == 2)
    rows = rows.filter(pl.struct(SETTING).n_unique().over('unit') == len(settings))
    method = CONTROL[task][1]
    th = units.group_by(*SETTING, 'batch').agg(threshold=pl.col('score').quantile(sidak(2, alpha), method))
    calls = (rows.join(th, on=[*SETTING, 'batch'], how='left')
             .with_columns(batch_hit=(pl.col('score') > pl.col('threshold')) & pl.col('gate'))
             .group_by(*SETTING, 'unit').agg(hit=pl.col('batch_hit').any()))
    return calls.group_by(*SETTING).agg(n_units=pl.len(), n_hits=pl.col('hit').sum().cast(pl.Int64)).with_columns(
        rate=pl.col('n_hits') / pl.col('n_units')).sort(*SETTING)
