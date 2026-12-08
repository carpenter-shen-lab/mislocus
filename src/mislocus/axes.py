"""Evaluate all benchmark metrics (detection, clinical/predictor agreement, visual validation, HPA) on per-batch scores with the paper's statistics.

Input: for each setting and task (xgb, pa) its per-batch score and control tables (``detect.score_xgb`` /
``retrieve.score_pa`` output, or the released ``results/scores``), and for HPA its display and query-AP tables. Output: one
row per setting and task with every axis (``AXES`` lists the columns).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl

from . import hits as H
from . import stats as S

PREDICTORS = ['alphamissense', 'esm1b', 'revel', 'mutpred']
AM = {'P': 'Pathogenic', 'LP': 'Pathogenic', 'B': 'Benign', 'LB': 'Benign', 'A': 'Ambiguous'}
ESM = {'D': 'Pathogenic', 'T': 'Benign'}
SINGLE_FEATURE = {'intensity-gfp'}   # retrieval by cosine of a 1-D profile is not meaningful (PA left out)
AXES = {
    'detection': ['n', 'hits', 'hit_rate', 'hit_rate_gm', 'hit_rate_gm_lo', 'hit_rate_gm_hi', 'score_gm', 'score_gm_lo', 'score_gm_hi',
                  'score_pooled', 'control_rate', 'control_units'],
    'expert': ['expert_TP', 'expert_pos', 'expert_precision', 'expert_AUROC', 'expert_AUROC_lo', 'expert_AUROC_hi'],
    'clinvar': ['clinvar_n_genes', 'clinvar_w', 'clinvar_p_w', 'clinvar_q_w', 'clinvar_m', 'clinvar_p_m', 'clinvar_q_m'],
    'predictors': [f'{p}_{k}' for p in PREDICTORS for k in ('w', 'q_w')] + ['predictors_mean', 'predictors_lo', 'predictors_hi'],
    'blinded': ['blinded_n', 'blinded_pos', 'blinded_AUROC', 'blinded_AUROC_lo', 'blinded_AUROC_hi', 'blinded_AP', 'blinded_recall',
                'blinded_precision', 'heldout_n', 'heldout_score', 'heldout_hit_rate', 'heldout_expert_AUROC'],
    'hpa': ['hpa_mean', 'hpa_lo', 'hpa_hi', 'hpa_significant', 'hpa_locations'],
}


def coarse_labels(alleles: pl.DataFrame, predictor: str) -> dict[str, str]:
    """Per-variant P/B label (exact consensus over the variant's annotation rows, then binned)."""
    col = {'clinvar': 'clinvar_clnsig_clean', 'alphamissense': 'AlphaMissense_pred', 'esm1b': 'ESM1b_pred',
           'revel': 'REVEL_score', 'mutpred': 'MutPred_score'}[predictor]
    raw = alleles.select('gene_variant', col).group_by('gene_variant').agg(
        pl.when(pl.col(col).n_unique() == 1).then(pl.col(col).first()).otherwise(None).alias(col))
    v = pl.col(col)
    if predictor in ('alphamissense', 'esm1b'):
        lab = v.replace({'': None, '.': None}).replace_strict(AM if predictor == 'alphamissense' else ESM, default=None, return_dtype=pl.String)
    elif predictor in ('revel', 'mutpred'):
        x = v.cast(pl.String).replace({'': None, '.': None}).cast(pl.Float64)
        lab = pl.when(x.is_null()).then(None).when(x >= .5).then(pl.lit('Pathogenic')).otherwise(pl.lit('Benign'))
    else:
        lab = v
    return dict(raw.select('gene_variant', lab.cast(pl.String).alias('l')).iter_rows())


def _wide(summary: pl.DataFrame, cohort: str, settings: list[str], column: str):
    t = summary.filter(pl.col('cohort') == cohort).pivot(on='representation', index='allele', values=column).sort('allele')
    return t['allele'].to_numpy(), t.select(settings).to_numpy().astype(float)


def _within(y_by_allele: dict, alleles, values, settings, n_perm=2000):
    lab = np.array([y_by_allele.get(a) for a in alleles], dtype=object)
    keep = np.isin(lab, ['Pathogenic', 'Benign'])
    y = (lab[keep] == 'Pathogenic').astype(int)
    return S.within_gene(y, values[keep], S.gene_of(alleles[keep]), n_perm=n_perm)


def task_axes(task: str, scores: dict[str, list[pl.DataFrame]], controls: dict[str, list[pl.DataFrame]], *, mask: pl.DataFrame,
              annotations: pl.DataFrame, expert: pd.DataFrame | None = None, blinded: pd.DataFrame | None = None,
              rng: np.random.Generator | None = None) -> pd.DataFrame:
    """All non-HPA evaluation axes for one task. ``scores``/``controls``: {setting: per-batch frames}; the setting name is the identity."""
    settings = list(scores)
    channel = lambda f: f.with_columns(channel=pl.lit('-'))  # noqa: E731
    sc = [channel(f.with_columns(representation=pl.lit(s))) for s in settings for f in scores[s]]
    ct = [channel(f.with_columns(representation=pl.lit(s))) for s in settings for f in controls[s]]
    summary = H.hit_cohorts(sc, ct, task, [(s, '-') for s in settings], mask=mask)['allele_summary']
    rows = {s: {'setting': s, 'task': task} for s in settings}
    # 1/2 detection or retrieval: hit rate and score (PA floored at 0 per variant), gene-macro means with gene-bootstrap CIs
    alleles, hit = _wide(summary, 'any_available', settings, 'hit')
    _, score = _wide(summary, 'any_available', settings, 'mean_score')
    genes = S.gene_of(alleles)
    hr = S.gene_means(hit, genes)
    sm = S.gene_means(np.clip(score, 0, None) if task == 'pa' else score, genes)
    rate = H.control_hit_rate(ct, task, [(s, '-') for s in settings])
    rate = {r['representation']: r for r in rate.iter_rows(named=True)}
    for i, s in enumerate(settings):
        rows[s] |= {'n': len(alleles), 'hits': int(hit[:, i].sum()), 'hit_rate': hit[:, i].mean(),
                    'hit_rate_gm': hr['gene_macro']['estimate'][i], 'hit_rate_gm_lo': hr['gene_macro']['lo'][i],
                    'hit_rate_gm_hi': hr['gene_macro']['hi'][i], 'score_gm': sm['gene_macro']['estimate'][i],
                    'score_gm_lo': sm['gene_macro']['lo'][i], 'score_gm_hi': sm['gene_macro']['hi'][i],
                    'score_pooled': sm['pooled']['estimate'][i], 'control_rate': rate[s]['rate'], 'control_units': rate[s]['n_units']}
    # 3 expert labels (Lacoste L0_author; derived by labels/expert/derive_expert_labels.py)
    if expert is not None:
        lab = expert.dropna(subset=['L0_author']).set_index('allele')
        for i, s in enumerate(settings):
            j = [k for k, a in enumerate(alleles) if a in lab.index]
            y = lab.loc[alleles[j], 'L0_author'].astype(int).to_numpy()
            m = S.label_metrics(y, score[j, i], hit[j, i].astype(bool), lab.loc[alleles[j], 'gene'].to_numpy())
            rows[s] |= {'expert_TP': m['TP'], 'expert_pos': m['n_pos'], 'expert_precision': m['precision'], 'expert_AUROC': m.get('AUROC'),
                        'expert_AUROC_lo': m.get('AUROC_lo'), 'expert_AUROC_hi': m.get('AUROC_hi')}
    # 4/5 ClinVar and sequence predictors: within-gene AUROC, labels permuted within genes, BH over the family
    fam = [s for s in settings if not (task == 'pa' and s in SINGLE_FEATURE)]
    fi = [settings.index(s) for s in fam]
    for predictor in ['clinvar'] + PREDICTORS:
        r = _within(coarse_labels(annotations, predictor), alleles, score[:, fi], fam)
        qw, qm = S.bh(r['p_w']), S.bh(r['p_m'])
        for k, s in enumerate(fam):
            if predictor == 'clinvar':
                rows[s] |= {'clinvar_n_genes': r['n_genes'], 'clinvar_w': r['w'][k], 'clinvar_p_w': r['p_w'][k], 'clinvar_q_w': qw[k],
                            'clinvar_m': r['m'][k], 'clinvar_p_m': r['p_m'][k], 'clinvar_q_m': qm[k]}
            else:
                rows[s] |= {f'{predictor}_w': r['w'][k], f'{predictor}_q_w': qw[k]}
    if rng is not None:
        boot = predictor_bootstrap(annotations, alleles, score[:, fi], rng)
        for k, s in enumerate(fam):
            rows[s] |= {'predictors_mean': boot['mean'][k], 'predictors_lo': boot['lo'][k], 'predictors_hi': boot['hi'][k]}
    # 3/7 blinded labels on the held-out genes (majority of three raters)
    if blinded is not None:
        for i, s in enumerate(settings):
            rows[s] |= blinded_axis(task, alleles, score[:, i], hit[:, i].astype(bool), blinded, expert)
    return pd.DataFrame(rows.values())


def predictor_bootstrap(annotations, alleles, score, rng, n_boot: int = 2000) -> dict:
    """Mean within-gene AUROC over the four predictors, gene bootstrap (2,000 draws) shared across settings."""
    preds = PREDICTORS + ['clinvar']
    labels = {p: coarse_labels(annotations, p) for p in preds}
    genes_all = S.gene_of(alleles)
    used = sorted({g for p in preds for a, g in zip(alleles, genes_all) if labels[p].get(a) in ('Pathogenic', 'Benign')})
    gi = {g: i for i, g in enumerate(used)}
    num = np.zeros((score.shape[1], len(preds), len(used))); den = np.zeros_like(num)
    for pi, p in enumerate(preds):
        lab = np.array([labels[p].get(a) for a in alleles], dtype=object)
        for g in used:
            sel = genes_all == g
            pos, neg = sel & (lab == 'Pathogenic'), sel & (lab == 'Benign')
            if pos.any() and neg.any():
                diff = score[pos][:, None, :] - score[neg][None, :, :]
                num[:, pi, gi[g]] = ((diff > 0).sum((0, 1)) + .5 * (diff == 0).sum((0, 1)))
                den[:, pi, gi[g]] = diff.shape[0] * diff.shape[1]
    G = len(used)
    b = np.zeros((n_boot, score.shape[1]))
    for k in range(n_boot):
        w = np.bincount(rng.integers(0, G, G), minlength=G)
        b[k] = ((num * w).sum(2) / np.maximum((den * w).sum(2), 1e-12))[:, :4].mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    return {'mean': (num.sum(2) / den.sum(2))[:, :4].mean(1), 'lo': lo, 'hi': hi, 'boots': b}


def blinded_axis(task, alleles, score, hit, blinded: pd.DataFrame, expert: pd.DataFrame | None) -> dict:
    """Held-out-gene profile: blinded majority labels (AUROC with gene-bootstrap CI, 1,000 draws), score and hit rate on the
    rated held-out variants, expert AUROC there."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    rated = set(blinded['allele'])
    keep = np.array([a in rated for a in alleles])
    a, s, h = alleles[keep], score[keep], hit[keep]
    g = S.gene_of(a)
    sc = np.clip(s, 0, None) if task == 'pa' else s
    out = {'heldout_n': int(keep.sum()), 'heldout_score': pd.Series(sc).groupby(g).mean().sort_index().mean(), 'heldout_hit_rate': h.mean()}
    if expert is not None:
        e = expert.dropna(subset=['L0_author']).set_index('allele')['L0_author']
        j = np.array([x in e.index for x in a])
        y = e.loc[a[j]].astype(int).to_numpy()
        out['heldout_expert_AUROC'] = roc_auc_score(y, s[j]) if len(set(y)) == 2 else np.nan
    lab = blinded.dropna(subset=['mislocalized_majority3']).set_index('allele')['mislocalized_majority3']
    j = np.array([x in lab.index for x in a])
    y, sj, hj, gj = lab.loc[a[j]].astype(int).to_numpy(), s[j], h[j], g[j]
    order = np.argsort(a[j], kind='stable')   # rows sorted by allele, as the paper's joined table
    y, sj, hj, gj = y[order], sj[order], hj[order], gj[order]
    genes = sorted(set(gj))
    by = {x: np.flatnonzero(gj == x) for x in genes}
    rng, vals = np.random.default_rng(0), []
    for _ in range(1000):
        ii = np.concatenate([by[genes[i]] for i in rng.integers(0, len(genes), len(genes))])
        if y[ii].min() != y[ii].max():
            vals.append(roc_auc_score(y[ii], sj[ii]))
    tp = int((hj & (y == 1)).sum())
    return out | {'blinded_n': int(len(y)), 'blinded_pos': int(y.sum()), 'blinded_AUROC': roc_auc_score(y, sj),
                  'blinded_AUROC_lo': np.percentile(vals, 2.5), 'blinded_AUROC_hi': np.percentile(vals, 97.5),
                  'blinded_AP': average_precision_score(y, sj), 'blinded_recall': tp / max(y.sum(), 1),
                  'blinded_precision': tp / hj.sum() if hj.sum() else np.nan}


def heldout_genes(scores: dict[str, pd.DataFrame], heldout: set[str], pairs: list[tuple[str, str]] = (), n_boot: int = 2000) -> pd.DataFrame:
    """Protocol 2, held-out genes: gene-macro score (variant score averaged per gene, then over genes) on all genes, the 24 held-out
    genes and the seen genes, with gene-bootstrap 95% CIs, and for each (retrained, reference) pair the paired differences and the
    held-out minus seen difference. ``scores``: {setting: frame(allele, score)} on the same variants (the paper cohort). Draws as
    the paper: one set of resamples per gene subset shared by all settings (paired), independent ones for held-out minus seen."""
    alleles = {s: f.dropna(subset=['score']).assign(gene=lambda d: S.gene_of(d['allele'])) for s, f in scores.items()}
    first = next(iter(alleles.values()))
    genes = {'all': sorted(first['gene'].unique()), 'held_out': sorted(g for g in first['gene'].unique() if g in heldout),
             'seen': sorted(g for g in first['gene'].unique() if g not in heldout)}
    rng = np.random.default_rng(0)
    idx = {sub: np.stack([rng.integers(0, len(genes[sub]), len(genes[sub])) for _ in range(n_boot)]) for sub in ('all', 'held_out', 'seen')}
    rng2 = np.random.default_rng(2)
    did = {sub: np.stack([rng2.integers(0, len(genes[sub]), len(genes[sub])) for _ in range(n_boot)]) for sub in ('held_out', 'seen')}
    all_boot = np.random.default_rng(0).multinomial(len(genes['all']), np.full(len(genes['all']), 1 / len(genes['all'])), size=n_boot)

    def gm(s, sub):
        means = alleles[s].groupby('gene')['score'].mean()
        return means.reindex(genes[sub]).to_numpy()

    def est(v, i):
        d = v[i].mean(1)
        return float(v.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

    rows = []
    for s in scores:
        v = gm(s, 'all')
        d = (all_boot @ v) / len(v)
        row = {'setting': s, 'all': v.mean(), 'all_lo': np.percentile(d, 2.5), 'all_hi': np.percentile(d, 97.5)}
        for sub in ('held_out', 'seen'):
            row[sub], row[f'{sub}_lo'], row[f'{sub}_hi'] = est(gm(s, sub), idx[sub])
        rows.append(row)
    for a, b in pairs:
        row = {'setting': f'{a} - {b}'}
        for sub in ('held_out', 'seen'):
            row[sub], row[f'{sub}_lo'], row[f'{sub}_hi'] = est(gm(a, sub) - gm(b, sub), idx[sub])
        dh, ds_ = gm(a, 'held_out') - gm(b, 'held_out'), gm(a, 'seen') - gm(b, 'seen')
        draws = dh[did['held_out']].mean(1) - ds_[did['seen']].mean(1)
        row['held_out_minus_seen'], row['did_lo'], row['did_hi'] = dh.mean() - ds_.mean(), np.percentile(draws, 2.5), np.percentile(draws, 97.5)
        rows.append(row)
    return pd.DataFrame(rows)
