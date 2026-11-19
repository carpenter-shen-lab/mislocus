"""Statistics shared by the axes. Variants are nested in genes, so intervals come from a gene bootstrap (whole genes resampled)
and clinical tests permute labels within genes. Same random streams as the paper (seed 0, 2,000 draws)."""
from __future__ import annotations

import numpy as np


def gene_of(alleles) -> np.ndarray:
    out = []
    for a in alleles:
        gene, sep, variant = str(a).partition('_')
        if not sep or not gene.strip() or not variant.strip():
            raise ValueError(f'allele is not GENE_variant: {a!r}')
        out.append(gene)
    return np.asarray(out, dtype=object)


def gene_codes(genes):
    return np.unique(np.asarray(genes, dtype=object).astype(str), return_inverse=True, return_counts=True)


def _interval(values):
    with np.errstate(invalid='ignore'):
        return np.nanpercentile(values, [2.5, 97.5], axis=0)


def gene_means(values, genes, *, n_boot: int = 2000, seed: int = 0) -> dict:
    """Pooled and gene-macro means of a (n_alleles, n_settings) matrix with gene-bootstrap 95% intervals."""
    values = np.asarray(values, dtype=float)
    values = values[:, None] if values.ndim == 1 else values
    if not np.isfinite(values).all():
        raise ValueError('values must be finite')
    names, codes, counts = gene_codes(genes)
    sums = np.zeros((len(names), values.shape[1]))
    np.add.at(sums, codes, values)
    means = sums / counts[:, None]
    boot = np.random.default_rng(seed).multinomial(len(names), np.full(len(names), 1 / len(names)), size=n_boot)
    out = {'pooled': {'estimate': values.mean(0), 'boots': (boot @ sums) / (boot @ counts)[:, None]},
           'gene_macro': {'estimate': means.mean(0), 'boots': (boot @ means) / len(names)}}
    for r in out.values():
        r['lo'], r['hi'] = _interval(r['boots'])
    return out


def bh(p) -> np.ndarray:
    """Benjamini-Hochberg q-values (NaN stays NaN)."""
    p = np.asarray(p, dtype=float)
    q = np.full(len(p), np.nan)
    f = np.flatnonzero(np.isfinite(p))
    if len(f):
        v = p[f]
        o = np.argsort(v)
        adj = np.minimum.accumulate((v[o] * len(v) / np.arange(1, len(v) + 1))[::-1])[::-1]
        q[f[o]] = np.minimum(adj, 1)
    return q


def _within_pairs(codes):
    order = np.argsort(codes, kind='stable')
    left, right = [], []
    for block in np.split(order, np.flatnonzero(np.diff(codes[order])) + 1):
        if len(block) > 1:
            i, j = np.meshgrid(block, block, indexing='ij')
            left.append(i[i != j]); right.append(j[i != j])
    return (np.concatenate(left), np.concatenate(right)) if left else (np.zeros(0, int), np.zeros(0, int))


def _permute_within(y, codes, rng):
    base = np.argsort(codes, kind='stable')
    shuffled = np.argsort(codes + rng.random(len(codes)), kind='stable')
    out = np.empty_like(y)
    out[base] = y[shuffled]
    return out


def within_gene(y, scores, genes, hits=None, *, n_perm: int = 2000, seed: int = 0) -> dict:
    """Within-gene agreement of scores (and optionally binary hits) with P/B labels, labels permuted within genes.

    Only genes with a pathogenic and a benign variant count. ``w``: pair-weighted AUROC (all within-gene P/B comparisons
    pooled, ties 1/2), ``m``: gene-balanced AUROC (mean of per-gene AUROCs), two-sided permutation p (|stat - 0.5|),
    ``tp_p``: one-sided p of the within-gene count of pathogenic hits. p = (1 + #extreme) / (1 + n_perm).
    """
    from scipy import sparse
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    S = scores.shape[1]
    _, codes, _ = gene_codes(genes)
    informative = (np.bincount(codes, weights=y) > 0) & (np.bincount(codes, weights=1 - y) > 0)
    keep = informative[codes]
    out = {'n_genes': int(informative.sum())}
    if not informative.any():
        return out
    y_i, x_i, c_i = y[keep], scores[keep], codes[keep]
    h_i = None if hits is None else np.asarray(hits, dtype=float)[keep]
    left, right = _within_pairs(c_i)
    compare = (np.sign(x_i[left] - x_i[right]) + 1) / 2
    _, pg = np.unique(c_i[left], return_inverse=True)
    M = sparse.csr_matrix((np.ones(len(pg)), (pg, np.arange(len(pg)))), shape=(pg.max() + 1, len(pg)))

    def stats(labels):
        mask = labels[left] * (1 - labels[right])
        return (mask @ compare) / mask.sum(), ((M @ (mask[:, None] * compare)) / (M @ mask)[:, None]).mean(0)

    w_obs, m_obs = stats(y_i)
    tp_obs = None if h_i is None else y_i @ h_i
    rng = np.random.default_rng(seed)
    ew, em, et = np.zeros(S), np.zeros(S), np.zeros(S)
    for _ in range(n_perm):
        perm = _permute_within(y_i, c_i, rng)
        w, m = stats(perm)
        ew += np.abs(w - .5) >= np.abs(w_obs - .5) - 1e-12
        em += np.abs(m - .5) >= np.abs(m_obs - .5) - 1e-12
        if h_i is not None:
            et += perm @ h_i >= tp_obs - 1e-9
    f = lambda e: (1 + e) / (1 + n_perm)  # noqa: E731
    out |= {'w': w_obs, 'p_w': f(ew), 'm': m_obs, 'p_m': f(em)}
    if h_i is not None:
        out |= {'tp': tp_obs, 'tp_p': f(et)}
    return out


def _gene_resamples(groups, n_boot, seed):
    rng = np.random.default_rng(seed)
    genes = np.unique(groups)
    index = {g: np.flatnonzero(groups == g) for g in genes}
    for _ in range(n_boot):
        yield np.concatenate([index[g] for g in rng.choice(genes, size=len(genes), replace=True)])


def _ci(values):
    v = [x for x in values if x is not None and np.isfinite(x)]
    return (None, None) if len(v) < 20 else tuple(float(x) for x in np.percentile(v, [2.5, 97.5]))


def label_metrics(y, score, hit, genes, *, n_boot: int = 2000, n_perm: int = 2000, seed: int = 0) -> dict:
    """Agreement with binary localization labels: AUROC/AP of the score with gene-bootstrap CIs and a label-permutation p,
    and precision/recall of the hit calls."""
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import average_precision_score, roc_auc_score
    y, score, hit, genes = np.asarray(y, int), np.asarray(score, float), np.asarray(hit, bool), np.asarray(genes)
    tp, fp = int((hit & (y == 1)).sum()), int((hit & (y == 0)).sum())
    fn, tn = int((~hit & (y == 1)).sum()), int((~hit & (y == 0)).sum())
    out = {'n': len(y), 'n_pos': int(y.sum()), 'n_neg': int((1 - y).sum()), 'n_genes': len(np.unique(genes)), 'TP': tp, 'FP': fp,
           'precision': tp / (tp + fp) if tp + fp else None, 'recall': tp / (tp + fn) if tp + fn else None,
           'specificity': tn / (tn + fp) if tn + fp else None}
    if y.sum() < 2 or (1 - y).sum() < 2:
        return out
    auc = roc_auc_score(y, score)
    aucs, aps = [], []
    for ii in _gene_resamples(genes, n_boot, seed):
        if 0 < y[ii].sum() < len(ii):
            aucs.append(roc_auc_score(y[ii], score[ii])); aps.append(average_precision_score(y[ii], score[ii]))
    rng = np.random.default_rng(seed + 1)
    perm = [roc_auc_score(rng.permutation(y), score) for _ in range(n_perm)]
    lo, hi = _ci(aucs)
    return out | {'AUROC': auc, 'AUROC_lo': lo, 'AUROC_hi': hi, 'AP': average_precision_score(y, score),
                  'AUROC_perm_p': (1 + sum(p >= auc for p in perm)) / (1 + n_perm),
                  'MWU_p': float(mannwhitneyu(score[y == 1], score[y == 0], alternative='two-sided').pvalue)}
