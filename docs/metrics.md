# Metrics

All protocols score each variant against its wild-type reference in each batch, and call hits across batches. Every number is
computed on the paper's variant cohort (`manifest/cohort-*.parquet`, or the matched cohort under the confound protocol), so
every setting is compared on the same variants. Variants are nested in genes. For 95% intervals, we resample genes
2,000 times with seed 0, except for blinded-label AUROC (1,000 resamples with seed 0).

## Per-batch scores (`ml.score`)

- **Detection (`xgb`)** requires at least 50 reference and 50 variant cells per pair. A fold uses at least two
  training plates from T1–T3, at least 50 training cells and 10 T4 test cells, with both classes in each split.
  Training excludes class ratios above 100:1. We aggregate only folds at or below 5:1 for both variants and controls.
  The variant score is the mean held-out AUROC over eligible classifiers.
- **Retrieval (`pa`)** requires at least 50 cells per variant. We normalize site-level retrieval mAP analytically
  against expected random-ranking precision (`copairs` `mAP_norm`), and estimate empirical p-values from
  10,000 permutations for variants and 1,000 for leave-one-well-out controls (seed 42). Benjamini–Hochberg (BH)
  correction groups variants within each batch and setting. The evaluator scores each control separately, so
  its adjusted p-value equals its raw p-value. A PA hit also requires an adjusted p-value below 0.05.
- **Across batches**, the Šidák rule calls a hit if a variant scored in k batches exceeds the
  (0.95)^(1/k) control quantile in at least one batch, subject to the PA significance criterion.
- **HPA (`hpa`)** uses reference-cell medians to retrieve genes with the same Human Protein Atlas location
  (multilabel cosine AP, 10,000 permutations with seed 42).

For ClinVar and each predictor, the within-gene analysis permutes labels 2,000 times with seed 0.
We require agreement across the annotation rows for each allele before applying the binary rules.
We exclude missing and conflicting values. AlphaMissense P/LP and B/LB map to the positive and negative classes,
respectively. Ambiguous calls do not enter the binary comparison. ESM-1b uses D and T.
Our REVEL and MutPred threshold is ≥0.5. The latter uses `MutPred_score` from
[dbNSFP v5.0a](https://dist.genos.us/release/dbNSFP5.0a.readme.txt) (MutPred v1.2).

## Standard protocol columns (`ml.evaluate(scores)`)

| Columns | Meaning |
|---|---|
| `n`, `hits`, `hit_rate` | variants in the cohort, hits, hit fraction |
| `hit_rate_gm`, `_lo`, `_hi` | gene-balanced hit rate (mean within gene, then over genes) with interval |
| `score_gm`, `_lo`, `_hi`, `score_pooled` | gene-balanced and pooled variant score (AUROC; `mAP_norm` floored at 0) |
| `control_rate`, `control_units` | share of paired null control units called hits (should be near 5%) |
| `expert_*` | Lacoste et al. expert calls (64 variants, 9 mislocalized): positives called, precision, AUROC with interval |
| `clinvar_w`, `clinvar_m`, `_p_*`, `_q_*` | within-gene ClinVar AUROC, pair-weighted (`w`) and gene-balanced (`m`), permutation p and BH q |
| `<predictor>_w`, `predictors_mean` | the same against AlphaMissense, ESM-1b, REVEL, MutPred; their mean with interval |
| `blinded_*`, `heldout_*` | majority-of-three blinded labels on the 162 held-out-gene variants: AUROC with interval, AP, recall, precision; score, hit rate and expert AUROC on those variants |
| `hpa_mean`, `_lo`, `_hi`, `hpa_significant` | mean normalized mAP over locations with at least 3 genes; locations with q < 0.05 |

## Held-out genes (`protocol="heldout_genes"`)

`all`, `held_out`, `seen`: gene-balanced XGBoost score on all genes, the 24 held-out genes and the other genes, with intervals.
For each pair `a - b`, the rows give the paired difference on held-out and on seen genes, and `held_out_minus_seen` tests whether
the difference is larger on unseen genes. The paper's references are included: released, retrained and frozen SubCell ViT and MAE,
and Cytoself.

## Confound control (`protocol="confound"`)

The standard columns, once per matching mode (`match`):

- **`gfp`**: per comparison unit, the reference and variant cells are kept inside the overlap of their GFP-intensity windows
  (quantiles 0.25 to 0.75, else 0.10 to 0.90), with at least 20 cells per side and at most 3:1 imbalance.
- **`gfp_size`**: as many cells as `gfp` keeps, drawn at random.
- **`4ch`** uses the 10th–90th percentile window in all four channels jointly, with the same
  20-cell minimum and 3:1 cap. The matching and size-control sampling use seed 42.

A drop under `gfp` that `gfp_size` does not show is driven by intensity. The comparison units are XGBoost training and test cells,
separately per fold, and retrieval comparisons per plate.
