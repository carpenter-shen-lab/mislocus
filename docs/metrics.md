# Metrics

All protocols score each variant against its wild-type reference in each batch, and call hits across batches. Every number is
computed on the paper's variant cohort (`manifest/cohort-*.parquet`, or the matched cohort under the confound protocol), so
every setting is compared on the same variants. Intervals are gene-bootstrap 95% intervals (2,000 draws, seed 0), because
variants are nested in genes. BH corrections run across the evaluated settings.

## Per-batch scores (`ml.score`)

- **Detection (`xgb`)**: one XGBoost classifier per variant/reference pair, trained on plates T1 to T3 and tested on T4. The
  variant score is the T4 AUROC. The threshold is the 95th percentile of null classifiers between wells of the same control.
- **Retrieval (`pa`)**: mAP of the variant's T4 site profiles against its gene's reference sites on the same plate, normalized
  (`mAP_norm`). The threshold is the 95th percentile of leave-one-well-out control nulls; a hit also needs BH q < 0.05 in the batch.
- **Across batches**: a variant scored in k batches is a hit if any batch exceeds that batch's (0.95)^(1/k) control percentile
  (the Šidák rule).
- **HPA (`hpa`)**: reference-cell medians per gene retrieve genes with the same Human Protein Atlas location (multilabel cosine AP).

## Standard protocol columns (`ml.evaluate(scores)`)

| Columns | Meaning |
|---|---|
| `n`, `hits`, `hit_rate` | variants in the cohort, hits, hit fraction |
| `hit_rate_gm`, `_lo`, `_hi` | gene-balanced hit rate (mean within gene, then over genes) with interval |
| `score_gm`, `_lo`, `_hi`, `score_pooled` | gene-balanced and pooled variant score (AUROC; `mAP_norm` floored at 0) |
| `control_rate`, `control_units` | share of paired null control units called hits (should be near 5%) |
| `expert_*` | Lacoste et al. expert calls (64 variants, 9 mislocalized): positives called, precision, AUROC with interval |
| `clinvar_w`, `clinvar_m`, `_p_*`, `_q_*` | within-gene ClinVar AUROC, pair-weighted (`w`) and gene-balanced (`m`), permutation p and BH q |
| `<predictor>_w`, `predictors_mean` | the same against AlphaMissense, ESM-1b, REVEL, MutPred2; their mean with interval |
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
- **`4ch`**: matched on all four channel intensities.

A drop under `gfp` that `gfp_size` does not show is driven by intensity. The comparison units are XGBoost training and test cells,
separately per fold, and retrieval comparisons per plate.
