# mislocus

Benchmark a protein-localization representation on MisLocus: about 1,000 missense variants of about 120 disease genes,
each imaged with its wild-type reference in human cells (DNA, GFP-tagged protein, AGP, Mito), 3.3 million QC-passed cells in
six batches. You bring per-cell features; `mislocus` scores them on the paper's seven axes, with the paper's statistics, and
puts your row next to the paper's 23 settings.

## Install

```bash
pixi install            # CPU
pixi install -e gpu     # XGBoost on CUDA (the paper fitted its classifiers on GPU)
export MISLOCUS_DATA=/path/to/mislocus-data
```

`mislocus-data` is the dataset folder (features of every paper setting, variant cohort, labels, HPA table, released scores,
fine-tuned checkpoints). Its README describes the layout.

## Five-minute quickstart

```python
import mislocus as ml

ds = ml.load()                         # MISLOCUS_DATA
ds.settings                            # the paper's settings (23 main + retrained, seeds, ablations)
ml.paper_results(ds)                   # the paper's values, one row per setting and task

# Score the paper's own features of one setting from scratch (CellProfiler GFP, one batch):
f = ds.features('cellprofiler-gfp', '2025_03_17_Batch_15')
s = ml.score({'2025_03_17_Batch_15': f}, name='cp-gfp-b15', tasks=('pa',))

# Your representation: one per-cell table per batch with the Metadata_* columns of the crops and your feature columns.
feats = ml.embed(ds, my_model_fn, crops='crops/')   # or build the tables yourself
feats = {b: ml.prepare(t) for b, t in feats.items()} # the paper's recipe for learned embeddings
scores = ml.score(feats, name='my-model', backend='gpu', ds=ds)
res = ml.evaluate(scores, ds)          # every axis, evaluated together with the paper's settings
ml.compare(res, ml.paper_results(ds))  # your row next to the paper's, with ranks
```

Command line: `mislocus evaluate --features 'my/{batch}.parquet' --name my-model --backend gpu --out results/`.

Crops are not in the dataset. `python $MISLOCUS_DATA/scripts/make_crops.py extract --output crops/` downloads the pinned public crop
release (44 shards, about 271 GB compressed; `make_crops.py inspect` lists them), checks every shard's sha256 and extracts
`crops/<batch>/<variant>/{dna,agp,mito,gfp}.npy` with per-cell metadata. `ml.crops(dir, batch)` iterates over them.

## The seven axes

Every axis uses the paper's variant cohort (`manifest/cohort-{xgb,pa}.parquet`: the batch/variant rows every setting is scored
on, 980 variants for XGBoost and 993 for retrieval), so your numbers are directly comparable with the paper's. Intervals come
from a gene bootstrap (2,000 draws, seed 0) because variants are nested in genes.

| # | Axis | What `mislocus` computes | Columns |
|---|---|---|---|
| 1 | Supervised detection | One XGBoost classifier per variant vs its wild type, trained on plates T1-T3, tested on T4; variant score = T4 AUROC. Per batch, threshold = p95 of null classifiers between wells of the same control. Across batches the Šidák rule: a variant in k batches is a hit if any batch exceeds that batch's (0.95)^(1/k) control percentile. | `score_gm` (gene-macro mean AUROC, CI), `hit_rate_gm` (CI), `hits`, `control_rate` (paired control units called hits) |
| 2 | Unsupervised retrieval | Phenotypic activity: cosine mAP of the variant's site profiles (positives: its other plates) against its gene's reference sites on the same plate, normalized; hit = above the p95 of leave-one-well-out control nulls and BH q < 0.05 in the batch, Šidák across batches. Scores floored at 0 per variant in summaries. | same columns, task `pa` |
| 3 | Expert and blinded labels | AUROC (gene-bootstrap CI) and precision against Lacoste et al. 2024 expert calls (derive them locally with `labels/expert/derive_expert_labels.py`; the source is copyrighted) and against blinded majority-of-three labels on the 24 held-out genes. | `expert_*`, `blinded_*` |
| 4 | ClinVar, within gene | Pathogenic vs benign within genes: pair-weighted (`clinvar_w`) and gene-balanced (`clinvar_m`) AUROC, labels permuted within genes (2,000 permutations), two-sided, BH across the evaluated settings. | `clinvar_*` |
| 5 | Sequence predictors | The same within-gene AUROC against AlphaMissense, ESM-1b, REVEL and MutPred2 labels; their mean with a gene-bootstrap CI. | `<predictor>_w`, `predictors_mean` |
| 6 | Reference localization (HPA) | Gene medians of T4 reference cells retrieve genes with the same Human Protein Atlas location (multilabel cosine AP); mean over locations with at least 3 genes (CI), locations with q < 0.05. | `hpa_*` |
| 7 | Generalization splits | Held-out plates: every classifier is tested on T4, a plate it never saw. Held-out genes: `ml.heldout_split(ds)` gives the 24 genes (162 variants) the paper removed when retraining; train without them and compare the held-out profile (`heldout_*`, `blinded_*`). | |

`ml.evaluate(scores, ds)` evaluates your settings together with the paper's (shared cohort and draws, BH over all), so the paper
settings' rows equal `ml.paper_results(ds)` and yours are on the same footing. `with_paper=False` evaluates yours alone.

## Exactness

`tests/test_paper_equivalence.py` runs `ml.evaluate` on the released scores of the paper's settings and requires every value of
`paper_results.parquet` to match (2,000+ values, all exact). Rescoring from the released features reproduces the released scores
exactly: retrieval on CPU, XGBoost on GPU with the pinned versions (`pixi -e gpu`, xgboost 3.2.0, polars 1.40.0, copairs 0.5.4).
On CPU, XGBoost finds the same classifiers with near-identical AUROCs. `tests/test_smoke.py` is a one-minute CPU test on one batch.

## Training your own model

`ml.crops(dir, batch)` yields per-variant crop stacks with metadata; `ml.heldout_split(ds)` gives the held-out genes;
`notebooks/train_example.ipynb` fine-tunes a small ViT without the held-out genes and scores it. SubCell and Cytoself training
recipes are in the paper's reproduction repository (`mislocus-paper`).
