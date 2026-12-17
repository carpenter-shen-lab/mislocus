# MisLocus Workflows Guide

End-to-end recipes for analyzing released MisLocus data and models, benchmarking custom representations, training/fine-tuning models without leakage, and running downstream biological analyses.

All Python examples assume:

```python
import mislocus as ml

ds = ml.load()  # reads $MISLOCUS_DATA or ~/.cache/mislocus/data
```

If you downloaded the expert table ([README.md](../README.md#1-install-and-download-data)), set `MISLOCUS_EXPERT_LABELS=/path/to/localization_labels.csv` so `expert_*` columns populate automatically.

---

## 1. Exploring Released Models and Scores

### Inspect settings and paper benchmark results

```python
# Metadata for all 42 released settings (23 main-table + ablations/seeds/held-out/context)
ds.settings[["setting", "paper_name", "group", "role", "input_channels"]]

# Main 23 settings reported in Table 1 and Table 2
main_names = ds.paper_settings()

# Summary table across all evaluation axes (xgb and pa tasks)
paper = ml.paper_results(ds)
paper.loc[paper["task"] == "xgb", ["paper_name", "score_gm", "hit_rate_gm", "clinvar_w", "blinded_AUROC", "hpa_mean"]]
```

### Load per-batch variant/control scores and HPA retrieval

```python
# Per-batch supervised (xgb) or unsupervised retrieval (pa) scores
var_batches, ctrl_batches = ds.scores("sc-ft-vit", "xgb")
print(len(var_batches), "batches; Batch 7 rows:", var_batches[0].height)

# Combine across all 6 batches for variant-level downstream analysis
import polars as pl
all_xgb = pl.concat(var_batches)

# Reference localization against Human Protein Atlas (21 locations with >= 3 genes)
hpa_loc, hpa_all_genes = ds.hpa_scores("sc-ft-vit")
hpa_loc.sort_values("mAP_hpa_norm", ascending=False).head(5)

# Intensity-matched confound scores ("gfp", "gfp_size", "4ch")
gfp_var, gfp_ctrl = ds.confound_scores("sc-ft-vit", "xgb", "gfp")
```

### Load released per-cell features

Use the same `MISLOCUS_DATA` as in the [setup](../README.md#1-install-and-download-data) and download the required settings.

```bash
HF_SHA=$(pixi run --locked python -c 'import mislocus as ml; print(ml.HF_REVISION)')
pixi run --locked mislocus download --revision "$HF_SHA" --features sc-ft-vit cellprofiler-gfp
```

```python
# Loads one batch with standardized Metadata_* columns and setting feature columns
feats_b15 = ds.features("sc-ft-vit", "2025_03_17_Batch_15")

# Or load and score a subset/combination manually
feats = {b: ds.features("sc-ft-vit", b) for b in ml.BATCHES}
```

---

## 2. Single-Cell Crops Extraction and Embedding

Download the Batch 13 shards and extract them into a new directory. Each allele gets
`metadata.parquet` and four channel arrays. The separate `sample/` download contains
individual allele archives and is outside the shard extractor’s input layout.

```bash
HF_SHA=$(pixi run --locked python -c 'import mislocus as ml; print(ml.HF_REVISION)')
pixi run --locked mislocus download --revision "$HF_SHA" --crops 2025_01_27_Batch_13
pixi run --locked python "$MISLOCUS_DATA/scripts/make_crops.py" extract --revision "$HF_SHA" --local "$MISLOCUS_DATA" --output crops-b13/ --batch 2025_01_27_Batch_13
```

Iterate over crops or pass a PyTorch / NumPy feature extractor to `ml.embed()`:

```python
# Direct crop iterator: yields (metadata: pl.DataFrame, img: np.ndarray of shape (N, 4, 128, 128))
# Channel axis order is always (DNA, AGP, Mito, GFP)
batch = "2025_01_27_Batch_13"
for allele in ["RHO", "RHO_Arg135Leu"]:
    for meta, img in ml.crops("crops-b13/", batch, alleles=[allele]):
        print(allele, img.shape, img.dtype)

# Compute embeddings for the extracted batch
def my_model(batch_imgs):
    # batch_imgs: numpy array (B, 4, 128, 128) in DNA, AGP, Mito, GFP order
    # Return (B, D) numpy array of features
    return batch_imgs.mean(axis=(2, 3))

feats_b13 = ml.embed(ds, my_model, crops="crops-b13/", batches=[batch], batch_size=512, prefix="emb_")
```

For the full comparison in section 3, use `feats` from section 1 or extract all six batches
into a fresh `crops/` directory and run `feats = ml.embed(ds, my_model, crops="crops/")`.
For external per-cell Parquet tables, standardize each batch with

```python
# Standardize Metadata_* columns and apply paper QC / clipping / zero-variance filtering
clean = ml.prepare(ml.standard_metadata(raw_df, batch="2025_03_17_Batch_15"))
```

---

## 3. Evaluating Your Representation Across All Protocols

```python
# 1. Standard protocol (held-out T4 test plate; includes xgb, pa, and hpa)
scores = ml.score(feats, name="my-model", ds=ds, backend="cpu")  # use backend="gpu" for exact CUDA XGBoost match
res = ml.evaluate(scores, ds)
ml.compare(res)

# 2. Intensity confound control ("gfp", "gfp_size", "4ch")
confound_scores = {
    mode: ml.score(feats, name="my-model", tasks=("xgb", "pa"), match=mode, ds=ds)
    for mode in ("gfp", "gfp_size", "4ch")
}
confound_res = ml.evaluate(confound_scores, ds, protocol="confound")

# 3. Held-out genes protocol (requires two models: standard split vs heldout_genes split)
# std_scores = ml.score(std_feats, name="my-model-std", tasks=("xgb", "pa"), ds=ds)
# ho_scores = ml.score(ho_feats, name="my-model-heldout", tasks=("xgb", "pa"), ds=ds)
# ho_res = ml.evaluate([ho_scores, std_scores], ds, protocol="heldout_genes", pairs=[("my-model-heldout", "my-model-std")])
```

From the CLI:

```bash
pixi run mislocus evaluate --features 'my_feats/{batch}.parquet' --name my-model --backend gpu --out results/
```

---

## 4. Training and Fine-Tuning New Models

Always enforce the replicate and gene splits returned by `ml.training_split(ds, protocol)` so T4 test plates (and the 24 held-out genes in `heldout_genes` mode) never leak into training or validation:

```python
std_split = ml.training_split(ds, "standard")
# {'train': ['T1', 'T2'], 'val': ['T3'], 'test': ['T4'], 'exclude_genes': []}

ho_split = ml.training_split(ds, "heldout_genes")
# {'train': ['T1', 'T2'], 'val': ['T3'], 'test': ['T4'], 'exclude_genes': ['BRCA1', ..., 'TTPA']} (24 genes)
```

Filtering crop metadata inside a custom PyTorch `Dataset` (each crop folder is named `<GENE>` or `<GENE>_<variant>`):

```python
from pathlib import Path

excluded = set(ho_split["exclude_genes"])
batch_dir = Path("crops-b13") / "2025_01_27_Batch_13"
for allele_dir in sorted(p for p in batch_dir.iterdir() if p.is_dir()):
    gene = allele_dir.name.split("_", 1)[0]
    if gene in excluded:
        continue  # skip held-out genes during training and validation
    meta, img = next(ml.crops("crops-b13/", "2025_01_27_Batch_13", alleles=[allele_dir.name]))
    plate_rep = meta["Metadata_Plate"].str.slice(-2)
    is_train = plate_rep.is_in(ho_split["train"])
    is_val = plate_rep.is_in(ho_split["val"])
```

### Ready-to-run training paths

1. **Lightweight custom ViT notebook (`mislocus`)**: [notebooks/train_example.ipynb](../notebooks/train_example.ipynb) walks through `ml.training_split(ds, "standard")` and `ml.training_split(ds, "heldout_genes")` end-to-end with PyTorch on extracted crops (`MISLOCUS_CROPS=crops/ pixi run -e example notebook`).
2. **Paper-exact model training & frozen feature extraction (`carpenter-shen-lab/mislocus-paper`)**:
   - **SubCell ViT / MAE fine-tuning**:
     - Download pre-trained HPA weights via `pipeline/00b_download_subcell_weights.py` and run preflight via `pipeline/08a_prepare_subcell.py`.
     - Train using `configs/subcell_allele_v2/subcell_finetune_vit_s42.yaml` or `configs/subcell_allele_v2/subcell_finetune_mae_s42.yaml` with `pipeline/08c_train_subcell_allele_v2.py` (`torchrun --nproc_per_node=2 pipeline/08c_train_subcell_allele_v2.py -c configs/subcell_allele_v2/subcell_finetune_mae_s42.yaml`).
     - Extract embeddings via `pipeline/08d_extract_subcell_allele_v2.py`.
   - **Cytoself VQ-VAE training**: `pipeline/07b_train_cytoself.py` and `pipeline/07d_infer_cytoself_embeddings.py`.
   - **Frozen MorphEM / DINOv3 extraction**: `pipeline/08b_extract_vit_embeddings.py` and `pipeline/08e_extract_dino_embeddings.py`.

---

## 5. Downstream Biological Analyses

Join per-variant detection scores with clinical, evolutionary, structural, intensity, and expert tables exposed on `Dataset`:

```python
import polars as pl

# Combine sc-ft-vit XGBoost scores across batches and summarize per variant
var_batches, _ = ds.scores("sc-ft-vit", "xgb")
var_summary = (
    pl.concat(var_batches)
    .group_by(["gene", "allele_var"])
    .agg(
        pl.col("auroc_mean").mean().alias("mean_auroc"),
        pl.col("reporting_hit").any().alias("is_sidak_hit"),
    )
)

# Join the ClinVar, AlphaFold and OMIM fields shown here. See metrics.md for the four predictor rules.
alleles_unique = (
    ds.alleles.select(["symbol", "gene_variant", "clinvar_clnsig", "plddt_f32", "rsa_f32", "OMIM_disease_names"])
    .unique(subset=["gene_variant"])
)
annotated = var_summary.join(
    alleles_unique,
    left_on="allele_var",
    right_on="gene_variant",
    how="left",
)

# Join blinded visual labels on held-out genes (162 variants; ds.blinded is pandas) and batch intensity tables
blinded_joined = annotated.join(pl.from_pandas(ds.blinded), left_on="allele_var", right_on="allele", how="inner")
intens_b15 = ds.intensity("2025_03_17_Batch_15")

# Gene-level Human Protein Atlas ground-truth multi-label annotations (262 rows x 52 cols)
hpa_gt = ds.hpa_annotation()
```
