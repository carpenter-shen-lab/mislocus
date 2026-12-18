# mislocus

[**Paper (arXiv:2612.29218)**](https://arxiv.org/abs/2612.29218) · [PDF (v1)](https://arxiv.org/pdf/2612.29218v1) · [DOI](https://doi.org/10.48550/arXiv.2612.29218)

Does your cell-image representation see when a missense variant moves a protein? `mislocus` scores per-cell features on the
**MisLocus** benchmark (**3,332,309** QC-passed single cells across **6 batches / 56 plates**; **250** wild-type reference
proteins and **1,291** missense variants across **282** genes; **1,055** paired comparisons across **125** genes, evaluating
**980** XGBoost and **993** PA variants) and places them next to the **23** main-table settings (**19** image representations and
**4** trivial baselines, out of **42** released settings) using the paper's exact evaluation code.

- Code: [carpenter-shen-lab/mislocus](https://github.com/carpenter-shen-lab/mislocus) (BSD-3-Clause)
- Paper code: [carpenter-shen-lab/mislocus-paper](https://github.com/carpenter-shen-lab/mislocus-paper)
- Dataset: [carpenter-shen-lab/MisLocus](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus) on Hugging Face (DOI: [10.57967/hf/12509](https://doi.org/10.57967/hf/12509), revision `mislocus.HF_REVISION`)
- Guides: [docs/workflows.md](docs/workflows.md) (end-to-end recipes) · [docs/metrics.md](docs/metrics.md) (metric definitions)

## 1. Install and download data

Requires `pixi >= 0.68` (tested on `0.68.1`, lockfile v7):

```bash
pixi install --locked
export HF_SHA=4fc15bcdfb77e47f8a037b0deb3ca3413ab0e481
export MISLOCUS_DATA="$HOME/.cache/mislocus/$HF_SHA"
pixi run --locked mislocus download --revision "$HF_SHA"
```

The core download (about 860 MB) includes the released scores, labels, manifests, intensity baselines and metadata.
Use it to evaluate existing scores. To rescore a representation, add its feature tables or provide your own features.
For CUDA XGBoost, install the GPU environment with `pixi install --locked -e gpu`.

`ml.download()` pins the official dataset to `ml.HF_REVISION`. An explicit revision overrides the pin.
Custom repositories use their own default branch. Use a separate directory for each revision.
`ml.load()` opens existing files without checking their revision. Without `MISLOCUS_DATA` the default is `~/.cache/mislocus/data`.

```bash
pixi run --locked mislocus download --revision "$HF_SHA" --features sc-ft-vit cellprofiler-all
pixi run --locked mislocus download --revision "$HF_SHA" --crops 2025_03_17_Batch_15
```

Pass `--all-features` or `--all-crops` to pull everything, or use `ml.download(revision=ml.HF_REVISION, features=["sc-ft-vit"])` in Python.

> **Extracting single-cell crops.** Each batch under `single_cell_crops/` contains shards with multiple alleles.
> The following command extracts the Batch 15 shards downloaded above into a new directory.
> The inspection sample uses separate per-allele archives under `sample/`.
>
> ```bash
> pixi run --locked python "$MISLOCUS_DATA/scripts/make_crops.py" extract --revision "$HF_SHA" --local "$MISLOCUS_DATA" --output crops/ --batch 2025_03_17_Batch_15
> ```
>
> Keep `--local` to extract the shards you downloaded. The release script checks their SHA-256 digests.

The expert labels are derived from a copyrighted table: run `$MISLOCUS_DATA/labels/expert/derive_expert_labels.py` once and set
`MISLOCUS_EXPERT_LABELS`. Without it, the expert columns are left empty.

## 2. Explore released data and models

Use `ml.load()` to inspect all **42** benchmark settings (**23** main-table settings plus held-out, multi-seed, fixed-scale,
context-only, and CellProfiler intensity ablations), released variant/control scores, HPA localization scores, confound-matched
scores, metadata, and pre-extracted per-cell features:

```python
import mislocus as ml

ds = ml.load()                                          # reads MISLOCUS_DATA or ~/.cache/mislocus/data
ds.settings                                             # all 42 settings (group, model, input_channels, feature_channel)
ds.paper_settings()                                     # the 23 main-table settings
results = ml.paper_results(ds)                          # precomputed summary table across all metrics
var_scores, ctrl_scores = ds.scores("sc-ft-vit", "xgb") # 6 per-batch variant and control frames
hpa_loc, hpa_mean = ds.hpa_scores("sc-ft-vit")          # HPA localization retrieval table (21 locations)
feats = ds.features("sc-ft-vit", "2025_03_17_Batch_15") # per-cell features (requires `--features`)
```

For the two- and three-channel fine-tuned SubCell models, `ml.paper_results(ds)` leaves `hit_rate`, `score_pooled`, and
`control_units` blank for both tasks. Use `ml.evaluate(None, ds)` to compute them from the released scores.

Rich variant annotations (`ds.alleles`, including ClinVar, AlphaMissense/ESM-1b/REVEL/MutPred, pLDDT/RSA, and UniProt domains),
well summaries (`ds.wells`), blinded visual calls (`ds.blinded`), expert labels (`ds.expert()`), and per-cell channel intensity
tables (`ds.intensity(batch)`) are also directly exposed on `ds`. See [docs/workflows.md](docs/workflows.md) for runnable analysis examples.

## 3. Evaluate your own representation

The full comparison below assumes you have extracted all six batches. For the Batch 15 example above,
pass `batches=["2025_03_17_Batch_15"]` to `ml.embed()` to inspect embeddings for that batch alone.

```python
import mislocus as ml

ds = ml.load()                                          # reads MISLOCUS_DATA or ~/.cache/mislocus/data
feats = ml.embed(ds, my_model, crops="crops/")          # per-cell features from your model (or bring your own tables)
scores = ml.score(feats, name="my-model", ds=ds)        # detection (xgb), retrieval (pa), and HPA localization
results = ml.evaluate(scores, ds)                       # standard protocol against the paper's cohort
ml.compare(results)                                     # your row alongside the paper's 23 settings
```

From the command line: `mislocus evaluate --features 'my/{batch}.parquet' --name my-model` (add `--prepare` for normalization/QC, plus `--decorrelate` for the paper's single-pass correlation filter).

### The three evaluation protocols

| Protocol | What it asks | How |
|---|---|---|
| **Standard** (held-out plate) | Does the representation detect variant effects on a plate it was never trained or calibrated on? | `ml.evaluate(scores, ds)` |
| **Held-out genes** | Does a representation trained on MisLocus still work on genes it never saw? | train on `ml.training_split(ds, "heldout_genes")`, then `ml.evaluate([retrained, reference], ds, protocol="heldout_genes", pairs=[("retrained", "reference")])` |
| **Confound control** (intensity matched) | Is the signal more than protein abundance? | `ml.evaluate({m: ml.score(feats, name="my-model", match=m, ds=ds) for m in ("gfp", "gfp_size", "4ch")}, ds, protocol="confound")` |

Every protocol evaluates your setting together with the paper's settings, on the same variants and with the same gene-bootstrap
statistics, so the numbers are directly comparable. See [docs/metrics.md](docs/metrics.md) for column definitions.

## 4. Train/fine-tune new models and run downstream analyses

If your model learns from MisLocus images, train it strictly on the plate and gene splits returned by `ml.training_split(ds, protocol)`:

| Protocol | Train | Validate | Never use |
|---|---|---|---|
| `standard` | plates T1, T2 | T3 | T4 (the test plate) |
| `heldout_genes` | plates T1, T2, excluding the 24 held-out genes | T3, excluding them | T4, or any cell of the 24 held-out genes |
| `confound` | same splits as `standard` (re-scores the same model on intensity-matched test cells) | | |

Plates are identified by technical replicate suffix (`Metadata_Plate` ends in `T1`–`T4`), and the gene symbol of a crop directory
is the substring before the first underscore (`<GENE>` for WT or `<GENE>_<variant>`).

- **Quick-start PyTorch ViT example**: [notebooks/train_example.ipynb](notebooks/train_example.ipynb) (`MISLOCUS_CROPS=crops/ pixi run -e example notebook`, requires GPU).
- **Full paper training & extraction pipelines** ([carpenter-shen-lab/mislocus-paper](https://github.com/carpenter-shen-lab/mislocus-paper)):
  - SubCell pre-trained weights: `pipeline/00b_download_subcell_weights.py`
  - SubCell fine-tuning (ViT contrastive & MAE multitask): `pipeline/08c_train_subcell_allele_v2.py`
  - Cytoself VQ-VAE training: `pipeline/07b_train_cytoself.py`
  - Frozen MorphEM & DINOv3 extraction: `pipeline/08b_extract_vit_embeddings.py`, `pipeline/08e_extract_dino_embeddings.py`
- **Downstream analyses**: see [docs/workflows.md](docs/workflows.md) for variant stratification by clinical/structural annotations (`ds.alleles`), confound inspection (`ds.confound_scores()`, `ds.intensity()`), and crop visualization (`ml.crops()`).

## Exactness

On the paper's own features and scores, `mislocus` reproduces the paper's tables identically
(`MISLOCUS_DATA=/path/to/mislocus-data pixi run test` runs the full dataset-backed equivalence & smoke test suite;
without `MISLOCUS_DATA`, only offline unit tests run and data-backed tests skip). XGBoost is bit-identical on CUDA
(`-e gpu`) with the pinned versions and near-identical on CPU.

## License

The [BSD-3-Clause license](LICENSE) covers the code. MisLocus contributors license their
original data under CC BY 4.0. Third-party data retain their own terms. In particular,
`manifest/alleles.parquet` and `labels/variant_annotations.parquet` contain annotations from
[dbNSFP v5.0a](https://dist.genos.us/release/dbNSFP5.0a.readme.txt) (academic branch,
[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)) and other sources.
Review the [dataset notices](https://huggingface.co/datasets/carpenter-shen-lab/MisLocus/blob/main/LICENSE)
and [upstream terms](https://www.dbnsfp.org/license/) before reuse or redistribution.
