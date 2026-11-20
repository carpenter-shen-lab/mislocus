# mislocus

Does your cell-image representation see when a missense variant moves a protein? `mislocus` scores per-cell features on the
MisLocus benchmark (about 1,000 variants of about 120 disease genes, imaged next to their wild type) and places them next to the 23
representations of the paper, using the paper's own evaluation code.

## Install

```bash
pixi install                              # add `-e gpu` for XGBoost on CUDA, as the paper used
export MISLOCUS_DATA=/path/to/mislocus-data
```

## Use

```python
import mislocus as ml

feats = ml.embed(ml.load(), my_model, crops="crops/")   # per-cell features from your model (or bring your own tables)
scores = ml.score(feats, name="my-model")               # per-batch scores
results = ml.evaluate(scores)                           # the standard protocol
ml.compare(results)                                     # your row in the paper's table
```

From the command line: `mislocus evaluate --features 'my/{batch}.parquet' --name my-model`.


## The three protocols of the paper

| Protocol | What it asks | How |
|---|---|---|
| **Standard** (held-out plate) | Does the representation detect variant effects on a plate it was never trained or calibrated on? | `ml.evaluate(scores)` |
| **Held-out genes** | Does a representation trained on MisLocus still work on genes it never saw? | train on `ml.training_split(ds, "heldout_genes")`, then `ml.evaluate([retrained, reference], protocol="heldout_genes", pairs=[("retrained", "reference")])` |
| **Confound control** (intensity matched) | Is the signal more than protein abundance? | `ml.evaluate({m: ml.score(feats, name="my-model", match=m) for m in ("gfp", "gfp_size", "4ch")}, protocol="confound")` |

The **standard** protocol reports, for every setting:

- **detection** (XGBoost classifiers) and **retrieval** (mAP), as gene-balanced scores and hit rates;
- the **control hit rate**;
- agreement with **expert** and **blinded visual** labels;
- within-gene agreement with **ClinVar** and four **sequence predictors**;
- **localization retrieval** against the Human Protein Atlas.

**Held-out genes** compares scores on the 24 held-out genes with the seen genes. **Confound control** compares variants with
reference cells of matched protein intensity (`gfp`), with a random subset of the same size (`gfp_size`) and matched on all four
channels (`4ch`).

Every protocol evaluates your setting together with the paper's settings, on the same variants and with the same statistics, so
the numbers are directly comparable. Definitions of every column: [docs/metrics.md](docs/metrics.md).

## Training your own model

If your model learns from MisLocus images, train it only on what `ml.training_split(ds, protocol)` allows, or the evaluation
is not valid:

| Protocol | Train | Validate | Never use |
|---|---|---|---|
| Standard | plates T1, T2 | T3 | T4 (the test plate) |
| Held-out genes | plates T1, T2, without the 24 held-out genes | T3, without them | T4; any cell of a held-out gene |
| Confound control | as standard: it scores the same model again on intensity-matched cells | | |

Plates are named by their technical replicate (`Metadata_Plate` ends in T1 to T4), and the gene of a crop folder is the text
before the first underscore. The paper trained on all six batches with this split. For the held-out-gene protocol, train one
model on the standard split and one on the held-out-gene split, and pass both as a pair. `notebooks/train_example.ipynb` does
this end to end with a small ViT (`MISLOCUS_CROPS=crops/ pixi run -e example notebook`; needs a GPU).

## Data you need

`ml.load()` reads the dataset folder. It holds features of every paper setting, released scores, labels and the intensity tables.
Crops are not included: `python $MISLOCUS_DATA/scripts/make_crops.py extract --output crops/` downloads and checks them. The expert
labels are derived from a copyrighted table: run `$MISLOCUS_DATA/labels/expert/derive_expert_labels.py` once and set
`MISLOCUS_EXPERT_LABELS`. Without it, the expert columns are left empty.

## Exactness

On the paper's own features and scores, `mislocus` reproduces the paper's tables exactly; the tests check every value
(`pixi run test`). XGBoost is bit-identical on GPU with the pinned versions and near-identical on CPU.
