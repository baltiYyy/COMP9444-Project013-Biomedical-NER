# COMP9444 Project 013 – Biomedical Named Entity Recognition

[English](README.md) | [简体中文](README_zh-CN.md)

This project studies disease named entity recognition and cross-dataset generalization in biomedical abstracts. We compare four transformer encoders trained on NCBI Disease, evaluate their transfer to BC5CDR, and investigate regularization and domain-adaptive pretraining with PubMedBERT.

**Final deliverables:** [Notebook](notebooks/COMP9444_Final.ipynb) · [Report](report/COMP9444_Project_Report.pdf) · [Presentation](presentation/COMP9444_Project_Presentation.pptx)

## Datasets

- **NCBI Disease:** official Train/Dev/Test splits of 593/100/100 records. The training split contains 592 unique PMIDs because one official record is duplicated. Train provides supervised labels; Dev selects checkpoints; Test measures in-domain performance.
- **BC5CDR:** 500 documents per split. Test contains 4,371 disease mentions and is used for cross-dataset evaluation. Domain adaptation uses only unlabelled titles and abstracts from the 500 Train documents; Dev is unused. Chemical annotations are excluded from the disease NER targets.

Both corpora use offset-preserving sentence/token preprocessing and `O`, `B-Disease`, `I-Disease` labels. Two incomplete NCBI Train annotation boundaries are corrected; Dev/Test annotations are unchanged. Raw NCBI data, processed NCBI exports, and the required raw BC5CDR Train/Test files are included. [BC5CDR provenance](data/raw/bc5cdr/provenance.json) records the download revision and checksums.

## Models and methods

| Model | Pretrained encoder |
|---|---|
| BERT-base | `bert-base-cased` |
| BioBERT | `dmis-lab/biobert-base-cased-v1.1` |
| PubMedBERT | `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract` |
| SciBERT | `allenai/scibert_scivocab_cased` |

Each encoder has a three-label token-classification head. Shared supervised settings are learning rate `2e-5`, three epochs, effective batch size 16 (8 × 2), maximum length 128, AdamW, weight decay 0.01, 10% warmup, and seed 42. Checkpoints are selected by NCBI Dev strict entity F1. First-subword supervision and whole-word chunk reconstruction preserve the original sentence labels. Standard cross-entropy retains the original class distribution; entity metrics do not themselves resolve class imbalance.

PubMedBERT enhancements comprise FGM embedding perturbations (`epsilon=1.0`), R-Drop consistency regularization (`alpha=0.5`), their combination, domain-adaptive pretraining (DA) with 15% masked language modelling on BC5CDR Train, and DA followed by R-Drop during NER fine-tuning. The enhancement experiments use a separately retrained plain PubMedBERT control.

## Results

The following strict entity-level F1 scores (%) come from the **stored final Notebook outputs** (§§4.2–4.3) and agree with Report Tables II and IV at the reported precision. [Machine-readable scores](results/final/notebook_test_metrics.csv) are extracted from those outputs, not from a new evaluation.

| Initial model | NCBI Test F1 | BC5CDR Test F1 |
|---|---:|---:|
| BERT-base | 84.99 | 58.99 |
| BioBERT | 87.87 | 66.09 |
| PubMedBERT | **87.93** | **68.55** |
| SciBERT | 87.56 | 65.69 |

| PubMedBERT enhancement experiment | NCBI Test F1 | BC5CDR Test F1 |
|---|---:|---:|
| Retrained control | 86.89 | 68.56 |
| FGM | 86.53 | 67.43 |
| R-Drop | **87.81** | 69.95 |
| FGM + R-Drop | 87.32 | 66.81 |
| DA | 87.42 | 69.89 |
| DA + R-Drop | 87.43 | **70.35** |

DA + R-Drop improves BC5CDR F1 by **1.78 percentage points** over the retrained control, calculated before rounding. The initial PubMedBERT and retrained control are different runs. These are single-seed, exploratory comparisons: test results informed the choice of encoder and later methods, and convergence was not established. Historical development-set results and BioBERT tuning records remain in `results/`.

## Repository structure

```text
project/
├── README.md
├── requirements.txt
├── notebooks/COMP9444_Final.ipynb
├── report/COMP9444_Project_Report.pdf
├── presentation/COMP9444_Project_Presentation.pptx
├── src/             # Historical preprocessing/training reference modules
├── data/            # Raw corpora and processed NCBI exports
├── results/         # Experiment records, figures, audits, and final score export
├── models/          # Model/tokenizer configuration; weights stay local
└── outputs/         # Local enhancement artifacts; absent from this checkout
```

The final Notebook contains its own pipeline and does not import `src/`. Existing result aliases and audit snapshots are retained for provenance. The [initial publication manifest](results/provenance/initial_publication_manifest.json) describes the earlier release, including its old filenames and LFS weights; it is not a manifest of the current tree.

## Setup and reproduction

Use Python 3.10 or 3.11 in a virtual environment. Install a suitable CPU/CUDA build from the [official PyTorch instructions](https://pytorch.org/get-started/locally/), then install the remaining dependencies. Run these commands **from the repository root**, with the environment activated:

```bash
python -m pip install -r requirements.txt
python -m pip install jupyterlab
python -m jupyterlab notebooks/COMP9444_Final.ipynb
```

Select that environment as the Notebook kernel. The Notebook requires `transformers==4.57.6` and resolves all project paths from the root, including when launched from `notebooks/`. The initial environment records Python 3.10.11 / PyTorch 2.14.0+cu130; the final Notebook records a Python 3.11.17 / PyTorch 2.14.1+cpu replay. Matching package versions alone does not guarantee identical numerical results.

**Viewing:** the Notebook opens with all supplied tables and figures intact; no weights or execution are needed to read them.

**Re-evaluation:** keep `RETRAIN=False`, `TRAIN_NEW_MODELS=False`, and `RETRAIN_ENHANCEMENTS=False`. Before running all cells, restore:

1. Four baseline checkpoints in `models/{bert_base,biobert,pubmedbert,scibert}/baseline/best/`, including weights and tokenizer/configuration files. Their matching Dev records are already in `results/`.
2. The following original enhancement run directories under `outputs/`:

   ```text
   pubmedbert_baseline
   pubmedbert_method_a_v2
   pubmedbert_method_b_v2
   pubmedbert_method_ab_v2
   pubmedbert_domain_train
   pubmedbert_domain_train_b_v2
   ```

   Each needs `model/{model.safetensors,config.json,tokenizer.json,tokenizer_config.json,vocab.txt}`, `validation_metrics.json`, and `training_history.csv`. These six original run bundles were **not present in the supplied project or the initial GitHub release**; obtain them from the original experiment authors. Downloading a pretrained encoder does not replace a fine-tuned checkpoint.

NCBI raw files are checked and processed exports rebuilt or verified by the Notebook. Missing NCBI data can be downloaded automatically. Section 4.2.2 builds BC5CDR Test exports from `data/raw/bc5cdr/CDR_TestSet.PubTator.txt`; Section 4.3.4 uses `CDR_TrainingSet.PubTator.txt`. Both raw files are included. If needed, restore them from the [pinned source archive](https://huggingface.co/datasets/bigbio/bc5cdr/resolve/6ba1463320d003e8232dfa0c3ee9aaa2559998ec/CDR_Data.zip), using the member paths and SHA-256 values in the provenance file. Results and `outputs/` must be writable.

### Baseline weights from the existing release

Model weights, checkpoints, environments, and caches are excluded from the current Git tree. Existing local weights are preserved. The original release retains ten Git LFS weights in its unchanged history (about 4.05 GiB). To retrieve that older baseline bundle separately, install Git LFS and use:

```bash
git clone --no-checkout https://github.com/baltiYyy/COMP9444-Project013-Biomedical-NER.git ../comp9444-baseline-archive
git -C ../comp9444-baseline-archive checkout b124299c2041851e4266c2df8140110ce50a9ada
git -C ../comp9444-baseline-archive lfs pull
```

Copy its `models/` contents into the current `models/` directory, preserving the layout. LFS retrieval was not re-tested during this cleanup. Pretrained encoders for new baseline training can also be downloaded at the revisions pinned in the Notebook. The Notebook includes training code, but regenerating the missing enhancement bundles was not tested; retraining flags and existing run-directory protections require deliberate configuration.

**Validation:** [recorded checks](results/final/repository_validation.json) cover Notebook parsing, syntax for all 70 code cells, byte-identical NCBI export reconstruction, BC5CDR preparation, and two-sample CPU inference for each baseline (all checked labels matched the saved predictions). No training or full test-set inference was performed. A complete fresh-kernel replay remains unverified because the six enhancement bundles are missing. Embedded results and report/presentation binaries are preserved; historical audits describe earlier baseline verification.

## References

- BERT — Devlin et al. (2019), [paper](https://aclanthology.org/N19-1423/).
- BioBERT — Lee et al. (2020), [paper](https://arxiv.org/abs/1901.08746).
- PubMedBERT — Gu et al. (2021), [paper](https://arxiv.org/abs/2007.15779).
- SciBERT — Beltagy et al. (2019), [paper](https://aclanthology.org/D19-1371/).
- NCBI Disease — Doğan et al. (2014), [paper](https://doi.org/10.1016/j.jbi.2013.12.006).
- BC5CDR — Li et al. (2016), [paper](https://doi.org/10.1093/database/baw068).
- FGM — Miyato et al. (2017), [paper](https://openreview.net/forum?id=r1X3g2_xl).
- R-Drop — Liang et al. (2021), [paper](https://proceedings.neurips.cc/paper/2021/hash/5a66b9200f29ac3fa0ae244cc2a51b39-Abstract.html).
- Domain adaptation — Gururangan et al. (2020), [paper](https://aclanthology.org/2020.acl-main.740/).
