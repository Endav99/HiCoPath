# HiCoPath

Official-style implementation scaffold for HiCoPath: Hierarchical Pathological Knowledge-Guided Complementary Vision-Language Learning for Whole Slide Image Analysis.

## Structure

```text
HiCoPath/
├── configs/
│   ├── classification.yaml
│   └── survival.yaml
├── data/
│   ├── metadata/
│   │   ├── classification.csv
│   │   └── survival.csv
│   ├── pat/
│   │   └── lung_adenocarcinoma_pat.xlsx
│   └── wsi/
├── hicopath/
│   ├── data/
│   ├── engine/
│   ├── metrics/
│   ├── models/
│   └── utils/
├── scripts/
│   ├── encode_pat.py
│   ├── evaluate_classification.py
│   ├── evaluate_survival.py
│   ├── extract_features.py
│   ├── extract_patches.py
│   ├── train_classification.py
│   └── train_survival.py
├── tests/
├── pyproject.toml
└── requirements.txt
```

## Installation

```bash
conda create -n hicopath python=3.10 -y
conda activate hicopath
pip install -e .
```

OpenSlide system libraries must be installed before using WSI patch extraction.

## WSI preprocessing

Place raw WSI files under `data/wsi/` and extract non-overlapping 256 × 256 patches at 10× magnification.

```bash
python scripts/extract_patches.py --wsi-dir data/wsi --output-dir data/patches
```

Extract frozen PLIP patch features.

```bash
python scripts/extract_features.py --patch-root data/patches --output-dir data/features --model vinid/plip
```

## Pathological Attribute Tree

The example workbook `data/pat/lung_adenocarcinoma_pat.xlsx` contains a synthetic three-level PAT with one diagnostic concept, five pathological attributes, and two descriptions under each attribute.

Encode PAT nodes with frozen PLIP text features.

```bash
python scripts/encode_pat.py --input data/pat/lung_adenocarcinoma_pat.xlsx --output data/pat/classification_pat.pt --model vinid/plip
```

For classification, the PAT workbook should contain all diagnostic categories in the same order as label indices. For survival prediction, use one cohort-specific PAT.

## Metadata

Classification metadata follows:

```text
patient_id,slide_id,feature_path,label
TCGA-XX-0001,TCGA-XX-0001-01Z,data/features/TCGA-XX-0001-01Z.pt,0
```

Survival metadata follows:

```text
patient_id,slide_id,feature_path,time,event
TCGA-XX-0001,TCGA-XX-0001-01Z,data/features/TCGA-XX-0001-01Z.pt,1234,1
```

Multiple slides from the same patient can be listed on separate rows. Their patch features are combined into one patient-level bag before training, and cross-validation is performed after patient-level grouping.

## Classification

```bash
python scripts/train_classification.py --config configs/classification.yaml
```

Run a single fold:

```bash
python scripts/train_classification.py --config configs/classification.yaml --fold 0
```

Evaluate a fold:

```bash
python scripts/evaluate_classification.py --config configs/classification.yaml --fold 0 --checkpoint outputs/classification/fold_0/best.pt
```

## Survival prediction

```bash
python scripts/train_survival.py --config configs/survival.yaml
```

Evaluate a fold:

```bash
python scripts/evaluate_survival.py --config configs/survival.yaml --fold 0 --checkpoint outputs/survival/fold_0/best.pt
```

## Default implementation settings

The default configuration uses a 512-dimensional internal representation, Adam with learning rate 1e-4 and weight decay 1e-5, cosine annealing to 1e-6, 100 maximum epochs, early stopping patience of 10, bag-level batch size 8, and five-fold patient-level cross-validation. Classification uses lambda_m = 0.2, lambda_s = 0.2, lambda_comp = 0.10, lambda_ins = 1.0, lambda_cov = 0.1, and tau = 0.05. Survival uses lambda_comp = 0.05 and tau = 0.10.
