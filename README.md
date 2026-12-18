# AffiEvo-RMI

**AffiEvo-RMI** is a computational framework for **RNA–small-molecule binding affinity prediction and constraint-aware lead refinement**. It combines multimodal affinity prediction with lead-guided evolutionary refinement to prioritize candidate variants of a starting molecule for a given RNA sequence.

The model predicts a continuous binding affinity value (**pKd**), rather than a binary interaction label. Its trained predictor also serves as an **affinity surrogate** during molecular optimization. Affinity gains produced by the refinement workflow are surrogate-predicted estimates, not experimentally measured improvements in binding affinity. Candidate molecules require independent experimental validation.

## Overview

The overall framework of **AffiEvo-RMI** is illustrated below.

![AffiEvo-RMI framework](figures/framework.png)

## Repository Layout

```text
AffiEvo-RMI/
├── README.md
├── requirements.txt
├── environment.yml
├── create_data.py
├── training.py
├── inference.py
├── evaluate_optimization.py
├── models/
│   ├── predictor.py
│   └── optimizer.py
├── utils/
│   ├── chem_utils.py
│   ├── train_metrics.py
│   ├── sascorer.py
│   └── fpscores.pkl.gz               # SA fragment scores
├── pre-train/
│   └── RNA-FM/
│       ├── config.json
│       ├── pytorch_model.bin
│       └── ...                       # Compatible tokenizer files
├── data/
│   ├── RNA-Molecule/
│   │   ├── Molecule.xlsx
│   │   ├── RNA.xlsx
│   │   └── RNA-Molecule.xlsx
│   └── processed/
│       ├── RNA-Molecule_random_fold1_tra.csv
│       ├── RNA-Molecule_random_fold1_val.csv
│       ├── RNA-Molecule_random_fold1_tes.csv
│       ├── RNA-Molecule_random_fold1_train_y_stats.pt
│       ├── ...                       # Corresponding files for folds 2–10
│       └── RNA-Molecule_random_split_manifest.json
├── results/
│   ├── models/
│   │   └── random_best_predictor_fold1.pt
│   └── optimization/
│       └── optimization_cases.csv
├── figures/
│   └── framework.png
└── predict/
    ├── test_data.csv
    └── results_inference.csv
```

The repository includes the retained dataset, fixed random-interaction partitions and training-derived normalization parameters, a fold-1 predictor checkpoint, and archived case-level optimization results. RNA-FM weights must be obtained separately. Feature caches and additional training or optimization outputs are generated during execution.

## Environment

The supplied `environment.yml` describes an environment named **AffiEvo-RMI** with Python 3.11. The project relies on PyTorch, PyTorch Geometric, Transformers, RDKit, NumPy, pandas, SciPy, scikit-learn, and OpenPyXL.

Create the environment and run the commands from the repository root:

```bash
conda env create -f environment.yml
conda activate AffiEvo-RMI
```

Alternatively, on a compatible Linux x86_64 system with Python 3.11 and CUDA 12.1:

```bash
pip install -r requirements.txt
```

The reference environment uses Python 3.11.11, PyTorch 2.5.1, CUDA 12.1, PyTorch Geometric 2.7.0, and RDKit 2024.09.6. `requirements.txt` specifies the corresponding CUDA/PyG wheel sources and pinned project dependencies. Other platforms or CUDA versions may require compatible alternative wheels.

### RNA-FM weights

Both `create_data.py` and `inference.py` read RNA-FM from:

```text
pre-train/RNA-FM/
```

Place the compatible RNA-FM configuration, tokenizer files, and `pytorch_model.bin` weights in this directory.

RNA-FM tokenization uses a maximum of **1,024 input tokens**; the downstream dataset representation is padded or truncated to **401 embedding positions** by default. These limits refer to different processing stages.

### Synthetic-accessibility scorer

The SA scorer and its fragment-score file are included as `utils/sascorer.py` and `utils/fpscores.pkl.gz`. Keep both files in the `utils/` directory.

## Data Preparation

The retained dataset is included under `data/RNA-Molecule/` and contains 289 RNA targets, 738 molecules, and 1,328 RNA–molecule interactions.

| File | Required columns | Purpose |
|---|---|---|
| `Molecule.xlsx` | `Molecule_ID`, `SMILES` | Maps molecule identifiers to molecular structures |
| `RNA.xlsx` | `RNA_ID`, `RNA_Sequence` | Maps RNA identifiers to nucleotide sequences |
| `RNA-Molecule.xlsx` | `RNA_ID`, `Molecule_ID`, `pKd` | RNA–molecule pairs with **continuous numeric** binding affinity labels |

The IDs in the interaction table must match those in the molecule and RNA tables.

To prepare data for the default ten-fold random-interaction workflow:

```bash
python create_data.py
```

This prepares RNA-FM embeddings, molecular graph and fingerprint features, fold-specific target normalization statistics, and PyTorch Geometric caches under `data/processed/`.

The included split manifest identifies the fixed ten-fold random-interaction partitions (seed 42; validation fraction 0.1 of the outer training pool). `create_data.py` uses these CSVs directly and preserves their row order when the manifest is present. The partitions were reconstructed using the original split-generation procedure; all 1,328 held-out records and their within-fold order match the archived case-level optimization results in `results/optimization/optimization_cases.csv`. Exact agreement of the reconstructed training and validation subsets with those used to generate the archived results has not been independently verified. Use a separate workspace for different split settings.

You may skip the separate preparation command because `training.py` calls the data-preparation routine itself.

The supplied training workflow uses random-interaction cross-validation (`--split_mode random`).

## Model Training

Run the default training configuration:

```bash
python training.py --stage train --dataset RNA-Molecule --split_mode random --n_splits 10 --seed 42
```

Training uses the supplied stratified ten-fold partitions with an inner validation subset, fits one predictor per fold, selects checkpoints based on **validation Pearson correlation**, and records regression performance. The evaluation metrics include RMSE, MAE, R², Pearson correlation, and Spearman correlation. Labels are normalized using statistics from the corresponding training fold.

Default settings in `training.py` include:

| Setting | Default |
|---|---:|
| Outer folds / validation fraction | 10 / 0.1 |
| Seed / maximum epochs | 42 / 500 |
| Batch size / learning rate | 64 / 0.0005 |
| Weight decay / dropout | 0.0005 / 0.8 |
| Embedding dimension / GATv2 layers | 128 / 3 |
| Configured attention heads | 4 |
| Huber / ranking / outer auxiliary weights | 1.0 / 0.1 / 0.005 |
| Alignment / hard-mining weights | 0.05 / 2.0 |
| Pairwise ranking margin | 0.01 |

The predictor internally uses half of the configured `num_heads` value for the GATv2 and cross-attention heads, so the default command-line value of 4 corresponds to **2 heads** in those modules.

The repository includes `results/models/random_best_predictor_fold1.pt` for direct inference. Training writes fold-specific predictor checkpoints using this naming convention:

```text
results/models/random_best_predictor_fold1.pt
results/models/random_best_predictor_fold2.pt
...
results/models/random_best_predictor_fold10.pt
```

Epoch-level logs are saved under `results/predictor/`. Training can replace the included fold-1 checkpoint; run new training in a separate working copy if the supplied checkpoint is to be preserved.

## Evolutionary Refinement

After obtaining or training all ten matching fold checkpoints, run evolutionary refinement on the fixed, size-limited cohort for each fold:

```bash
python training.py --stage opt --dataset RNA-Molecule --split_mode random --n_splits 10 --seed 42
```

To train and then optimize within one run:

```bash
python training.py --stage all --dataset RNA-Molecule --split_mode random --n_splits 10 --seed 42
```

The optimization defaults are:

| Setting | Default |
|---|---:|
| Evolution steps / candidate population | 50 / 80 |
| QED weight / SA weight | 1.5 / 0.08 |
| Minimum Tanimoto similarity | 0.1 |
| Maximum final SA | 5.5 |
| Minimum surrogate-predicted ΔpKd for success | 0.3 |
| Mutation probability thresholds | 0.35, 0.60, 0.80 |
| Aromatic protection probability | 0.8 |

The search ranks chemically feasible candidates with a composite score based on surrogate-predicted pKd, QED, and SA. Optimization-success flags additionally require all three conditions:

```text
predicted ΔpKd >= 0.3
final SA       <= 5.5
Tanimoto       >= 0.1
```

The `training.py` optimization stage constructs a fixed cohort of at most ten distinct RNA targets per outer fold. For evaluation of all held-out RNA–molecule pairs, use `evaluate_optimization.py`; for user-defined pairs, use `inference.py`.

Optimization output filenames follow the pattern:

```text
results/optimizer/random_fold1_optimized_<timestamp>.csv
```

## Batch Inference

`inference.py` supports two modes:

- `predict`: report surrogate-predicted initial pKd, QED, and SA, without generating candidates.
- `optimize`: report the initial prediction and run evolutionary refinement for each valid input row.

### Input file

The default input file is `predict/test_data.csv`, which must contain at least the following two columns:

| Column         | Description                  |
| -------------- | ---------------------------- |
| `smiles`       | Small-molecule SMILES string |
| `rna_sequence` | RNA nucleotide sequence      |

The script also accepts Excel input and recognizes common alternative column names such as `SMILES` and `RNA_Sequence`. Rows with missing SMILES or RNA sequences are skipped.

### Affinity prediction only

```bash
python inference.py --mode predict --input_file predict/test_data.csv --output_file predict/predictions.csv --model_path results/models/random_best_predictor_fold1.pt
```

The output includes:

```text
original_smiles, rna_sequence, Init_pKd, Init_QED, Init_SA
```

### Prediction with molecular optimization

```bash
python inference.py --mode optimize --input_file predict/test_data.csv --output_file predict/optimized_candidates.csv --model_path results/models/random_best_predictor_fold1.pt --opt_steps 50 --opt_candidates 80 --sim_cutoff 0.1 --sa_cutoff 5.5 --success_delta 0.3
```

The output includes initial and final surrogate-predicted pKd, predicted ΔpKd, QED and SA scores, Tanimoto similarity, optimization-success status, and selected candidate SMILES.

**Inference notes:**

1. The included fold-1 checkpoint and `data/processed/RNA-Molecule_random_fold1_train_y_stats.pt` are used by default. No model retraining is required for the inference example; the compatible RNA-FM files are still required.
2. Preserve `data/RNA-Molecule/RNA.xlsx` for cached RNA-embedding lookup. Previously unseen sequences are embedded with the local RNA-FM model.
