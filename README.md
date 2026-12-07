# AffiEvo-RMI

**AffiEvo-RMI** is a computational framework for **RNA–small-molecule binding affinity prediction and structure-constrained molecular optimization**. It combines multimodal affinity prediction with lead-guided evolutionary refinement to prioritize candidate molecules for a given RNA sequence.

The model predicts a continuous binding affinity value (**pKd**), rather than a binary interaction label. Its trained predictor also serves as an **affinity surrogate** during molecular optimization. Reported affinity gains are surrogate-predicted results and require independent biochemical or experimental validation.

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

The retained dataset, fixed random-interaction partitions and training-derived normalization parameters, a fold-1 predictor checkpoint, and the original case-level optimization results are included. RNA-FM weights must be obtained separately. Feature caches and additional training or optimization outputs are generated during execution.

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

To prepare the default ten-fold random-interaction data separately:

```bash
python create_data.py
```

This prepares RNA-FM embeddings, molecular graph and fingerprint features, fold-specific target normalization statistics, and PyTorch Geometric caches under `data/processed/`.

The included split manifest identifies the fixed ten-fold random-interaction partitions (seed 42; validation fraction 0.1 of the outer training pool). `create_data.py` uses these CSVs directly and preserves their row order when the manifest is present. The partitions were reconstructed using the original split-generation procedure; all 1,328 held-out records and their within-fold order match the archived optimization cases. Exact historical training/validation membership has not been independently established. Use a separate workspace for different split settings.

You may skip the separate preparation command because `training.py` calls the data-preparation routine itself.

The supplied training workflow uses random-interaction cross-validation (`--split_mode random`).

## Model Training

Run the default training configuration:

```bash
python training.py --stage train --dataset RNA-Molecule --split_mode random --n_splits 10 --seed 42
```

Training uses the supplied stratified ten-fold partitions with an inner validation subset, fits one predictor per fold, selects checkpoints based on **validation Pearson correlation**, and records regression performance. The main reported metrics include RMSE, MAE, R², Pearson correlation, and Spearman correlation. Labels are normalized using statistics from the corresponding training fold.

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

After obtaining or training all ten matching fold checkpoints, optimize the capped per-fold cohort using:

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

### Full held-out-pair evaluation

The original results for all 1,328 held-out RNA–lead pairs (Table 5) are available in [`results/optimization/optimization_cases.csv`](results/optimization/optimization_cases.csv). This file records the initial and final molecular structures, surrogate-predicted affinities, QED, SA, similarity, and success status. The reported aggregate results can be recalculated directly from this CSV without rerunning molecular optimization.

To evaluate the held-out pairs of the included fold-1 checkpoint:

```bash
python evaluate_optimization.py --split_mode random --n_splits 10 --folds 1 --sim_cutoff 0.1 --output_dir results/optimization/fold1_reproduction
```

To rerun the full ten-fold evaluation, first provide the corresponding ten fold-specific checkpoints under `results/models/`:

```bash
python evaluate_optimization.py --split_mode random --n_splits 10 --sim_cutoff 0.1 --output_dir results/optimization/full_all_test_pairs_reproduction
```

The evaluator reads the fixed test partitions and training-derived normalization statistics. These commands write to separate output directories and leave the archived `results/optimization/optimization_cases.csv` unchanged. A single checkpoint supports fold-1 inference and evaluation, not the full ten-fold rerun.

## Batch Inference

`inference.py` supports two modes:

- `predict`: report surrogate-predicted initial pKd, QED, and SA, without generating candidates.
- `optimize`: report the initial prediction and run evolutionary refinement for each valid input row.

### Input file

The default input is `predict/test_data.csv`. Supply at least these two columns:

```csv
smiles,rna_sequence
CCO,AUGCUAGCUAGCUAGCUAGC
c1ccccc1,GGCAUUGCAUUGCAUUGCAU
```

The script also accepts Excel input and recognizes common alternative header spellings such as `SMILES` and `RNA_Sequence`. Empty SMILES or RNA sequences are skipped. These example rows illustrate the file format only, not expected affinity or optimization performance.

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
