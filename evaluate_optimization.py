#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_optimization.py

Full-test-pair evaluation for structure-constrained molecular optimization.

Purpose
-------
Generate the aggregate results for Table V by optimizing EVERY RNA-molecule
pair in the held-out test set of each outer fold exactly once.

Protocol
--------
- No RNA-level deduplication.
- No "first 10 subjects" subsampling.
- Every item in each fold's tes_loader is an optimization case.
- Each case uses the corresponding fold-specific FULL predictor checkpoint.
- Each case is optimized once (no K repeated random runs).
- A deterministic case-specific seed is used.
- Failed optimization cases are retained as no-improvement fallbacks rather
  than silently dropped/replaced.
- Table V is aggregated over all held-out test pairs across folds.

The script reuses the existing project implementation:
    models/predictor.py
    models/optimizer.py
    utils/chem_utils.py
    utils/train_metrics.py
    create_data.py

Expected checkpoint names (same as training.py full model):
    results/models/random_best_predictor_fold1.pt
    ...
    results/models/random_best_predictor_fold10.pt

Quick sanity check on Fold 1 only:
    python evaluate_optimization.py --split_mode random --n_splits 10 --folds 1 --sim_cutoff 0.1

Evaluate selected existing folds:
    python evaluate_optimization.py --split_mode random --n_splits 10 --folds 1 2 3 --sim_cutoff 0.1

Final Table V evaluation over all 10 held-out folds:
    python evaluate_optimization.py --split_mode random --n_splits 10 --sim_cutoff 0.1

Note:
    Extract the fixed random-interaction CSVs and matching checkpoints first.
    Run in a clean release workspace; generated feature caches are permitted.
    Resume only with the same files, checkpoint hashes and run parameters.
    --n_splits 10 describes the CV partition and should stay 10.
    --folds controls which already-created folds are run in the current command.
"""

import os
import gc
import argparse
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from models.predictor import AffinityPredictor
from models.optimizer import EvolutionaryOptimizer
from utils.chem_utils import (
    set_seed,
    molecule_quality_metrics,
    is_optimization_success,
)
from torch_geometric.loader import DataLoader
from create_data import extract_rna_features, trans


# Match the deterministic settings used by training.py.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")
torch.use_deterministic_algorithms(True, warn_only=True)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


RESULT_COLUMNS = [
    "Fold",
    "Case_Index",
    "Case_Seed",
    "RNA_seq",
    "Init_SMILES",
    "Final_SMILES",
    "Init_pKd",
    "Final_pKd",
    "Delta_pKd",
    "Init_QED",
    "Final_QED",
    "Init_SA",
    "Final_SA",
    "Similarity",
    "Optimization_Success",
    "Best_Composite_SMILES",
    "Successful_Optimized_SMILES",
    "Fallback",
    "Error",
]


def get_args():
    parser = argparse.ArgumentParser(
        description=(
            "Optimize every held-out test RNA-molecule pair once and "
            "generate Table V aggregate statistics."
        )
    )

    # Data / CV
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--dataset", type=str, default="RNA-Molecule")
    parser.add_argument(
        "--split_mode",
        type=str,
        default="random",
        choices=["random"],
    )
    parser.add_argument("--n_splits", type=int, default=10)
    parser.add_argument(
        "--folds",
        type=int,
        nargs="+",
        default=None,
        help=(
            "Which existing outer folds to evaluate, e.g. --folds 1 or "
            "--folds 1 2 3. Default: evaluate all 1..n_splits folds. "
            "This does NOT change the n_splits used to create/load the data."
        ),
    )
    parser.add_argument("--val_size", type=float, default=0.1)
    parser.add_argument("--max_rna_len", type=int, default=401)
    parser.add_argument("--max_smiles_len", type=int, default=350)
    parser.add_argument("--batch_size", type=int, default=64)

    # Predictor architecture; must match trained checkpoints.
    parser.add_argument("--dim_atom", type=int, default=80)
    parser.add_argument("--embed_dim", type=int, default=128)
    parser.add_argument("--num_heads", type=int, default=4)
    parser.add_argument("--gnn_layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.8)

    # Full predictor flags retained for checkpoint/model compatibility.
    parser.add_argument("--no_interaction", action="store_true")
    parser.add_argument("--no_gnn", action="store_true")
    parser.add_argument("--no_fp", action="store_true")
    parser.add_argument("--no_masking", action="store_true")
    parser.add_argument("--no_alignment", action="store_true")
    parser.add_argument("--no_hard_mining", action="store_true")
    parser.add_argument("--no_aux", action="store_true")

    # Auxiliary args retained because AffinityPredictor receives the args dict.
    parser.add_argument("--reg_weight", type=float, default=1.0)
    parser.add_argument("--rank_weight", type=float, default=0.1)
    parser.add_argument("--cl_weight", type=float, default=0.005)
    parser.add_argument("--aux_weight", type=float, default=None)
    parser.add_argument("--alignment_weight", type=float, default=0.05)
    parser.add_argument("--hard_mining_weight", type=float, default=2.0)
    parser.add_argument("--margin", type=float, default=0.01)
    parser.add_argument("--cl_alpha", type=float, default=0.5)

    # Optimization defaults copied from the uploaded training.py.
    parser.add_argument("--opt_steps", type=int, default=50)
    parser.add_argument("--opt_candidates", type=int, default=80)
    parser.add_argument(
        "--sim_cutoff",
        type=float,
        default=0.1,
        help=(
            "Minimum Tanimoto similarity. The reported Table 5 protocol uses 0.1."
        ),
    )
    parser.add_argument("--qed_weight", type=float, default=1.5)
    parser.add_argument("--sa_weight", type=float, default=0.08)
    parser.add_argument("--sa_cutoff", type=float, default=5.5)
    parser.add_argument("--success_delta", type=float, default=0.3)
    parser.add_argument(
        "--mutation_probs",
        type=float,
        nargs=3,
        default=[0.35, 0.60, 0.80],
    )
    parser.add_argument("--aromatic_protect_prob", type=float, default=0.8)

    # I/O / recovery
    parser.add_argument("--model_dir", type=str, default="results/models")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results/optimization/full_all_test_pairs_reproduction",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Resume from output_dir/optimization_cases.csv. Completed "
            "Fold+Case_Index rows are skipped."
        ),
    )
    parser.add_argument(
        "--save_every",
        type=int,
        default=1,
        help="Rewrite the cumulative CSV after this many newly evaluated cases.",
    )
    return vars(parser.parse_args())


def _id_text(value):
    """Compare scalar IDs independently of PyG's numeric tensor storage."""
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError("Expected a scalar interaction ID")
        value = value.item()
    if isinstance(value, np.generic):
        value = value.item()
    return str(value)


def load_fixed_test_data(args, fold):
    """Read the fixed random-interaction CSVs and training-only label range.

    Run from the project root after extracting the archived split and checkpoint
    files. Feature caches can be generated by the existing preprocessing code.
    Existing split CSVs and checkpoint files are not rewritten by this loader.
    """
    base = os.path.join("data", "processed")
    prefix = f"{args['dataset']}_{args['split_mode']}_fold{fold}"
    paths = [os.path.join(base, f"{prefix}_{part}.csv")
             for part in ("tra", "val", "tes")]
    for path in paths:
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Missing fixed partition: {path}")
    frames = [pd.read_csv(path) for path in paths]
    columns = ["RNA_ID", "RNA_Sequence", "Molecule_ID", "SMILES", "pKd"]
    keysets = []
    for path, frame in zip(paths, frames):
        if not set(columns).issubset(frame.columns):
            raise ValueError(f"Missing columns in {path}")
        if frame.empty or frame[columns].isna().any().any():
            raise ValueError(f"Empty partition or missing values: {path}")
        if not np.isfinite(pd.to_numeric(frame["pKd"], errors="raise")).all():
            raise ValueError(f"Non-finite affinity: {path}")
        keys = set(zip(frame["RNA_ID"], frame["Molecule_ID"]))
        if len(keys) != len(frame):
            raise ValueError(f"Duplicate interaction IDs: {path}")
        keysets.append(keys)
    if any(keysets[i] & keysets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError(f"Fold {fold}: partition overlap")
    train, _, test = frames
    lo, hi = float(train["pKd"].min()), float(train["pKd"].max())
    if not hi > lo:
        raise ValueError(f"Fold {fold}: invalid training-label range")
    stats_path = os.path.join(base, f"{prefix}_train_y_stats.pt")
    if os.path.isfile(stats_path):
        stored = torch.load(stats_path, map_location="cpu", weights_only=True)
        if len(stored) != 2 or not np.allclose(
            [float(stored[0]), float(stored[1])], [lo, hi],
            rtol=0, atol=1e-7,
        ):
            raise ValueError(f"Fold {fold}: saved scaler differs from training CSV")
        lo, hi = float(stored[0]), float(stored[1])
    embeddings = extract_rna_features(args["dataset"], force_recalc=False)
    ds = trans(
        args["dataset"], test, "tes", args["seed"], fold,
        train_stats=(lo, hi), rna_embeddings=embeddings,
        force_reprocess=False, split_mode=args["split_mode"],
        max_rna_len=args["max_rna_len"], n_splits=args["n_splits"],
        val_size=args["val_size"],
    )
    if len(ds) != len(test):
        raise ValueError(f"Fold {fold}: feature cache changed the test record count")
    # Reject a stale cache instead of silently changing the fixed case order.
    for i, row in enumerate(test.itertuples(index=False)):
        sample = ds[i]
        expected = (float(row.pKd) - lo) / (hi - lo)
        if (str(sample.rna_seq) != str(row.RNA_Sequence)
                or str(sample.smiles_seq) != str(row.SMILES)
                or _id_text(sample.rna_id) != _id_text(row.RNA_ID)
                or _id_text(sample.drug_id) != _id_text(row.Molecule_ID)
                or abs(float(sample.y.item()) - expected) > 2e-6
                or int(sample.rna_mask.sum()) <= 0):
            raise ValueError(
                f"Fold {fold}, test row {i + 1}: cache does not match the fixed CSV. "
                "Use a clean release workspace and regenerate feature caches only."
            )
    return DataLoader(ds, batch_size=args["batch_size"], shuffle=False), lo, hi


def checkpoint_path(args, fold):
    # Same FULL-model filename convention as training.py.
    return os.path.join(
        args["model_dir"],
        f"{args['split_mode']}_best_predictor_fold{fold}.pt",
    )


def load_predictor(args, fold, device):
    path = checkpoint_path(args, fold)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing FULL predictor checkpoint for fold {fold}: {path}"
        )

    predictor = AffinityPredictor(
        dim_atom=args["dim_atom"],
        embed_dim=args["embed_dim"],
        num_heads=args["num_heads"],
        gnn_layers=args["gnn_layers"],
        dropout=args["dropout"],
        args=args,
    ).to(device)

    checkpoint = torch.load(path, map_location=device, weights_only=False)
    predictor.load_state_dict(
        checkpoint.get("model_state_dict", checkpoint),
        strict=True,
    )
    predictor.eval()
    return predictor


def make_optimizer(args, predictor, device, g_min, g_max):
    # Keep construction consistent with the current training.py.
    return EvolutionaryOptimizer(
        predictor_model=predictor,
        device=device,
        y_min=g_min,
        y_max=g_max,
        mutation_probs=args["mutation_probs"],
        qed_weight=args["qed_weight"],
        sa_weight=args["sa_weight"],
        sa_cutoff=args["sa_cutoff"],
        aromatic_protect_prob=args["aromatic_protect_prob"],
    )


def trim_rna_embedding(test_batch, i):
    """
    Extract one sample's valid RNA embedding exactly from the test batch mask.
    Returns a CPU tensor so test batches do not remain resident on the GPU.
    """
    rna_emb = test_batch.rna_embedding[i]
    rna_mask_all = getattr(test_batch, "rna_mask", None)
    if rna_mask_all is None:
        raise ValueError("Missing rna_mask in test batch")
    rna_mask = rna_mask_all[i]

    while rna_emb.dim() > 2 and rna_emb.size(0) == 1:
        rna_emb = rna_emb.squeeze(0)
    while rna_mask.dim() > 1 and rna_mask.size(0) == 1:
        rna_mask = rna_mask.squeeze(0)

    if rna_emb.dim() != 2 or rna_mask.dim() != 1:
        raise ValueError(
            "Unexpected RNA embedding/mask shapes: "
            f"{tuple(rna_emb.shape)}, {tuple(rna_mask.shape)}"
        )

    valid_len = int(rna_mask.bool().sum().item())
    if valid_len <= 0:
        raise ValueError("RNA mask contains no valid tokens")

    return rna_emb[:valid_len].detach().cpu().clone()


def deterministic_case_seed(base_seed, fold, case_index, rna_seq, smiles):
    """
    Stable per-case seed.

    Fold+case index already uniquely identifies a CV test row, while the hash
    protects against accidental reordering. Python's built-in hash() is not
    used because it is process-dependent.
    """
    token = f"{fold}|{case_index}|{rna_seq}|{smiles}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    offset = int.from_bytes(digest[:4], byteorder="big", signed=False)
    # Keep the seed in a conventional 32-bit signed range.
    return int((int(base_seed) + offset) % 2_147_483_647)


def iter_all_test_pairs(tes_loader, device):
    """
    Yield EVERY pair from tes_loader.

    Deliberately:
      - no RNA deduplication,
      - no SMILES deduplication,
      - no top-N selection.

    Case_Index follows the loader's sample order within a fold.
    """
    case_index = 0

    for test_batch in tes_loader:
        test_batch = test_batch.to(device)
        n = len(test_batch.smiles_seq)

        for i in range(n):
            case_index += 1
            rna_seq = str(test_batch.rna_seq[i])
            init_smi = str(test_batch.smiles_seq[i])
            try:
                emb_cpu = trim_rna_embedding(test_batch, i)
                prep_error = ""
            except Exception as exc:
                emb_cpu = None
                prep_error = f"{type(exc).__name__}: {exc}"

            yield case_index, rna_seq, init_smi, emb_cpu, prep_error

        # Release the batch before the next potentially expensive optimization.
        del test_batch


def evaluate_case(
    fold,
    case_index,
    args,
    optimizer,
    rna_seq,
    init_smi,
    emb_cpu,
    prep_error,
    device,
):
    case_seed = deterministic_case_seed(
        args["seed"], fold, case_index, rna_seq, init_smi
    )
    set_seed(case_seed)

    init_pkd = float("nan")
    final_pkd = float("nan")
    init_qed = float("nan")
    final_qed = float("nan")
    init_sa = float("nan")
    final_sa = float("nan")
    similarity = float("nan")
    final_smi = init_smi
    best_composite_smi = init_smi
    successful_smi = ""
    success = False
    fallback = False
    error_text = ""

    # Molecular descriptors do not require the RNA embedding.
    try:
        init_qed, init_sa, _ = molecule_quality_metrics(init_smi)
    except Exception as exc:
        error_text = f"Initial descriptor error: {type(exc).__name__}: {exc}"

    if prep_error:
        # The pair remains in the output. It is not silently dropped.
        fallback = True
        error_text = prep_error if not error_text else f"{error_text}; {prep_error}"
        return {
            "Fold": fold,
            "Case_Index": case_index,
            "Case_Seed": case_seed,
            "RNA_seq": rna_seq,
            "Init_SMILES": init_smi,
            "Final_SMILES": final_smi,
            "Init_pKd": init_pkd,
            "Final_pKd": final_pkd,
            "Delta_pKd": float("nan"),
            "Init_QED": init_qed,
            "Final_QED": init_qed,
            "Init_SA": init_sa,
            "Final_SA": init_sa,
            "Similarity": 1.0,
            "Optimization_Success": False,
            "Best_Composite_SMILES": init_smi,
            "Successful_Optimized_SMILES": "",
            "Fallback": True,
            "Error": error_text,
        }

    rna_emb = emb_cpu.to(device)

    try:
        init_pkd = optimizer._predict_single(init_smi, rna_emb)

        final_smi, history = optimizer.optimize(
            initial_smiles=init_smi,
            rna_embedding=rna_emb,
            steps=args["opt_steps"],
            population_size=args["opt_candidates"],
            similarity_cutoff=args["sim_cutoff"],
            success_delta=args["success_delta"],
        )

        if not history:
            raise RuntimeError("optimizer returned empty history")

        history_init = history[0][1]
        if np.isfinite(init_pkd) and np.isfinite(history_init):
            if abs(float(history_init) - float(init_pkd)) > 1e-6:
                raise RuntimeError(
                    "Initial affinity changed inside optimizer: "
                    f"pre={init_pkd:.8f}, history={float(history_init):.8f}"
                )

        # Preserve the output semantics of current training.py.
        final_pkd = float(history[-1][1])

        final_qed, final_sa, similarity = molecule_quality_metrics(
            final_smi,
            reference_smiles=init_smi,
        )

        best_composite_smi = getattr(
            optimizer,
            "last_best_composite_smiles",
            final_smi,
        )

        success = is_optimization_success(
            final_pkd - init_pkd,
            final_sa,
            similarity,
            delta_threshold=args["success_delta"],
            sa_cutoff=args["sa_cutoff"],
            similarity_cutoff=args["sim_cutoff"],
        )
        successful_smi = final_smi if success else ""

    except Exception as exc:
        # Preserve the case as no improvement, matching the fairness principle
        # already used in training.py.
        fallback = True
        error_text = f"{type(exc).__name__}: {exc}"

        if not np.isfinite(init_pkd):
            try:
                init_pkd = optimizer._predict_single(init_smi, rna_emb)
            except Exception as pred_exc:
                if error_text:
                    error_text += "; "
                error_text += (
                    "fallback prediction failed: "
                    f"{type(pred_exc).__name__}: {pred_exc}"
                )

        final_pkd = init_pkd
        final_qed = init_qed
        final_sa = init_sa
        similarity = 1.0
        final_smi = init_smi
        best_composite_smi = init_smi
        success = False
        successful_smi = ""

    delta_pkd = (
        float(final_pkd - init_pkd)
        if np.isfinite(init_pkd) and np.isfinite(final_pkd)
        else float("nan")
    )

    del rna_emb

    return {
        "Fold": fold,
        "Case_Index": case_index,
        "Case_Seed": case_seed,
        "RNA_seq": rna_seq,
        "Init_SMILES": init_smi,
        "Final_SMILES": final_smi,
        "Init_pKd": init_pkd,
        "Final_pKd": final_pkd,
        "Delta_pKd": delta_pkd,
        "Init_QED": init_qed,
        "Final_QED": final_qed,
        "Init_SA": init_sa,
        "Final_SA": final_sa,
        "Similarity": similarity,
        "Optimization_Success": bool(success),
        "Best_Composite_SMILES": best_composite_smi,
        "Successful_Optimized_SMILES": successful_smi,
        "Fallback": bool(fallback),
        "Error": error_text,
    }


def save_cases(rows, path):
    pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(
        path, index=False, encoding="utf-8-sig"
    )


def load_resume_rows(path):
    if not os.path.exists(path):
        return [], set()

    df = pd.read_csv(path)
    missing = [c for c in RESULT_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Cannot resume: {path} is missing columns: {missing}"
        )

    rows = df[RESULT_COLUMNS].to_dict("records")
    completed = {
        (int(row["Fold"]), int(row["Case_Index"]))
        for row in rows
    }
    return rows, completed


def numeric(series):
    return pd.to_numeric(series, errors="coerce").dropna().astype(float)


def describe_metric(series):
    x = numeric(series)
    if len(x) == 0:
        return {
            "mean": np.nan,
            "sd": np.nan,
            "median": np.nan,
            "q1": np.nan,
            "q3": np.nan,
        }

    return {
        "mean": float(x.mean()),
        "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
        "median": float(x.median()),
        "q1": float(x.quantile(0.25)),
        "q3": float(x.quantile(0.75)),
    }


def table5_summary(df):
    """
    Aggregate over ALL valid held-out test-pair cases.

    Rows with non-finite metric values are excluded only from that metric's
    numerical summary and are reported in the audit file. Optimization success
    itself is summarized over every recorded case.
    """
    metrics = [
        "Init_pKd",
        "Final_pKd",
        "Delta_pKd",
        "Init_QED",
        "Final_QED",
        "Init_SA",
        "Final_SA",
        "Similarity",
    ]

    mean_row = {"Statistic": "Mean ± SD"}
    median_row = {"Statistic": "Median [IQR]"}

    for m in metrics:
        d = describe_metric(df[m])
        mean_row[m] = f"{d['mean']:.4f} ± {d['sd']:.4f}"
        median_row[m] = (
            f"{d['median']:.4f} [{d['q1']:.4f}, {d['q3']:.4f}]"
        )

    success = df["Optimization_Success"].map(
        lambda x: str(x).strip().lower() in {"true", "1", "yes"}
    ).astype(float)

    # Keep raw decimal form, consistent with the user's Table VI convention.
    mean_row["Success_Rate"] = f"{success.mean():.4f}"
    median_row["Success_Rate"] = "—"

    return pd.DataFrame([mean_row, median_row])


def fold_summary(df):
    rows = []
    for fold, g in df.groupby("Fold", sort=True):
        success = g["Optimization_Success"].map(
            lambda x: str(x).strip().lower() in {"true", "1", "yes"}
        ).astype(float)

        rows.append({
            "Fold": int(fold),
            "N_Test_Pairs": int(len(g)),
            "N_Fallbacks": int(
                g["Fallback"].map(
                    lambda x: str(x).strip().lower() in {"true", "1", "yes"}
                ).sum()
            ),
            "Init_pKd_Mean": numeric(g["Init_pKd"]).mean(),
            "Final_pKd_Mean": numeric(g["Final_pKd"]).mean(),
            "Delta_pKd_Mean": numeric(g["Delta_pKd"]).mean(),
            "Final_QED_Mean": numeric(g["Final_QED"]).mean(),
            "Final_SA_Mean": numeric(g["Final_SA"]).mean(),
            "Similarity_Mean": numeric(g["Similarity"]).mean(),
            "Success_Rate": success.mean(),
        })
    return pd.DataFrame(rows)


def cross_fold_summary(fold_df):
    """
    Optional fold-level mean ± SD, useful when comparing with Table VI's
    fold-level reporting convention. Table V itself is generated from all
    held-out pair-level cases.
    """
    metrics = [
        "Init_pKd_Mean",
        "Final_pKd_Mean",
        "Delta_pKd_Mean",
        "Final_QED_Mean",
        "Final_SA_Mean",
        "Similarity_Mean",
        "Success_Rate",
    ]

    out = {
        "N_Folds": int(len(fold_df)),
        "N_Test_Pairs": int(fold_df["N_Test_Pairs"].sum()),
    }

    for m in metrics:
        x = numeric(fold_df[m])
        out[f"{m}_Mean"] = x.mean()
        out[f"{m}_SD"] = x.std(ddof=1) if len(x) > 1 else 0.0

    return pd.DataFrame([out])


def paired_delta_test(df):
    """
    Wilcoxon signed-rank test of pair-level Delta_pKd against zero.
    Saved separately; it is not required to construct Table V.
    """
    x = numeric(df["Delta_pKd"]).to_numpy()
    result = {
        "N": int(len(x)),
        "Test": "Wilcoxon signed-rank",
        "Statistic": np.nan,
        "P_value": np.nan,
    }

    if len(x) == 0:
        result["Test"] = "Not computed: no finite Delta_pKd"
        return pd.DataFrame([result])

    try:
        from scipy.stats import wilcoxon

        if np.allclose(x, 0.0):
            result["Statistic"] = 0.0
            result["P_value"] = 1.0
        else:
            stat, p = wilcoxon(x, alternative="two-sided")
            result["Statistic"] = float(stat)
            result["P_value"] = float(p)
    except Exception as exc:
        result["Test"] = f"Not computed: {type(exc).__name__}: {exc}"

    return pd.DataFrame([result])


def audit_summary(df):
    finite_delta = pd.to_numeric(df["Delta_pKd"], errors="coerce").notna()
    fallback = df["Fallback"].map(
        lambda x: str(x).strip().lower() in {"true", "1", "yes"}
    )
    success = df["Optimization_Success"].map(
        lambda x: str(x).strip().lower() in {"true", "1", "yes"}
    )

    return pd.DataFrame([{
        "N_Total_Test_Pairs": int(len(df)),
        "N_Folds": int(df["Fold"].nunique()),
        "N_Finite_Delta_pKd": int(finite_delta.sum()),
        "N_Nonfinite_Delta_pKd": int((~finite_delta).sum()),
        "N_Fallbacks": int(fallback.sum()),
        "N_Successes": int(success.sum()),
        "Success_Rate_All_Recorded_Cases": float(success.mean()),
    }])


def save_protocol(args, path):
    protocol = pd.DataFrame([{
        "Evaluation_scope": "all held-out test RNA-molecule pairs across outer folds",
        "Runs_per_pair": 1,
        "RNA_deduplication": False,
        "Pair_subsampling": False,
        "Failure_replacement": False,
        "Seed_scheme": "deterministic SHA256-derived case-specific seed",
        "Dataset": args["dataset"],
        "Split_mode": args["split_mode"],
        "N_splits": args["n_splits"],
        "Folds_requested": (
            "all"
            if args.get("folds") is None
            else " ".join(map(str, args["folds"]))
        ),
        "Base_seed": args["seed"],
        "Opt_steps": args["opt_steps"],
        "Population_size": args["opt_candidates"],
        "Similarity_cutoff": args["sim_cutoff"],
        "QED_weight": args["qed_weight"],
        "SA_weight": args["sa_weight"],
        "SA_cutoff": args["sa_cutoff"],
        "Success_delta_pKd": args["success_delta"],
        "Mutation_probs": " ".join(map(str, args["mutation_probs"])),
        "Aromatic_protect_prob": args["aromatic_protect_prob"],
    }])
    protocol.to_csv(path, index=False, encoding="utf-8-sig")


def main():
    args = get_args()
    device = torch.device(args["device"])

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested, but torch.cuda.is_available() is False."
        )

    os.makedirs(args["output_dir"], exist_ok=True)
    set_seed(args["seed"])

    cases_path = os.path.join(
        args["output_dir"], "optimization_cases.csv"
    )

    if os.path.exists(cases_path) and not args["resume"]:
        raise FileExistsError(f"{cases_path} already exists; use a new --output_dir.")
    if args["resume"]:
        all_rows, completed = load_resume_rows(cases_path)
        print(
            f"[Resume] Loaded {len(all_rows)} completed rows from {cases_path}"
        )
    else:
        all_rows, completed = [], set()

    # --n_splits describes the existing CV partition. --folds only controls
    # which of those already-defined folds are evaluated in this invocation.
    if args["folds"] is None:
        folds_to_run = list(range(1, args["n_splits"] + 1))
    else:
        # Remove accidental duplicates while preserving the user's order.
        folds_to_run = list(dict.fromkeys(args["folds"]))
        invalid_folds = [
            f for f in folds_to_run
            if f < 1 or f > args["n_splits"]
        ]
        if invalid_folds:
            raise ValueError(
                f"Invalid --folds values {invalid_folds}; valid fold IDs are "
                f"1..{args['n_splits']}."
            )

    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_since_save = 0

    print("=" * 80)
    print("FULL OPTIMIZATION EVALUATION — ALL HELD-OUT TEST PAIRS")
    print(f"Dataset            : {args['dataset']}")
    print(f"Split mode         : {args['split_mode']}")
    print(f"CV n_splits        : {args['n_splits']}")
    print(f"Folds this run     : {folds_to_run}")
    print("Pair subsampling   : NO")
    print("RNA deduplication  : NO")
    print("Runs per pair      : 1")
    print(f"Similarity cutoff  : {args['sim_cutoff']}")
    print(f"Output             : {args['output_dir']}")
    print("=" * 80)

    for fold in folds_to_run:
        print(f"\n{'#' * 28} FOLD {fold} {'#' * 28}")

        # Read the archived partition without regenerating the split.
        tes_loader, g_min, g_max = load_fixed_test_data(args, fold)

        predictor = load_predictor(args, fold, device)
        optimizer = make_optimizer(
            args, predictor, device, g_min, g_max
        )

        # len(dataset) is the expected number of held-out pair rows.
        expected_n = len(tes_loader.dataset)
        print(f"[Fold {fold}] held-out test pairs = {expected_n}")

        seen = 0
        for (
            case_index,
            rna_seq,
            init_smi,
            emb_cpu,
            prep_error,
        ) in iter_all_test_pairs(tes_loader, device):
            seen += 1
            key = (fold, case_index)

            if key in completed:
                continue

            row = evaluate_case(
                fold=fold,
                case_index=case_index,
                args=args,
                optimizer=optimizer,
                rna_seq=rna_seq,
                init_smi=init_smi,
                emb_cpu=emb_cpu,
                prep_error=prep_error,
                device=device,
            )
            all_rows.append(row)
            completed.add(key)
            new_since_save += 1

            delta = row["Delta_pKd"]
            delta_text = (
                f"{delta:.4f}" if np.isfinite(delta) else "nan"
            )
            print(
                f"[Fold {fold} | {case_index}/{expected_n}] "
                f"Delta_pKd={delta_text} | "
                f"Success={row['Optimization_Success']} | "
                f"Fallback={row['Fallback']}"
            )

            if new_since_save >= max(1, args["save_every"]):
                save_cases(all_rows, cases_path)
                new_since_save = 0

        if seen != expected_n:
            raise RuntimeError(
                f"Fold {fold}: iterated {seen} test pairs, "
                f"but tes_loader.dataset contains {expected_n}."
            )

        # Always checkpoint at fold boundary.
        save_cases(all_rows, cases_path)
        new_since_save = 0

        del optimizer
        del predictor
        del tes_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Final aggregate outputs
    # ------------------------------------------------------------------
    all_df = pd.DataFrame(all_rows, columns=RESULT_COLUMNS)
    all_df = all_df.sort_values(
        ["Fold", "Case_Index"]
    ).reset_index(drop=True)
    save_cases(all_df.to_dict("records"), cases_path)

    table5 = table5_summary(all_df)
    table5_path = os.path.join(
        args["output_dir"], "table5_summary.csv"
    )
    table5.to_csv(table5_path, index=False, encoding="utf-8-sig")

    folds = fold_summary(all_df)
    folds_path = os.path.join(
        args["output_dir"], "fold_summary.csv"
    )
    folds.to_csv(folds_path, index=False, encoding="utf-8-sig")

    cross = cross_fold_summary(folds)
    cross_path = os.path.join(
        args["output_dir"], "cross_fold_summary.csv"
    )
    cross.to_csv(cross_path, index=False, encoding="utf-8-sig")

    test = paired_delta_test(all_df)
    test_path = os.path.join(
        args["output_dir"], "paired_delta_test.csv"
    )
    test.to_csv(test_path, index=False, encoding="utf-8-sig")

    audit = audit_summary(all_df)
    audit_path = os.path.join(
        args["output_dir"], "audit_summary.csv"
    )
    audit.to_csv(audit_path, index=False, encoding="utf-8-sig")

    protocol_path = os.path.join(
        args["output_dir"], "protocol.csv"
    )
    save_protocol(args, protocol_path)

    # Also save a timestamped immutable snapshot of all case-level results.
    snapshot_path = os.path.join(
        args["output_dir"],
        f"optimization_cases_{run_id}.csv",
    )
    all_df.to_csv(snapshot_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("TABLE V SUMMARY")
    print("=" * 80)
    print(table5.to_string(index=False))
    print("\nAUDIT")
    print(audit.to_string(index=False))
    print("\nSaved:")
    for path in [
        cases_path,
        snapshot_path,
        table5_path,
        folds_path,
        cross_path,
        test_path,
        audit_path,
        protocol_path,
    ]:
        print(f"  {path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
