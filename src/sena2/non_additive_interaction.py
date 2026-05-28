import argparse
import logging
import os
import pickle
import random
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import scanpy as sc
import torch
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from torch.utils.data import DataLoader, TensorDataset

from .models.cmvae import CMVAE

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class Config:
    def __init__(self, args):
        # base paths
        self.BASE_PATH = Path(__file__).resolve().parents[2]
        self.DATA_NAME = "Norman2019_reduced"
        self.DATA_FILE = f"{self.DATA_NAME}.h5ad"

        # CLI-driven
        self.MODEL_FOLDER = args.MODEL_FOLDER
        self.OUTPUT_DIR = (
            self.BASE_PATH / "results/interaction_analysis" / self.MODEL_FOLDER
        )
        # derived paths
        self.DATA_PATH = self.BASE_PATH / "data" / self.DATA_FILE
        self.MODELS_PATH = self.BASE_PATH / "results/trained_models" / self.MODEL_FOLDER

        # run params
        self.BASE_SEED = args.BASE_SEED
        self.EVAL_BATCH_SIZE = args.EVAL_BATCH_SIZE
        self.NUM_RUNS = args.NUM_RUNS

        # device
        self.EVAL_DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Parse command line arguments.")
    parser.add_argument(
        "-s",
        "--OUTPUT_DIR",
        type=str,
        default="./results/interaction_analysis",
        help="Directory to save the results.",
    )
    parser.add_argument(
        "--MODEL_FOLDER",
        type=str,
        default="",
        help="Folder name in /results/trained_models that holds best model",
    )
    parser.add_argument("--EVAL_BATCH_SIZE", type=int, default=16, help="Batch size")
    parser.add_argument("--BASE_SEED", type=int, default=42, help="Seed")
    parser.add_argument("--NUM_RUNS", type=int, default=1, help="Number of model runs")
    parser.add_argument("--DEVICE", type=str, default="cpu", help="cpu or cuda")

    return parser.parse_args()


def set_seed(seed: int):
    """Sets the random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logging.info(f"Random seed set to {seed}")


def normalize_perturbation(pert: str) -> str:
    """Normalizes perturbation order and removes 'ctrl'."""
    parts = sorted([p for p in pert.split("+") if p != "ctrl"])
    if not parts:
        return "ctrl"
    return "+".join(parts)


def get_batched_prediction(
    model: CMVAE,
    ctrl_profile_batch: np.ndarray,
    pert_name: str,
    pert_to_idx: Dict[str, int],
    num_perts: int,
    config: Config,
) -> np.ndarray:
    """Gets a batch of prediction vectors for a given perturbation from the dVAE model."""
    model.eval()

    batch_size = ctrl_profile_batch.shape[0]

    # gene_indices/pathway_indices are batched during training
    # and must be expanded here for inference
    if model.mode == "sena2":
        # use existing 1xG / 1xP and only expand as a view
        model.gene_indices = (
            model.gene_indices[:1].to(config.EVAL_DEVICE).expand(batch_size, -1)
        )
        model.pathway_indices = (
            model.pathway_indices[:1].to(config.EVAL_DEVICE).expand(batch_size, -1)
        )

    ctrl_tensor = torch.tensor(
        ctrl_profile_batch, device=config.EVAL_DEVICE, dtype=torch.float64
    )
    pert_parts = pert_name.split("+")
    num_interv = len(pert_parts)

    c1_idx = pert_to_idx.get(pert_parts[0], -1)
    c2_idx = pert_to_idx.get(pert_parts[1], -1) if num_interv > 1 else -1

    if c1_idx == -1 or (num_interv > 1 and c2_idx == -1):
        logging.warning(
            f"Perturbation '{pert_name}' contains genes not in model vocabulary. Skipping."
        )
        return None

    c1 = torch.eye(num_perts, device=config.EVAL_DEVICE, dtype=torch.float64)[
        c1_idx
    ].expand(batch_size, -1)
    c2 = torch.zeros_like(c1)
    if num_interv > 1:
        c2 = torch.eye(num_perts, device=config.EVAL_DEVICE, dtype=torch.float64)[
            c2_idx
        ].expand(batch_size, -1)

    with torch.no_grad():
        predicted_gep, _, _, _, _, _ = model(
            ctrl_tensor, c=c1, c2=c2, num_interv=num_interv
        )

    return predicted_gep.cpu().numpy()


def get_averaged_prediction(
    model: CMVAE,
    all_ctrl_profiles: np.ndarray,
    pert_name: str,
    pert_to_idx: Dict[str, int],
    num_perts: int,
    config: Config,
) -> np.ndarray:
    """Generates predictions for all control cells and returns the averaged result.
    This matches the methodology used in the Raptor script for a fairer comparison.
    """
    ctrl_dataset = TensorDataset(torch.tensor(all_ctrl_profiles, dtype=torch.float64))
    ctrl_loader = DataLoader(
        ctrl_dataset, batch_size=config.EVAL_BATCH_SIZE, shuffle=False
    )

    all_predictions = []
    for batch in ctrl_loader:
        batch_predictions = get_batched_prediction(
            model, batch[0].numpy(), pert_name, pert_to_idx, num_perts, config
        )
        if batch_predictions is not None:
            all_predictions.append(batch_predictions)

    if not all_predictions:
        return None

    return np.concatenate(all_predictions, axis=0).mean(axis=0)


def calculate_interaction_scores(delta_A, delta_B, delta_AB) -> Dict[str, float]:
    """Calculates genetic interaction scores based on vector effects using the naive additive method.
    IMPROVEMENT: Synergy/Suppression is now a ratio for better normalization.
    """
    delta_A = np.asarray(delta_A).flatten()
    delta_B = np.asarray(delta_B).flatten()
    delta_AB = np.asarray(delta_AB).flatten()
    epsilon = 1e-8

    additive_delta = delta_A + delta_B

    mag_AB = np.linalg.norm(delta_AB)
    mag_additive = np.linalg.norm(additive_delta)

    cosine_sim_additive = cosine_similarity(
        delta_AB.reshape(1, -1), additive_delta.reshape(1, -1) + epsilon
    )[0, 0]

    scores = {}

    if mag_additive > epsilon:
        scores["synergy_ratio"] = mag_AB / mag_additive
    else:
        scores["synergy_ratio"] = 1.0  # Avoid division by zero

    scores["neomorphism_score"] = 1 - cosine_sim_additive

    sim_A_AB = cosine_similarity(
        delta_A.reshape(1, -1), delta_AB.reshape(1, -1) + epsilon
    )[0, 0]
    sim_B_AB = cosine_similarity(
        delta_B.reshape(1, -1), delta_AB.reshape(1, -1) + epsilon
    )[0, 0]

    scores["redundancy_score"] = min(sim_A_AB, sim_B_AB)
    scores["epistasis_score"] = abs(sim_A_AB - sim_B_AB)

    return scores


def analyze_run(
    run_id: int, adata: sc.AnnData, config: Config
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Performs the non-additive interaction analysis for a single model run."""
    run_model_dir = config.MODELS_PATH
    logging.info(f"Loading model from {run_model_dir}")

    if not (run_model_dir / "best_model.pt").exists():
        logging.error(
            f"Model file not found for run {run_id} at {run_model_dir}. Skipping."
        )
        return pd.DataFrame(), pd.DataFrame()

    model = torch.load(
        run_model_dir / "best_model.pt",
        map_location=config.EVAL_DEVICE,
        weights_only=False,
    )

    model.double()
    model.eval()

    with open(run_model_dir / "ptb_targets.pkl", "rb") as f:
        ptb_targets = pickle.load(f)
    pert_to_idx = {name: i for i, name in enumerate(ptb_targets)}
    num_perts = len(pert_to_idx)

    mean_profiles_dict = {}
    for condition, group_labels in adata.obs.groupby(
        "condition_normalized"
    ).groups.items():
        positions = adata.obs.index.get_indexer(group_labels)
        mean_profiles_dict[condition] = adata.X[positions].mean(axis=0)
    mean_profiles = pd.DataFrame.from_dict(
        mean_profiles_dict, orient="index", columns=adata.var_names
    )

    ctrl_profile_true = mean_profiles.loc["ctrl"].values
    all_ctrl_profiles = adata[adata.obs.condition_normalized == "ctrl"].X

    logging.info(f"Run {run_id}: Generating predictions for single perturbations...")
    single_perts = [p for p in ptb_targets if "+" not in p and p != "ctrl"]
    single_predictions = {}
    for pert in single_perts:
        single_predictions[pert] = get_averaged_prediction(
            model, all_ctrl_profiles, pert, pert_to_idx, num_perts, config
        )

    double_perts = sorted(
        [p for p in adata.obs.condition_normalized.unique() if "+" in p]
    )
    results = []

    logging.info(f"Run {run_id}: Analyzing {len(double_perts)} double perturbations...")
    for pert_ab in double_perts:
        pert_a, pert_b = pert_ab.split("+")
        if pert_a not in single_predictions or pert_b not in single_predictions:
            continue

        delta_a_true = mean_profiles.loc[pert_a].values - ctrl_profile_true
        delta_b_true = mean_profiles.loc[pert_b].values - ctrl_profile_true
        delta_ab_true = mean_profiles.loc[pert_ab].values - ctrl_profile_true

        delta_a_pred = single_predictions[pert_a] - ctrl_profile_true
        delta_b_pred = single_predictions[pert_b] - ctrl_profile_true
        pred_ab = get_averaged_prediction(
            model, all_ctrl_profiles, pert_ab, pert_to_idx, num_perts, config
        )
        if pred_ab is None:
            continue
        delta_ab_pred = pred_ab - ctrl_profile_true

        true_scores = calculate_interaction_scores(
            delta_a_true, delta_b_true, delta_ab_true
        )
        pred_scores = calculate_interaction_scores(
            delta_a_pred, delta_b_pred, delta_ab_pred
        )

        results.append(
            {
                "perturbation": pert_ab,
                "true_synergy_ratio": true_scores.get("synergy_ratio", 1.0),
                "pred_synergy_ratio": pred_scores.get("synergy_ratio", 1.0),
                "true_neomorphism": true_scores.get("neomorphism_score", 0),
                "pred_neomorphism": pred_scores.get("neomorphism_score", 0),
                "true_redundancy": true_scores.get("redundancy_score", 0),
                "pred_redundancy": pred_scores.get("redundancy_score", 0),
                "true_epistasis": true_scores.get("epistasis_score", 0),
                "pred_epistasis": pred_scores.get("epistasis_score", 0),
            }
        )

    results_df = pd.DataFrame(results)

    logging.info(f"Run {run_id}: Calculating Precision@10...")
    precision_summary = {}

    synergy_threshold = results_df["true_synergy_ratio"].quantile(0.75)
    suppression_threshold = results_df["true_synergy_ratio"].quantile(0.25)
    neomorphism_threshold = results_df["true_neomorphism"].quantile(0.75)
    redundancy_threshold = results_df["true_redundancy"].quantile(0.75)
    epistasis_threshold = results_df["true_epistasis"].quantile(0.75)

    logging.info("Interaction Thresholds (by quantile):")
    logging.info(f"  - Synergy (Top 25%): > {synergy_threshold:.4f}")
    logging.info(f"  - Suppression (Bottom 25%): < {suppression_threshold:.4f}")
    logging.info(f"  - Neomorphism (Top 25%): > {neomorphism_threshold:.4f}")
    logging.info(f"  - Redundancy (Top 25%): > {redundancy_threshold:.4f}")
    logging.info(f"  - Epistasis (Top 25%): > {epistasis_threshold:.4f}")

    interaction_types = [
        "synergy",
        "suppression",
        "neomorphism",
        "redundancy",
        "epistasis",
    ]
    for interaction_type in interaction_types:
        if interaction_type == "synergy":
            sorted_df = results_df.sort_values(by="pred_synergy_ratio", ascending=False)
            top_10_pred = sorted_df.head(10)
            num_true_positives = (
                top_10_pred["true_synergy_ratio"] > synergy_threshold
            ).sum()
        elif interaction_type == "suppression":
            sorted_df = results_df.sort_values(by="pred_synergy_ratio", ascending=True)
            top_10_pred = sorted_df.head(10)
            num_true_positives = (
                top_10_pred["true_synergy_ratio"] < suppression_threshold
            ).sum()
        else:
            sorted_df = results_df.sort_values(
                by=f"pred_{interaction_type}", ascending=False
            )
            top_10_pred = sorted_df.head(10)
            if interaction_type == "neomorphism":
                num_true_positives = (
                    top_10_pred["true_neomorphism"] > neomorphism_threshold
                ).sum()
            elif interaction_type == "redundancy":
                num_true_positives = (
                    top_10_pred["true_redundancy"] > redundancy_threshold
                ).sum()
            elif interaction_type == "epistasis":
                num_true_positives = (
                    top_10_pred["true_epistasis"] > epistasis_threshold
                ).sum()

        precision_at_10 = num_true_positives / 10.0
        precision_summary[interaction_type] = precision_at_10

    summary_df = pd.DataFrame([precision_summary])
    return results_df, summary_df


"""Main execution function."""


def main(args):
    config = Config(args)
    set_seed(config.BASE_SEED)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    logging.info(f"Loading and preparing AnnData from {config.DATA_PATH}")
    adata = sc.read_h5ad(config.DATA_PATH)
    if isinstance(adata.X, csr_matrix):
        adata.X = adata.X.toarray()
    adata.obs["condition"] = adata.obs["guide_ids"].str.replace(",", "+").fillna("ctrl")
    adata.obs.loc[adata.obs["condition"] == "", "condition"] = "ctrl"
    adata.obs["condition_normalized"] = adata.obs["condition"].apply(
        normalize_perturbation
    )

    all_run_results = []
    all_run_summaries = []

    for run_id in range(1, config.NUM_RUNS + 1):
        logging.info(
            f"\n{'=' * 10} Starting Analysis for Run {run_id}/{config.NUM_RUNS} {'=' * 10}"
        )

        detailed_df, summary_df = analyze_run(run_id, adata, config)

        if not detailed_df.empty:
            detailed_df["run"] = run_id
            summary_df["run"] = run_id
            all_run_results.append(detailed_df)
            all_run_summaries.append(summary_df)

    if not all_run_results:
        logging.error("Analysis could not be completed for any run.")
        return

    final_detailed_df = pd.concat(all_run_results, ignore_index=True)
    final_summary_df = pd.concat(all_run_summaries, ignore_index=True)

    detailed_output_file = config.OUTPUT_DIR / "interaction_scores_all_runs.csv"
    final_detailed_df.to_csv(detailed_output_file, index=False)
    logging.info(
        f"Saved detailed interaction scores for all runs to {detailed_output_file}"
    )

    summary_stats = final_summary_df.drop(columns=["run"]).agg(["mean", "std"])
    logging.info("\n--- Aggregated Precision@10 Summary ---")
    logging.info(summary_stats)

    summary_output_file = config.OUTPUT_DIR / "precision_at_10_summary.csv"
    summary_stats.to_csv(summary_output_file)
    logging.info(f"Saved aggregated Precision@10 summary to {summary_output_file}")


if __name__ == "__main__":
    args = parse_args()
    main(args)
