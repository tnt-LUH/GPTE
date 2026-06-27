import argparse
import json
import logging
import os
import pickle
import random
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

import numpy as np
import scanpy as sc
import torch
from scipy.sparse import csr_matrix

from .evaluation import evaluation, normalize_perturbation
from .train import train
from .utils import Norman2019DataLoader, Wessel2023THP1DataLoader

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("training.log"),  # Logs to a file
        logging.StreamHandler(),  # Also logs to the console
    ],
)


@dataclass
class Options:
    # Training settings
    savedir_base_train: str = "./results/trained_models"
    savedir_train: str = ""  # Internal
    name_train: str = "example_train"
    model: str = "sena2"
    dataset_name_train: str = "Norman2019_reduced"  # or "wessel_thp1"
    batch_size_train: int = 32
    sena_lambda: float = 0
    edim: int = 1
    heads: int = 1
    layers: int = 1
    mask_type: str | None = None
    lr: float = 1e-3
    epochs: int = 100
    grad_clip: bool = False
    mxAlpha: float = 1.0  # noqa: N815
    alpha_schedule: int = 0
    mxBeta: float = 1  # noqa: N815  0.1 versucht
    beta_schedule: int = 0
    mxTemp: float = 100.0  # noqa: N815
    lmbda: float = 0.1
    MMD_sigma: float = 200.0
    kernel_num: int = 10
    matched_IO: bool = False  # noqa: N815
    latdim: int = 105
    seed_train: int = 42
    num_runs_train: int = 1
    dim: Optional[int] = None
    cdim: Optional[int] = None
    log: bool = False

    # Evaluation Settings
    savedir_base_eval: str = "./results/evaluation"
    savedir_eval: str = ""
    name_eval: str = "example"
    dataset_name_eval: str = "Norman2019_reduced"  # or "wessel_hefk293"
    batch_size_eval: int = 32
    seed_eval: int = 13
    runs_eval: list[int] = field(default_factory=list)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Parse command line arguments.")
    # Training command line arguments
    parser.add_argument(
        "-s_base_train",
        "--savedir_base_train",
        type=str,
        default="./results/trained_models",
        help="Directory to save the training results.",
    )
    parser.add_argument(  # Not in ops
        "--device_train", type=str, default="cpu", help="Device to run the training."
    )
    parser.add_argument(
        "--name_train", type=str, default="example", help="Name of the run."
    )
    parser.add_argument(
        "--model", type=str, default="sena", help="Model to use for training."
    )

    parser.add_argument(
        "--dataset_name_train",
        type=str,
        default="Norman2019_reduced",
        help="Name of the train dataset.",
    )
    parser.add_argument(
        "--batch_size_train", type=int, default=32, help="Batch size for training."
    )
    parser.add_argument("--sena_lambda", type=float, default=0, help="Sena λ value")
    parser.add_argument(
        "--edim", type=int, default=1, help="Transformer embedding dimension"
    )
    parser.add_argument("--heads", type=int, default=1, help="Transformer heads")
    parser.add_argument("--layers", type=int, default=1, help="Transformer layers")
    parser.add_argument(
        "--mask_type", type=str, default=None, help="Transformer attention mask"
    )
    parser.add_argument(
        "--epochs", type=int, default=100, help="Number of training epochs."
    )
    parser.add_argument("--mxAlpha", type=float, default=1, help="Alpha maximum")
    parser.add_argument("--alpha_schedule", type=int, default=0, help="Alpha scheudle")
    parser.add_argument("--mxBeta", type=float, default=1, help="Beta maxmimum")
    parser.add_argument("--beta_schedule", type=int, default=0, help="Alpha scheulde")
    parser.add_argument(
        "--seed_train", type=int, default=42, help="Random seed fpr training."
    )

    parser.add_argument(
        "--num_runs_train", type=int, default=1, help="Number of training runs"
    )
    parser.add_argument("--log", action="store_true", help="flow server log system")

    # Evaluation command line arguments
    parser.add_argument(
        "-s_base_eval",
        "--savedir_base_eval",
        type=str,
        default="./results/evaluation",
        help="Directory to save the results.",
    )

    parser.add_argument(  # Not in opts
        "--device_eval", type=str, default="cpu", help="Device to run the evaluation."
    )

    parser.add_argument(
        "--name_eval",
        type=str,
        default=None,
        help="Name of Model to Evaluate.",
    )
    parser.add_argument(
        "--dataset_name_eval",
        type=str,
        default="Norman2019_reduced",
        help="Name of the evaluation dataset.",
    )
    parser.add_argument(
        "--batch_size_eval", type=int, default=32, help="Batch size for evaluation."
    )
    parser.add_argument(
        "--seed_eval", type=int, default=13, help="Random seed fpr training."
    )
    parser.add_argument(
        "--runs_eval",
        type=int,
        nargs="+",
        default=[],
        help="IDs of evaluation runs",
    )

    # Meta arguments
    parser.add_argument(  # Not in opts
        "--train_only",
        action="store_true",
        default=False,
        help="If true only train model(s).",
    )
    parser.add_argument(  # Not in opts
        "--eval_only",
        action="store_true",
        default=False,
        help="If true only evaluate model(s).",
    )

    return parser.parse_args()


def set_seeds(seed: int):
    """Sets the random seed for reproducibility."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_config(opts: Options, save_dir: str) -> None:
    """Save the configuration options to a JSON file."""
    config_path = os.path.join(save_dir, "config.json")
    with open(config_path, "w") as f:
        json.dump(asdict(opts), f, indent=4)


def save_pickle(data: Any, filepath: str) -> None:
    """Save data to a pickle file."""
    with open(filepath, "wb") as f:
        pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)


def set_up_train_data(opts: Options) -> tuple:
    logging.info(f"Loading {opts.dataset_name_train} dataset for training")
    if "Norman2019" in opts.dataset_name_train:
        data_handler = Norman2019DataLoader(batch_size=opts.batch_size_train)
    elif opts.dataset_name_train == "wessel_thp1":
        data_handler = Wessel2023THP1DataLoader(batch_size=opts.batch_size_train)

    # Get data from single-gene perturbation
    (
        dataloader,
        dataloader2,
        dim,
        cdim,
        ptb_targets,
    ) = data_handler.get_data(mode="train")

    # Get data from double perturbation
    dataloader_double, _, _, _ = data_handler.get_data(mode="test")

    opts.dim = dim
    opts.cdim = cdim

    # Update latent dimension if not specified
    if opts.latdim is None:
        opts.latdim = opts.cdim

    return data_handler, dataloader, dataloader2, ptb_targets, dataloader_double


def set_up_eval_data(opts: Options) -> sc.AnnData:
    """Load data for evaluation"""

    if "Norman2019" in opts.dataset_name_eval:
        data_path = os.path.join("data", opts.dataset_name_eval + ".h5ad")
    elif opts.dataset_name_eval == "wessel_thp1":
        data_path = os.path.join(
            "data", "wessel_dataset", "THP1_carpool_processed" + ".h5ad"
        )

    logging.info(f"Loading and preparing evaluation AnnData from {data_path}")
    adata = sc.read_h5ad(data_path)

    if isinstance(adata.X, csr_matrix):
        adata.X = adata.X.toarray()

    if "Norman2019" in opts.dataset_name_eval:
        adata.obs["condition"] = (
            adata.obs["guide_ids"].str.replace(",", "+").fillna("ctrl")
        )

    elif "wessel" in opts.dataset_name_eval:
        adata.obs["condition"] = adata.obs["GenePair"].apply(
            lambda x: "+".join(p for p in x.split("_") if p != "NT") or "ctrl"
        )

    adata.obs.loc[adata.obs["condition"] == "", "condition"] = "ctrl"
    adata.obs["condition_normalized"] = adata.obs["condition"].apply(
        normalize_perturbation
    )
    return adata


def set_up_save_dirs(args: argparse.Namespace, opts: Options) -> None:
    """Build save dirs for eval and train"""
    # Build the base save directory path for training
    opts.savedir_train = os.path.join(args.savedir_base_train, args.name_train)
    os.makedirs(opts.savedir_train, exist_ok=True)

    # Build the base save directory path for evaluation
    if args.name_eval is not None:
        opts.savedir_eval = os.path.join(args.savedir_base_eval, args.name_eval)
        os.makedirs(opts.savedir_eval, exist_ok=True)
    else:
        opts.savedir_eval = os.path.join(args.savedir_base_eval, args.name_train)
        os.makedirs(opts.savedir_eval, exist_ok=True)

        if args.eval_only:
            logging.warning("Evaluation model has been set to training model")


def resolve_runs_eval(args: argparse.Namespace, opts: Options) -> None:
    """Set runs for evaluaion depending on training/eval/both mode"""
    # If training is active and models to evaluate are not spescified:
    # 1. Evaluate all model runs
    # 2. Automatically set appropriate model name for later use
    if args.runs_eval == [] and not args.eval_only:
        for i in range(1, opts.num_runs_train + 1):
            opts.runs_eval.append(i)
        opts.name_eval = opts.name_train
        logging.warning(
            f"Evaluation was automatically set for all runs of model {opts.name_eval}"
        )
    # If training is inactive and no models have been specified for evaluation
    # 1. Report an error
    elif args.eval_only and not opts.runs_eval:
        raise ValueError(
            "No runs were chosen for evaluation, please specify the argument runs_eval"
        )


def main(args: argparse.Namespace) -> None:

    # Make sure either training or evluation is active
    if args.train_only and args.eval_only:
        raise ValueError(
            "Train only and eval only are both acitivated, please only set one of the agruments to True."
        )
    # Create Options instance with arguments overriding defaults
    opts = Options(
        savedir_base_train=args.savedir_base_train,
        name_train=args.name_train,
        model=args.model,
        dataset_name_train=args.dataset_name_train,
        batch_size_train=args.batch_size_train,
        sena_lambda=args.sena_lambda,
        edim=args.edim,
        heads=args.heads,
        layers=args.layers,
        mask_type=args.mask_type,
        epochs=args.epochs,
        mxAlpha=args.mxAlpha,
        mxBeta=args.mxBeta,
        alpha_schedule=args.alpha_schedule,
        beta_schedule=args.beta_schedule,
        seed_train=args.seed_train,
        num_runs_train=args.num_runs_train,
        log=args.log,
        savedir_base_eval=args.savedir_base_eval,
        name_eval=args.name_eval,
        dataset_name_eval=args.dataset_name_eval,
        batch_size_eval=args.batch_size_eval,
        seed_eval=args.seed_eval,
        runs_eval=args.runs_eval,
    )

    # When training and eval are run together set eval dataset to train dataset
    if not args.train_only and not args.eval_only:
        opts.dataset_name_eval = opts.dataset_name_train

    # Build the base save directory path for training
    set_up_save_dirs(args, opts)

    # Set up for training (data, vars)
    if not args.eval_only:
        data_handler, dataloader, dataloader2, ptb_targets, dataloader_double = (
            set_up_train_data(opts)
        )

    # Set up for evaluation (data)
    if not args.train_only:
        adata = set_up_eval_data(opts)
        resolve_runs_eval(args, opts)

    # Only train model if eval_only is not activated
    if not args.eval_only:
        # Loop over number of runs and train amount models respectively
        for run_idx in range(1, opts.num_runs_train + 1):
            logging.info(f"\n=== Starting Run {run_idx}/{args.num_runs_train} ===")

            # Set seed for current run
            run_seed = opts.seed_train + run_idx - 1
            opts.seed_train = run_seed
            set_seeds(run_seed)

            logging.info(f"Configuration: {opts}")

            # Build the run specific save directory path
            run_savedir = os.path.join(opts.savedir_train, "Run" + str(run_idx))
            os.makedirs(run_savedir, exist_ok=True)

            logging.info("Saving configuration dict...")

            # Save configurations and data
            save_config(opts, run_savedir)
            save_pickle(
                ptb_targets,
                os.path.join(run_savedir, "ptb_targets.pkl"),
            )
            save_pickle(
                dataloader2,
                os.path.join(run_savedir, "test_data_single_node.pkl"),
            )
            save_pickle(
                dataloader,
                os.path.join(run_savedir, "train_data.pkl"),
            )
            save_pickle(
                dataloader_double,
                os.path.join(run_savedir, "double_data.pkl"),
            )

            # Train the model
            train(
                dataloader=dataloader,
                opts=opts,
                device=args.device_train,
                savedir=run_savedir,
                logger=logging,
                data_handler=data_handler,
            )

    # Only evaluate model if train_only is not activated
    if not args.train_only:
        # Evaluate the model
        eval_results = evaluation(
            adata=adata,
            opts=opts,
            device_eval=args.device_eval,
            logger=logging,
        )
        return eval_results

    return None


if __name__ == "__main__":
    args = parse_args()
    main(args)
