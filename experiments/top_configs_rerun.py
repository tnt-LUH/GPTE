import argparse
import json
import sys
import traceback
from pathlib import Path

import pandas as pd
import torch

from src.gpte.main import main, parse_args


def get_stage2_combinations(csv_path: str) -> list[dict]:
    df = pd.read_csv(csv_path)
    return df.to_dict("records")

def is_none(value) -> bool:
    return isinstance(value, str) and value.strip().lower() == "none"

def build_args(params: dict, trial_idx: int, savedir_base_train: str, savedir_base_eval: str):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    mask_type = params.get("mask_type")
    mask_label = "none" if is_none(mask_type) else str(mask_type)

    argv = [
        "main.py",
        "--edim", str(int(params["edim"])),
        "--heads", str(int(params["heads"])),
        "--layers", str(int(params["layers"])),
        "--num_runs_train", "5",
        "--seed_train", "42",
        "--name_train", f"stage2_{mask_label}_{trial_idx}",
        "--savedir_base_train", savedir_base_train,
        "--savedir_base_eval", savedir_base_eval,
        "--device_train", device,
        "--device_eval", device,
        "--model", "gpte",
        "--alpha_schedule", "1",
        "--mxAlpha", "0.1",
        "--dataset_name_train", "wessel_thp1",
    ]

    if not _is_missing(mask_type):
        argv += ["--mask_type", str(mask_type)]

    sys.argv = argv
    return parse_args()


def run_single_trial(params: dict, trial_idx: int, savedir_base_train: str, savedir_base_eval: str):
    args = build_args(params, trial_idx, savedir_base_train, savedir_base_eval)
    summary_stats = main(args)
    if summary_stats is None:
        return None
    return float(summary_stats.loc["mean"].mean())


def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial_index", type=int, required=True)
    parser.add_argument("--csv_path", type=str, default="./experiments/grid_search/top_configs_wessel_stage2.csv")
    parser.add_argument("--savedir_base_train", type=str, default="./experiments/top_configs_rerun/models")
    parser.add_argument("--savedir_base_eval", type=str, default="./experiments/top_configs_rerun/eval")
    cli_args = parser.parse_args()

    combinations = get_stage2_combinations(cli_args.csv_path)

    if cli_args.trial_index >= len(combinations):
        raise ValueError(f"trial_index außerhalb des Bereichs (0-{len(combinations)-1})")

    params = combinations[cli_args.trial_index]

    trials_dir = Path(cli_args.savedir_base_train)
    eval_dir = Path(cli_args.savedir_base_eval)
    summary_dir = trials_dir.parent / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)

    result = {"trial_index": cli_args.trial_index, **params, "score": None, "status": "failed", "error": None}

    try:
        score = run_single_trial(params, cli_args.trial_index, str(trials_dir), str(eval_dir))
        result["score"] = score
        result["status"] = "ok" if score is not None else "pruned"
    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
        print(f"Trial {cli_args.trial_index} ({params}) failed: {e}")

    with open(summary_dir / f"trial_{cli_args.trial_index}.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"Trial {cli_args.trial_index} done: {result}")


if __name__ == "__main__":
    main_cli()
