<<<<<<< Updated upstream
import itertools
import json
import sys
import traceback
from pathlib import Path

import torch

from src.gpte.main import main, parse_args#

# Search Space
search_space = {
    "edim": [4, 8, 16, 32, 64],
    "heads": [1, 2, 4],
    "layers": [1, 2, 3],
}


def get_all_combinations() -> list[dict]:
    keys = list(search_space.keys())
    values = list(search_space.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def build_args(
    params: dict,
    trial_idx: int,
    epochs: int,
    savedir_base_train: str,
    savedir_base_eval: str,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sys.argv = [
        "main.py",
        "--edim", str(params["edim"]),
        "--heads", str(params["heads"]),
        "--layers", str(params["layers"]),
        "--epochs", str(epochs),
        "--name_train", f"trial_{trial_idx}",
        "--savedir_base_train", savedir_base_train,
        "--savedir_base_eval", savedir_base_eval,
        "--device_train", device,
        "--device_eval", device,
        "--model", "gpte",
        "--alpha_schedule", "1",
        "--mxAlpha", "0.1",
        "--mask_type","dynamic",
        "--dataset_name_train", "wessel_thp1",
    ]

    return parse_args()


def run_single_trial(
    params: dict,
    trial_idx: int,
    epochs: int,
    savedir_base_train: str,
    savedir_base_eval: str,
) -> float | None:
    args = build_args(params, trial_idx, epochs, savedir_base_train, savedir_base_eval)

    summary_stats = main(args)

    if summary_stats is None:
        return None

    return float(summary_stats.loc["mean"].mean())


def main_cli():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--trial_index", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--savedir_base_train", type=str, default="./results/grid_search/models")
    parser.add_argument("--savedir_base_eval", type=str, default="./results/geid_search/eval")

    cli_args = parser.parse_args()

    combinations = get_all_combinations()

    if cli_args.trial_index >= len(combinations):
        raise ValueError(
            f"trial_index {cli_args.trial_index} außerhalb des Bereichs "
            f"(0-{len(combinations) - 1}, insgesamt {len(combinations)} Kombinationen)"
        )

    params = combinations[cli_args.trial_index]

    trials_dir = Path(cli_args.savedir_base_train)
    eval_dir = Path(cli_args.savedir_base_eval)
    summary_dir = Path(".results" / "grid_search" / "summaries")
    summary_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "trial_index": cli_args.trial_index,
        **params,
        "score": None,
        "status": "failed",
        "error": None,
    }

    try:
        score = run_single_trial(
            params,
            cli_args.trial_index,
            epochs=cli_args.epochs,
            savedir_base_train=str(trials_dir),
            savedir_base_eval=str(eval_dir),
        )
        result["score"] = score
        result["status"] = "ok" if score is not None else "pruned"
    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
        print(f"Trial {cli_args.trial_index} ({params}) failed: {e}")

    out_path = summary_dir / f"trial_{cli_args.trial_index}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Trial {cli_args.trial_index} done: {result}")


if __name__ == "__main__":
    main_cli()
=======
import itertools
import json
import sys
import traceback
from pathlib import Path

import torch

from src.gpte.main import main, parse_args#

# Search Space
search_space = {
    "edim": [4, 8, 16, 32, 64],
    "heads": [1, 2, 4],
    "layers": [1, 2, 3],
}


def get_all_combinations() -> list[dict]:
    keys = list(search_space.keys())
    values = list(search_space.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def build_args(
    params: dict,
    trial_idx: int,
    epochs: int,
    savedir_base_train: str,
    savedir_base_eval: str,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    sys.argv = [
        "main.py",
        "--edim", str(params["edim"]),
        "--heads", str(params["heads"]),
        "--layers", str(params["layers"]),
        "--epochs", str(epochs),
        "--name_train", f"trial_{trial_idx}",
        "--savedir_base_train", savedir_base_train,
        "--savedir_base_eval", savedir_base_eval,
        "--device_train", device,
        "--device_eval", device,
        "--model", "gpte",
        "--alpha_schedule", "1",
        "--mxAlpha", "0.1",
        #"--mask_type","dynamic",
        "--dataset_name_train", "wessel_thp1",
    ]

    return parse_args()


def run_single_trial(
    params: dict,
    trial_idx: int,
    epochs: int,
    savedir_base_train: str,
    savedir_base_eval: str,
) -> float | None:
    args = build_args(params, trial_idx, epochs, savedir_base_train, savedir_base_eval)

    summary_stats = main(args)

    if summary_stats is None:
        return None

    return float(summary_stats.loc["mean"].mean())


def main_cli():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--trial_index", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--savedir_base_train", type=str, default="./results/grid_search/models")
    parser.add_argument("--savedir_base_eval", type=str, default="./results/grid_search/eval")

    cli_args = parser.parse_args()

    combinations = get_all_combinations()

    if cli_args.trial_index >= len(combinations):
        raise ValueError(
            f"trial_index {cli_args.trial_index} außerhalb des Bereichs "
            f"(0-{len(combinations) - 1}, insgesamt {len(combinations)} Kombinationen)"
        )

    params = combinations[cli_args.trial_index]

    trials_dir = Path(cli_args.savedir_base_train)
    eval_dir = Path(cli_args.savedir_base_eval)
    summary_dir = trials_dir.parent / "summaries"
    summary_dir.mkdir(parents=True, exist_ok=True)

    result = {
        "trial_index": cli_args.trial_index,
        **params,
        "score": None,
        "status": "failed",
        "error": None,
    }

    try:
        score = run_single_trial(
            params,
            cli_args.trial_index,
            epochs=cli_args.epochs,
            savedir_base_train=str(trials_dir),
            savedir_base_eval=str(eval_dir),
        )
        result["score"] = score
        result["status"] = "ok" if score is not None else "pruned"
    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
        print(f"Trial {cli_args.trial_index} ({params}) failed: {e}")

    out_path = summary_dir / f"trial_{cli_args.trial_index}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Trial {cli_args.trial_index} done: {result}")


if __name__ == "__main__":
    main_cli()
>>>>>>> Stashed changes
