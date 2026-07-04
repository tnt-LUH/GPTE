import argparse
import itertools
import json
import traceback
from pathlib import Path

import torch

from src.gpte.main import main

# ---------------------------------------------------------------------------
# Suchraum
# ---------------------------------------------------------------------------
search_space = {
    "edim": [4, 8, 16, 32, 64],
    "heads": [1, 2, 4],
    "layers": [1, 2, 3],
}
results_dir = Path("./results")
trials_dir = results_dir / "optuna_trials"
eval_dir = results_dir / "optuna_trials_eval"
summary_dir = results_dir / "summaries"


def get_all_combinations() -> list[dict]:
    keys = list(search_space.keys())
    values = list(search_space.values())
    return [dict(zip(keys, combo)) for combo in itertools.product(*values)]


def run_single_trial(params: dict, trial_idx: int) -> float | None:
    args = argparse.Namespace(
        savedir_base_train=str(trials_dir),
        device_train="cuda" if torch.cuda.is_available() else "cpu",
        name_train=f"trial_{trial_idx}",
        model="gpte",
        dataset_name_train="Norman2019_reduced",
        edim=params["edim"],
        heads=params["heads"],
        layers=params["layers"],
        epochs=100,
        num_runs_train=1,
        savedir_base_eval=str(eval_dir),
    )

    summary_stats = main(args)

    if summary_stats is None:
        return None

    return float(summary_stats.loc["mean"].mean())


def main_cli():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial_index", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100,
                         help="Override für Testläufe, z.B. --epochs 2")
    parser.add_argument("--savedir_base_train", type=str, default="./results/optuna_trials",
                         help="Override für Testläufe, z.B. Pfad in einem Wegwerf-Verzeichnis")
    parser.add_argument("--savedir_base_eval", type=str, default="./results/optuna_trials_eval")
    parser.add_argument("--no_save_results", action="store_true",
                         help="Falls gesetzt, wird kein summary-JSON geschrieben (nur Konsolen-Output)")
    cli_args = parser.parse_args()

    combinations = get_all_combinations()

    if cli_args.trial_index >= len(combinations):
        raise ValueError(
            f"trial_index {cli_args.trial_index} außerhalb des Bereichs "
            f"(0-{len(combinations) - 1}, insgesamt {len(combinations)} Kombinationen)"
        )

    params = combinations[cli_args.trial_index]

    for d in (trials_dir, eval_dir, summary_dir):
        d.mkdir(parents=True, exist_ok=True)

    result = {
        "trial_index": cli_args.trial_index,
        **params,
        "score": None,
        "status": "failed",
        "error": None,
    }

    try:
        score = run_single_trial(params, cli_args.trial_index)
        result["score"] = score
        result["status"] = "ok" if score is not None else "pruned"
    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
        print(f"Trial {cli_args.trial_index} ({params}) failed: {e}")

    out_path = summary_dir/ f"trial_{cli_args.trial_index}.json"
    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"Trial {cli_args.trial_index} done: {result}")


if __name__ == "__main__":
    main_cli()