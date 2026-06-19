import argparse

import optuna
import torch

from src.sena2.main import main  # Pfad an dein Package anpassen


def objective(trial: optuna.Trial) -> float:
    args = argparse.Namespace(
        savedir_base_train="./results/optuna_trials",
        device_train="cuda" if torch.cuda.is_available() else "cpu",
        name_train=f"trial_{trial.number}",
        model="sena2",
        dataset_name_train="Norman2019_reduced",
        # Die 3 Hyperparameter, die wir tunen
        edim=trial.suggest_categorical("edim", [4, 8, 16]),
        heads=trial.suggest_categorical("heads", [1, 2, 4]),
        layers=trial.suggest_categorical("layers", [1, 2, 3]),
        # Set
        epochs=100,
        num_runs_train=1,
        savedir_base_eval="./results/optuna_trials_eval",
        dataset_name_eval="Norman2019_reduced",
    )

    summary_stats = main(args)

    if summary_stats is None:
        raise optuna.exceptions.TrialPruned()

    return summary_stats.loc["mean"].mean()


if __name__ == "__main__":
    study = optuna.create_study(
        direction="maximize",  # Precision@10: höher = besser
        study_name="transformer_encoder_hpo",
        storage="sqlite:///optuna_study.db",  # damit du fortsetzen/nachvollziehen kannst
        load_if_exists=True,
    )
    study.optimize(objective, n_trials=15)

    print("\nBeste Hyperparameter:", study.best_params)
    print("Bester Precision@10-Durchschnitt:", study.best_value)
