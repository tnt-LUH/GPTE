# Experiments — Grid Search & Reproducibility

This folder contains the two-stage grid search used to select and validate
GPTE hyperparameters, as described in **[Paper Name]**.

For HPC/Slurm execution, see
[`apptainer_singularity/README.md`](../apptainer_singularity/README.md).
This document explains what the pipeline does and how to run it directly.

## Overview

| Stage | Script | Purpose |
|---|---|---|
| 1 — Grid Search | `grid_search.py` | Trains all combinations of pre-selected hyperparameters (`edim`, `heads`, `layers`) for **ONE** of the three masking strategy (`none`, `static`, `dynamic`). |
| Selection | `grid_search/top_models.py` | Selects the best 3 configurations per masking strategy and writes `top_configs_<dataset>_stage2.csv`. |
| 2 — Top-Configs Rerun | `top_configs_rerun.py` | Retrains each selected configurations for 5 runs (varying seeds). |

### Stage 1: Grid search

```shell
python -m experiments.grid_search --trial_index $SLURM_ARRAY_TASK_ID 
```

| **Argument** | **Default** | **Description** |
|---|---|---|
|‑‑trial_index|-(required)|Index (0-based) selecting which hyperparameter combination from the pre-defined grid to train. Not meant to be set by hand, it is provided by Slurm via `$SLURM_ARRAY_TASK_ID` in [`gpte_grid_search.sh`](https://github.com/tnt-LUH/GPTE/blob/main/apptainer_singularity/gpte_grid_search.sh) (`--array=0-44`), so that each array task trains exactly one combination. Valid range: `0`–`44` (45 combinations).|
|‑‑savedir_base_train|"./experiments/grid_search/models"|Output directory for trained models.|
|‑‑savedir_base_eval|"./experiments/grid_search/eval"|Output directory for evaluation results.|
|--mask_type|"None"|Choices: "None", "Static", "Dynamic"|

Results are written to `experiments/grid_search/summaries/`.

### Selecting top configs

```shell
python experiments/grid_search/top_models.py 
```

| **Argument** | **Default** | **Description** |
|---|---|---|
|‑‑static_dir|"./experiments/grid_search/wessel/summaries_static"|Directory containing trial_*.json for mask_type=static.|
|‑‑dynamic_dir|"./experiments/grid_search/wessel/summaries_dynamic"|Directory containing trial_*.json for mask_type=dynamic.|
|‑‑none_dir|"./experiments/grid_search/wessel/summaries_none"|Directory containing trial_*.json for mask_type=none.|
|‑‑top_n|3|Number of top configs to keep per mask type.|
|‑‑output_csv|"./experiments/grid_search/top_configs_wessel_stage2.csv"|Path to write the resulting stage-2 csv to.|

Produces `top_configs_<dataset>_stage2.csv` with columns
`edim, heads, layers, mask_type, score, status`, where `mask_type` is
`dynamic`, `static`, or `none`.

### Stage 2: Rerun top configs

```shell
python -m experiments.top_configs_rerun --trial_index $SLURM_ARRAY_TASK_ID 
```
| **Argument** | **Default** | **Description** |
|---|---|---|
|‑‑trial_index|-(required)|Index (0-based) of the row in `--csv_path` to rerun. Not meant to be set by hand, it is provided by Slurm via `$SLURM_ARRAY_TASK_ID` in [`gpte_grid_search.sh`](https://github.com/tnt-LUH/GPTE/blob/main/apptainer_singularity/gpte_grid_search.sh) (`--array=0-8`), so that each array task reruns exactly one top configuration. Valid range: `0`–`8` (9 rows: top 3 configs × 3 masking strategies).|
|‑‑csv_path|"./experiments/grid_search/top_configs_wessel_stage2.csv"|Path to csv file containing top models.|
|‑‑savedir_base_train|"./experiments/top_configs_rerun/models"|Output directory for trained models.|
|‑‑savedir_base_eval|"./experiments/top_configs_rerun/eval"|Output directory for evaluation results.|

Results are written to `experiments/top_configs_rerun/summaries/`.
