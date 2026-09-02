# Experiments — Grid Search & Reproducibility

This folder contains the two-stage grid search used to select and validate
GPTE hyperparameters, as described in **[Paper Name]**.

For HPC/Slurm execution, see
[`apptainer_singularity/README.md`](../apptainer_singularity/README.md).
This document explains what the pipeline does and how to run it directly.

## Overview

| Stage | Script | Purpose |
|---|---|---|
| 1 — Grid Search | `grid_search.py` | Trains all combinations of pre-selected hyperparameters (`edim`, `heads`, `layers`) for **one** of the three masking strategy (`none`, `static`, `dynamic`) |
| Selection | `grid_search/top_models.py` | Selects the best 3 configurations per masking strategy and writes `top_configs_<dataset>_stage2.csv` |
| 2 — Top-Configs Rerun | `top_configs_rerun.py` | Retrains each selected configurations for 5 runs (varying seeds) |

### Stage 1: Grid search

```shell
python -m experiments.grid_search
```

| **Argument** | **Default** | **Description** |
|---|---|---|
|--trial_index|-|Index (0-based) selecting which hyperparameter combination (edim, heads, layers) from the pre-defined grid to train. Used to run trials in parallel, e.g. one per Slurm array task.|
|--savedir_base_train|"./experiments/grid_search/models"|Output directory for trained models.|
|--savedir_base_eval|"./experiments/grid_search/eval"|Output directory for evaluation results.|

Results are written to `experiments/grid_search/summaries/`.

### Selecting top configs

```shell
python experiments/grid_search/top_models.py
```

Produces `top_configs_<dataset>_stage2.csv` with columns
`edim, heads, layers, mask_type, score, status`, where `mask_type` is
`dynamic`, `static`, or `none`.

**Directories** for the summary results of the first stage **need to be adjusted** in *lines 14–16*, and the **naming** of the resulting **`.csv` file** in **line 29**, of [`top_models.py`](grid_search/top_models.py).

### Stage 2: Rerun top configs

```shell
python -m experiments.top_configs_rerun
```
| **Argument** | **Default** | **Description** |
|---|---|---|
|--trial_index|-|Index (0-based) of the row in --csv_path to rerun. Determines which top configuration and seed run this trial corresponds to; used for parallel execution (e.g. one Slurm array task per index).|
|--csv_path|"./experiments/grid_search/top_configs_wessel_stage2.csv"|Path of csv file containing top models.|
|--savedir_base_train|"./experiments/top_configs_rerun/models"|Output directory for trained models.|
|--savedir_base_eval|"./experiments/top_configs_rerun/eval"|Output directory for evaluation results.|

Results are written to `experiments/top_configs_rerun/summaries/`.
