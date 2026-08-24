# Experiments — Grid Search & Reproducibility

This folder contains the two-stage grid search used to select and validate
GPTE hyperparameters, as described in **[Paper Name]**.

For HPC/Slurm execution, see
[`apptainer_singularity/README.md`](../apptainer_singularity/README.md).
This document explains what the pipeline does and how to run it directly.

## Overview

| Stage | Script | Purpose |
|---|---|---|
| 1 — Grid Search | `grid_search.py` | Trains all combinations of pre-selected hyperparameters (`edim`, `heads`, `layers`) for each masking strategy (`none`, `static`, `dynamic`) |
| Selection | `grid_search/top_models.py` | Selects the best 3 configurations per masking strategy and writes `top_configs_<dataset>_stage2.csv` |
| 2 — Top-Configs Rerun | `top_configs_rerun.py` | Retrains each selected configuration for 5 runs (varying seeds) |


For the exact lines and arguments to adjust when switching between Stage 1 and
Stage 2 (and for Slurm submission), see the table in
[`apptainer_singularity/README.md`](../apptainer_singularity/README.md#gird-search).

### Stage 1: Grid search

```shell
python -m experiments.grid_search
```

Results are written to `experiments/grid_search/summaries/`.

### Selecting top configs

```shell
python experiments/grid_search/top_models.py
```

Produces `top_configs_<dataset>_stage2.csv` with columns
`edim, heads, layers, mask_type, score, status`, where `mask_type` is
`dynamic`, `static`, or `none`.

Directories for the summary results of the first stage need to be adjusted in lines 14–16, and the naming of the resulting `.csv` file in line 26, of [`top_models.py`](grid_search/top_models.py).

### Stage 2: Rerun top configs

```shell
python -m experiments.top_configs_rerun
```
    parser.add_argument("--csv_path", type=str, default="./experiments/grid_search/top_configs_wessel_stage2.csv")

Each `trial_index` corresponds to one row (configuration) in the CSV and is trained for `--num_runs_train 5`. Results are written to `experiments/top_configs_rerun/summaries/.
