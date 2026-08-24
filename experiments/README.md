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
python -m experiments.grid_search \
  --savedir_base_train ./experiments/grid_search/models \
  --savedir_base_eval ./experiments/grid_search/eval
```

Set `--mask_type static`, `--mask_type dynamic`, or omit the argument entirely
for the unmasked (`none`) variant. Results are written to
`experiments/grid_search/summaries/`.

### Selecting top configs

```shell
python experiments/grid_search/top_models.py
```

Produces `top_configs_<dataset>_stage2.csv` with columns
`edim, heads, layers, mask_type, score, status`, where `mask_type` is
`dynamic`, `static`, or `none`.

### Stage 2: Rerun top configs

```shell
python -m experiments.top_configs_rerun \
  --trial_index <0-8> \
  --csv_path ./experiments/grid_search/top_configs_wessel_stage2.csv \
  --savedir_base_train ./experiments/top_configs_rerun/models \
  --savedir_base_eval ./experiments/top_configs_rerun/eval
```

Each `trial_index` corresponds to one row (configuration) in the CSV and is
trained for `--num_runs_train 5`. Results are written to
`experiments/top_configs_rerun/summaries/trial_<i>.json`.

## Output structure

```
experiments/
├── grid_search/
│   ├── models/, eval/, summaries/     # Stage 1 outputs (not tracked in git)
│   └── top_configs_<dataset>_stage2.csv
└── top_configs_rerun/
    ├── models/, eval/                 # Stage 2 outputs (not tracked in git)
    └── summaries/trial_<i>.json       # Per-trial result summary
```
