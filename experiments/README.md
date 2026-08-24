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

### Selecting top configs

```shell
python experiments/grid_search/top_models.py
```

### Stage 2: Rerun top configs

```shell
python -m experiments.top_configs_rerun
```
