## Training and Evaluation environment 
This folder contains all relevant environmental 
settings included in the paper on **[Paper Name]**.


### Singularity / Apptainer Environment (.sif) 

The Singularity environment is based on the ML container described earlier and can be built using:

```shell
apptainer build --fakeroot --ignore-fakeroot-command gpte_ml_env.sif Singularity
```

It uses the same requirement files, requirements_other.txt and requirements_torch.txt, as the ML container.
The same environment is used for both training and evaluation.

## Training on HPC

### Training jobs 
Training jobs are submitted via Slurm:

```shell
cd apptainer_singularity
sbatch gpte_gpu.sh
```



The batch script executes the same training command used in the ML container.
Arguments should be adjusted depending on the model configuration, more information under [README.md](https://github.com/tnt-LUH/GPTE/blob/main/README.md#training).

### Gird Search

Grid search jobs are submitted via Slurm:

```shell
cd apptainer_singularity
sbatch gpte_grid_search.sh
```

Depending which stage of the grid search is executed the following files and arguments need to be adjusted:

|**Line**|**Argument**| **First Stage** | **Second Stage**|**File**|
|---|---|---|---|---|
|8|#SBATCH --array=|0-44%4|0-8%4|[gpte_grid_search.sh](https://github.com/tnt-LUH/GPTE/blob/main/apptainer_singularity/gpte_grid_search.sh)|
|28|python -m|experiments.grid_search|experiments.top_configs_rerun|[gpte_grid_search.sh](https://github.com/tnt-LUH/GPTE/blob/main/apptainer_singularity/gpte_grid_search.sh)|

More information with regards to the expermients structure under [experiments/README.md](https://github.com/tnt-LUH/GPTE/blob/main/experiments/README.md).   
