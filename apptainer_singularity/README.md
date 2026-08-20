### Training and Evaluation environment 
This folder contains all relevant environmental 
settings included in the paper on **[Paper Name]**.


## Singularity / Apptainer Environment (.sif) 

The Singularity environment is based on the ML container described earlier and can be built using:

apptainer build --fakeroot --ignore-fakeroot-command myenv.sif Singularity

It uses the same requirement files, requirements_other.txt and requirements_torch.txt, as the ML container.
The same environment is used for both training and evaluation.

## Training on HPC

### Training jobs 
Training jobs are submitted via Slurm:

sbtach gpte_gpu.sh

The batch script executes the same training command used in the ML container.
Arguments should be adjusted depending on the model configuration.

### Gird Search

Grid search jobs are submitted via Slurm:

sbtach gpte_grid_search.sh

|**Argumenzt**| **grid_search** | **top_configs_reun** | 
|---|---|---|
|#SBATCH --array=|0-8%4|0-44%4|
|python -m|'src.gpte.grid_search \'|'src.gpte.top_configs_rerun \'|


All experiments described in the paper can be reproduced using the commands above.
