### Training and Evaluation environment 
This folder contains all relevant environmental 
settings included in the paper on **[Paper Name]**.


## Singularity / Apptainer Environment (.sif) 

The Singularity environment is based on the ML container described earlier and can be built using:

apptainer build --fakeroot --ignore-fakeroot-command myenv.sif Singularity

It uses the same requirement files, requirements_other.txt and requirements_torch.txt, as the ML container.
The same environment is used for both training and evaluation.

## Training on HPC

Training jobs are submitted via Slurm:

sbtach gpte_gpu.sh

The batch script executes the same training command used in the ML container.
Arguments should be adjusted depending on the model configuration.

Example training command:
python3 -m src.gpte.main \
  --model gpte \
  --name GPTE_dynamic_alpha_0.1_s13 \
  --seed 13 \
  --batch_size 16 \
  --mxAlpha 0.1\
  --mxBeta 1\
  --alpha_schedule 0\
  --beta_schedule 1\
  --edim 1\
  --heads 1\
  --layers 1\
  --device cuda


All experiments described in the paper can be reproduced using the commands above.
