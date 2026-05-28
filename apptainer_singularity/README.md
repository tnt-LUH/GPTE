### Training and Evaluation environment 
This folder contains all relevant environmental and experimental 
settings included in the thesis on **Interpretable Single-Cell RNA Sequencing Data Modeling**.


## Singularity / Apptainer Environment (.sif) 

The Singularity environment is based on the ML container described earlier and can be built using:

apptainer build --fakeroot --ignore-fakeroot-command myenv.sif Singularity

It uses the same requirement files, requirements_other.txt and requirements_torch.txt, as the ML container.
The same environment is used for both training and evaluation.

## Training on HPC

Training jobs are submitted via Slurm:

sbtach sena2_train_gpu.sh

The batch script executes the same training command used in the ML container.
Arguments should be adjusted depending on the model configuration.

Example training command:
python3 -m src.sena2.main \
  --model sena2 \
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

## Relevant Experiment Parameters

The following arguments were varied during the experiments:

--mxAlpha 
--mxBeta

Maximum weighting factors used in the training objective.

--alpha_schedule
Controls the alpha ramp-up strategy:

0: Original schedule, warm-up until epoch 5, linear ramp to mxAlpha until epoch 50 (A1)

1: Optimized schedule, no warm-up, linear ramp to epoch 50 (A2-A4)

--beta_schedule
Controls the beta ramp-up strategy:

0: Original schedule, warm-up until epoch 10, linear ramp to mxBeta until epoch 100 (B1)

1: Attempted optimized schedule, no warm-up, linear ramp to epoch 100 (B2)

## GPTE Variants

Two GPTE configurations are used in this work:

**GPTE1**:
  --edim 1
  --heads 1
  --layers 1

**GPTE2**:
  --edim 16
  --heads 4
  --layers 2

## SENA Variants 

Two SENA encoder configurations are used in this work:

--sena_lambda 0.1
--sena_lambda 0

## Evaluation 

Evaluation jobs are submitted via Slurm:

sbatch non_additive_eval_gpu.sh

Arguments may need to be adjusted depending on the model configuration.
In this work, only the folder name containing the model to be evaluated needs to be changed.
batch_size, seed, and the number of runs are correctly set by default.

python3 -m src.sena2.non-additive-interaction\
--MODEL_FOLDER GPTE_dynamic_alpha_0.1_s13


### Reproducibility Note
All experiments described in the thesis can be reproduced using the commands above.