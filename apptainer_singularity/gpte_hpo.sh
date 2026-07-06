#!/bin/bash
#SBATCH --job-name=test_gpte_hpo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:v100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --array=0-0
#SBATCH --output=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/hpo_%A_%a.out
#SBATCH --error=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/hpo_%A_%a.err

# 0-44%6
# Go to project directory
PROJECT_DIR=/bigwork/nhmlchar/GPTE
CACHE_DIR=/bigwork/nhmlchar/GPTE/apptainer_singularity
CONTAINER=/bigwork/nhmlchar/GPTE/apptainer_singularity/gpte_ml_env.sif
cd $PROJECT_DIR

# Create directories if missing
mkdir -p results "$CACHE_DIR/tmp" "$CACHE_DIR/apptainer_cache"

# Redirect all Singularity temp and cache files to BigWork
export APPTAINER_TMPDIR="$CACHE_DIR/tmp"
export  APPTAINER_CACHEDIR="$CACHE_DIR/apptainer_cache"


apptainer exec --nv --containall \
  --pwd /workspace \
  --bind $PROJECT_DIR:/workspace \
  --bind $CACHE_DIR/tmp:/tmp \
  --bind $CACHE_DIR/apptainer_cache:/var/tmp \
  $CONTAINER \
  python -m src.gpte.optimization \
  --trial_index $SLURM_ARRAY_TASK_ID

echo "Testlauf beendet, räume auf..."
rm -rf "$CACHE_DIR/tmp/test_train" "$CACHE_DIR/tmp/test_eval"
