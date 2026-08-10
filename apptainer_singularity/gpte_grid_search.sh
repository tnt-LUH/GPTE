<<<<<<< Updated upstream
#!/bin/bash
#SBATCH --job-name=gpte_hpo
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-8%4
#SBATCH --output=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/hpo_%A_%a.out
#SBATCH --error=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/hpo_%A_%a.err

PROJECT_DIR=/bigwork/nhmlchar/GPTE
CACHE_DIR=/bigwork/nhmlchar/GPTE/apptainer_singularity
CONTAINER=/bigwork/nhmlchar/GPTE/apptainer_singularity/gpte_ml_env.sif
cd $PROJECT_DIR

mkdir -p results "$CACHE_DIR/tmp" "$CACHE_DIR/apptainer_cache" "$CACHE_DIR/debug_logs"

export APPTAINER_TMPDIR="$CACHE_DIR/tmp"
export APPTAINER_CACHEDIR="$CACHE_DIR/apptainer_cache"

apptainer exec --nv --containall \
  --pwd /workspace \
  --bind $PROJECT_DIR:/workspace \
  --bind $CACHE_DIR/tmp:/tmp \
  --bind $CACHE_DIR/apptainer_cache:/var/tmp \
  $CONTAINER \
  python -m src.gpte.top_configs_rerun \
  --trial_index $SLURM_ARRAY_TASK_ID

echo "Trial $SLURM_ARRAY_TASK_ID beendet."
=======
#!/bin/bash
#SBATCH --job-name=gpte_wessel_gird
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --array=0-44%4
#SBATCH --output=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/wessel_gird_%A_%a.out
#SBATCH --error=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/wessel_gird_%A_%a.err

PROJECT_DIR=/bigwork/nhmlchar/GPTE
CACHE_DIR=/bigwork/nhmlchar/GPTE/apptainer_singularity
CONTAINER=/bigwork/nhmlchar/GPTE/apptainer_singularity/gpte_ml_env.sif
cd $PROJECT_DIR

mkdir -p results "$CACHE_DIR/tmp" "$CACHE_DIR/apptainer_cache" "$CACHE_DIR/debug_logs"

export APPTAINER_TMPDIR="$CACHE_DIR/tmp"
export APPTAINER_CACHEDIR="$CACHE_DIR/apptainer_cache"

apptainer exec --nv --containall \
  --pwd /workspace \
  --bind $PROJECT_DIR:/workspace \
  --bind $CACHE_DIR/tmp:/tmp \
  --bind $CACHE_DIR/apptainer_cache:/var/tmp \
  $CONTAINER \
  python -m src.gpte.grid_search \
  --trial_index $SLURM_ARRAY_TASK_ID

echo "Trial $SLURM_ARRAY_TASK_ID beendet."
>>>>>>> Stashed changes
