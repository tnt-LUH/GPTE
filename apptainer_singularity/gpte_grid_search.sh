#!/bin/bash
#SBATCH --job-name=example_rerun
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --array=0-8%4
#SBATCH --output=debug_logs/example_rerun_%A_%a.out
#SBATCH --error=debug_logs/example_rerun_%A_%a.err

PROJECT_DIR="${GPTE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CACHE_DIR="$PROJECT_DIR/apptainer_singularity"
CONTAINER="$CACHE_DIR/gpte_ml_env.sif"
cd "$PROJECT_DIR"

mkdir -p results "$CACHE_DIR/tmp" "$CACHE_DIR/apptainer_cache" "$CACHE_DIR/debug_logs"

export APPTAINER_TMPDIR="$CACHE_DIR/tmp"
export APPTAINER_CACHEDIR="$CACHE_DIR/apptainer_cache"

apptainer exec --nv --containall \
  --pwd /workspace \
  --bind $PROJECT_DIR:/workspace \
  --bind $CACHE_DIR/tmp:/tmp \
  --bind $CACHE_DIR/apptainer_cache:/var/tmp \
  $CONTAINER \
  python -m experiments.top_configs_rerun \
  --trial_index $SLURM_ARRAY_TASK_ID

echo "Trial $SLURM_ARRAY_TASK_ID beendet."

