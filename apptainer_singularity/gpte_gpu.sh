#!/bin/bash
#SBATCH --job-name=example_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=debug_logs/example_train_%A_%a.out

PROJECT_DIR="${GPTE_PROJECT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CACHE_DIR="$PROJECT_DIR/apptainer_singularity"
CONTAINER="$CACHE_DIR/gpte_ml_env.sif"
cd "$PROJECT_DIR"

mkdir -p results "$CACHE_DIR/tmp" "$CACHE_DIR/apptainer_cache" "$CACHE_DIR/debug_logs"

export APPTAINER_TMPDIR="$CACHE_DIR/tmp"
export APPTAINER_CACHEDIR="$CACHE_DIR/apptainer_cache"

echo "=== GPU Check ==="
apptainer exec --nv "$CONTAINER" nvidia-smi
apptainer exec --nv "$CONTAINER" python3 - << 'EOF'
import torch
print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
EOF

apptainer exec --nv --containall \
  --pwd /workspace \
  --bind "$PROJECT_DIR":/workspace \
  --bind "$CACHE_DIR/tmp":/tmp \
  --bind "$CACHE_DIR/apptainer_cache":/var/tmp \
  "$CONTAINER" \
  python3 -m src.gpte.main \
  --model gpte \
  --name_train example_train \
  --mask_type dynamic \
  --edim 64 \
  --heads 4 \
  --layers 3 \
  --dataset_name_train wessel_thp1 \
  --alpha_schedule 1 \
  --mxAlpha 0.1 \
  --seed_train 42 \
  --batch_size_train 32 \
  --device_train cuda \
  --device_eval cuda