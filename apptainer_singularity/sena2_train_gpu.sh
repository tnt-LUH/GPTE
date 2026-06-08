#!/bin/bash
#SBATCH --job-name=original_alpha_0.1_s13
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=0:30:00
#SBATCH --output=debug_logs/original_alpha_0.1_s13_%j.out

# NOTE: Replace <USER> paths with your cluster workspace directory.

# Go to project directory
PROJECT_DIR=/bigwork/nhmlchar/GPTE
CACHE_DIR=/bigwork/nhmlchar
CONTAINER=/bigwork/nhmlchar/GPTE/apptainer_singularity/sena2_train_env.sif
cd $PROJECT_DIR

# Create directories if missing
mkdir -p debug_logs results "$CACHE_DIR/tmp" "$CACHE_DIR/apptainer_cache"

# Redirect all Singularity temp and cache files to BigWork
export APPTAINER_TMPDIR="$CACHE_DIR/tmp"
export  APPTAINER_CACHEDIR="$CACHE_DIR/apptainer_cache"

echo "=== GPU Check ==="
apptainer exec --nv $CONTAINER nvidia-smi
apptainer exec --nv $CONTAINER python3 - << 'EOF'
import torch
print("CUDA available:", torch.cuda.is_available())
print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
EOF

# Run training (with verbose debugging enabled)
apptainer exec --nv --containall \
  --pwd /workspace \
  --bind $PROJECT_DIR:/workspace \
  --bind $CACHE_DIR/tmp:/tmp \
  --bind $CACHE_DIR/apptainer_cache:/var/tmp \
  $CONTAINER\
  python3 -m src.sena2.main \
  --model original \
  --name original_alpha_0.1_s13 \
  --seed 13 \
  --batch_size 16 \
  --device cuda
