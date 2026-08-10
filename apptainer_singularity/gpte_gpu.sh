<<<<<<< Updated upstream
#!/bin/bash
#SBATCH --job-name=GPTE_dynamic
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/GPTE_dynamic_%j.out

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
  python3 -m src.gpte.main \
  --model original \
  --name_train dVAE_norman \
  --seed_train 42 \
  --num_runs_train 3\
  --batch_size_train 16 \
  --mask_type dynamic \
  --seed_train 42 \
  --device_train cuda\
  --device_eval cuda
=======
#!/bin/bash
#SBATCH --job-name=GPTE_dynamic_wessel_44
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/bigwork/nhmlchar/GPTE/apptainer_singularity/debug_logs/GPTE_dynamic_wessel_44_%j.out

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
  python3 -m src.gpte.main \
  --model gpte \
  --name_train GPTE_dynamic_wessel_44 \
  --mask_type dynamic \
  --edim 64\
  --heads 4\
  --layers 3\
  --dataset_name_train wessel_thp1 \
  --alpha_schedule 1\
  --mxAlpha 0.1 \
  --seed_train 42 \
  --batch_size_train 32\
  --device_train cuda\
  --device_eval cuda
>>>>>>> Stashed changes
