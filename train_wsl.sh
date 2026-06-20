#!/bin/bash
# Train in WSL with GPU
# Usage: wsl -d Ubuntu -- bash /mnt/f/OrbitWars/train_wsl.sh [generations] [population]

# Set library path for CUDA
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:/usr/lib/x86_64-linux-gnu:$LD_LIBRARY_PATH
export XLA_FLAGS=--xla_gpu_cuda_data_dir=/usr/lib/nvidia-cuda-toolkit

cd /home/ftabaei/OrbitWars
source venv-wsl/bin/activate

GENERATIONS=${1:-50}
POPULATION=${2:-50}

echo "=========================================="
echo "JAX Training with GPU (RTX 3080 Ti)"
echo "=========================================="
echo "Generations: $GENERATIONS"
echo "Population: $POPULATION"
echo ""

# Verify GPU
echo "Checking GPU..."
python3 -c "import jax; print('Devices:', jax.devices()); print('Backend:', jax.default_backend())" 2>&1 | grep -E 'Devices|Backend'
echo ""

# Train
cd jax-training
python3 jax_es_trainer.py \
    --generations $GENERATIONS \
    --population $POPULATION \
    --checkpoint-dir ../weights/jax \
    --log-dir ../logs/jax

echo ""
echo "=========================================="
echo "Training Complete!"
echo "=========================================="
echo "Results in: /home/ftabaei/OrbitWars/logs/jax/"
echo ""
echo "Copy to Windows:"
echo "  cp -r /home/ftabaei/OrbitWars/logs/jax/* /mnt/f/OrbitWars/logs/jax/"
echo "  cp -r /home/ftabaei/OrbitWars/weights/jax/* /mnt/f/OrbitWars/weights/jax/"
echo ""
