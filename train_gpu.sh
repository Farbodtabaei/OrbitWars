#!/bin/bash
# GPU Training Script for WSL
# Usage: wsl -d Ubuntu -- bash /mnt/f/OrbitWars/train_gpu.sh [generations] [population]

cd /mnt/f/OrbitWars
source venv-wsl/bin/activate

# Default parameters
GENERATIONS=${1:-50}
POPULATION=${2:-50}

echo "=================================="
echo "JAX Training with GPU (RTX 3080 Ti)"
echo "=================================="
echo "Generations: $GENERATIONS"
echo "Population: $POPULATION"
echo ""

# Check GPU is available
echo "Checking GPU..."
python3 -c "import jax; print('Devices:', jax.devices()); print('Backend:', jax.default_backend())"
echo ""

# Run training
cd jax-training
python3 jax_es_trainer.py \
    --generations $GENERATIONS \
    --population $POPULATION \
    --checkpoint-dir ../weights/jax \
    --log-dir ../logs/jax

echo ""
echo "=================================="
echo "Training complete!"
echo "Logs: logs/jax/"
echo "Weights: weights/jax/"
echo "=================================="
