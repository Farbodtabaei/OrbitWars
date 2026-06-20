#!/bin/bash
# Fast Training Script - Optimized for Speed and Learning
# Usage: ./train_fast.sh

set -e

GREEN='\033[0;32m'
BLUE='\033[0;34m'
NC='\033[0m'

echo -e "${GREEN}=========================================================================${NC}"
echo -e "${GREEN}OrbitWars FAST Training (Optimized for Learning Speed)${NC}"
echo -e "${GREEN}=========================================================================${NC}"
echo ""

cd ~/OrbitWars/jax-training
source ~/OrbitWars/venv-wsl/bin/activate
export LD_LIBRARY_PATH=/usr/lib/wsl/lib:$LD_LIBRARY_PATH
export XLA_FLAGS=--xla_gpu_cuda_data_dir=/home/ftabaei/OrbitWars/venv-wsl/lib/python3.14/site-packages/nvidia/cuda_nvcc

echo -e "${BLUE}Optimizations:${NC}"
echo "  • Dense rewards (ship differential every step)"
echo "  • 50% aggressive opponent exposure"
echo "  • No position randomization (P0 only)"
echo "  • Higher LR (0.05) + Sigma (0.15) for faster exploration"
echo "  • Smaller population (50) for 2x faster iterations"
echo "  • More games per agent (20) for better fitness signal"
echo ""
echo -e "${BLUE}Expected: ~100 generations in 2 hours${NC}"
echo ""

python train_selfplay.py \
    --generations 100 \
    --population 50 \
    --games 20 \
    --chunk-size 50 \
    --lr 0.05 \
    --sigma 0.15 \
    --mix-players \
    --monitor

echo ""
echo -e "${GREEN}=========================================================================${NC}"
echo -e "${GREEN}Training Complete!${NC}"
echo -e "${GREEN}=========================================================================${NC}"
