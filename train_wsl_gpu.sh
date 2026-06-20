#!/bin/bash
# OrbitWars JAX Training Script for WSL GPU
# Usage: ./train_wsl_gpu.sh [quick|short|full|extended]

set -e  # Exit on error

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${GREEN}=========================================================================${NC}"
echo -e "${GREEN}OrbitWars JAX Self-Play Training (WSL GPU)${NC}"
echo -e "${GREEN}=========================================================================${NC}"
echo ""

# Check if we're in the right directory
if [ ! -f "train_selfplay.py" ]; then
    echo -e "${YELLOW}Error: train_selfplay.py not found${NC}"
    echo "Make sure you're in the jax-training directory"
    echo "Run: cd ~/OrbitWars/jax-training"
    exit 1
fi

# Verify JAX GPU is available
echo -e "${BLUE}Checking JAX GPU availability...${NC}"
python -c "import jax; print(f'JAX devices: {jax.devices()}'); assert len(jax.devices()) > 0 and 'gpu' in str(jax.devices()[0]).lower(), 'GPU not found!'" || {
    echo -e "${YELLOW}Warning: GPU not detected! Training will be slow.${NC}"
    echo "Check WSL GPU setup: https://docs.nvidia.com/cuda/wsl-user-guide/"
    read -p "Continue anyway? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
}

# Training mode selection
MODE=${1:-short}

case $MODE in
    quick)
        echo -e "${BLUE}Mode: QUICK TEST (2 generations)${NC}"
        python train_selfplay.py \
            --test \
            --save-replay-every 1 \
            --replay-dir /kaggle/working/replays
        ;;

    short)
        echo -e "${BLUE}Mode: SHORT TRAINING (50 generations, ~30-45 min)${NC}"
        python train_selfplay.py \
            --generations 50 \
            --population 50 \
            --games 10 \
            --chunk-size 50 \
            --mix-players \
            --save-replay-every 10 \
            --replay-dir /kaggle/working/replays \
            --monitor
        ;;

    full)
        echo -e "${BLUE}Mode: FULL TRAINING (200 generations, ~2-3 hours)${NC}"
        python train_selfplay.py \
            --generations 200 \
            --population 100 \
            --games 10 \
            --chunk-size 100 \
            --lr 0.02 \
            --sigma 0.1 \
            --mix-players \
            --save-replay-every 20 \
            --replay-dir /kaggle/working/replays \
            --monitor
        ;;

    extended)
        echo -e "${BLUE}Mode: EXTENDED TRAINING (500 generations, multi-player)${NC}"
        python train_selfplay.py \
            --generations 500 \
            --population 100 \
            --games 12 \
            --chunk-size 100 \
            --mix-players \
            --save-replay-every 25 \
            --replay-dir /kaggle/working/replays \
            --monitor
        ;;

    *)
        echo -e "${YELLOW}Unknown mode: $MODE${NC}"
        echo "Usage: $0 [quick|short|full|extended]"
        echo ""
        echo "Modes:"
        echo "  quick    - 2 generations (test run)"
        echo "  short    - 50 generations (~30-45 min)"
        echo "  full     - 200 generations (~2-3 hours)"
        echo "  extended - 500 generations with multi-player mix"
        exit 1
        ;;
esac

echo ""
echo -e "${GREEN}=========================================================================${NC}"
echo -e "${GREEN}Training Complete!${NC}"
echo -e "${GREEN}=========================================================================${NC}"
echo ""
echo "Output locations:"
echo "  Best weights: ../weights/jax/selfplay_best.npy"
echo "  Checkpoints: ../weights/jax/selfplay_gen*.npy"
echo "  Training log: ../logs/jax/selfplay_training_*.json"
echo "  Replays: /kaggle/working/replays/"
echo ""
echo "Next steps:"
echo "  1. Copy best weights to Windows for replay viewing:"
echo "     cp ../weights/jax/selfplay_best.npy /mnt/f/OrbitWars/weights/jax/"
echo ""
echo "  2. Copy replays to Windows for visualization:"
echo "     cp -r /kaggle/working/replays/* /mnt/f/OrbitWars/replays/"
echo ""
echo "  3. View replays:"
echo "     Open F:\\OrbitWars\\replays\\viewer_standalone\\index.html"
echo ""
