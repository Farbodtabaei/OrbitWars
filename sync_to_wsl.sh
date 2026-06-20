#!/bin/bash
# Sync Phase 1 changes from Windows to WSL
# Run this from WSL: bash /mnt/f/OrbitWars/sync_to_wsl.sh

echo "=========================================="
echo "Syncing Phase 1 Changes to WSL"
echo "=========================================="
echo ""

# Create directory if needed
mkdir -p /home/ftabaei/OrbitWars/jax-training
mkdir -p /home/ftabaei/OrbitWars/weights/jax

echo "Copying modified files..."

# Copy all modified training files
cp /mnt/f/OrbitWars/jax-training/jax_selfplay_trainer.py /home/ftabaei/OrbitWars/jax-training/
cp /mnt/f/OrbitWars/jax-training/train_selfplay.py /home/ftabaei/OrbitWars/jax-training/
cp /mnt/f/OrbitWars/jax-training/jax_policy.py /home/ftabaei/OrbitWars/jax-training/
cp /mnt/f/OrbitWars/jax-training/jax_strategic_agent.py /home/ftabaei/OrbitWars/jax-training/
cp /mnt/f/OrbitWars/jax-training/orbit_wars_jax.py /home/ftabaei/OrbitWars/jax-training/
cp /mnt/f/OrbitWars/jax-training/precise_expansion_agent.py /home/ftabaei/OrbitWars/jax-training/

# Copy other needed files
cp /mnt/f/OrbitWars/jax-training/jax_network.py /home/ftabaei/OrbitWars/jax-training/
cp /mnt/f/OrbitWars/train_wsl_gpu.sh /home/ftabaei/OrbitWars/

echo ""
echo "=========================================="
echo "Sync Complete!"
echo "=========================================="
echo ""
echo "Latest Changes Applied:"
echo "  [1] Ratio-based reward: tanh(log(ratio)) for 60x stronger early-game signal"
echo "  [2] Configurable network depth: Can use depth=2 (~11K) or depth=3 (~18K params)"
echo "  [3] Growth-aware prediction: Accounts for production during transit"
echo "  [4] Target filtering: Enables reinforcement & consolidation"
echo "  [5] Training curriculum: 80% precise expansion, 10% best, 10% random"
echo ""
echo "Key Innovation: Ratio-based reward provides scale-invariant learning signal"
echo "  Old reward (20 vs 10): +0.01 (weak)"
echo "  New reward (20 vs 10): +0.60 (60x stronger!)"
echo "  Same signal at all scales: 20 vs 10 = 2000 vs 1000"
echo ""
echo "Expected Impact: Agent learns rapid expansion → positive reward immediately"
echo ""
echo "=========================================="
echo "Test Training (10 gens, ~2-3 min):"
echo "=========================================="
echo "cd ~/OrbitWars/jax-training"
echo "python train_selfplay.py --generations 10 --monitor \\"
echo "    --population 20 --games 5"
echo ""
echo "Weights will be saved to: ~/OrbitWars/weights/jax/"
echo ""
echo "=========================================="
echo "Full Training (200 gens, ~5-6 hours):"
echo "=========================================="
echo "cd ~/OrbitWars/jax-training"
echo ""
echo "# Standard depth=2 (11K params, faster):"
echo "python train_selfplay.py --generations 200 --monitor \\"
echo "    --population 50 --games 10 --hidden 64 --depth 2"
echo ""
echo "# OR depth=3 for more capacity (18K params, slower):"
echo "python train_selfplay.py --generations 200 --monitor \\"
echo "    --population 50 --games 10 --hidden 64 --depth 3"
echo ""
echo "Checkpoints saved every 5 generations to: ~/OrbitWars/weights/jax/"