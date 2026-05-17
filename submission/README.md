# Orbit Wars - Strategic NN Agent Submission

## What's Included

- `main.py` - Complete agent with neural network and physics engine
- `strategic_best.pth` - Trained model weights (7,233 parameters)
- `submission.tar.gz` - Ready-to-submit bundle

## Agent Architecture

**Hybrid Approach:**
- Neural network (46 features) selects strategic targets
- Physics engine executes with accurate interception

**Key Features:**
- Pairwise scoring (evaluates each source→target pair independently)
- Fleet awareness (sees in-flight fleets, predicts future states)
- 7,233 parameters (optimized for Evolution Strategies training)

**Training:**
- Evolution Strategies (ES) with population size 50
- Trained vs starter_agent + perfect_agent
- Achieved 100% win rate vs starter_agent on validation set

## How to Submit

### Option 1: Submit the tarball
```bash
kaggle competitions submit orbit-wars -f submission.tar.gz -m "Strategic NN Agent v1"
```

### Option 2: Submit files separately (if tarball doesn't work)
```bash
# Copy both files to a clean directory
cp main.py strategic_best.pth /tmp/submission/
cd /tmp/submission
tar -czf submission.tar.gz main.py strategic_best.pth
kaggle competitions submit orbit-wars -f submission.tar.gz -m "Strategic NN Agent v1"
```

## Expected Performance

- vs starter_agent: ~100% win rate
- vs perfect_agent (physics baseline): ~40-50% win rate
- Small model size: fast inference (<0.1s per turn)

## Technical Details

**Input Features (46 total):**
- Source planet [9]: position, ships, growth, ownership
- Target planet [9]: position, ships, growth, ownership
- Global state [5]: step, planet counts, total ships
- Relative features [5]: distance, angle, ship difference, travel time
- Fleet dynamics [18]: ally/enemy fleets to source/target, ETAs, predicted states

**Network Architecture:**
- Input: 46 features per pair
- Hidden: 64 → 64 (ReLU activation)
- Output: 1 score per pair
- Total: 7,233 parameters

**Execution:**
- Scores all valid (source, target) pairs
- Selects top 10 pairs by softmax probability
- Physics engine calculates safe fleet size and angle
- Returns moves list

## Model Weights

The `strategic_best.pth` file contains:
- PyTorch state_dict with all network parameters
- Compatible with PyTorch 1.x and 2.x
- CPU-only (no CUDA required for inference)

## Dependencies

All dependencies are standard Kaggle environment:
- `torch` - Neural network
- `numpy` - Feature encoding
- `math` - Physics calculations

No external packages needed!

## Version History

- **v1**: Initial submission with strategic_best weights from gen 20 (100% validation)
