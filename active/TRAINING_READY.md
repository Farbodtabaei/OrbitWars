# Training Setup - READY TO START

## Configuration Confirmed

### Opponents (3 total)
1. **tactical_agent_v6_adaptive** - Primary challenge
   - Adaptive physics (sends exact amounts, not forced 50%)
   - Threshold 10 (can move at step 1-2)
   - Proven strategy: 60% vs V1
   
2. **economic_agent** - Production baseline
   - Focuses on high-production planets
   - Good for learning economic strategy

3. **self-play** - Best previous NN
   - Prevents regression
   - Learns from own improvements

### Training Parameters
- Population: 50 individuals
- Games per opponent: 5
- Total games per generation: 50 × 3 × 5 = **750 games**
- Workers: 31 (parallel processing)
- Expected time: 4-6 minutes per generation

### Current Status
- All imports fixed (using physics_engine_adaptive)
- Imports verified: ✓
- Opponent configuration: ✓
- File cleanup complete: ✓

### Current Best Performance
- generalized_best.pth (from gen 55):
  - vs V6_adaptive: **75%** (3/4)
  - vs economic: **100%** (4/4)
  - This is excellent progress!

## Start Training

### Fresh Start (Recommended)
```bash
cd F:/OrbitWars/active
python train_generalized_parallel.py --generations 100 --workers 31
```

Benefits:
- Clean training with fixed adaptive physics imports
- Builds on proven architecture (already 75% vs V6)
- Only ~6-10 hours for 100 generations

### Resume from Gen 60 (Alternative)
```bash
cd F:/OrbitWars/active
python train_generalized_parallel.py --generations 100 --workers 31 --resume ../weights/generalized_gen60.pth --start-gen 60
```

Note: Previous training may have had import issues, fresh start is safer.

## Monitoring

Watch for:
1. Mean fitness improving over generations
2. Validation scores (every 5 generations)
3. "NEW BEST" when overall validation improves
4. Target: >80% vs V6_adaptive for Kaggle submission

## Files
- Training: train_generalized_parallel.py
- V6_adaptive: tactical_agent_v6_adaptive.py
- Physics: physics_engine_adaptive.py
- Weights: ../weights/generalized_*.pth
- Best: ../weights/generalized_best.pth

## Submission Ready
- V6_adaptive packaged: ../submission/submission_v6_adaptive.tar.gz
- Contains main.py as required by Kaggle
