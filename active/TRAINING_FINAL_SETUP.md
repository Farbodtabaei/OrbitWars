# Training Setup - V6_adaptive + Adaptive Physics

## Summary

After extensive development and testing, we've optimized the training pipeline:

### Opponent: tactical_agent_v6_adaptive

**Why V6_adaptive:**
- Proven strategy: 60% win rate vs tactical_agent_v1
- Enhanced with adaptive physics engine
- Can send fleets as small as 10 ships (old physics required 40)
- Sends exact amounts needed (not forced 50%)
- Targets 20 planets simultaneously
- Fleet-aware: Calculates minimum needed per target

**Performance:**
- Beats economic_agent consistently
- Beats V1 at 60% (12-8 across 20 games)
- 50-50 vs V7_smart (both strong strategies)

### Adaptive Physics Engine

**Key improvements:**
1. **Lower minimum**: 10 ships (was 20)
2. **Exact amounts**: Try desired amount first (not forced 50%)
3. **Smart fallbacks**: Try variations if desired blocked by comets
4. **Backward compatible**: Old agents still work

**Benefits:**
- Faster early game (threshold 10 achievable at step 1-2)
- More efficient expansion (send exactly what's needed)
- Better resource utilization

### Training Configuration

**Opponents (3 total):**
1. `tactical_agent_v6_adaptive` - Strongest rule-based
2. `economic_agent` - Production-focused baseline
3. `self-play` - Best previous NN

**Parameters:**
- Population: 50 individuals
- Games per opponent: 5
- Total games per generation: 750 (50 × 3 × 5)
- Workers: 31 (parallel processing)
- Expected time: 4-6 minutes per generation

**Validation:**
- Every 5 generations
- Seeds: [42, 123, 456, 789, 1000]
- Tests vs tactical_v6_adaptive and economic
- Saves best to `../weights/generalized_best.pth`

## Training Command

```bash
cd F:/OrbitWars/active
python train_generalized_parallel.py --generations 50 --workers 31
```

### Optional Parameters

```bash
# Custom configuration
python train_generalized_parallel.py \
    --generations 100 \
    --population 50 \
    --games 5 \
    --sigma 0.1 \
    --lr 0.02 \
    --workers 31

# Resume from checkpoint
python train_generalized_parallel.py \
    --generations 100 \
    --workers 31 \
    --resume ../weights/generalized_gen50.pth \
    --start-gen 50
```

## What to Expect

### Early Generations (1-10)
- NN learns basic mechanics
- Win rate vs V6_adaptive: 0-20%
- Win rate vs economic: 20-40%

### Mid Training (11-30)
- NN develops strategies
- Win rate vs V6_adaptive: 20-40%
- Win rate vs economic: 40-60%

### Late Training (31-50)
- NN refines tactics
- Win rate vs V6_adaptive: 40-60% (target)
- Win rate vs economic: 60-80%

### Success Criteria
- **>50% vs V6_adaptive**: NN has surpassed best rule-based agent
- **>70% vs economic**: NN has strong production strategy
- **Overall >60%**: Ready for Kaggle submission

## File Locations

- Training script: `F:/OrbitWars/active/train_generalized_parallel.py`
- V6_adaptive: `F:/OrbitWars/active/tactical_agent_v6_adaptive.py`
- Adaptive physics: `F:/OrbitWars/active/physics_engine_adaptive.py`
- Weights: `F:/OrbitWars/weights/generalized_best.pth`
- Checkpoints: `F:/OrbitWars/weights/generalized_gen{N}.pth`

## Monitoring Training

Watch for:
1. **Mean fitness improving**: Should trend upward
2. **Max fitness**: Best individual in population
3. **Validation scores**: Real performance metric
4. **NEW BEST**: When overall validation improves

## Next Steps After Training

1. **Test final agent**:
   ```bash
   python test_final_agent.py
   ```

2. **Package for Kaggle**:
   ```bash
   cd ../submission
   python build_submission.py
   ```

3. **Submit**:
   ```bash
   kaggle competitions submit orbit-wars -f submission.tar.gz -m "NN trained vs V6_adaptive"
   ```

## Development History

- V1: Focus-fire strategy (70% vs economic)
- V2-V5: Various attempts to beat V1 (failed)
- V6: Adaptive fleet sizing (60% vs V1) ✓
- V6_adaptive: V6 + adaptive physics ✓
- V7_smart: Strategic fleet sizing (55% vs V6_adaptive)

**Final choice: V6_adaptive** for its proven strength and adaptive physics benefits.
