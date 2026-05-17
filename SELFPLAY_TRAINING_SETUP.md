# Self-Play Multi-Player Training Setup

## Overview

Train the NN agent **ONLY against itself** across multiple game formats (1v1, 1v2, 1v3) to develop robust strategies.

**Why self-play?**
- Gen 15 already beats all rule-based opponents (100%)
- Training against weak opponents won't improve the agent
- Self-play forces continuous improvement (AlphaGo approach)
- Multi-player formats ensure generalization

---

## Training Configuration

### Starting Point
- **Resume from:** `generalized_gen15.pth` (100% validation vs V6/economic)
- **Starting generation:** 15
- **Target generations:** 50 (total: gen 15 → gen 65)

### Game Formats (Per Individual)
```
1v1 (2 players):  3 games  → Train vs 1 opponent
1v2 (3 players):  3 games  → Train vs 2 opponents  
1v3 (4 players):  3 games  → Train vs 3 opponents
────────────────────────────
Total per individual: 9 games
Total per generation: 50 × 9 = 450 games
```

### Opponent Strategy
**Primary (70% of games):**
- Best previous version (most recent checkpoint)

**Diversity (30% of games):**
- Mix of best + older versions
- Prevents overfitting to current strategy
- Maintains generalization

**Version tracking:**
- Keep 5 most recent versions
- Saved every 5 generations
- Older versions rotate out automatically

---

## Training Command

```bash
cd F:/OrbitWars/active

python train_selfplay_multiplayer.py \
    --generations 50 \
    --workers 31 \
    --resume ../weights/generalized_gen15.pth \
    --start-gen 15 \
    --keep-old 5
```

### Optional Parameters

```bash
# Custom configuration
python train_selfplay_multiplayer.py \
    --generations 100 \
    --population 50 \
    --sigma 0.1 \
    --lr 0.02 \
    --workers 31 \
    --keep-old 5 \
    --resume ../weights/generalized_gen15.pth \
    --start-gen 15
```

---

## What to Expect

### Early Generations (16-25)
- Learning multi-player dynamics
- Win rate vs self: ~50% (baseline)
- Validation: Tracking progress against gen 15

### Mid Training (26-40)
- Developing counter-strategies
- Win rate vs old versions: 55-60%
- New strategies emerge

### Late Training (41-65)
- Refined multi-player tactics
- Win rate vs old versions: 60-70%
- Robust across 1v1, 1v2, 1v3

### Success Criteria
- **>55% vs gen 15 (1v1):** Improved strategy
- **>50% vs gen 15 (1v2):** Multi-player competence
- **>50% vs gen 15 (1v3):** 4-player mastery
- **Overall >55%:** Ready for competition

---

## Validation

**Every 5 generations:**
- Test on seeds: [42, 123, 456, 789, 1000]
- Test each format: 1v1, 1v2, 1v3
- Opponent: Best previous version
- Saves best to `../weights/selfplay_mp_best.pth`

**Format:**
```
Validation:
  vs self (1v1):     60.0%
  vs self (1v2):     55.0%
  vs self (1v3):     52.0%
  OVERALL:           55.7%
```

---

## File Locations

**Training script:**
- `F:/OrbitWars/active/train_selfplay_multiplayer.py`

**Weights:**
- Starting: `F:/OrbitWars/weights/generalized_gen15.pth`
- Best: `F:/OrbitWars/weights/selfplay_mp_best.pth`
- Checkpoints: `F:/OrbitWars/weights/selfplay_mp_gen{N}.pth`

**Logs:**
- Console output shows progress
- Mean fitness, max fitness, validation results

---

## Monitoring Training

**Key metrics:**

1. **Mean fitness (55-65%):**
   - Population average
   - Should gradually increase
   - Indicates overall learning

2. **Max fitness (70-80%):**
   - Best individual in population
   - Shows peak performance
   - Can be noisy

3. **Validation overall (55%+):**
   - Real performance metric
   - Against best previous version
   - **Most important metric**

4. **NEW BEST:**
   - When validation improves
   - Saves to selfplay_mp_best.pth
   - Indicates genuine progress

---

## Why This Approach Works

### 1. Continuous Improvement
```
Gen 15 → trains → Gen 20 (better)
Gen 20 → trains → Gen 25 (even better)
...
Each generation must beat previous versions
```

### 2. Prevents Overfitting
- 70% best opponent: Forces improvement
- 30% older opponents: Maintains generalization
- Keeps 5 versions: Diverse strategy exposure

### 3. Multi-Player Robustness
- 1v1: Head-to-head tactics
- 1v2: Handling multiple threats
- 1v3: 4-player dynamics
- Equal weight: No format bias

### 4. Self-Discovery
- No human bias (rule-based opponents)
- NN discovers novel strategies
- Exploits opponent weaknesses
- Creates counter-strategies

---

## After Training

### Test Final Weights

```bash
cd F:/OrbitWars/active
python test_selfplay_final.py
```

This will test the final agent against:
- Gen 15 baseline (should beat it)
- V6_adaptive (should still beat it)
- Economic (should still beat it)

### Package for Submission

```bash
cd F:/OrbitWars/submission
python build_nn_submission.py --weights ../weights/selfplay_mp_best.pth
```

### Submit

```bash
cd F:/OrbitWars/submission
kaggle competitions submit orbit-wars \
    -f submission.tar.gz \
    -m "NN v3: Self-play trained on 1v1/1v2/1v3, gen 15→65"
```

---

## Comparison: Old vs New Training

| Aspect | Old (Gen 1-15) | New (Gen 15-65) |
|--------|----------------|-----------------|
| **Opponents** | V6_adaptive, economic, self | Self ONLY |
| **Formats** | 1v1 only | 1v1, 1v2, 1v3 |
| **Games/gen** | 750 (3 opponents × 5 each) | 450 (9 per individual) |
| **Strategy** | Beat fixed opponents | Beat improving self |
| **Result** | 100% vs fixed opponents | Continuous improvement |

---

## Expected Training Time

- **Per generation:** ~3-4 minutes (450 games with 31 workers)
- **50 generations:** ~2.5-3.5 hours
- **Total time:** Similar to previous training

**Faster per generation** because:
- 450 games (vs 750 before)
- No opponent loading overhead
- All opponents are same architecture

---

## Troubleshooting

### If validation doesn't improve:
- Check mean fitness trend (should increase)
- Verify opponents are from previous versions
- Consider reducing sigma (more conservative)
- Increase learning rate (more aggressive)

### If validation decreases:
- Normal! Self-play can be unstable
- Best weights are saved automatically
- Old versions provide stability

### If training crashes:
- Resume from last checkpoint
- Use `--resume` and `--start-gen` flags
- All state is preserved in checkpoints

---

## Ready to Start!

**Verify setup:**
```bash
cd F:/OrbitWars/active
python -c "import torch; from agent_strategic import StrategicNetwork; network = StrategicNetwork(hidden_size=64); network.load_state_dict(torch.load('../weights/generalized_gen15.pth')); print('Ready!')"
```

**Start training:**
```bash
python train_selfplay_multiplayer.py --generations 50 --workers 31 --resume ../weights/generalized_gen15.pth --start-gen 15 --keep-old 5
```

**Monitor progress:**
- Watch console for validation results
- Check `../weights/` for checkpoints
- Best model automatically saved

---

## Theory: Why Self-Play Works

**AlphaGo approach:**
1. Start with reasonable baseline (gen 15: 100% vs opponents)
2. Train against copies of self
3. Each generation must beat previous → continuous improvement
4. No ceiling (unlike fixed opponents)
5. Discovers strategies humans never thought of

**Our case:**
- Gen 15 is already strong (beats all rule-based)
- Self-play pushes beyond rule-based strategies
- Multi-player training ensures robustness
- Result: Agent that beats itself repeatedly → superhuman

**Expected outcome:** Agent significantly stronger than gen 15, with robust multi-player strategies.
