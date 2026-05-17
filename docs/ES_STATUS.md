# Evolution Strategies Training - Status

## Current Training

**Quick ES Test** is running:
- 10 generations
- Population: 20
- Games per opponent: 2
- Estimated time: ~30 minutes

This validates the ES approach before running full training.

## Training Setup

### Initial State
- **Starting weights**: `strategic_nn_weights.pth` (imitation-trained, 45% win rate)
- **Goal**: Evolve to beat starter_agent consistently (80%+ win rate)

### Progressive Training Schedule

| Phase | Generations | Opponents | Goal |
|-------|------------|-----------|------|
| Phase 1 | 1-15 | starter_agent | Learn basics, reach 75% |
| Phase 2 | 16-30 | starter + perfect | Face stronger opponent, 60% |
| Phase 3 | 31+ | starter + perfect + self | Self-improvement, 70%+ |

### Why This Works

1. **Start Easy**: Learn fundamentals against starter_agent
2. **Add Challenge**: Introduce perfect_agent to force adaptation
3. **Self-Play**: Compete against previous best to continuously improve

## Expected Results

### Training Trajectory

```
Generation 0:  45% win rate (imitation baseline)
Generation 5:  55% win rate (basic improvements)
Generation 10: 65% win rate (solid strategy)
Generation 15: 75% win rate (mastered starter)
Generation 20: 50% win rate (learning from perfect agent)
Generation 30: 65% win rate (adapted to both opponents)
Generation 50: 75%+ win rate (robust strategy)
```

### Final Performance Goals

**vs starter_agent**: 80%+ win rate (significantly better than imitation 45%)
**vs perfect_agent**: 50%+ win rate (competitive with expert)
**vs imitation agent**: 70%+ win rate (clear superiority)

## Files Created

During/after training:

```
quick_es_test.py              - Quick validation (10 gen)
train_es_strategic.py         - Full training script
use_es_agent.py              - Load and test ES agent

strategic_es_gen5.pth        - Checkpoint at gen 5
strategic_es_gen10.pth       - Checkpoint at gen 10
strategic_es_final.pth       - Final generation
strategic_es_best.pth        - Best across all generations ⭐

es_agent_replay.html         - Visualization
ES_TRAINING_GUIDE.md         - Complete documentation
```

## How to Use After Training

### Test the ES Agent
```bash
python use_es_agent.py
```

This will:
1. Generate replay showing ES agent in action
2. Compare all agent versions (perfect, imitation, ES)
3. Report win rates

### Compare Agents Only
```bash
python use_es_agent.py --compare
```

### Generate Replay Only
```bash
python use_es_agent.py --replay
```

## Training Commands

### After Quick Test Completes, Run Full Training:

**30 Generations (Recommended)**:
```bash
python train_es_strategic.py --generations 30 --population 30 --games 3
```
Time: ~2-3 hours

**50 Generations (Best Results)**:
```bash
python train_es_strategic.py --generations 50 --population 50 --games 5
```
Time: ~4-6 hours

**100 Generations (Maximum)**:
```bash
python train_es_strategic.py --generations 100 --population 50 --games 5
```
Time: ~8-12 hours

## Why ES > Imitation Learning

| Aspect | Imitation (45%) | ES (Target 80%) |
|--------|----------------|-----------------|
| **Learning** | Copy expert | Optimize wins |
| **Exploration** | Limited | Extensive |
| **Ceiling** | Expert level | No limit |
| **Strategy** | Expert's style | Discovers own |
| **Adaptability** | Fixed | Evolves |

## Key Innovation

The **hybrid architecture** is preserved:
- ✅ ES evolves the **strategy network** (which planets to attack)
- ✅ **Perfect physics** still handles execution (angles, ships)
- ✅ 100% shot accuracy maintained
- ✅ Sun/comet avoidance guaranteed

We get the best of both worlds:
- ES discovers winning strategies
- Physics ensures perfect execution

## Next Steps

1. ✅ Quick test validates approach (running now)
2. ⏳ Run full 30-50 generation training
3. ⏳ Evaluate final performance
4. ⏳ Generate comparison replays
5. ⏳ Submit to competition

## Current Status

**Stage**: Quick ES test running (10 generations)
**Time**: Started recently, ~30 min remaining
**Next**: If successful, launch full 30-50 generation training

Check progress:
- Quick test saves: `strategic_es_gen5.pth`, `strategic_es_gen10.pth`
- Look for "*** NEW BEST!" messages in output
- Final best model: `strategic_es_best.pth`
