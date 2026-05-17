# Evolution Strategies Training Guide

## What is Evolution Strategies (ES)?

Evolution Strategies is a **black-box optimization** method that evolves neural networks to maximize a fitness function (win rate) without requiring gradients.

### Key Advantages over Imitation Learning

| Aspect | Imitation Learning | Evolution Strategies |
|--------|-------------------|---------------------|
| **Objective** | Copy expert behavior | Maximize win rate |
| **Training Signal** | Expert demonstrations | Game outcomes |
| **Exploration** | Limited to expert | Discovers new strategies |
| **Parallelization** | Difficult | Easy (evaluate multiple agents) |
| **Upper Bound** | Expert performance | No limit! Can exceed expert |

## How ES Works

### 1. Population Generation
```
For each generation:
  - Take current best weights θ
  - Generate population of N variations:
    θ_i = θ + ε_i  where ε_i ~ N(0, σ²)
```

Each variation is a **slight perturbation** of current weights.

### 2. Fitness Evaluation
```
For each variation θ_i:
  - Create agent with those weights
  - Play K games against opponents
  - Fitness = win_rate (0.0 to 1.0)
```

### 3. Parameter Update
```
- Select top 20% by fitness (elite)
- Compute weighted average of their noise:
  update = Σ(fitness_i * ε_i) / (elite_count * σ)
- Update weights:
  θ ← θ + learning_rate * update
```

This moves parameters toward variations that won more games!

## Our Implementation

### Progressive Training

The training gradually increases difficulty:

**Generations 1-15**: vs `starter_agent` only
- Learn basic strategy
- Master fundamental mechanics
- Build confidence

**Generations 16-30**: vs `starter_agent` + `perfect_agent`
- Face tougher opponent
- Learn defensive play
- Improve timing

**Generations 31+**: vs `starter` + `perfect` + `self` (previous best)
- Self-play for continuous improvement
- Discover counter-strategies
- Refine advanced tactics

### Hyperparameters

```python
population_size = 30      # Number of variations per generation
sigma = 0.05             # Noise strength (exploration)
learning_rate = 0.02     # Step size for updates
games_per_opponent = 3   # Games to evaluate each variation
```

**Tuning Guide**:
- **High sigma** (0.1+): More exploration, slower convergence
- **Low sigma** (0.01): Less exploration, faster convergence
- **High LR** (0.05+): Fast learning, may be unstable
- **Low LR** (0.01): Slow but stable learning

## Training Commands

### Quick Test (10 generations, ~30 min)
```bash
python quick_es_test.py
```

### Short Training (30 generations, ~2-3 hours)
```bash
python train_es_strategic.py --generations 30 --population 30 --games 3
```

### Full Training (50 generations, ~4-6 hours)
```bash
python train_es_strategic.py --generations 50 --population 50 --games 5
```

### Custom Training
```bash
python train_es_strategic.py \
    --generations 100 \
    --population 40 \
    --games 3 \
    --sigma 0.05 \
    --lr 0.02 \
    --init-weights strategic_nn_weights.pth
```

## Expected Results

### Training Progression

| Generation | Opponent(s) | Expected Win Rate |
|-----------|-------------|-------------------|
| 0 (imitation) | starter | 45% |
| 5 | starter | 55% |
| 10 | starter | 65% |
| 15 | starter | 75% |
| 20 | starter+perfect | 50% |
| 30 | starter+perfect | 60% |
| 40 | starter+perfect+self | 65% |
| 50 | starter+perfect+self | 70%+ |

### Final Performance Goals

**vs starter_agent**: 80%+ win rate
**vs perfect_agent**: 50%+ win rate
**vs imitation agent**: 70%+ win rate

## Output Files

During training, these files are created:

```
strategic_es_gen5.pth      # Checkpoint at generation 5
strategic_es_gen10.pth     # Checkpoint at generation 10
...
strategic_es_final.pth     # Final generation weights
strategic_es_best.pth      # Best performing weights across all generations
```

**Important**: Use `strategic_es_best.pth` for competition - it's the highest win rate achieved!

## Monitoring Training

The training prints progress:

```
Generation 15/50
--------------------------------------------------------------------------------
  Opponents: starter_agent + perfect_agent
  Evaluating 30 individuals...
    Evaluated 10/30
    Evaluated 20/30
    Evaluated 30/30
  Best fitness: 0.667 (66.7% win rate)
  Avg fitness:  0.489 (48.9% win rate)
  *** NEW BEST! Win rate: 66.7% ***
```

**Key Metrics**:
- **Best fitness**: Top performer in this generation
- **Avg fitness**: Population average (shows diversity)
- **NEW BEST**: When we exceed all previous generations

## Why ES Works So Well

### 1. Direct Optimization
- Optimizes **exactly what we care about**: winning games
- No need to approximate with surrogate losses
- No gradient errors or instabilities

### 2. Exploration
- Random perturbations discover unexpected strategies
- Not limited to expert's playstyle
- Can find better approaches the expert never tried

### 3. Robustness
- Works well with noisy fitness (game randomness)
- Stable training (no gradient explosions)
- Naturally handles non-differentiable reward functions

### 4. Parallelization
- Each variation evaluated independently
- Easy to distribute across CPUs/GPUs
- Linear speedup with more compute

## Comparison to Other Methods

### vs Supervised Learning (Imitation)
✅ ES: Can exceed expert performance
❌ Imitation: Capped at expert level

✅ ES: Optimizes for wins directly
❌ Imitation: Optimizes for copying behavior

### vs Reinforcement Learning (PPO, DQN)
✅ ES: Simpler to implement
✅ ES: More stable training
✅ ES: Works with sparse rewards

❌ RL: Better sample efficiency
❌ RL: Can handle longer time horizons

### vs Genetic Algorithms
✅ ES: Uses gradient-like updates (faster)
✅ ES: Better for continuous parameters

❌ GA: Better for discrete architectures
❌ GA: More exploration

## Troubleshooting

### Problem: Fitness not improving
**Solutions**:
- Increase population size (more exploration)
- Increase sigma (larger perturbations)
- Decrease learning rate (more stable)
- Change opponents (may be stuck in local optimum)

### Problem: Training too slow
**Solutions**:
- Reduce games_per_opponent (faster but noisier)
- Reduce population size (fewer evaluations)
- Use smaller network (faster inference)

### Problem: Fitness very noisy
**Solutions**:
- Increase games_per_opponent (more reliable fitness)
- Use fixed seeds for evaluation
- Increase elite fraction (use more top performers)

### Problem: Overfitting to one opponent
**Solutions**:
- Add more diverse opponents
- Use self-play (prevents exploiting specific weaknesses)
- Alternate between different opponent sets

## Advanced Techniques

### 1. Adaptive Sigma
Start with high exploration, decrease over time:
```python
sigma = 0.1 * (0.95 ** generation)
```

### 2. Fitness Shaping
Transform raw fitness for better gradients:
```python
fitness_shaped = np.sign(fitness) * np.sqrt(np.abs(fitness))
```

### 3. Island Model
Train multiple populations in parallel, occasionally mix best:
```python
if generation % 10 == 0:
    # Exchange best individuals between islands
```

### 4. Novelty Search
Reward new behaviors, not just wins:
```python
fitness = 0.7 * win_rate + 0.3 * behavior_novelty
```

## Next Steps After Training

1. **Evaluate thoroughly**:
   ```bash
   python use_strategic_nn.py  # Test the trained model
   ```

2. **Generate replays**:
   ```python
   # Create visualization of ES-trained agent
   agent = load_strategic_agent('strategic_es_best.pth')
   ```

3. **Submit to competition**:
   - Package `strategic_es_best.pth` + inference code
   - Test on different map seeds
   - Analyze failure cases

4. **Continue training**:
   - Use best weights as starting point
   - Add tougher opponents
   - Increase generation count

## References

- **Paper**: "Evolution Strategies as a Scalable Alternative to RL" (Salimans et al., 2017)
- **Tutorial**: OpenAI ES blog post
- **Code**: This implementation adapted for Orbit Wars

## Expected Timeline

| Task | Time |
|------|------|
| Quick test (10 gen) | 30 min |
| Short training (30 gen) | 2-3 hours |
| Full training (50 gen) | 4-6 hours |
| Extended training (100 gen) | 8-12 hours |

**Recommended**: Start with quick test, then run full training overnight!
