# ES Training Evaluation - How It Works

## Overview

During Evolution Strategies (ES) training, each agent variant is evaluated by **playing actual games** and measuring its **win rate**. This is fundamentally different from supervised learning where we compute loss on training data.

## Evaluation Pipeline

### Step 1: Create Population (per generation)

```python
population_size = 30  # Create 30 weight variations
sigma = 0.05         # Noise strength

for i in range(population_size):
    noise = random.normal(0, sigma, num_params)
    variant_weights = current_weights + noise
    population.append(variant_weights)
```

**Result**: 30 different neural networks, each slightly different from the current best.

### Step 2: Evaluate Each Variant

For **each** of the 30 variants:

```python
def _evaluate_fitness(agent, opponents, games_per_opponent=3):
    total_wins = 0
    total_games = 0
    
    # Play against each opponent
    for opponent in opponents:
        for game in range(games_per_opponent):
            # Play one game with random map
            seed = random.randint(0, 100000)
            result = play_game(agent, opponent, seed)
            
            if agent_wins(result):
                total_wins += 1
            total_games += 1
    
    # Fitness = win rate (0.0 to 1.0)
    return total_wins / total_games
```

**Example with 2 opponents, 3 games each**:

| Variant | vs starter_agent | vs perfect_agent | Total | Win Rate |
|---------|-----------------|------------------|-------|----------|
| Variant #1 | 3/3 wins | 1/3 wins | 4/6 | **0.667** |
| Variant #2 | 2/3 wins | 0/3 wins | 2/6 | **0.333** |
| Variant #3 | 3/3 wins | 2/3 wins | 5/6 | **0.833** ⭐ |
| ... | ... | ... | ... | ... |

### Step 3: Select Elite Performers

```python
elite_fraction = 0.2  # Top 20%
elite_count = population_size * 0.2 = 6

# Sort by fitness (win rate)
sorted_variants = sort_by_fitness(population)

# Keep top 6
elite = sorted_variants[:6]
```

**Only the best performers influence the next generation!**

### Step 4: Update Weights

```python
# Compute weighted average of elite noise vectors
update = sum(fitness[i] * noise[i] for i in elite) / (elite_count * sigma)

# Apply update
current_weights += learning_rate * update
```

This **moves the weights toward** the variations that won more games.

## Progressive Opponent Difficulty

The opponents change as training progresses:

### Phase 1: Generations 1-15
```python
opponents = [starter_agent]
games_per_opponent = 3
```
- Each variant plays **3 games** vs starter_agent
- **Total per variant**: 3 games
- **Win rate target**: 75%+

### Phase 2: Generations 16-30
```python
opponents = [starter_agent, perfect_agent]
games_per_opponent = 3
```
- Each variant plays **3 games** vs starter_agent
- Each variant plays **3 games** vs perfect_agent
- **Total per variant**: 6 games
- **Win rate target**: 60%+ (harder opponent now)

### Phase 3: Generations 31+
```python
opponents = [starter_agent, perfect_agent, self_previous_best]
games_per_opponent = 3
```
- **Total per variant**: 9 games
- **Win rate target**: 70%+ (continuous improvement)

## Computational Cost

### Per Generation

With default settings:
- Population: 30 variants
- Opponents: varies (1-3)
- Games per opponent: 3
- Game length: 500 steps

**Generation 1-15** (1 opponent):
```
30 variants × 1 opponent × 3 games = 90 games
Time: ~5-10 minutes
```

**Generation 16-30** (2 opponents):
```
30 variants × 2 opponents × 3 games = 180 games
Time: ~10-15 minutes
```

**Generation 31+** (3 opponents):
```
30 variants × 3 opponents × 3 games = 270 games
Time: ~15-20 minutes
```

### Full Training (30 generations)

```
Generation 1-15:  15 gen × 10 min  = 150 min (2.5 hours)
Generation 16-30: 15 gen × 15 min  = 225 min (3.75 hours)
Total: ~6-7 hours
```

## Why This Works

### 1. Direct Optimization
- **Metric**: Win rate (exactly what we care about!)
- **No surrogate loss**: No cross-entropy, MSE, etc.
- **Clear signal**: Win = good, Loss = bad

### 2. Robust to Noise
- Multiple games per evaluation (3-5)
- Random map seeds each game
- Elite selection filters out lucky wins

### 3. Exploration
- Random noise discovers unexpected strategies
- Not limited to expert demonstrations
- Can find better solutions than any training data

### 4. Scalability
- Each variant evaluated independently
- Easy to parallelize (future improvement)
- No gradient computation needed

## Monitoring Training

During training, you see:

```
Generation 15/50
--------------------------------------------------------------------------------
  Opponents: starter_agent
  Evaluating 30 individuals...
    Evaluated 10/30
    Evaluated 20/30
    Evaluated 30/30
  Best fitness: 0.833 (83.3% win rate)    ← Best variant this gen
  Avg fitness:  0.667 (66.7% win rate)    ← Population average
  *** NEW BEST! Win rate: 83.3% ***        ← Better than all previous!
```

**Key metrics**:
- **Best fitness**: Highest win rate in this generation
- **Avg fitness**: Population average (shows diversity)
- **NEW BEST**: When we exceed all previous generations

## Fitness Function Details

### Raw Fitness
```python
fitness = total_wins / total_games  # Range: [0.0, 1.0]
```

### Example Fitness Scores

| Win Record | Fitness |
|-----------|---------|
| 0/6 wins | 0.000 (worst) |
| 3/6 wins | 0.500 (average) |
| 6/6 wins | 1.000 (perfect) |

### Normalized Fitness (for update)

Before computing the update, fitness is normalized:

```python
if elite_fitness.std() > 0:
    elite_fitness = (elite_fitness - elite_fitness.mean()) / elite_fitness.std()
```

This ensures variants are compared relatively, not absolutely.

**Example**:
- Variant A: 0.67 win rate → normalized to +1.0 (best in elite)
- Variant B: 0.50 win rate → normalized to  0.0 (average)
- Variant C: 0.33 win rate → normalized to -1.0 (worst in elite)

## Comparison to Other Methods

### vs Supervised Learning (Imitation)

**Imitation**:
- Metric: Cross-entropy loss on expert actions
- Evaluation: Loss on validation set
- Problem: Loss ≠ win rate

**ES**:
- Metric: Win rate directly
- Evaluation: Play games
- Advantage: Optimizes what matters!

### vs Reinforcement Learning (PPO, DQN)

**RL**:
- Metric: Cumulative reward
- Evaluation: Estimated value function
- Problem: Complex, unstable gradients

**ES**:
- Metric: Win rate (simpler)
- Evaluation: Direct game outcomes
- Advantage: More stable, simpler

## Hyperparameter Effects

### Population Size

```python
population_size = 20   # Faster, less exploration
population_size = 30   # Balanced (recommended)
population_size = 50   # Slower, more exploration
```

**Trade-off**: More variants = better exploration but slower training

### Games Per Opponent

```python
games_per_opponent = 2   # Faster, noisier fitness
games_per_opponent = 3   # Balanced (recommended)
games_per_opponent = 5   # Slower, more reliable fitness
```

**Trade-off**: More games = more accurate fitness but slower

### Elite Fraction

```python
elite_frac = 0.1   # Top 10% only (aggressive)
elite_frac = 0.2   # Top 20% (recommended)
elite_frac = 0.3   # Top 30% (conservative)
```

**Trade-off**: Smaller fraction = faster improvement but less stable

## Example Training Run

**Generation 1** (vs starter_agent):
```
30 variants × 3 games = 90 games
Best: 60% win rate
Avg:  45% win rate
Time: 8 minutes
```

**Generation 10** (vs starter_agent):
```
30 variants × 3 games = 90 games
Best: 80% win rate    ← Significant improvement!
Avg:  65% win rate
Time: 8 minutes
```

**Generation 20** (vs starter + perfect):
```
30 variants × 2 opponents × 3 games = 180 games
Best: 55% win rate    ← Expected drop (harder opponent)
Avg:  40% win rate
Time: 15 minutes
```

**Generation 30** (vs starter + perfect):
```
30 variants × 2 opponents × 3 games = 180 games
Best: 70% win rate    ← Recovered and improved!
Avg:  55% win rate
Time: 15 minutes
```

## Why Random Seeds?

Each game uses a random seed:

```python
seed = np.random.randint(0, 100000)
```

**Prevents overfitting** to specific maps:
- Different planet positions each game
- Different comet patterns
- Different initial conditions

The agent must learn **general strategies**, not memorize specific maps!

## Summary

ES evaluation is simple but powerful:

1. ✅ **Create** 30 weight variations
2. ✅ **Play** 3-9 games per variation
3. ✅ **Measure** win rate as fitness
4. ✅ **Select** top 20% performers
5. ✅ **Update** weights toward winners
6. ✅ **Repeat** for 30-50 generations

**Result**: Agent evolves to maximize win rate directly! 🎯
