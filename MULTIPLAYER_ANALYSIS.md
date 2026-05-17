# Multi-Player Training Analysis

## Current Situation

**Training:** 1v1 (NN vs 1 opponent)
**Competition:** 1v1, 1v2, or 1v3 (2-4 players total)

## Key Differences: 2-Player vs 4-Player

### Strategic Differences

| Aspect | 2-Player (1v1) | 4-Player (1v3) |
|--------|----------------|----------------|
| **Enemies** | 1 enemy (fight one front) | 3 enemies (multi-front war) |
| **Enemy focus** | All enemy attention on YOU | Enemies fight each other too |
| **Expansion** | Race opponent to neutrals | Fight 3 opponents for neutrals |
| **Alliances** | N/A | Implicit (weakest player = ally of opportunity) |
| **Target priority** | Attack enemy planets | Attack ALL non-friendly (2 enemy colors) |
| **Resource split** | 50% vs 50% total ships | 25% vs 25% vs 25% vs 25% |
| **Win condition** | Beat 1 opponent | Beat 3 opponents OR survive until others eliminate each other |

### Tactical Differences

**1v1 Strategy:**
```python
# Simple: enemy vs me
enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
# Attack enemy, defend from enemy
```

**1v3 Strategy:**
```python
# Complex: track EACH enemy separately
enemy_0_planets = [p for p in planets if p[1] == 1]
enemy_1_planets = [p for p in planets if p[1] == 2]
enemy_2_planets = [p for p in planets if p[1] == 3]

# Different strategies:
# - Attack weakest enemy first (eliminate early)
# - Attack strongest enemy (prevent domination)
# - Let enemies fight, expand into neutrals
# - Form implicit alliance with weakest
```

### Current NN Limitations

**What NN sees (our features):**
```python
global_state = [
    step / EPISODE_STEPS,
    len(my_planets) / 25.0,
    len(enemy_planets) / 25.0,  # ← Treats ALL enemies as ONE
    sum(p[5] for p in my_planets) / 12500.0,
    sum(p[5] for p in enemy_planets) / 12500.0  # ← Aggregates all enemies
]
```

**Problem:** NN doesn't distinguish between enemies!
- Can't identify "weak enemy to eliminate"
- Can't track "which enemy is winning"
- Can't exploit "enemies fighting each other"

---

## Impact Assessment

### Best Case Scenario
NN trained on 1v1 transfers well to 1v3:
- Basic tactics work (swarm, timing, greedy allocation)
- Treats 3 enemies as "one big enemy"
- Wins through superior execution

**Likelihood:** 40-60% win rate in 4-player

### Worst Case Scenario
NN trained on 1v1 fails in 1v3:
- Overcommits to one enemy while others expand
- Can't identify weakest enemy to eliminate
- Dies to coordinated attacks (accidental "teaming")

**Likelihood:** 0-25% win rate in 4-player

---

## Solutions

### Option 1: Add 4-Player Training (RECOMMENDED)

**Modify training loop:**
```python
# 50% of games: 1v1 (current)
# 50% of games: 1v3 (4-player)

for generation in range(num_generations):
    # Half population trains 1v1
    for i in range(population_size // 2):
        fitness_1v1 = evaluate_2player(individual)
    
    # Half population trains 1v3
    for i in range(population_size // 2):
        fitness_1v3 = evaluate_4player(individual, [opp1, opp2, opp3])
    
    # Combine fitness (weighted average)
    fitness = 0.5 * fitness_1v1 + 0.5 * fitness_1v3
```

**Pros:**
- ✅ NN learns both scenarios
- ✅ No architecture changes needed
- ✅ Weighted fitness ensures both skills

**Cons:**
- ❌ 2x training time (750 games → 1500 games per gen)
- ❌ More complex training setup

---

### Option 2: Enhanced Features (Track Multiple Enemies)

**Add enemy-specific features:**
```python
# Current: 5 global features
# New: 5 global + 9 per-enemy features

def encode_game_state_multiplayer(obs):
    # Global [5]
    global_state = [step, my_planet_count, total_enemy_planets, my_ships, enemy_ships]
    
    # Per-enemy [9 each, up to 3 enemies]
    for enemy_id in [1, 2, 3]:
        enemy_planets = [p for p in planets if p[1] == enemy_id]
        enemy_features = [
            len(enemy_planets) / 25.0,
            sum(p[5] for p in enemy_planets) / 12500.0,
            avg_distance_to_me,
            is_closest_enemy,  # Boolean
            # ... 5 more features
        ]
        global_state.extend(enemy_features)
    
    # Total: 5 + 9*3 = 32 global features (was 5)
```

**Pros:**
- ✅ NN can distinguish enemies
- ✅ Can learn "attack weakest" strategy

**Cons:**
- ❌ Architecture change (32 features instead of 5)
- ❌ Retrain from scratch
- ❌ Harder to learn (more complex)

---

### Option 3: Train Only on 4-Player (Simpler)

**Replace 1v1 with 1v3:**
```python
# All training in 4-player mode
for generation in range(num_generations):
    fitness = evaluate_4player(individual, [opp1, opp2, opp3])
```

**Pros:**
- ✅ Directly optimizes for competition format
- ✅ Simpler than mixed training

**Cons:**
- ❌ Loses 1v1 scenarios (if competition has those)
- ❌ Training might be noisier (more randomness with 4 players)

---

### Option 4: Test Current NN First (NO CHANGES)

**Hypothesis:** Current NN might already work in 4-player
- Basic tactics (swarm, timing) are universal
- Treating "all enemies as one" might be good enough
- Superior execution beats mediocre multi-enemy strategy

**Test:**
- Run 20 games: NN vs 3x V6_adaptive
- If win rate > 40%: Current approach is fine
- If win rate < 25%: Need multi-player training

---

## My Recommendation

**Step 1: TEST FIRST**
Run current NN in 20x 4-player games to establish baseline.

**Step 2a: If NN > 40% win rate**
→ Current training is sufficient, just document the capability

**Step 2b: If NN < 25% win rate**
→ Implement **Option 1 (Mixed Training)**: 50% 1v1, 50% 1v3

**Why Option 1:**
- Covers both competition formats (1v1 and 1v3)
- No architecture changes (easier)
- Proven approach (AlphaGo trained on varied opponents)

---

## Training Configuration (If Option 1)

```python
def train_generalized_multiplayer(
    num_generations=50,
    population_size=50,
    games_per_opponent=5,
    multiplayer_ratio=0.5,  # 50% 4-player games
    num_workers=31
):
    """
    Train with mixed 1v1 and 1v3 games
    """
    
    opponents_2p = [v6_adaptive, economic]
    opponents_4p = [v6_adaptive, v6_adaptive, economic]
    
    for generation in range(num_generations):
        # Evaluate population
        for individual in population:
            # 1v1 fitness
            fitness_2p = 0
            for opp in opponents_2p:
                for _ in range(games_per_opponent):
                    result = run_2player_game(individual, opp)
                    fitness_2p += result
            
            # 1v3 fitness
            fitness_4p = 0
            for _ in range(games_per_opponent):
                result = run_4player_game(individual, opponents_4p)
                fitness_4p += result
            
            # Combined fitness
            total_2p_games = len(opponents_2p) * games_per_opponent
            total_4p_games = games_per_opponent
            
            fitness = (
                (1 - multiplayer_ratio) * (fitness_2p / total_2p_games) +
                multiplayer_ratio * (fitness_4p / total_4p_games)
            )
```

**Total games per generation:**
- 2-player: 50 individuals × 2 opponents × 5 games = 500 games
- 4-player: 50 individuals × 1 game × 5 games = 250 games  
- **Total: 750 games** (same as current!)

---

## Expected Results

**After mixed training (Option 1):**
- 1v1 performance: 90-100% (similar to current)
- 1v3 performance: 60-80% (learns multi-enemy tactics)
- Overall: Well-rounded agent for any competition format

**Training time:** ~5-6 min/gen (same as current, just different opponent counts)

---

## Competition Rules (TO VERIFY)

**IMPORTANT:** Check actual Orbit Wars competition rules:
1. How many players per game? (2, 3, or 4?)
2. Is it always same format, or varies?
3. Scoring: Winner-takes-all, or ranked (1st=3pts, 2nd=2pts, etc)?

If competition is ONLY 1v1 → Current training is perfect
If competition includes 1v3 → Need multi-player training
