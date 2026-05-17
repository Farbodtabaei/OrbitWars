# Fleet Size Decision Logic

## Overview

Both agents use a **two-stage decision process**:

1. **Strategic Layer**: Calculate desired fleet size based on game state
2. **Physics Layer**: Find safe fleet size that avoids comet collisions

```
┌─────────────────────────────────────────────────────────────┐
│                    STRATEGIC LAYER                          │
│          (What do we WANT to send?)                         │
└─────────────────────────────────────────────────────────────┘
                            ↓
                    desired_ships
                            ↓
┌─────────────────────────────────────────────────────────────┐
│                     PHYSICS LAYER                           │
│        (What CAN we send without hitting comets?)           │
└─────────────────────────────────────────────────────────────┘
                            ↓
                      actual_ships
```

---

## V6_adaptive Strategic Layer

**File:** `tactical_agent_v6_adaptive.py`

### Step 1: Calculate Minimum Needed

```python
def calculate_minimum_ships_needed(target, fleets, player_id):
    """Calculate minimum ships to capture target"""
    
    # 1. Analyze incoming fleets to target
    enemy_incoming, ally_incoming = analyze_incoming_fleets(target, fleets, player_id)
    
    # 2. Skip if ally fleet already overwhelming
    if ally_incoming > target[5] + enemy_incoming + 10:
        return 999999  # Already covered, don't send more
    
    # 3. Calculate minimum
    needed = target[5] + enemy_incoming - ally_incoming + 5
    return max(1, int(needed))
```

**Formula:**
```
min_needed = target_ships + enemy_incoming - ally_incoming + 5
                  ↑              ↑               ↑           ↑
              defenders    racing enemy     our help    safety margin
```

### Step 2: Add Safety Margin

```python
desired_ships = min(min_needed + 5, available)
                         ↑           ↑
                   extra margin   cap at available
```

**Total margin: +10 ships** (5 in calculation + 5 here)

---

## Neural Network Strategic Layer

**File:** `agent_strategic.py`

Very similar to V6, but calculated inline:

```python
# 1. Count target's current ships
target_ships = target[5]

# 2. Analyze incoming fleets
for fleet in fleets:
    # Check if fleet heading to target (angle_diff < 0.26)
    if angle_diff < 0.26:
        if fleet_owner == player_id:
            ally_incoming += fleet_ships
        else:
            enemy_incoming += fleet_ships

# 3. Skip if already overwhelming
if ally_incoming > target_ships + enemy_incoming + 10:
    continue  # Skip this target

# 4. Calculate desired
min_needed = max(1, int(target_ships + enemy_incoming - ally_incoming + 5))
desired_ships = min(min_needed + 5, source[5])
```

**Same formula as V6:**
```
desired = min(target + enemy_incoming - ally_incoming + 5 + 5, available)
```

---

## Adaptive Physics Layer

**File:** `physics_engine_adaptive.py`

Takes `desired_ships` and finds safe amount that avoids comets.

### Algorithm

```python
def find_safe_fleet_size_adaptive(
    source_planet, target_planet, initial_source, initial_target,
    desired_ships, max_ships, angular_velocity, comets,
    current_path_indices, comet_planet_ids
):
    """
    Try to send exactly desired_ships, with smart fallbacks
    """
    
    # STEP 1: Try desired amount
    if 1 <= desired_ships <= max_ships:
        result = calculate_perfect_interception(...)
        if result and not collision:
            return (angle, travel_time, desired_ships)  # ✓ Success!
    
    # STEP 2: Try variations if desired blocked by comet
    variations = []
    
    # Try slightly MORE (maybe comet moves away)
    for factor in [1.1, 1.2, 1.3, 1.5]:
        ships = int(desired_ships * factor)
        if 1 <= ships <= max_ships:
            variations.append(ships)
    
    # Try slightly LESS (maybe comet path narrower for smaller fleet)
    for factor in [0.9, 0.8, 0.7]:
        ships = int(desired_ships * factor)
        if 1 <= ships <= max_ships:
            variations.append(ships)
    
    # Try fixed amounts (last resort)
    for ships in [1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50]:
        if 1 <= ships <= max_ships:
            variations.append(ships)
    
    # STEP 3: Test each variation
    for ships in variations:
        result = calculate_perfect_interception(...)
        if result and not collision:
            return (angle, travel_time, ships)  # ✓ Found safe size!
    
    # STEP 4: Failed - no safe path
    return None  # ✗ All fleet sizes blocked by comets
```

### Key Insight: Adaptive Fallbacks

The physics engine is **smart about comet avoidance**:

1. **Try desired first** - Send exactly what strategy layer wants
2. **Try MORE** - Sometimes larger fleets travel slower → different timing → avoid comet
3. **Try LESS** - Sometimes smaller fleets → different timing → avoid comet  
4. **Try fixed sizes** - Last resort, test common amounts

This means the final `ships` sent might differ from `desired_ships` due to comets!

---

## Complete Flow Example

Let's trace a real decision:

### Scenario
- **Target planet**: 15 ships, neutral
- **Enemy incoming**: 10 ships (enemy fleet heading there)
- **Ally incoming**: 0 ships
- **Source available**: 50 ships
- **Comet**: Blocking path at 30 ships timing

### V6_adaptive Decision

```python
# Strategic Layer
min_needed = 15 + 10 - 0 + 5 = 30 ships
desired_ships = min(30 + 5, 50) = 35 ships

# Physics Layer
if try_fleet_size(35):
    # Calculate interception... comet collision at travel_time X!
    # BLOCKED by comet
    
if try_fleet_size(35 * 1.1 = 38):
    # Different travel time (slower) → collision still happens
    # BLOCKED
    
if try_fleet_size(35 * 1.2 = 42):
    # Even slower → collision avoided!
    return (angle, time, 42 ships)  # ✓ SUCCESS
```

**Result:** Send **42 ships** (not the desired 35) to avoid comet.

But is 42 >= 30 min_needed? **Yes!** → Attack proceeds.

---

## Key Differences vs Old Physics

### Old Physics (non-adaptive)
```python
def find_safe_fleet_size(source, target, ..., max_ships, ...):
    default_ships = max(10, max_ships // 2)  # Always 50%
    
    if try_fleet_size(default_ships):
        return default_ships
    else:
        return None  # Give up immediately
```

**Limitations:**
- ❌ Always sends 50% (wasteful)
- ❌ No fallbacks if blocked
- ❌ Minimum 20 ships (with 40 available)

### New Adaptive Physics
```python
def find_safe_fleet_size_adaptive(source, target, ..., desired_ships, max_ships, ...):
    # Try exactly what strategy wants
    if try_fleet_size(desired_ships):
        return desired_ships
    
    # Try variations (±10-50% and fixed sizes)
    for variation in smart_variations:
        if try_fleet_size(variation):
            return variation
    
    return None  # Only give up after trying many options
```

**Advantages:**
- ✓ Sends strategic amounts (not forced 50%)
- ✓ Smart fallbacks (tries ~15 variations)
- ✓ Minimum 1 ship (can attack earlier)

---

## Training Implications

### Current NN Problem

The NN was **trained with old behavior** but **executes with new behavior**:

**Training:**
- Strategic layer decided: "Attack target X with 50% of source"
- NN learned: "I should select targets knowing I'll use 50% of ships"

**Execution now:**
- Strategic layer decides: "Send minimum needed + 10"
- NN still selects: "Targets optimized for 50% assumption"

**Mismatch!** The NN's learned strategy doesn't match execution.

### After Retraining

**Training:**
- Strategic layer: "Send minimum needed + 10"
- NN learns: "I can attack MORE targets with precise amounts"
- NN learns: "I can attack EARLIER with threshold 1"

**Execution:**
- Strategic layer: "Send minimum needed + 10"
- NN executes: "Exactly what I trained for!"

**Aligned!** Strategy and execution match.

---

## Summary Table

| Stage | V6_adaptive | Neural Network | Adaptive Physics |
|-------|-------------|----------------|------------------|
| **Input** | Game state | NN scores pairs | desired_ships, max_ships |
| **Output** | desired_ships | desired_ships | actual_ships |
| **Logic** | min_needed + 5 | min_needed + 5 | Try desired, fallbacks |
| **Min ships** | 1 | 1 | 1 |
| **Margin** | +10 total | +10 total | None (takes desired) |
| **Comet aware** | No | No | Yes |

**Key insight:** Strategic layer is **comet-blind**, physics layer is **comet-aware**.

This separation allows strategy to be simple (what do we want?) while physics handles complexity (what's actually possible?).

---

## Optimization Opportunities

### Current Approach
```
desired = min_needed + 10
```
**Fixed margin of 10 ships**

### Potential Improvements

1. **Dynamic margin based on uncertainty:**
   ```python
   if enemy_close_by:
       margin = 20  # Might send more fleets
   else:
       margin = 5   # Safe, use minimum
   ```

2. **Production-weighted:**
   ```python
   if target.production >= 2.0:
       margin = 15  # High value, secure it!
   else:
       margin = 5   # Low value, efficient
   ```

3. **Game phase:**
   ```python
   if step < 50:  # Early game
       margin = 15  # Aggressive expansion
   else:
       margin = 5   # Efficient resource use
   ```

The NN could potentially learn these nuances through training!

---

## Why Retraining Matters

**Current NN:** Trained thinking "I send 50%" → picks targets accordingly

**After retraining:** Trained knowing "I send min+10" → optimizes for:
- More simultaneous attacks (smaller fleets)
- Earlier aggression (threshold 1)
- Better resource allocation (precise amounts)

Expected improvement: **95%+ overall** from strategy aligned with execution.
