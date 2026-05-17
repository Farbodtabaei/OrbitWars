# Hardcoded Constraints Audit

## Issues Found

### 🔴 CRITICAL ISSUE #1: Threshold 40 in `get_valid_pairs`

**Location:** `agent_strategic.py` line 308

```python
if src_owner != player_id or src_ships < 40:
    continue
```

**Impact:** 
- ❌ NN can't even CONSIDER sources with < 40 ships
- ❌ Completely defeats threshold 1 improvements!
- ❌ Can't attack early (step 1-5) when planets have 10-30 ships
- ❌ This is why first move is at step 11 (waiting for 40 ships!)

**Solution:** Change to `src_ships < 1`

---

### 🟡 ISSUE #2: Hardcoded top_k=10

**Location:** `agent_strategic.py` line 406

```python
strategic_actions = select_top_pairs(network, obs, top_k=10)
```

**Impact:**
- ⚠️ Limits NN to considering only 10 attacks per turn
- ⚠️ With swarms, could attack 15-20 targets efficiently
- ⚠️ Arbitrary limit not learned by NN

**Solution:** Make adaptive based on available ships, or increase to 20

---

### 🟡 ISSUE #3: Hardcoded min_needed tolerance

**Location:** `agent_strategic.py` line 461

```python
if ships >= min_needed - 2:  # Allow small tolerance
```

**Impact:**
- ⚠️ Hardcoded -2 tolerance may be too conservative
- ⚠️ Could miss valid attacks
- ⚠️ Not learned by NN

**Solution:** Make tolerance adaptive or learned parameter

---

### 🟢 OK: Greedy allocation logic

**Location:** Lines 416, 443-444, 464

```python
source_availability = {p[0]: p[5] for p in planets if p[1] == player_id}
if available < min_needed:
    continue
source_availability[src_id] = available - ships
```

**Impact:** ✅ Good - enables swarms, no issues

---

## Priority Fixes

### 🔥 FIX NOW: Threshold 40

This is killing the agent's early game!

**Before:**
```python
if src_owner != player_id or src_ships < 40:
    continue
```

**After:**
```python
if src_owner != player_id or src_ships < 1:
    continue
```

**Expected improvement:**
- First move: Step 11 → Step 1-2
- Early game moves: 2 → 10+
- Overall aggression: Much higher

---

### 🔧 FIX RECOMMENDED: Increase top_k

**Before:**
```python
strategic_actions = select_top_pairs(network, obs, top_k=10)
```

**After:**
```python
strategic_actions = select_top_pairs(network, obs, top_k=20)
```

**Expected improvement:**
- Max attacks: 10 → 20 per turn
- Better exploitation of swarm capability
- More strategic options

---

### 🔧 FIX OPTIONAL: Adaptive tolerance

**Before:**
```python
if ships >= min_needed - 2:
```

**After:**
```python
# Adaptive tolerance based on available ships
tolerance = max(1, int(min_needed * 0.05))  # 5% tolerance
if ships >= min_needed - tolerance:
```

---

## Other Hardcoded Logic

### ✅ In `fleet_utils.py`:

```python
MAX_FLEET_SPEED = 6.0  # Game constant - OK
needed = target[5] + enemy_incoming - ally_incoming + 3  # +3 margin - reasonable
```

These are fine - they're either game constants or small reasonable margins.

---

## Impact Summary

| Issue | Severity | Impact on Performance | Fix Difficulty |
|-------|----------|----------------------|----------------|
| Threshold 40 | 🔴 CRITICAL | **Huge** - blocks early game entirely | Easy (1 line) |
| top_k=10 | 🟡 Medium | **Moderate** - limits swarm potential | Easy (1 line) |
| Tolerance -2 | 🟡 Low | **Small** - minor efficiency loss | Easy (1 line) |

---

## Before vs After Expected Performance

### Current (Threshold 40)
```
First move: Step 11
Early game (1-20): 2 moves
Total moves: 123
Win rate: 100% (but slow start)
```

### After Fix (Threshold 1)
```
First move: Step 1-2
Early game (1-20): 15-20 moves
Total moves: 180-250
Win rate: 100% (faster wins)
```

---

## Why This Matters for Training

**Current training:**
- NN learns strategies assuming threshold 40
- All training games have slow early phase
- NN never experiences aggressive early game

**After fix:**
- NN can learn ultra-early aggression
- Self-play will discover early-game strategies
- Much more diverse strategy space

**Recommendation:** Fix threshold 40 BEFORE starting self-play training!

---

## Action Items

1. ✅ Fix `get_valid_pairs` threshold: 40 → 1
2. ✅ Increase `top_k`: 10 → 20  
3. ✅ Rebuild submission with fixes
4. ✅ Test new behavior
5. ✅ Start self-play training with fixed agent

The gen 15 weights will immediately benefit from these fixes (no retraining needed for the fixes to work).
