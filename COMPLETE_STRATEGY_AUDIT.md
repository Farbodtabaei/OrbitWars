# Complete Strategy Audit - Impediments to Learning

## Executive Summary

**Critical Issues Found:** 3
**Medium Issues:** 4
**Minor Issues:** 2

Most concerning: **Execution logic overrides NN decisions** in multiple ways.

---

## 🔴 CRITICAL ISSUE #1: Skip Logic Overrides NN

**Location:** `agent_strategic.py` lines 443-444

```python
# Only attack if we have enough
if available < min_needed:
    continue  # Not enough ships - skip this target
```

**Problem:**
- NN says "attack target X" (ranked it highly)
- Execution says "nope, not enough ships"
- **NN never learns** this constraint because the attack is silently skipped
- Creates train/test mismatch

**Why it's bad for learning:**
- NN thinks attack happened (or should have)
- Reality: attack was blocked by execution logic
- NN can't learn to avoid these situations
- Gradient signal is corrupted

**Solution:**
Either:
1. **Pre-filter in `get_valid_pairs`**: Don't show NN pairs where `available < min_needed`
2. **Let NN learn**: Remove check and let NN learn consequences of insufficient ships
3. **Encode constraint**: Add `has_enough_ships` as a feature (binary flag)

---

## 🔴 CRITICAL ISSUE #2: Physics Failure Silently Skips

**Location:** `agent_strategic.py` lines 455-456

```python
if result is None:
    continue
```

**Problem:**
- NN says "attack target X"
- Physics engine says "comet in the way, can't send"
- Attack silently skipped
- **NN never learns** some targets are blocked by comets

**Why it's bad:**
- NN wastes "probability mass" on impossible moves
- Can't learn comet avoidance strategies
- Training is less efficient

**Solution:**
1. **Add comet risk to features**: Encode "is this path blocked?" in NN input
2. **Pre-filter**: Don't show NN pairs that are comet-blocked
3. **Penalty signal**: Actually try the move and let game reject it (NN sees failure)

---

## 🔴 CRITICAL ISSUE #3: Ally Coverage Check

**Location:** `fleet_utils.py` line 88

```python
if ally_incoming > target_ships + enemy_incoming + 10:
    return 999999
```

**Problem:**
- NN may rank this target highly
- Execution says "ally has it covered, skip"
- NN doesn't see this information during scoring!

**Why it's bad:**
- NN can't learn to avoid "already covered" targets
- Wastes computation scoring redundant moves
- Creates confusion in training signal

**Solution:**
Add to features: `ally_coverage_ratio = ally_incoming / (target_ships + enemy_incoming + 1)`

---

## 🟡 MEDIUM ISSUE #4: Hardcoded Safety Margins

**Locations:**
- `fleet_utils.py` line 92: `needed = ... + 3`
- `agent_strategic.py` line 461: `ships >= min_needed - 2`

**Problem:**
- NN can't learn optimal margins
- Fixed +3 margin may be too much or too little
- Fixed -2 tolerance is arbitrary

**Why it's medium:**
- Doesn't block learning
- But prevents NN from discovering optimal margins
- Reduces strategy space

**Solution:**
Make margins learnable:
```python
# Add to NN output
class StrategicNetwork(nn.Module):
    def __init__(self):
        self.scorer = ...
        self.margin_head = nn.Linear(hidden_size, 1)  # Learn margin
    
    def forward(self, x):
        score = self.scorer(x)
        margin = torch.sigmoid(self.margin_head(x)) * 10  # 0-10 margin
        return score, margin
```

---

## 🟡 MEDIUM ISSUE #5: Top-K Selection Limits Strategy Space

**Location:** `agent_strategic.py` line 406

```python
strategic_actions = select_top_pairs(network, obs, top_k=20)
```

**Problem:**
- NN scores 50+ pairs
- Only top 20 are executed
- **NN never learns** that only top-K matters
- May waste capacity distinguishing between rank 21 vs rank 50

**Why it's medium:**
- Top-K is reasonable constraint
- But arbitrary cutoff
- NN can't learn "how many attacks is optimal?"

**Solution:**
1. **Make K adaptive**: `top_k = min(20, available_ships // 10)`
2. **Let NN decide**: Add "execute this?" head (probability)
3. **Accept current**: This is reasonable, may not be worth fixing

---

## 🟡 MEDIUM ISSUE #6: Greedy Allocation Order

**Location:** `agent_strategic.py` lines 420-464

```python
for src_id, tgt_id in strategic_actions:
    # ... execute in order of NN score
    source_availability[src_id] -= ships
```

**Problem:**
- NN ranks pairs: [(A→X, 0.9), (A→Y, 0.8), (A→Z, 0.7)]
- Execution tries them in order
- If A→X uses all ships, A→Y and A→Z are skipped
- **NN doesn't know** this greedy behavior!

**Why it's medium:**
- NN thinks all 3 attacks happen
- Reality: only first one happens (depleted source)
- NN can't learn resource constraints

**Solution:**
Add features about resource constraints:
```python
# Per-pair features
available_ships_at_source / max_ships  # How full is source?
rank_in_source_attacks  # Is this the 1st, 2nd, 3rd attack from source?
```

---

## 🟡 MEDIUM ISSUE #7: Angle Threshold for Fleet Detection

**Location:** `fleet_utils.py` line 57

```python
if angle_diff < 0.26:  # Fleet heading to target
```

**Problem:**
- Hardcoded 0.26 radians (~15 degrees)
- Fleet 16 degrees off is ignored
- NN can't see or learn this constraint

**Why it's medium:**
- Reasonable heuristic
- But prevents learning "how close is close enough?"
- May miss edge cases

**Solution:**
- Make threshold adaptive: `0.26 * (1 + distance/100)`  (wider for far targets)
- Or encode actual angle in features: `angle_to_target` for each fleet

---

## 🟢 MINOR ISSUE #8: Distance Check

**Location:** Multiple places

```python
if distance < 1:
    continue
```

**Impact:** ✅ Reasonable - fleets very close are assumed at target

---

## 🟢 MINOR ISSUE #9: Max Fleet Speed Constant

**Location:** `fleet_utils.py` line 6

```python
MAX_FLEET_SPEED = 6.0
```

**Impact:** ✅ This is a game constant - correct to hardcode

---

## Summary Table

| Issue | Severity | Blocks Learning? | Fix Priority |
|-------|----------|------------------|--------------|
| Skip if not enough ships | 🔴 Critical | **YES** | HIGH |
| Physics failure skips | 🔴 Critical | **YES** | HIGH |
| Ally coverage check | 🔴 Critical | **YES** | HIGH |
| Hardcoded margins | 🟡 Medium | Partial | Medium |
| Top-K limit | 🟡 Medium | Partial | Low |
| Greedy allocation | 🟡 Medium | Partial | Medium |
| Angle threshold | 🟡 Medium | No | Low |
| Distance < 1 | 🟢 Minor | No | None |
| Fleet speed | 🟢 Minor | No | None |

---

## Recommended Fixes for Training

### HIGH PRIORITY (Fix before self-play)

**1. Add constraint awareness to features:**

```python
def encode_pair_features(src, tgt, global_state, player_id, fleets):
    # ... existing features ...
    
    # NEW: Constraint awareness features
    min_needed = calculate_minimum_ships_needed(src, tgt, fleets, player_id)
    available = src[5]
    
    constraint_features = [
        available / (min_needed + 1),  # Can we afford this? (>1 = yes)
        1.0 if available >= min_needed else 0.0,  # Binary: executable?
        min(available, 100) / 100.0,  # How many ships at source?
        min(min_needed, 100) / 100.0,  # How many needed?
    ]
    
    return all_features + constraint_features
```

**2. Pre-filter impossible moves:**

```python
def get_valid_pairs(obs):
    # ... existing code ...
    
    # Only return pairs where we have enough ships
    filtered_pairs = []
    for src_idx, tgt_idx, src, tgt in valid_pairs:
        min_needed = calculate_minimum_ships_needed(src, tgt, fleets, player_id)
        if src[5] >= min_needed:  # Only if we can afford it
            filtered_pairs.append((src_idx, tgt_idx, src, tgt))
    
    return filtered_pairs
```

**3. Add ally coverage to features:**

```python
# In encode_pair_features
enemy_incoming, ally_incoming = analyze_incoming_fleets_with_timing(...)
ally_coverage = ally_incoming / (tgt[5] + enemy_incoming + 1)
is_covered = 1.0 if ally_coverage > 1.5 else 0.0
```

---

### MEDIUM PRIORITY (Nice to have)

**4. Encode greedy allocation context:**

```python
# Track how many attacks already planned from this source
source_attack_count = {}
for src_id, tgt_id in strategic_actions:
    count = source_attack_count.get(src_id, 0)
    # Add to features: count / 10.0  (normalized)
    source_attack_count[src_id] = count + 1
```

---

## What to Fix NOW

**For immediate self-play training:**

1. ✅ **Keep threshold 1** (already fixed)
2. ✅ **Keep top_k=20** (already fixed)
3. ❌ **DON'T add features yet** (requires architecture change)

**Why:** The current architecture can still learn with these issues. The critical problems will show up as:
- Lower fitness (NN wastes effort on impossible moves)
- Slower convergence (confusion from skipped moves)
- But still functional!

**After gen 1 training completes:**
- Evaluate if performance is acceptable
- If stagnant, implement feature additions
- Retrain with enhanced features

---

## Long-term Recommendation

**Phase 1 (Now):** Train with current fixes
- Learn what's possible with existing architecture
- Establish baseline

**Phase 2 (If needed):** Add constraint features
- 4 new features (affordability, coverage, etc.)
- Total: 46 → 50 features
- Retrain from scratch

**Phase 3 (Advanced):** Learned margins
- Add margin prediction head
- More complex architecture
- Potential for superhuman play

---

## Conclusion

**Can we train now?** YES
- Current architecture is functional
- Will learn despite these issues
- Issues slow learning but don't block it

**Should we fix first?** OPTIONAL
- Fixes would help convergence
- But add complexity
- Start simple, iterate if needed

**Recommendation:** **Start self-play training now with current fixes**, monitor progress, add features if needed.
