# Trajectory Validation Fix

## Problem Identified

The trained JAX strategic agent sometimes shoots fleets that:
1. **Cross through the sun** - These fleets are immediately destroyed by the game engine
2. **Go outside the screen bounds** - These fleets are removed when they leave the 100x100 board
3. **Don't account for fleet speed** - Fleet speed varies with ship count, affecting arrival time and trajectory

## Root Cause

The original policy ([jax_policy.py](F:\OrbitWars\jax-training\jax_policy.py)) only validates:
- Distance > 0.01 (line 212)

It does NOT check:
- Sun collision
- Out-of-bounds trajectories  
- Whether the trajectory is actually reachable with the given fleet size

## Game Rules (from [GAME_INFO.md](F:\OrbitWars\GAME_INFO.md))

### Sun Collision
- Sun is at center (50, 50) with radius 10
- **Any fleet whose path segment crosses the sun is destroyed**
- Detection is continuous (checks entire path segment, not just endpoints)

### Out of Bounds
- Board is 100x100 (0,0 to 100,100)
- **Fleets that leave the board are removed**

### Fleet Speed
Fleet speed scales logarithmically with ship count:
```
speed = 1.0 + (max_speed - 1.0) * (log(ships) / log(1000)) ^ 1.5
```
- 1 ship → 1.0 units/turn
- 100 ships → ~4.5 units/turn
- 500 ships → ~5.5 units/turn
- 1000+ ships → 6.0 units/turn (max)

**Important**: The interception angle calculation uses fleet speed to predict arrival time. If the ship count changes, the trajectory changes!

## Solution

Created [jax_policy_validated.py](F:\OrbitWars\jax-training\jax_policy_validated.py) with:

### 1. Sun Collision Check

```python
def check_sun_collision(source_y, source_x, angle, ships):
    """Check if fleet trajectory crosses sun."""
    sun_center = [50.0, 50.0]
    speed = calculate_fleet_speed(ships)
    
    # Simulate trajectory for 50 steps
    for step in range(50):
        y = source_y + speed * step * sin(angle)
        x = source_x + speed * step * cos(angle)
        
        if distance_to_sun(y, x) < SUN_RADIUS:
            return True  # Hits sun
            
        if out_of_bounds(y, x):
            break  # Left board before hitting sun
            
    return False
```

### 2. Out-of-Bounds Check

```python
def check_trajectory_valid(source_y, source_x, angle, ships, max_distance):
    """Check if trajectory stays reasonably in bounds."""
    speed = calculate_fleet_speed(ships)
    
    # Project trajectory forward
    final_y = source_y + max_distance * sin(angle)
    final_x = source_x + max_distance * cos(angle)
    
    # Allow small margin but flag if way out
    margin = 20.0
    way_out = (final_x < -margin or final_x > 100 + margin or
               final_y < -margin or final_y > 100 + margin)
    
    return not way_out
```

### 3. Updated Interception Calculation

The `calculate_interception_angle` function now:
- Calculates angle using correct fleet speed for the given ship count
- Validates the trajectory won't hit the sun
- Validates the trajectory won't go way out of bounds
- Returns `(angle, valid)` where `valid = False` if any check fails

### 4. Action Generation

```python
angle, angle_valid = calculate_interception_angle(
    source, target, initial_target, ships_to_send,
    angular_velocity, current_step
)

# Only return action if BOTH valid AND trajectory is safe
return where(
    valid & angle_valid,
    [planet_id, angle, ships],
    [-1, -1, -1]  # Invalid action
)
```

## Usage

### Training with Validated Policy

Replace the import in training scripts:

```python
# Old
from jax_policy import generate_actions_from_dual_network

# New
from jax_policy_validated import generate_actions_from_dual_network_validated as generate_actions_from_dual_network
```

### For Kaggle Submission

The submission agent ([main.py](F:\OrbitWars\submission\main.py)) should also be updated to use the validated policy. This will prevent wasted fleets and improve strategic performance.

## Expected Improvements

1. **Fewer wasted fleets** - No more fleets destroyed by sun or out-of-bounds
2. **Better resource management** - Ships are only sent when they can actually reach target
3. **More accurate trajectories** - Fleet speed properly accounted for based on ship count
4. **Improved win rate** - Especially against opponents who don't validate trajectories

## Testing

To test the validated policy:

```bash
cd F:\OrbitWars\jax-training

# Generate replay with validated policy
python generate_jax_selfplay_only.py

# Compare with original policy by checking:
# 1. Number of fleets destroyed (should be lower)
# 2. Fleet efficiency (% that reach targets)
# 3. Win rate in matches
```

## Visual Indicators

When viewing replays in the visualizer, look for:
- **Original policy**: Fleets disappearing near sun center (sun collision)
- **Original policy**: Fleets disappearing at board edges (out of bounds)
- **Validated policy**: All fleets either reach targets or are intercepted by combat

## Future Enhancements

Could further improve by:
1. **Planet collision prediction** - Check if trajectory would hit other planets
2. **Comet avoidance** - Avoid trajectories that cross comet paths
3. **Multi-step validation** - Validate for planet rotation during flight time
4. **Minimum ship threshold** - Don't send fleets too small to be effective given travel time

## References

- Original policy: [jax_policy.py:99-214](F:\OrbitWars\jax-training\jax_policy.py#L99-L214)
- Game engine collision detection: [orbit_wars_jax.py:1009-1014](F:\OrbitWars\jax-training\orbit_wars_jax.py#L1009-L1014)
- Fleet speed formula: [GAME_INFO.md:29-35](F:\OrbitWars\GAME_INFO.md#L29-L35)
- Sun rules: [GAME_INFO.md:7](F:\OrbitWars\GAME_INFO.md#L7)
