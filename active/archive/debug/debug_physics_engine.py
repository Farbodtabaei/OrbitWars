"""
Debug why find_safe_fleet_size returns None
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from physics_engine import find_safe_fleet_size
import math

seed = 42
env = make('orbit_wars', configuration={'seed': seed}, debug=False)
env.reset()

# Try to send a fleet at step 1
for step in [1, 4, 10]:
    # Manually step to desired step
    env.reset()
    for i in range(step):
        env.step([[], []])

    obs = env.state[0]['observation']
    planets = obs['planets']
    initial_planets = obs['initial_planets']
    angular_velocity = obs['angular_velocity']
    comets = obs['comets']
    comet_planet_ids = obs['comet_planet_ids']
    current_path_indices = [group['path_index'] for group in comets]
    initial_by_id = {p[0]: p for p in initial_planets}

    my_planets = [p for p in planets if p[1] == 0]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

    if len(my_planets) == 0 or len(neutral_planets) == 0:
        continue

    source = my_planets[0]

    # Find nearest neutral
    src_x, src_y = source[2], source[3]
    nearest_target = None
    min_dist = float('inf')

    for target in neutral_planets:
        tgt_x, tgt_y = target[2], target[3]
        dx = tgt_x - src_x
        dy = tgt_y - src_y
        dist = math.sqrt(dx*dx + dy*dy)

        if dist < min_dist:
            min_dist = dist
            nearest_target = target

    initial_source = initial_by_id.get(source[0], source)
    initial_target = initial_by_id.get(nearest_target[0], nearest_target)

    print(f"Step {step}: source has {source[5]:.0f} ships, target at dist {min_dist:.1f}")

    result = find_safe_fleet_size(
        source, nearest_target, initial_source, initial_target,
        source[5], angular_velocity, comets, current_path_indices,
        comet_planet_ids
    )

    if result:
        angle, travel_time, ships = result
        print(f"  -> SUCCESS: Can send {ships} ships")
    else:
        print(f"  -> FAILED: find_safe_fleet_size returned None")
        print(f"     Checking why...")

        # Check if comet blocking
        print(f"     Comet planets: {comet_planet_ids}")
        print(f"     Number of comets: {len(comets)}")
