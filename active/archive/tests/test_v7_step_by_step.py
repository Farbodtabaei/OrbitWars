"""
Step-by-step debug of V7's first move
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make

# Manually inline V7 logic with debug prints
def v7_debug(obs):
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])

    my_planet_count = len([p for p in planets if p[1] == player_id])
    threshold = 13

    my_planets_all = [p for p in planets if p[1] == player_id]
    my_planets_ready = [p for p in planets if p[1] == player_id and p[5] >= threshold]

    step = obs.get('step', 0)

    if len(my_planets_all) > 0:
        print(f"Step {step}: planet_count={my_planet_count}, ships={my_planets_all[0][5]:.0f}, threshold={threshold}, ready_planets={len(my_planets_ready)}")

        if len(my_planets_ready) == 0:
            print(f"  ->No planets with >={threshold} ships")
            return []

        if my_planet_count >= 4:
            print(f"  ->Not in early expansion (planet_count >= 4)")
            return []

        print(f"  ->Should move! (planet_count < 4, ships >= threshold)")

    return []

seed = 42
env = make('orbit_wars', configuration={'seed': seed}, debug=False)

def passive(obs):
    return []

# Run just first 15 steps
env.reset()
for step in range(15):
    v7_debug(env.state[0]['observation'])
    env.step([[], []])
