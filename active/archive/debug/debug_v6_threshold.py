"""
Debug why V6 moves at step 4 when threshold is 15
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make

seed = 42
env = make('orbit_wars', configuration={'seed': seed}, debug=False)

# Get initial state
env.reset()
initial_state = env.state[0]
initial_obs = initial_state['observation']

print("Initial state (step 0):")
print(f"  Player 0 starting planet:")
my_planets = [p for p in initial_obs['planets'] if p[1] == 0]
for p in my_planets:
    print(f"    Planet {p[0]}: {p[5]} ships, production {p[6]}")

print()
print("Ship accumulation per turn:")
for step in range(20):
    ships = 10 + step * my_planets[0][6]
    print(f"  Step {step:2d}: {ships:.1f} ships (threshold 15 reached at step {max(0, int((15 - 10) / my_planets[0][6]))})")
    if ships >= 15:
        print(f"    → V6 should move at step {step}")
        break
