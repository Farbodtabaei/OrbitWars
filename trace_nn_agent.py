"""
Trace NN agent through a full game to see what moves it makes.
"""

import os
import sys

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'kaggle-environments'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent
from kaggle_environments.envs.orbit_wars.nn_agent import nn_agent

# Wrapper to trace moves
move_count = 0

def traced_nn_agent(obs):
    global move_count
    move_count += 1
    moves = nn_agent(obs)

    step = obs.get("step", 0)
    player = obs.get("player", 0)
    my_planets = [p for p in obs.get("planets", []) if p[1] == player]
    my_ships = sum(p[5] for p in my_planets)

    if step < 20 or step % 50 == 0:  # Print first 20 steps and every 50th step
        print(f"Step {step}: {len(my_planets)} planets, {my_ships} ships, moves={moves}")

    return moves

# Run game
env = make('orbit_wars', configuration={'episodeSteps': 500, 'seed': 42}, debug=False)
steps = env.run([traced_nn_agent, starter_agent])

print(f"\nTotal move calls: {move_count}")
print(f"Total game steps: {len(steps)}")

final_obs = steps[-1][0].observation
my_score = sum(p[5] for p in final_obs['planets'] if p[1] == 0)
my_score += sum(f[6] for f in final_obs['fleets'] if f[1] == 0)

enemy_score = sum(p[5] for p in final_obs['planets'] if p[1] == 1)
enemy_score += sum(f[6] for f in final_obs['fleets'] if f[1] == 1)

print(f"\nFinal score: NN={my_score}, Starter={enemy_score}")
