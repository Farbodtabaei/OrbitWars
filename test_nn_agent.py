"""
Test script for neural network agent.
"""

import os
import sys

# Add kaggle-environments to path
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'kaggle-environments'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent, random_agent
from kaggle_environments.envs.orbit_wars.nn_agent import nn_agent

if __name__ == '__main__':
    print("Testing NN Agent vs starter_agent...")

    env = make('orbit_wars', configuration={
        'episodeSteps': 500,
        'seed': 42
    }, debug=True)

    steps = env.run([nn_agent, starter_agent])

    # Print results
    print(f"\nTotal steps: {len(steps)}")

    final_obs = steps[-1][0].observation
    my_score = sum(p[5] for p in final_obs['planets'] if p[1] == 0)
    my_score += sum(f[6] for f in final_obs['fleets'] if f[1] == 0)

    enemy_score = sum(p[5] for p in final_obs['planets'] if p[1] == 1)
    enemy_score += sum(f[6] for f in final_obs['fleets'] if f[1] == 1)

    print(f"NN Agent score: {my_score}")
    print(f"starter_agent score: {enemy_score}")

    if my_score > enemy_score:
        print("NN Agent WINS!")
    elif my_score < enemy_score:
        print("starter_agent wins")
    else:
        print("Draw")

    # Generate replay
    out = env.render(mode="html", width=800, height=600)
    with open("nn_agent_replay.html", "w") as f:
        f.write(out)
    print("\nReplay saved to nn_agent_replay.html")
