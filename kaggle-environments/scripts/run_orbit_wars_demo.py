import os
import sys

# Ensure the repository root is on sys.path so the local `kaggle_environments`
# package can be imported when running the script from the `kaggle-environments` folder.
# The package `kaggle_environments` lives inside this folder (`kaggle-environments/kaggle_environments`).
# Add the `kaggle-environments` folder (one level up) to sys.path so the local package can be imported.
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import random_agent, starter_agent, my_agent, starter_agent_v2

if __name__ == '__main__':
    env = make('orbit_wars', configuration={'episodeSteps':500, 'cometSpeed':4, 'shipSpeed':6}, debug=True)
    steps = env.run([starter_agent, starter_agent_v2])
    # Print captured agent logs stored in the environment for debugging.
    import pprint
    pprint.pprint(env.logs)
    print('Ran env; total steps:', len(steps))
    print('Last step observation (agent 0):')
    print(steps[-1][0].observation)

# 1. Generate the HTML visualization
out = env.render(mode="html", width=800, height=600)

# 2. Save it to a file
with open("replay.html", "w") as f:
    f.write(out)

print("Visualization saved to replay.html. Open this file in your browser!")
