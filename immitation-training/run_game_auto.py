import logging
import sys
import random
import numpy as np

# 1. SILENCE HARMFUL AND NOISY DEPENDENCY LOGS
logging.getLogger("LiteLLM").setLevel(logging.ERROR)
logging.getLogger("litellm").setLevel(logging.ERROR)

# 2. SEED GLOBAL GENERATORS (Keep this to protect your map layout)
GLOBAL_SEED = 11

random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)

# Wipe residual memory modules
for key in list(sys.modules.keys()):
    if "kaggle_environments" in key or "imitation_training" in key:
        del sys.modules[key]

# 3. RUN CLEAN ENVIRONMENT NOW
from pathlib import Path
import json
from kaggle_environments import make
from main import agent
from random_agent import agent as random_agent

env = make('orbit_wars', configuration={'episodeSteps': 500}, debug=True)
obs = env.run([agent, random_agent])

# Save replay
replay_string = r"F:\OrbitWars\Replays\IMMITATION_TEST.json"
replay_path = Path(replay_string)

# This will now create the directory synchronously without any warnings
replay_path.parent.mkdir(parents=True, exist_ok=True)

print(f"Saving replay to {replay_path}...", flush=True)

# Dump JSON data
replay_data = env.toJSON()
with open(replay_path, 'w') as f:
    json.dump(replay_data, f, indent=2)

