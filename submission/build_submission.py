"""
Build submission by combining physics_engine.py and agent_strategic.py
"""

print("Building submission package...")

# Read physics engine (everything except the test at the end)
with open('../active/physics_engine.py', 'r') as f:
    physics_lines = f.readlines()

# Find where the agent function starts in physics_engine (we don't want that)
physics_code = []
for i, line in enumerate(physics_lines):
    if line.strip().startswith('def agent(obs):'):
        break
    physics_code.append(line)

# Read agent_strategic for the NN parts
with open('../active/agent_strategic.py', 'r') as f:
    strategic_lines = f.readlines()

# Write new main.py
with open('main.py', 'w') as f:
    # Header
    f.write('"""\n')
    f.write('Orbit Wars - Strategic Neural Network Agent\n')
    f.write('Submission for Kaggle Competition\n')
    f.write('\n')
    f.write('Hybrid: NN for strategy, perfect physics for execution\n')
    f.write('"""\n')
    f.write('import torch\n')
    f.write('import torch.nn as nn\n')
    f.write('import numpy as np\n')
    f.write('import math\n')
    f.write('import os\n')
    f.write('\n\n')

    # Physics engine
    f.write('# ' + '='*76 + '\n')
    f.write('# PHYSICS ENGINE - Perfect Interception with Sun/Comet Avoidance\n')
    f.write('# ' + '='*76 + '\n\n')

    # Skip imports and docstring from physics_engine, start from constants
    writing = False
    for line in physics_code:
        if line.startswith('# Constants') or line.startswith('BOARD_SIZE'):
            writing = True
        if writing and not line.strip().startswith('import '):
            f.write(line)

    f.write('\n\n')

    # Neural network from agent_strategic
    f.write('# ' + '='*76 + '\n')
    f.write('# NEURAL NETWORK - Strategic Target Selection\n')
    f.write('# ' + '='*76 + '\n\n')

    # Find and write StrategicNetwork class and all helper functions
    writing = False
    skip_main = False
    for i, line in enumerate(strategic_lines):
        # Skip imports at top
        if i < 30 and (line.startswith('import ') or line.startswith('from ') or line.startswith('sys.path')):
            continue
        # Skip docstring at top
        if i < 10 and line.strip().startswith('"""'):
            continue
        # Skip constants (already in physics)
        if line.startswith('BOARD_SIZE') or line.startswith('CENTER') or line.startswith('MAX_FLEET_SPEED') or line.startswith('EPISODE_STEPS'):
            continue
        # Start writing from class definition
        if 'class StrategicNetwork' in line:
            writing = True
        # Stop at if __name__
        if line.startswith('if __name__'):
            skip_main = True
            break
        if writing and not skip_main:
            f.write(line)

    # Add agent function wrapper
    f.write('\n\n')
    f.write('# ' + '='*76 + '\n')
    f.write('# AGENT FUNCTION - Required for Kaggle Submission\n')
    f.write('# ' + '='*76 + '\n\n')
    f.write('_network = None\n\n')
    f.write('def _load_network():\n')
    f.write('    """Load network weights"""\n')
    f.write('    global _network\n')
    f.write('    if _network is None:\n')
    f.write('        _network = StrategicNetwork(hidden_size=64)\n')
    f.write('        weight_paths = ["strategic_best.pth", "./strategic_best.pth"]\n')
    f.write('        for path in weight_paths:\n')
    f.write('            try:\n')
    f.write('                if os.path.exists(path):\n')
    f.write('                    _network.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))\n')
    f.write('                    break\n')
    f.write('            except:\n')
    f.write('                pass\n')
    f.write('        _network.eval()\n')
    f.write('    return _network\n\n\n')
    f.write('def agent(obs):\n')
    f.write('    """Main agent function for Kaggle"""\n')
    f.write('    try:\n')
    f.write('        network = _load_network()\n')
    f.write('        planets = obs.get("planets", [])\n')
    f.write('        initial_planets = obs.get("initial_planets", [])\n')
    f.write('        angular_velocity = obs.get("angular_velocity", 0.03)\n')
    f.write('        comet_planet_ids = obs.get("comet_planet_ids", [])\n')
    f.write('        comets = obs.get("comets", [])\n\n')
    f.write('        strategic_actions = select_top_pairs(network, obs, top_k=10)\n\n')
    f.write('        if not strategic_actions:\n')
    f.write('            return []\n\n')
    f.write('        planet_by_id = {p[0]: p for p in planets}\n')
    f.write('        initial_by_id = {p[0]: p for p in initial_planets}\n')
    f.write('        current_path_indices = [group["path_index"] for group in comets]\n\n')
    f.write('        moves = []\n\n')
    f.write('        for src_id, tgt_id in strategic_actions:\n')
    f.write('            if src_id not in planet_by_id or tgt_id not in planet_by_id:\n')
    f.write('                continue\n\n')
    f.write('            source = planet_by_id[src_id]\n')
    f.write('            target = planet_by_id[tgt_id]\n\n')
    f.write('            if source[5] < 40:\n')
    f.write('                continue\n\n')
    f.write('            initial_source = initial_by_id.get(src_id, source)\n')
    f.write('            initial_target = initial_by_id.get(tgt_id, target)\n\n')
    f.write('            result = find_safe_fleet_size(\n')
    f.write('                source, target, initial_source, initial_target,\n')
    f.write('                source[5], angular_velocity, comets, current_path_indices,\n')
    f.write('                comet_planet_ids\n')
    f.write('            )\n\n')
    f.write('            if result is None:\n')
    f.write('                continue\n\n')
    f.write('            angle, _, ships = result\n')
    f.write('            moves.append([src_id, angle, ships])\n\n')
    f.write('            planet_by_id[src_id] = list(source)\n')
    f.write('            planet_by_id[src_id][5] -= ships\n\n')
    f.write('        return moves\n\n')
    f.write('    except Exception:\n')
    f.write('        return []\n')

print("OK - main.py created")
print("Building submission.tar.gz...")

import subprocess
subprocess.run(['tar', '-czf', 'submission.tar.gz', 'main.py', 'strategic_best.pth'], check=True)

print("OK - submission.tar.gz created")
print("\nDone! Submit with:")
print('  kaggle competitions submit orbit-wars -f submission.tar.gz -m "Strategic NN + Perfect Physics"')
