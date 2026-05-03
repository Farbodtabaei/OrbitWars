"""
Debug script to see what the NN agent is doing.
"""

import os
import sys
import torch

repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'kaggle-environments'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent, Planet
from kaggle_environments.envs.orbit_wars.nn_models import StateEncoder, MultiHeadOrbitWarsAgent

# Load model
device = torch.device('cpu')
encoder = StateEncoder()
model = MultiHeadOrbitWarsAgent(hidden_dim=128).to(device)

model_path = os.path.join(repo_root, 'kaggle_environments', 'envs', 'orbit_wars', 'nn_agent_weights.pth')
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print("Model loaded successfully")

# Create environment
env = make('orbit_wars', configuration={'episodeSteps': 500, 'seed': 42}, debug=False)

# Manually step through first few turns
env.reset()
obs = env.state[0].observation

print(f"\n=== Turn 0 ===")
print(f"Player 0 planets: {[p for p in obs['planets'] if p[1] == 0]}")

# Try NN agent
player_id = 0
state_dict = encoder.encode(obs, player_id)

# Move to device
for key in state_dict:
    if isinstance(state_dict[key], torch.Tensor):
        state_dict[key] = state_dict[key].to(device)

with torch.no_grad():
    planet_logits, direction, ship_ratio = model(state_dict)

print(f"\nModel outputs:")
print(f"  Planet logits: {planet_logits[:5]}")  # First 5
print(f"  Planet probs: {torch.softmax(planet_logits, dim=0)[:5]}")
print(f"  Direction (sin, cos): {direction}")
print(f"  Ship ratio: {ship_ratio}")

# Decode
planet_idx = torch.argmax(planet_logits).item()
print(f"\n  Selected planet index: {planet_idx}")
print(f"  Total my planets: {len(state_dict['raw_my_planets'])}")

if planet_idx < len(state_dict['raw_my_planets']):
    selected_planet = state_dict['raw_my_planets'][planet_idx]
    print(f"  Selected planet: {selected_planet}")

    import math
    angle = math.atan2(direction[0].item(), direction[1].item())
    ships = int(selected_planet.ships * ship_ratio.item())

    print(f"  Decoded angle: {angle:.2f} radians ({math.degrees(angle):.1f} degrees)")
    print(f"  Decoded ships: {ships} (ratio={ship_ratio.item():.2f}, planet has {selected_planet.ships})")

    if ships >= 10 and ships <= selected_planet.ships:
        print(f"  ✓ Valid move!")
    else:
        print(f"  ✗ Invalid move - ships={ships}, need 10-{selected_planet.ships}")
else:
    print(f"  ✗ Invalid planet index!")

# Compare to starter_agent
print(f"\n=== Starter Agent Output ===")
starter_moves = starter_agent(obs)
print(f"Starter agent moves: {starter_moves}")
