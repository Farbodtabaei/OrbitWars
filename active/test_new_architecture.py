"""Test new 50-feature architecture"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from agent_strategic import StrategicNetwork, encode_game_state
from kaggle_environments import make
import torch

print("="*80)
print("TESTING NEW 50-FEATURE ARCHITECTURE")
print("="*80)
print()

# Create network
print("1. Creating network with 50 features...")
network = StrategicNetwork(hidden_size=64, verbose=True)
print()

# Test encoding
print("2. Testing feature encoding...")
env = make('orbit_wars', debug=False)
env.reset(num_agents=2)
obs = env.state[0]['observation']

pair_features, pair_indices = encode_game_state(obs)
print(f"   Generated {len(pair_features)} pairs")
if len(pair_features) > 0:
    print(f"   Feature shape: {pair_features.shape}")
    print(f"   Expected: (N, 50)")
    if pair_features.shape[1] == 50:
        print("   OK Feature count correct!")
    else:
        print(f"   ERROR ERROR: Expected 50 features, got {pair_features.shape[1]}")
        sys.exit(1)

    # Test first pair
    print()
    print("3. Analyzing first pair features:")
    first_features = pair_features[0]
    print(f"   Source planet [0:9]:       {first_features[0:9]}")
    print(f"   Target planet [9:18]:      {first_features[9:18]}")
    print(f"   Global state [18:23]:      {first_features[18:23]}")
    print(f"   Relative [23:28]:          {first_features[23:28]}")
    print(f"   Fleet dynamics [28:46]:    {first_features[28:46]}")
    print(f"   Constraints [46:50]:       {first_features[46:50]}")
    print()
    print("   Constraint features breakdown:")
    print(f"     [46] Affordability ratio: {first_features[46]:.3f}")
    print(f"     [47] Is executable:       {first_features[47]:.3f}")
    print(f"     [48] Available ships:     {first_features[48]:.3f}")
    print(f"     [49] Min needed:          {first_features[49]:.3f}")
    print()

# Test forward pass
print("4. Testing forward pass...")
pair_features_t = torch.FloatTensor(pair_features).unsqueeze(0)
with torch.no_grad():
    scores = network(pair_features_t)
print(f"   Output shape: {scores.shape}")
print(f"   Expected: (1, {len(pair_features)})")
if scores.shape == (1, len(pair_features)):
    print("   OK Forward pass successful!")
else:
    print(f"   ERROR ERROR: Expected shape (1, {len(pair_features)}), got {scores.shape}")
    sys.exit(1)

print()
print("="*80)
print("ALL TESTS PASSED!")
print("="*80)
print()
print("Architecture ready for training:")
print("  - 50 input features (46 base + 4 constraints)")
print("  - Constraint awareness: affordability, executability, coverage")
print("  - Compatible with mixed opponent training")
print()
