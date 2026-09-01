"""
Checks whether CANDIDATE_HORIZON=60 is sufficient to reach realistic
distances at realistic fleet speeds, across a range of ship counts.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp
from training.config import MAX_DISTANCE, CANDIDATE_HORIZON

for ships in [1, 5, 10, 20, 50, 100, 200, 500]:
    fleet_speed = 1.0 + 5.0 * (jnp.log(jnp.maximum(float(ships), 1.0)) / jnp.log(1000.0)) ** 1.5
    max_reachable_dist = float(fleet_speed) * CANDIDATE_HORIZON
    print(f"ships={ships:4d}  speed={float(fleet_speed):.3f}  "
          f"max reachable in {CANDIDATE_HORIZON} steps={max_reachable_dist:.1f}  "
          f"(board MAX_DISTANCE={MAX_DISTANCE})")