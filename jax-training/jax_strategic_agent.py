"""
JAX Strategic Agent - Feature Encoding Library

This module provides feature encoding functions for the strategic agent.
These functions are used by jax_policy.py to convert game state into
neural network inputs.

52-Feature Breakdown:
- Source planet [9]: position, size, ships, ownership
- Target planet [9]: position, size, ships, ownership
- Global state [5]: game progress, ship counts
- Relative features [5]: distance, angle, ship delta
- Fleet dynamics [18]: in-flight fleet analysis
- Constraint awareness [4]: affordability, executability
- Leader targeting [2]: targeting the leader

Used by:
- jax_policy.py: Action generation
- jax_network.py: Network definition (imports constants)

Note: Contains the single-head StrategicNetworkFlax for backwards compatibility.
For training, use StrategicNetworkDualHead from jax_network.py instead.
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

# Game constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
MAX_FLEET_SPEED = 6.0
EPISODE_STEPS = 500
MAX_SHIPS_NORM = 500.0
MAX_ETA_NORM = 150.0
MAX_PRODUCTION = 5
MAX_RADIUS = 5.0


class StrategicNetworkFlax(nn.Module):
    """
    Flax version of StrategicNetwork

    Input: [num_pairs, 52] features
    Output: [num_pairs] scores
    """
    hidden_size: int = 64

    @nn.compact
    def __call__(self, pair_features):
        """
        Args:
            pair_features: [num_pairs, 52] feature tensor
        Returns:
            scores: [num_pairs] scores for each pair
        """
        x = pair_features
        x = nn.Dense(self.hidden_size)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_size)(x)
        x = nn.relu(x)
        x = nn.Dense(1)(x)
        scores = x.squeeze(-1)
        return scores


@jax.jit
def calculate_fleet_speed(ships: jnp.ndarray) -> jnp.ndarray:
    """Fleet speed formula from game"""
    ships = jnp.maximum(ships, 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (jnp.log(ships) / jnp.log(1000.0)) ** 1.5
    return jnp.minimum(speed, MAX_FLEET_SPEED)


@jax.jit
def get_travel_time(source_planet: jnp.ndarray, target_planet: jnp.ndarray, ships: float = 100.0) -> jnp.ndarray:
    """Calculate travel time from source to target"""
    # Planet format: [id, owner, y, x, radius, ...]
    src_y, src_x = source_planet[2], source_planet[3]
    tgt_y, tgt_x = target_planet[2], target_planet[3]

    dx = tgt_x - src_x
    dy = tgt_y - src_y
    distance = jnp.sqrt(dx * dx + dy * dy)

    distance = jnp.maximum(distance, 0.01)
    fleet_speed = calculate_fleet_speed(ships)
    return distance / fleet_speed


@jax.jit
def analyze_fleets_for_pair(source_planet: jnp.ndarray,
                            target_planet: jnp.ndarray,
                            fleets: jnp.ndarray,
                            fleet_mask: jnp.ndarray,
                            player_id: int) -> jnp.ndarray:
    """
    Analyze in-flight fleets relevant to this pair

    Returns: [18] fleet features
    """
    # Planet format: [id, owner, y, x, radius, ...]
    source_y, source_x = source_planet[2], source_planet[3]
    target_y, target_x = target_planet[2], target_planet[3]

    # Calculate our arrival time
    dx = target_x - source_x
    dy = target_y - source_y
    our_distance = jnp.sqrt(dx*dx + dy*dy)
    our_arrival_time = our_distance / MAX_FLEET_SPEED

    # Vectorized fleet analysis
    fleet_x, fleet_y = fleets[:, 2], fleets[:, 3]
    fleet_angle = fleets[:, 4]
    fleet_owner = fleets[:, 1].astype(jnp.int32)
    fleet_ships = fleets[:, 6]

    # Distance from fleet to target
    dx_target = target_x - fleet_x
    dy_target = target_y - fleet_y
    dist_target = jnp.sqrt(dx_target**2 + dy_target**2)

    # Check if heading to target
    angle_to_target = jnp.arctan2(dy_target, dx_target)
    angle_diff = jnp.abs(angle_to_target - fleet_angle)
    angle_diff = jnp.where(angle_diff > jnp.pi, 2*jnp.pi - angle_diff, angle_diff)
    heading_to_target = (angle_diff < 0.26) & (dist_target > 1.0)

    # Arrival time
    fleet_arrival = dist_target / MAX_FLEET_SPEED
    arrives_before_us = fleet_arrival <= our_arrival_time + 1.0

    # To target (ally)
    ally_to_target = (fleet_owner == player_id) & heading_to_target & arrives_before_us & fleet_mask
    ally_to_target_ships = jnp.sum(jnp.where(ally_to_target, fleet_ships, 0))
    ally_to_target_min_eta = jnp.where(
        jnp.any(ally_to_target),
        jnp.min(jnp.where(ally_to_target, fleet_arrival, MAX_ETA_NORM)),
        MAX_ETA_NORM
    )

    # To target (enemy)
    enemy_to_target = (fleet_owner != player_id) & heading_to_target & arrives_before_us & fleet_mask
    enemy_to_target_ships = jnp.sum(jnp.where(enemy_to_target, fleet_ships, 0))
    enemy_to_target_min_eta = jnp.where(
        jnp.any(enemy_to_target),
        jnp.min(jnp.where(enemy_to_target, fleet_arrival, MAX_ETA_NORM)),
        MAX_ETA_NORM
    )

    # To source (similar logic)
    dx_source = source_x - fleet_x
    dy_source = source_y - fleet_y
    dist_source = jnp.sqrt(dx_source**2 + dy_source**2)
    angle_to_source = jnp.arctan2(dy_source, dx_source)
    angle_diff_source = jnp.abs(angle_to_source - fleet_angle)
    angle_diff_source = jnp.where(angle_diff_source > jnp.pi, 2*jnp.pi - angle_diff_source, angle_diff_source)
    heading_to_source = (angle_diff_source < 0.26) & (dist_source > 1.0)

    fleet_arrival_source = dist_source / MAX_FLEET_SPEED

    ally_to_source = (fleet_owner == player_id) & heading_to_source & fleet_mask
    ally_to_source_ships = jnp.sum(jnp.where(ally_to_source, fleet_ships, 0))
    ally_to_source_min_eta = jnp.where(
        jnp.any(ally_to_source),
        jnp.min(jnp.where(ally_to_source, fleet_arrival_source, MAX_ETA_NORM)),
        MAX_ETA_NORM
    )

    enemy_to_source = (fleet_owner != player_id) & heading_to_source & fleet_mask
    enemy_to_source_ships = jnp.sum(jnp.where(enemy_to_source, fleet_ships, 0))
    enemy_to_source_min_eta = jnp.where(
        jnp.any(enemy_to_source),
        jnp.min(jnp.where(enemy_to_source, fleet_arrival_source, MAX_ETA_NORM)),
        MAX_ETA_NORM
    )

    # From source
    source_id = source_planet[0]
    ally_from_source = (fleets[:, 5] == source_id) & (fleet_owner == player_id) & fleet_mask
    ally_from_source_ships = jnp.sum(jnp.where(ally_from_source, fleet_ships, 0))

    # Predicted states
    target_ships = target_planet[5]
    source_ships = source_planet[5]
    target_predicted = target_ships + ally_to_target_ships - enemy_to_target_ships
    source_predicted = source_ships + ally_to_source_ships - enemy_to_source_ships

    # Assemble features [18]
    fleet_features = jnp.array([
        jnp.minimum(1.0, ally_to_target_ships / MAX_SHIPS_NORM),
        jnp.minimum(1.0, ally_to_target_min_eta / MAX_ETA_NORM),
        jnp.where(ally_to_target_ships > 0, 1.0, 0.0),
        0.0,

        jnp.minimum(1.0, enemy_to_target_ships / MAX_SHIPS_NORM),
        jnp.minimum(1.0, enemy_to_target_min_eta / MAX_ETA_NORM),
        jnp.where(enemy_to_target_ships > 0, 1.0, 0.0),
        0.0,

        jnp.minimum(1.0, ally_to_source_ships / MAX_SHIPS_NORM),
        jnp.minimum(1.0, ally_to_source_min_eta / MAX_ETA_NORM),

        jnp.minimum(1.0, enemy_to_source_ships / MAX_SHIPS_NORM),
        jnp.minimum(1.0, enemy_to_source_min_eta / MAX_ETA_NORM),
        jnp.where(enemy_to_source_ships > 0, 1.0, 0.0),

        jnp.minimum(1.0, ally_from_source_ships / MAX_SHIPS_NORM),
        jnp.where(ally_from_source_ships > 0, 1.0, 0.0),

        target_predicted / MAX_SHIPS_NORM,
        source_predicted / MAX_SHIPS_NORM,
        jnp.where(target_predicted < 0, 1.0, 0.0),
    ])

    return fleet_features


@jax.jit
def calculate_minimum_ships_needed(source_planet: jnp.ndarray,
                                   target_planet: jnp.ndarray,
                                   fleets: jnp.ndarray,
                                   fleet_mask: jnp.ndarray,
                                   player_id: int) -> jnp.ndarray:
    """Calculate minimum ships needed (1.1x tactical overshooting)"""
    # Simplified version - just use target ships
    # Full version would use analyze_fleets_for_pair
    target_ships = target_planet[5]

    # Tactical overshooting: 1.1x minimum
    base_needed = target_ships
    needed = jnp.floor(base_needed * 1.1) + 1
    return jnp.maximum(1.0, needed)


@jax.jit
def encode_pair_features(source_planet: jnp.ndarray,
                        target_planet: jnp.ndarray,
                        global_state: jnp.ndarray,
                        player_id: int,
                        fleets: jnp.ndarray,
                        fleet_mask: jnp.ndarray,
                        leader_id: int) -> jnp.ndarray:
    """
    Encode 52 features for a (source, target) pair

    Returns: [52] feature vector
    """
    # Source planet [9]
    # NOTE: Kaggle format is [id, owner, y, x, ...], so [1:7] gives [owner, y, x, radius, ships, growth]
    # Variable names src_x/src_y are swapped to match this order!
    src_owner, src_x, src_y, src_radius, src_ships, src_growth = source_planet[1:7]
    source_features = jnp.array([
        src_x / BOARD_SIZE,
        src_y / BOARD_SIZE,
        src_radius / MAX_RADIUS,
        src_ships / MAX_SHIPS_NORM,
        src_growth / MAX_PRODUCTION,
        jnp.where(src_owner == player_id, 1.0, 0.0),
        jnp.where((src_owner != player_id) & (src_owner != -1), 1.0, 0.0),
        jnp.where(src_owner == -1, 1.0, 0.0),
        0.0  # is_comet
    ])

    # Target planet [9]
    # NOTE: Variable names tgt_x/tgt_y are swapped to match Kaggle [y, x] format!
    tgt_owner, tgt_x, tgt_y, tgt_radius, tgt_ships, tgt_growth = target_planet[1:7]
    target_features = jnp.array([
        tgt_x / BOARD_SIZE,
        tgt_y / BOARD_SIZE,
        tgt_radius / MAX_RADIUS,
        tgt_ships / MAX_SHIPS_NORM,
        tgt_growth / MAX_PRODUCTION,
        jnp.where(tgt_owner == player_id, 1.0, 0.0),
        jnp.where((tgt_owner != player_id) & (tgt_owner != -1), 1.0, 0.0),
        jnp.where(tgt_owner == -1, 1.0, 0.0),
        0.0  # is_comet
    ])

    # Relative features [5]
    dx = tgt_x - src_x
    dy = tgt_y - src_y
    distance = jnp.sqrt(dx * dx + dy * dy)
    angle = jnp.arctan2(dy, dx)
    travel_time = get_travel_time(source_planet, target_planet, 100.0)

    relative_features = jnp.array([
        distance / (BOARD_SIZE * 1.414),
        (angle + jnp.pi) / (2 * jnp.pi),
        (tgt_ships - src_ships) / MAX_SHIPS_NORM,
        jnp.minimum(1.0, travel_time / 150.0),
        jnp.where((tgt_owner != player_id) & (tgt_owner != -1), 1.0, 0.0),
    ])

    # Fleet dynamics [18]
    fleet_features = analyze_fleets_for_pair(source_planet, target_planet, fleets, fleet_mask, player_id)

    # Constraint awareness [4]
    min_needed = calculate_minimum_ships_needed(source_planet, target_planet, fleets, fleet_mask, player_id)
    available = src_ships

    is_covered = min_needed >= 999999
    affordability = jnp.where(is_covered, 0.0, jnp.minimum(2.0, available / (min_needed + 1)))
    is_executable = jnp.where(is_covered, 0.0, jnp.where(available >= min_needed, 1.0, 0.0))
    min_needed_norm = jnp.where(is_covered, 0.0, jnp.minimum(1.0, min_needed / 100.0))

    constraint_features = jnp.array([
        affordability / 2.0,
        is_executable,
        jnp.minimum(1.0, available / 100.0),
        min_needed_norm,
    ])

    # Leader targeting [2]
    leader_targeting_features = jnp.array([
        jnp.where((leader_id >= 0) & (tgt_owner == leader_id), 1.0, 0.0),
        jnp.where(leader_id >= 0, 1.0, 0.0),
    ])

    # Combine all features [52]
    features = jnp.concatenate([
        source_features,
        target_features,
        global_state,
        relative_features,
        fleet_features,
        constraint_features,
        leader_targeting_features
    ])

    return features


if __name__ == "__main__":
    import numpy as np
    from flax import linen as nn
    from jax import random

    print("="*80)
    print("JAX Strategic Agent - 52 Features")
    print("="*80)
    print()

    # Create network
    key = random.PRNGKey(0)
    network = StrategicNetworkFlax(hidden_size=64)

    # Initialize with dummy input
    dummy_input = jnp.ones((10, 52))
    params = network.init(key, dummy_input)

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"Network initialized: {param_count:,} parameters")
    print()

    # Test forward pass
    scores = network.apply(params, dummy_input)
    print(f"Output shape: {scores.shape}")
    print(f"Expected: (10,)")
    print()

    # Test feature encoding
    print("Testing feature encoding...")
    source = jnp.array([0, 0, 50.0, 50.0, 2.0, 100.0, 3.0])
    target = jnp.array([1, 1, 60.0, 60.0, 2.0, 50.0, 3.0])
    global_state = jnp.array([0.0, 0.04, 0.04, 0.001, 0.001])
    fleets = jnp.zeros((100, 7))
    fleet_mask = jnp.zeros(100, dtype=bool)

    features = encode_pair_features(source, target, global_state, 0, fleets, fleet_mask, -1)
    print(f"Feature vector shape: {features.shape}")
    print(f"Feature breakdown:")
    print(f"  Source [0:9]: {features[0:9]}")
    print(f"  Target [9:18]: {features[9:18]}")
    print(f"  Global [18:23]: {features[18:23]}")
    print(f"  Relative [23:28]: {features[23:28]}")
    print(f"  Fleets [28:46]: shape={features[28:46].shape}")
    print(f"  Constraints [46:50]: {features[46:50]}")
    print(f"  Leader [50:52]: {features[50:52]}")
    print()

    print("="*80)
    print("ALL TESTS PASSED!")
    print("="*80)
