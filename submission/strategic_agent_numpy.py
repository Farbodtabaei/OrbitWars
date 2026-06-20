"""
NumPy Strategic Agent - EXACT port of jax_strategic_agent.py encode_pair_features
20 features, backwards coordinate naming preserved.
"""

import numpy as np
import math

# Game constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
MAX_FLEET_SPEED = 6.0
EPISODE_STEPS = 500
MAX_SHIPS_NORM = 500.0
MAX_PRODUCTION = 5
MAX_RADIUS = 5.0
ROTATION_RADIUS_LIMIT = 50.0


def is_planet_static(planet):
    """Check if planet doesn't orbit.
    Args: planet in SWAPPED format [id, owner, X, Y, ...]
    """
    # After swap: planet[2]=X, planet[3]=Y
    # Use BACKWARDS variable names!
    y, x = planet[2], planet[3]  # y gets X, x gets Y!
    radius = planet[4]
    dx = x - CENTER
    dy = y - CENTER
    orbital_radius = np.sqrt(dx * dx + dy * dy)
    return orbital_radius + radius >= ROTATION_RADIUS_LIMIT


def calculate_fleet_speed(ships):
    """Fleet speed formula"""
    ships = np.maximum(ships, 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (np.log(ships) / np.log(1000.0)) ** 1.5
    return np.minimum(speed, MAX_FLEET_SPEED)


def get_travel_time(source_planet, target_planet, ships=100.0):
    """Calculate travel time."""
    src_y, src_x = source_planet[2], source_planet[3]
    tgt_y, tgt_x = target_planet[2], target_planet[3]
    src_radius = source_planet[4]
    tgt_radius = target_planet[4]

    dx = tgt_x - src_x
    dy = tgt_y - src_y
    angle = np.arctan2(dy, dx)

    fleet_start_x = src_x + np.cos(angle) * (src_radius + 0.1)
    fleet_start_y = src_y + np.sin(angle) * (src_radius + 0.1)

    dx_actual = tgt_x - fleet_start_x
    dy_actual = tgt_y - fleet_start_y
    distance_to_center = np.sqrt(dx_actual * dx_actual + dy_actual * dy_actual)
    distance = distance_to_center - tgt_radius

    distance = np.maximum(distance, 0.01)
    fleet_speed = calculate_fleet_speed(ships)
    return distance / fleet_speed


def calculate_local_strength(planet_pos, all_planets, planet_mask, player_id, radius=40.0):
    """Calculate net local advantage."""
    dx = all_planets[:, 2] - planet_pos[0]
    dy = all_planets[:, 3] - planet_pos[1]
    dist = np.sqrt(dx**2 + dy**2)
    nearby = (dist < radius) & planet_mask

    ally_mask = (all_planets[:, 1] == player_id) & nearby
    enemy_mask = (all_planets[:, 1] != player_id) & (all_planets[:, 1] != -1) & nearby

    ally_strength = np.sum(np.where(ally_mask, all_planets[:, 5], 0.0))
    enemy_strength = np.sum(np.where(enemy_mask, all_planets[:, 5], 0.0))

    return (ally_strength - enemy_strength) / (ally_strength + enemy_strength + 1.0)


def count_nearby_enemies(planet_pos, all_planets, planet_mask, player_id, radius=30.0):
    """Count enemy planets within radius."""
    dx = all_planets[:, 2] - planet_pos[0]
    dy = all_planets[:, 3] - planet_pos[1]
    dist = np.sqrt(dx**2 + dy**2)

    enemy_mask = (all_planets[:, 1] != player_id) & (all_planets[:, 1] != -1) & planet_mask
    nearby_enemies = (dist < radius) & enemy_mask

    return float(np.sum(nearby_enemies))


def encode_pair_features(source_planet, target_planet, global_state, player_id,
                        fleets, fleet_mask, leader_id, planets, planet_mask,
                        initial_planets=None, angular_velocity=0.0, step=0):
    """Encode 20 features - EXACT match to JAX version.

    Simplified for submission: Uses simple fleet counting heuristics
    since we don't have full interception physics in submission.
    """
    # After swap: [2]=X, [3]=Y
    # Use BACKWARDS variable names to match submission!
    src_id, src_owner, src_y, src_x, src_radius, src_ships, src_growth = source_planet[0:7]  # src_y gets X!
    tgt_id, tgt_owner, tgt_y, tgt_x, tgt_radius, tgt_ships, tgt_growth = target_planet[0:7]  # tgt_y gets X!

    dx = tgt_x - src_x
    dy = tgt_y - src_y
    distance = np.sqrt(dx * dx + dy * dy)

    travel_time = get_travel_time(source_planet, target_planet, 100.0)

    # Simple fleet counting (submission doesn't have full interception tracking)
    enemy_fleets_inbound = 0.0
    ally_fleets_inbound = 0.0
    enemy_fleets_to_source = 0.0

    for i in range(len(fleets)):
        if not fleet_mask[i]:
            continue

        fleet = fleets[i]
        fleet_owner = int(fleet[1])
        fleet_y, fleet_x = fleet[2], fleet[3]
        fleet_ships = fleet[5]

        # Distance to target
        dist_to_tgt = np.sqrt((fleet_x - tgt_x)**2 + (fleet_y - tgt_y)**2)
        if dist_to_tgt < 20.0:  # Fleet within range of target
            if fleet_owner == player_id:
                ally_fleets_inbound += fleet_ships
            elif fleet_owner >= 0:
                enemy_fleets_inbound += fleet_ships

        # Distance to source
        dist_to_src = np.sqrt((fleet_x - src_x)**2 + (fleet_y - src_y)**2)
        if dist_to_src < 20.0 and fleet_owner != player_id and fleet_owner >= 0:
            enemy_fleets_to_source += fleet_ships

    ally_fleets_support = ally_fleets_inbound

    # Tactical calculation (EXACT match to JAX)
    ASSUMED_SHIP_FRACTION = 0.7
    target_defense = tgt_ships + tgt_growth * travel_time + enemy_fleets_inbound
    our_attack = src_ships * ASSUMED_SHIP_FRACTION
    tactical_advantage = (our_attack - target_defense) / (our_attack + target_defense + 1.0)

    # Strategic Value [7]
    target_capture_value = np.minimum((tgt_growth * 100.0) / (tgt_ships + 1.0), 100.0) / 100.0

    num_nearby_enemies = count_nearby_enemies(target_planet[2:4], planets, planet_mask, player_id, radius=30.0)
    target_defensibility = np.minimum(tgt_ships / (num_nearby_enemies + 1.0), 200.0) / 200.0

    source_support_capacity = np.minimum(src_ships / np.maximum(1.0, src_growth), 100.0) / 100.0

    safe_ship_ratio = np.log(np.maximum(tgt_ships, 1.0) / np.maximum(src_ships, 1.0))
    safe_ship_ratio = np.clip(safe_ship_ratio / 3.0, -1.0, 1.0)

    production_ratio = (tgt_growth - src_growth) / (MAX_PRODUCTION + 1.0)

    fleet_advantage = tactical_advantage

    # Spatial [3]
    distance_normalized = np.minimum(distance / 100.0, 1.0)

    local_balance = calculate_local_strength(target_planet[2:4], planets, planet_mask, player_id, radius=40.0)

    target_is_static = is_planet_static(target_planet)
    orbital_radius = np.sqrt((tgt_x - CENTER)**2 + (tgt_y - CENTER)**2)
    arc_length = orbital_radius * angular_velocity * travel_time
    position_uncertainty = 0.0 if target_is_static else np.minimum(arc_length / 20.0, 1.0)

    # Temporal [3]
    # Simple threat calculation (submission version)
    target_threat = np.minimum(enemy_fleets_inbound / (tgt_ships + 1.0), 1.0)

    time_remaining = (EPISODE_STEPS - step) / EPISODE_STEPS
    travel_time_normalized = np.minimum(travel_time / 50.0, 1.0)

    # Constraints [3]
    source_threat = np.minimum(enemy_fleets_to_source / (src_ships + 1.0), 1.0)

    target_is_leader = 1.0 if (leader_id >= 0 and tgt_owner == leader_id) else 0.0

    if tgt_owner == player_id:
        target_ownership = 1.0
    elif tgt_owner == -1:
        target_ownership = 0.0
    else:
        target_ownership = -1.0

    # Absolute Context [4]
    MAX_SHIPS = 500.0
    source_ships_absolute = np.minimum(src_ships / MAX_SHIPS, 1.0)
    target_ships_absolute = np.minimum(tgt_ships / MAX_SHIPS, 1.0)

    num_my_planets = np.sum((planets[:, 1] == player_id) & planet_mask)
    num_enemy_planets = np.sum((planets[:, 1] != player_id) & (planets[:, 1] != -1) & planet_mask)
    my_planets_normalized = num_my_planets / 20.0
    enemy_planets_normalized = num_enemy_planets / 20.0

    ally_support_normalized = np.minimum(ally_fleets_support / MAX_SHIPS, 1.0)

    # Assemble [20 features] - EXACT order from JAX
    features = np.array([
        # Source Planet [3]
        source_support_capacity,
        source_threat,
        source_ships_absolute,

        # Target Planet [6]
        target_capture_value,
        target_defensibility,
        target_threat,
        target_ships_absolute,
        target_is_leader,
        target_ownership,

        # Pair/Tactical [7]
        safe_ship_ratio,
        production_ratio,
        fleet_advantage,
        distance_normalized,
        travel_time_normalized,
        position_uncertainty,
        ally_support_normalized,

        # Global/Strategic [4]
        local_balance,
        my_planets_normalized,
        enemy_planets_normalized,
        time_remaining,
    ], dtype=np.float32)

    return features
