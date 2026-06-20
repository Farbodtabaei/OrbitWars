"""
Kaggle Orbit Wars Agent - Championship Submission

CRITICAL COORDINATE FIX:
- Kaggle uses: [id, owner, X, Y, radius, ships, production]
- JAX training uses: [id, owner, Y, X, radius, ships, production]
- We need to convert Kaggle format → JAX format before using our functions
"""
import sys
import os

# CRITICAL: Add Kaggle's agent directory to Python path FIRST!
# This allows imports to find network_numpy.py, policy_numpy.py, etc.
KAGGLE_AGENT_DIR = '/kaggle_simulations/agent/'  # FIXED: actual Kaggle path!
if os.path.exists(KAGGLE_AGENT_DIR) and KAGGLE_AGENT_DIR not in sys.path:
    sys.path.insert(0, KAGGLE_AGENT_DIR)

import numpy as np
import math
from network_numpy import load_network_from_file
from strategic_agent_numpy import encode_pair_features
from policy_numpy import (
    calculate_interception_angle,
    is_source_planet_safe,
    get_or_initialize_cache,
    MIN_SOURCE_SHIPS
)


# Load trained weights at import time (before first agent call)
MAX_ACTIONS = 20
NETWORK = None
LOAD_STATUS = "not_attempted"
FIRST_CALL = True

def load_model_weights():
    """Load weights using Kaggle's actual agent directory."""
    global NETWORK, LOAD_STATUS

    try:
        # Kaggle unpacks submissions to /kaggle_simulations/agent/
        if os.path.exists('/kaggle_simulations/agent/'):
            base_dir = '/kaggle_simulations/agent/'
        elif '__file__' in globals():
            base_dir = os.path.dirname(os.path.abspath(__file__))
        else:
            base_dir = '.'

        weights_path = os.path.join(base_dir, 'model_weights.npy')

        if os.path.exists(weights_path):
            # Gen 55 uses 2×64 architecture (depth=2)
            NETWORK = load_network_from_file(weights_path, depth=2)
            LOAD_STATUS = "success"
        else:
            LOAD_STATUS = "weights_not_found"

    except Exception as e:
        LOAD_STATUS = f"error:{type(e).__name__}"
        NETWORK = None

# Load weights at import time
load_model_weights()

# Debug: Confirm module loaded and network status
VERSION = "v8_GEN110_2x64_20260614"
print(f"VERSION:{VERSION}", flush=True)
print(f"INIT:LOAD_STATUS={LOAD_STATUS}:NETWORK={NETWORK is not None}", flush=True)


def kaggle_to_jax_format(planet):
    """Convert Kaggle [id, owner, X, Y, ...] to JAX [id, owner, Y, X, ...]"""
    return [planet[0], planet[1], planet[3], planet[2], planet[4], planet[5], planet[6]]


def jax_to_kaggle_format(planet):
    """Convert JAX [id, owner, Y, X, ...] back to Kaggle [id, owner, X, Y, ...]"""
    return [planet[0], planet[1], planet[3], planet[2], planet[4], planet[5], planet[6]]


def simple_fallback_agent(observation, configuration):
    """Simple fallback if network fails to load."""
    player_id = observation['player']
    planets_kaggle = observation['planets']

    # Convert to JAX format for our functions
    planets = [kaggle_to_jax_format(p) for p in planets_kaggle]
    my_planets = [p for p in planets if int(p[1]) == player_id]
    target_planets = [p for p in planets if int(p[1]) != player_id]

    if not my_planets or not target_planets:
        return []

    actions = []
    for source in my_planets[:3]:
        if source[5] < 10:
            continue

        # Find nearest target
        best_target = None
        best_dist = float('inf')

        for target in target_planets:
            dx = target[3] - source[3]
            dy = target[2] - source[2]
            dist = math.sqrt(dx*dx + dy*dy)
            if dist < best_dist:
                best_dist = dist
                best_target = target

        if best_target is not None:
            ships = max(1, int(source[5] * 0.5))
            source_y, source_x = source[2], source[3]
            target_y, target_x = best_target[2], best_target[3]
            dx = target_x - source_x
            dy = target_y - source_y
            angle = math.atan2(dy, dx)

            # Sun avoidance
            CENTER = 50.0
            dist_to_sun = math.sqrt((source_x - CENTER)**2 + (source_y - CENTER)**2)
            if dist_to_sun < 40:
                angle_to_sun = math.atan2(CENTER - source_y, CENTER - source_x)
                angle_diff = abs((angle - angle_to_sun + math.pi) % (2*math.pi) - math.pi)
                if math.degrees(angle_diff) < 25:
                    continue

            actions.append([int(source[0]), angle, ships])

    return actions


def agent(observation, configuration):
    """
    Main agent function called by Kaggle.

    Args:
        observation: Game state observation (Kaggle format: [id, owner, X, Y, ...])
        configuration: Game configuration

    Returns:
        list: Actions in format [[planet_id, angle, ships], ...]
    """
    # CRITICAL: Print IMMEDIATELY to confirm our agent is called
    step = observation.get('step', -1)
    print(f"STEP{step}:MY_AGENT_RUNNING", flush=True)

    try:
        # Get player info
        player_id = observation['player']
        planets_kaggle = observation['planets']
        fleets_kaggle = observation.get('fleets', [])
        step = observation.get('step', 0)
        angular_velocity = observation.get('angular_velocity', 0.0)
        initial_planets_kaggle = observation.get('initial_planets', planets_kaggle)

        # Debug: Print which path we're taking (only on step 0)
        global FIRST_CALL
        if FIRST_CALL:
            FIRST_CALL = False
            if NETWORK is None:
                print("USING:FALLBACK", flush=True)
            else:
                print("USING:NEURAL_NETWORK", flush=True)
                # Test network with dummy input to verify it works (20 features)
                test_input = np.random.randn(1, 20).astype(np.float32)
                test_scores, test_fracs = NETWORK.forward(test_input)
                print(f"NETWORK_TEST:scores={test_scores[0]:.3f}:fracs={test_fracs[0]:.3f}", flush=True)

        # If network failed to load, use simple fallback
        if NETWORK is None:
            return simple_fallback_agent(observation, configuration)

        # Convert planets/fleets from Kaggle [X,Y] to JAX [Y,X] format
        planets = np.array([kaggle_to_jax_format(p) for p in planets_kaggle], dtype=np.float32)
        initial_planets = np.array([kaggle_to_jax_format(p) for p in initial_planets_kaggle], dtype=np.float32)

        # Initialize pre-computed planet positions cache (needs JAX format)
        class ObsWrapper:
            pass
        obs_wrapper = ObsWrapper()
        obs_wrapper.initial_planets = initial_planets
        obs_wrapper.angular_velocity = angular_velocity
        get_or_initialize_cache(obs_wrapper)
        fleets_list = [kaggle_to_jax_format(f) for f in fleets_kaggle]

        # Pad planets to MAX_PLANETS
        MAX_PLANETS = 100
        planets_padded = np.zeros((MAX_PLANETS, 7), dtype=np.float32)
        planet_mask = np.zeros(MAX_PLANETS, dtype=bool)
        n_planets = min(len(planets), MAX_PLANETS)
        if n_planets > 0:
            planets_padded[:n_planets] = planets[:n_planets]
            planet_mask[:n_planets] = True

        # Pad fleets to MAX_FLEETS
        MAX_FLEETS = 1000
        fleets_padded = np.zeros((MAX_FLEETS, 7), dtype=np.float32)
        fleet_mask = np.zeros(MAX_FLEETS, dtype=bool)
        n_fleets = min(len(fleets_list), MAX_FLEETS)
        if n_fleets > 0:
            fleets_padded[:n_fleets] = np.array(fleets_list[:n_fleets])
            fleet_mask[:n_fleets] = True

        # Build global state
        time_remaining = min(step / 500.0, 1.0)

        my_total_ships = sum([p[5] for p in planets if int(p[1]) == player_id])
        enemy_total_ships = sum([p[5] for p in planets if int(p[1]) != player_id and int(p[1]) >= 0])

        global_state = np.array([
            time_remaining,
            my_total_ships / 1000.0,
            enemy_total_ships / 1000.0,
            0.0  # padding
        ], dtype=np.float32)

        # Find leader
        player_planet_counts = {}
        for p in planets:
            owner = int(p[1])
            if owner >= 0:
                player_planet_counts[owner] = player_planet_counts.get(owner, 0) + 1
        leader_id = max(player_planet_counts, key=player_planet_counts.get) if player_planet_counts else -1

        # Find valid source planets (owned, not comets, >=10 ships, safe from attack)
        my_planets = []
        for p in planets:
            # Exclude comets (ID > 100)
            if int(p[1]) == player_id and p[5] >= MIN_SOURCE_SHIPS and p[0] < 100:
                # Check if safe from incoming attacks
                if is_source_planet_safe(p, fleets_list, player_id):
                    my_planets.append(p)

        if not my_planets:
            return []

        # Find all target planets (not comets)
        target_planets = []
        for p in planets:
            if p[0] < 100:  # Not a comet
                target_planets.append(p)

        if not target_planets:
            return []

        # Create initial planet lookup (by ID)
        initial_planet_by_id = {}
        for p in initial_planets:
            initial_planet_by_id[int(p[0])] = p

        # Score all source-target pairs
        pair_scores = []
        for source in my_planets:
            for target in target_planets:
                # Skip self-attacks
                if source[0] == target[0]:
                    continue

                # Encode features (uses JAX format internally)
                features = encode_pair_features(
                    source, target, global_state, player_id,
                    fleets_padded, fleet_mask, leader_id,
                    planets_padded, planet_mask,
                    initial_planets, angular_velocity, step
                )

                # Get network prediction
                features_batch = features.reshape(1, -1)
                scores, ship_fractions = NETWORK.forward(features_batch)

                pair_scores.append({
                    'source': source,
                    'target': target,
                    'score': float(scores[0]),
                    'ship_fraction': float(ship_fractions[0])
                })

        # Sort by score (descending)
        pair_scores.sort(key=lambda x: x['score'], reverse=True)

        # Generate actions for top MAX_ACTIONS pairs
        actions = []
        for i, pair in enumerate(pair_scores[:MAX_ACTIONS]):
            source = pair['source']
            target = pair['target']
            ship_fraction = pair['ship_fraction']

            # Calculate ships to send
            available_ships = source[5]
            ships_to_send = int(available_ships * ship_fraction)
            ships_to_send = max(1, min(ships_to_send, int(available_ships)))

            # Get initial target planet for rotation prediction
            target_id = int(target[0])
            initial_target = initial_planet_by_id.get(target_id, target)

            # Calculate angle with trajectory validation and moving target prediction
            # NOTE: angle is calculated in JAX format [Y,X], but Kaggle uses [X,Y]
            angle_jax, angle_valid = calculate_interception_angle(
                source, target, initial_target, ships_to_send,
                angular_velocity, step,
                all_planets=planets
            )

            # FIXED: No conversion needed!
            # policy_numpy.py now returns angles in correct Kaggle format (atan2(dy, dx))
            # after we fixed it from the incorrect atan2(dx, dy)
            angle_kaggle = angle_jax

            # Only add if trajectory is valid
            if angle_valid:
                planet_id = int(source[0])
                actions.append([planet_id, angle_kaggle, ships_to_send])

        # Print what we're returning
        if step == 0:
            print(f"STEP{step}:RETURNING_{len(actions)}_ACTIONS", flush=True)
        return actions

    except Exception as e:
        # Catch any runtime errors and log them
        import traceback
        print(f"!!! AGENT ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return []  # Return empty actions to avoid disqualification


