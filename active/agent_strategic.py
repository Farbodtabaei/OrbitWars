"""
Strategic Neural Network Agent - Pairwise Scoring with Fleet Awareness

Features:
- 46 input features per (source, target) pair
- Sees in-flight fleets and predicts future planet states
- Uses actual game constants from orbit_wars.py
- Calculates exact travel times using fleet physics
- Hybrid approach: NN for strategy, physics engine for execution
"""
import torch
import torch.nn as nn
import numpy as np
import math
import sys
import os

# Add kaggle-environments to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from physics_engine_adaptive import calculate_fleet_speed

# Game constants from orbit_wars.py
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
MAX_FLEET_SPEED = 6.0  # From orbit_wars.json: shipSpeed default
EPISODE_STEPS = 500  # From orbit_wars.json: episodeSteps default


class StrategicNetwork(nn.Module):
    """
    Scores each valid (source, target) pair with precise fleet dynamics

    Input: 52 features
        - Source planet [9]
        - Target planet [9]
        - Global state [5]
        - Relative features [5]
        - Fleet dynamics [18]
        - Constraint awareness [4]  # affordability, executable, available, min_needed
        - Leader targeting [2]  # is_leader, has_leader
    Output: Score for this attack decision
    """

    def __init__(self, hidden_size=64, verbose=True):
        super().__init__()

        total_input = 52

        self.scorer = nn.Sequential(
            nn.Linear(total_input, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)
        )

        if verbose:
            total_params = sum(p.numel() for p in self.parameters())
            print(f"StrategicNetwork initialized: {total_params:,} parameters")

    def forward(self, pair_features):
        batch_size, num_pairs, feature_dim = pair_features.shape
        scores = self.scorer(pair_features)
        scores = scores.squeeze(-1)
        return scores


def get_travel_time(source_planet, target_planet, ships):
    """
    Calculate exact travel time from source to target

    Uses the same physics as the game engine:
    - distance / fleet_speed
    - fleet_speed depends on ship count
    """
    src_x, src_y = source_planet[2], source_planet[3]
    tgt_x, tgt_y = target_planet[2], target_planet[3]

    dx = tgt_x - src_x
    dy = tgt_y - src_y
    distance = math.sqrt(dx * dx + dy * dy)

    if distance < 0.01:
        return 0

    fleet_speed = calculate_fleet_speed(ships)
    return distance / fleet_speed


def analyze_fleets_for_pair(source_planet, target_planet, fleets, player_id):
    """
    Analyze in-flight fleets relevant to this (source, target) pair

    Fleet structure from orbit_wars.py:
    [id, owner, x, y, angle, from_planet_id, ships]
     0   1     2  3  4      5              6

    Returns: 18 features
    """
    source_id = source_planet[0]
    source_x, source_y = source_planet[2], source_planet[3]
    target_x, target_y = target_planet[2], target_planet[3]

    # Initialize counters
    ally_to_target_ships = 0
    enemy_to_target_ships = 0
    ally_to_source_ships = 0
    enemy_to_source_ships = 0
    ally_from_source_ships = 0

    ally_to_target_min_eta = float('inf')
    enemy_to_target_min_eta = float('inf')
    ally_to_source_min_eta = float('inf')
    enemy_to_source_min_eta = float('inf')

    # Analyze each fleet
    for fleet in fleets:
        owner = fleet[1]
        fleet_x, fleet_y = fleet[2], fleet[3]
        angle = fleet[4]
        from_planet_id = fleet[5]
        ships = fleet[6]

        is_ally = (owner == player_id)

        # Check if fleet is heading toward target planet
        dx_target = target_x - fleet_x
        dy_target = target_y - fleet_y
        dot_target = dx_target * math.cos(angle) + dy_target * math.sin(angle)

        if dot_target > 0:  # Target is ahead
            angle_to_target = math.atan2(dy_target, dx_target)
            angular_diff_target = abs(angle_to_target - angle)
            if angular_diff_target > math.pi:
                angular_diff_target = 2 * math.pi - angular_diff_target

            if angular_diff_target < 0.26:  # Within 15 degrees
                distance_target = math.sqrt(dx_target**2 + dy_target**2)
                fleet_speed = calculate_fleet_speed(ships)
                eta_target = distance_target / fleet_speed if fleet_speed > 0 else float('inf')

                if is_ally:
                    ally_to_target_ships += ships
                    ally_to_target_min_eta = min(ally_to_target_min_eta, eta_target)
                else:
                    enemy_to_target_ships += ships
                    enemy_to_target_min_eta = min(enemy_to_target_min_eta, eta_target)

        # Check if fleet is heading toward source planet
        dx_source = source_x - fleet_x
        dy_source = source_y - fleet_y
        dot_source = dx_source * math.cos(angle) + dy_source * math.sin(angle)

        if dot_source > 0:  # Source is ahead
            angle_to_source = math.atan2(dy_source, dx_source)
            angular_diff_source = abs(angle_to_source - angle)
            if angular_diff_source > math.pi:
                angular_diff_source = 2 * math.pi - angular_diff_source

            if angular_diff_source < 0.26:
                distance_source = math.sqrt(dx_source**2 + dy_source**2)
                fleet_speed = calculate_fleet_speed(ships)
                eta_source = distance_source / fleet_speed if fleet_speed > 0 else float('inf')

                if is_ally:
                    ally_to_source_ships += ships
                    ally_to_source_min_eta = min(ally_to_source_min_eta, eta_source)
                else:
                    enemy_to_source_ships += ships
                    enemy_to_source_min_eta = min(enemy_to_source_min_eta, eta_source)

        # Track fleets sent from source
        if from_planet_id == source_id and is_ally:
            ally_from_source_ships += ships

    # Calculate predicted states
    target_predicted_ships = target_planet[5] + ally_to_target_ships - enemy_to_target_ships
    source_predicted_ships = source_planet[5] + ally_to_source_ships - enemy_to_source_ships

    # Normalize using ACTUAL game values
    # Max ships per fleet: realistically 1-500, use 500 for normalization
    # Max travel time: board diagonal / min_speed ≈ 141 / 1.0 ≈ 141 steps
    MAX_SHIPS_NORM = 500.0
    MAX_ETA_NORM = 150.0  # Max realistic travel time

    # Handle infinite ETAs
    if ally_to_target_min_eta == float('inf'):
        ally_to_target_min_eta = MAX_ETA_NORM
    if enemy_to_target_min_eta == float('inf'):
        enemy_to_target_min_eta = MAX_ETA_NORM
    if ally_to_source_min_eta == float('inf'):
        ally_to_source_min_eta = MAX_ETA_NORM
    if enemy_to_source_min_eta == float('inf'):
        enemy_to_source_min_eta = MAX_ETA_NORM

    fleet_features = [
        # To target (ally) [4]
        min(1.0, ally_to_target_ships / MAX_SHIPS_NORM),
        min(1.0, ally_to_target_min_eta / MAX_ETA_NORM),
        1.0 if ally_to_target_ships > 0 else 0.0,  # Binary: any ally fleets?
        0.0,  # Reserved

        # To target (enemy) [4]
        min(1.0, enemy_to_target_ships / MAX_SHIPS_NORM),
        min(1.0, enemy_to_target_min_eta / MAX_ETA_NORM),
        1.0 if enemy_to_target_ships > 0 else 0.0,  # Binary: target under attack?
        0.0,  # Reserved

        # To source (ally) [2]
        min(1.0, ally_to_source_ships / MAX_SHIPS_NORM),
        min(1.0, ally_to_source_min_eta / MAX_ETA_NORM),

        # To source (enemy) [3]
        min(1.0, enemy_to_source_ships / MAX_SHIPS_NORM),
        min(1.0, enemy_to_source_min_eta / MAX_ETA_NORM),
        1.0 if enemy_to_source_ships > 0 else 0.0,  # Binary: source under attack?

        # From source [2]
        min(1.0, ally_from_source_ships / MAX_SHIPS_NORM),
        1.0 if ally_from_source_ships > 0 else 0.0,  # Binary: already committed?

        # Predicted states [3]
        target_predicted_ships / MAX_SHIPS_NORM,  # Can be negative!
        source_predicted_ships / MAX_SHIPS_NORM,  # Can be negative!
        1.0 if target_predicted_ships < 0 else 0.0,  # Binary: will target flip to enemy?
    ]

    return fleet_features


def encode_pair_features(source_planet, target_planet, global_state, player_id, fleets, leader_id=None):
    """
    Encode features for a single (source, target) pair

    Returns: [52] numpy array (46 base + 4 constraint + 2 leader targeting)
    """
    from fleet_utils import calculate_minimum_ships_needed, analyze_incoming_fleets_with_timing

    # Normalization based on ACTUAL game values
    MAX_PRODUCTION = 5  # From orbit_wars.py: rng.randint(1, 5)
    MAX_RADIUS = 5.0  # Approximate max from orbit_wars.py (1 + log(5) ≈ 2.6, round to 5)
    MAX_SHIPS_PLANET = 500.0  # Typical max ships on a planet

    # Source planet [9]
    src_owner, src_x, src_y, src_radius, src_ships, src_growth = source_planet[1:7]
    source_features = [
        src_x / BOARD_SIZE,
        src_y / BOARD_SIZE,
        src_radius / MAX_RADIUS,
        src_ships / MAX_SHIPS_PLANET,
        src_growth / MAX_PRODUCTION,
        1.0 if src_owner == player_id else 0.0,
        1.0 if src_owner != player_id and src_owner != -1 else 0.0,
        1.0 if src_owner == -1 else 0.0,
        0.0  # is_comet
    ]

    # Target planet [9]
    tgt_owner, tgt_x, tgt_y, tgt_radius, tgt_ships, tgt_growth = target_planet[1:7]
    target_features = [
        tgt_x / BOARD_SIZE,
        tgt_y / BOARD_SIZE,
        tgt_radius / MAX_RADIUS,
        tgt_ships / MAX_SHIPS_PLANET,
        tgt_growth / MAX_PRODUCTION,
        1.0 if tgt_owner == player_id else 0.0,
        1.0 if tgt_owner != player_id and tgt_owner != -1 else 0.0,
        1.0 if tgt_owner == -1 else 0.0,
        0.0  # is_comet
    ]

    # Relative features [5]
    dx = tgt_x - src_x
    dy = tgt_y - src_y
    distance = math.sqrt(dx * dx + dy * dy)
    angle = math.atan2(dy, dx)

    travel_time = get_travel_time(source_planet, target_planet, 100)

    relative_features = [
        distance / (BOARD_SIZE * 1.414),  # Normalized by max distance
        (angle + math.pi) / (2 * math.pi),  # Normalize angle
        (tgt_ships - src_ships) / MAX_SHIPS_PLANET,  # Ship difference
        min(1.0, travel_time / 150.0),  # Normalized travel time
        1.0 if tgt_owner != player_id and tgt_owner != -1 else 0.0,  # Target is enemy
    ]

    # Fleet dynamics [18]
    fleet_features = analyze_fleets_for_pair(source_planet, target_planet, fleets, player_id)

    # NEW: Constraint awareness [4]
    min_needed = calculate_minimum_ships_needed(source_planet, target_planet, fleets, player_id)
    available = src_ships

    # Handle ally coverage case (min_needed = 999999)
    if min_needed >= 999999:
        affordability_ratio = 0.0
        is_executable = 0.0
        is_covered = 1.0
        min_needed_normalized = 0.0
    else:
        affordability_ratio = min(2.0, available / (min_needed + 1))  # >1 = can afford
        is_executable = 1.0 if available >= min_needed else 0.0
        is_covered = 0.0
        min_needed_normalized = min(1.0, min_needed / 100.0)

    constraint_features = [
        affordability_ratio / 2.0,  # Normalize to 0-1 range
        is_executable,
        min(1.0, available / 100.0),  # Available ships at source
        min_needed_normalized,
    ]

    # Leader targeting features [2]
    # Top competitors focus fire on the leading opponent
    tgt_owner = target_planet[1]
    leader_targeting_features = [
        1.0 if leader_id is not None and tgt_owner == leader_id else 0.0,  # Is this the leader?
        1.0 if leader_id is not None else 0.0,  # Do we have a clear leader?
    ]

    # Combine [9 + 9 + 5 + 5 + 18 + 4 + 2 = 52]
    features = np.array(
        source_features + target_features + list(global_state) + relative_features + fleet_features + constraint_features + leader_targeting_features,
        dtype=np.float32
    )

    return features


def get_valid_pairs(obs):
    """Get all valid (source, target) pairs"""
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    comet_ids = set(obs.get('comet_planet_ids', []))

    valid_pairs = []

    for src_idx, src_planet in enumerate(planets):
        src_id, src_owner, src_ships = src_planet[0], src_planet[1], src_planet[5]

        if src_owner != player_id or src_ships < 1:
            continue

        for tgt_idx, tgt_planet in enumerate(planets):
            tgt_id, tgt_owner = tgt_planet[0], tgt_planet[1]

            if tgt_owner != player_id and tgt_id not in comet_ids:
                valid_pairs.append((src_idx, tgt_idx, src_planet, tgt_planet))

    return valid_pairs


def encode_game_state(obs):
    """Encode observation with fleet dynamics and leader targeting"""
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    fleets = obs.get('fleets', [])
    step = obs.get('step', 0)

    # Calculate opponent rankings (leader targeting)
    opponent_scores = {}
    for planet in planets:
        owner = planet[1]
        if owner != -1 and owner != player_id:
            if owner not in opponent_scores:
                opponent_scores[owner] = {'planets': 0, 'production': 0, 'ships': 0}
            opponent_scores[owner]['planets'] += 1
            opponent_scores[owner]['production'] += planet[6]  # growth rate
            opponent_scores[owner]['ships'] += planet[5]

    # Determine leader (highest planet count, tiebreak by production)
    leader_id = None
    if opponent_scores:
        leader_id = max(opponent_scores.items(),
                       key=lambda x: (x[1]['planets'], x[1]['production']))[0]

    # Global features [5]
    my_planets = [p for p in planets if p[1] == player_id]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]

    global_state = np.array([
        step / EPISODE_STEPS,
        len(my_planets) / 25.0,
        len(enemy_planets) / 25.0,
        sum(p[5] for p in my_planets) / 12500.0,  # Total possible ≈ 25 planets * 500 ships
        sum(p[5] for p in enemy_planets) / 12500.0
    ], dtype=np.float32)

    # Get valid pairs
    valid_pairs = get_valid_pairs(obs)

    if not valid_pairs:
        return np.zeros((0, 52), dtype=np.float32), []

    pair_features = []
    pair_indices = []

    for src_idx, tgt_idx, src_planet, tgt_planet in valid_pairs:
        features = encode_pair_features(
            src_planet, tgt_planet, global_state, player_id, fleets, leader_id
        )
        pair_features.append(features)
        pair_indices.append((src_idx, tgt_idx))

    pair_features = np.array(pair_features, dtype=np.float32)

    return pair_features, pair_indices


def select_top_pairs(network, obs, top_k=10):
    """Use network to select top K planet pairs"""
    pair_features, pair_indices = encode_game_state(obs)

    if len(pair_features) == 0:
        return []

    pair_features_t = torch.FloatTensor(pair_features).unsqueeze(0)

    with torch.no_grad():
        network.eval()
        scores = network(pair_features_t)
        scores = scores.squeeze(0).numpy()

    exp_scores = np.exp(scores - scores.max())
    probs = exp_scores / exp_scores.sum()

    top_k = min(top_k, len(probs))
    top_indices = np.argsort(probs)[-top_k:][::-1]

    planets = obs.get('planets', [])
    actions = []

    for idx in top_indices:
        src_idx, tgt_idx = pair_indices[idx]
        src_id = planets[src_idx][0]
        tgt_id = planets[tgt_idx][0]
        actions.append((src_id, tgt_id))

    return actions


def create_agent(network):
    """Create hybrid agent: NN for strategy, adaptive physics for execution"""
    from physics_engine_adaptive import find_safe_fleet_size_adaptive
    from fleet_utils import calculate_minimum_ships_needed

    def agent(obs):
        player_id = obs.get('player', 0)
        planets = obs.get('planets', [])
        initial_planets = obs.get('initial_planets', [])
        angular_velocity = obs.get('angular_velocity', 0.03)
        comet_planet_ids = obs.get('comet_planet_ids', [])
        comets = obs.get('comets', [])
        fleets = obs.get('fleets', [])

        strategic_actions = select_top_pairs(network, obs, top_k=20)

        if not strategic_actions:
            return []

        planet_by_id = {p[0]: p for p in planets}
        initial_by_id = {p[0]: p for p in initial_planets}
        current_path_indices = [group['path_index'] for group in comets]

        # Track available ships at each source (for greedy allocation)
        source_availability = {p[0]: p[5] for p in planets if p[1] == player_id}

        moves = []

        for src_id, tgt_id in strategic_actions:
            if src_id not in planet_by_id or tgt_id not in planet_by_id:
                continue

            # Check source availability (greedy allocation)
            available = source_availability.get(src_id, 0)
            if available < 1:
                continue

            source = planet_by_id[src_id]
            target = planet_by_id[tgt_id]

            initial_source = initial_by_id.get(src_id, source)
            initial_target = initial_by_id.get(tgt_id, target)

            # Calculate minimum ships needed WITH PROPER FLEET TIMING
            min_needed = calculate_minimum_ships_needed(source, target, fleets, player_id)

            # Skip if ally already has it covered
            if min_needed >= 999999:
                continue

            # Only attack if we have enough
            if available < min_needed:
                continue  # Not enough ships - skip this target

            # Use minimum needed (enables swarms!)
            desired_ships = min(min_needed, available)

            result = find_safe_fleet_size_adaptive(
                source, target, initial_source, initial_target,
                desired_ships, available, angular_velocity, comets,
                current_path_indices, comet_planet_ids
            )

            if result is None:
                continue

            angle, _, ships = result

            # Only proceed if we got enough ships
            if ships >= min_needed - 2:  # Allow small tolerance
                moves.append([src_id, angle, ships])
                # Update availability (CRITICAL for greedy allocation)
                source_availability[src_id] = available - ships

            planet_by_id[src_id] = list(source)
            planet_by_id[src_id][5] -= ships

        return moves

    return agent


if __name__ == "__main__":
    print("="*80)
    print("STRATEGIC NEURAL NETWORK AGENT")
    print("="*80)
    print()
    print("Features:")
    print("  - 52 input features (planets + fleets + constraints + leader targeting)")
    print("  - Sees in-flight fleets and predicts future states")
    print("  - Constraint awareness: affordability, executability, coverage")
    print("  - Leader targeting: focus fire on strongest opponent")
    print("  - Uses actual game constants (BOARD_SIZE=100, MAX_FLEET_SPEED=6)")
    print("  - Hybrid: NN for strategy, physics for execution")
    print()

    network = StrategicNetwork(hidden_size=64)
    print()
    print("Ready for training!")
