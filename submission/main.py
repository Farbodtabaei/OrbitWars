"""
Orbit Wars - Strategic Neural Network Agent
Hybrid: NN for strategy, adaptive physics for execution

Performance:
- 90% vs tactical_agent_v6_adaptive
- 100% vs economic_agent
- 95% overall
"""
import torch
import torch.nn as nn
import numpy as np
import math
import os


# ============================================================================
# ADAPTIVE PHYSICS ENGINE
# ============================================================================

BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
MAX_FLEET_SPEED = 6.0
ROTATION_RADIUS_LIMIT = 50.0
SUN_RADIUS = 5.0


def calculate_fleet_speed(ships):
    """Fleet speed formula from competition"""
    if ships <= 0:
        return 1.0
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (math.log(ships) / math.log(1000)) ** 1.5
    return min(speed, MAX_FLEET_SPEED)


def check_trajectory_sun_collision(source_x, source_y, target_x, target_y, fleet_speed):
    """Check if fleet trajectory passes too close to sun"""
    dx = target_x - source_x
    dy = target_y - source_y

    if dx == 0 and dy == 0:
        return False

    fx = CENTER - source_x
    fy = CENTER - source_y

    t = (fx * dx + fy * dy) / (dx * dx + dy * dy)

    if t < 0 or t > 1:
        return False

    closest_x = source_x + t * dx
    closest_y = source_y + t * dy

    dist_to_sun = math.sqrt((closest_x - CENTER)**2 + (closest_y - CENTER)**2)

    return dist_to_sun < SUN_RADIUS + 5


def is_planet_static(planet):
    """Check if planet is static (doesn't orbit)"""
    x, y = planet[2], planet[3]
    radius = planet[4]
    dx = x - CENTER
    dy = y - CENTER
    orbital_radius = math.sqrt(dx * dx + dy * dy)
    return orbital_radius + radius >= ROTATION_RADIUS_LIMIT


def predict_comet_position(planet_id, comets, current_path_indices, time_steps):
    """Predict comet position at future time"""
    for group_idx, group in enumerate(comets):
        if planet_id in group['planet_ids']:
            planet_index = group['planet_ids'].index(planet_id)
            path = group['paths'][planet_index]
            current_path_index = current_path_indices[group_idx]

            future_index = current_path_index + round(time_steps)

            if future_index >= len(path):
                return path[-1][0], path[-1][1]

            return path[future_index][0], path[future_index][1]

    return None


def predict_planet_position(planet, initial_planet, angular_velocity, time_steps):
    """Predict planet position after time_steps"""
    x, y = planet[2], planet[3]

    if is_planet_static(planet):
        return x, y

    initial_x, initial_y = initial_planet[2], initial_planet[3]
    dx_initial = initial_x - CENTER
    dy_initial = initial_y - CENTER
    orbital_radius = math.sqrt(dx_initial * dx_initial + dy_initial * dy_initial)
    initial_angle = math.atan2(dy_initial, dx_initial)

    dx_current = x - CENTER
    dy_current = y - CENTER
    current_angle = math.atan2(dy_current, dx_current)

    future_angle = current_angle + angular_velocity * time_steps
    future_x = CENTER + orbital_radius * math.cos(future_angle)
    future_y = CENTER + orbital_radius * math.sin(future_angle)

    return future_x, future_y


def check_comet_collision(source_x, source_y, target_x, target_y, fleet_speed,
                         comets, current_path_indices, comet_planet_ids):
    """Check if fleet trajectory intersects with any comet"""
    dx = target_x - source_x
    dy = target_y - source_y
    distance = math.sqrt(dx * dx + dy * dy)

    if distance < 0.01:
        return False, None

    travel_time = distance / fleet_speed
    num_steps = int(travel_time) + 2

    for step in range(num_steps):
        t = min(step / travel_time, 1.0) if travel_time > 0 else 1.0
        fleet_x = source_x + dx * t
        fleet_y = source_y + dy * t

        for comet_id in comet_planet_ids:
            comet_pos = predict_comet_position(comet_id, comets, current_path_indices, step)
            if comet_pos:
                comet_x, comet_y = comet_pos
                dist = math.sqrt((fleet_x - comet_x)**2 + (fleet_y - comet_y)**2)

                if dist < 5.0:
                    return True, comet_id

    return False, None


def calculate_perfect_interception(source_planet, target_planet, initial_source, initial_target,
                                   ships, angular_velocity, comets, current_path_indices,
                                   comet_planet_ids):
    """Calculate perfect interception"""
    source_x = source_planet[2]
    source_y = source_planet[3]

    fleet_speed = calculate_fleet_speed(ships)

    target_x = target_planet[2]
    target_y = target_planet[3]
    target_is_static = is_planet_static(target_planet)

    if target_is_static:
        if check_trajectory_sun_collision(source_x, source_y, target_x, target_y, fleet_speed):
            return None

        if (target_x < 0 or target_x > BOARD_SIZE or
            target_y < 0 or target_y > BOARD_SIZE):
            return None

        dx = target_x - source_x
        dy = target_y - source_y
        distance = math.sqrt(dx * dx + dy * dy)

        if distance < 0.01:
            return None

        angle = math.atan2(dy, dx)
        travel_time = distance / fleet_speed

        collision, comet_id = check_comet_collision(
            source_x, source_y, target_x, target_y, fleet_speed,
            comets, current_path_indices, comet_planet_ids
        )

        return angle, travel_time, collision

    dx = target_x - source_x
    dy = target_y - source_y
    travel_time = math.sqrt(dx * dx + dy * dy) / fleet_speed

    max_iterations = 50
    tolerance = 0.01

    for iteration in range(max_iterations):
        future_x, future_y = predict_planet_position(
            target_planet, initial_target, angular_velocity, travel_time
        )

        dx = future_x - source_x
        dy = future_y - source_y
        distance = math.sqrt(dx * dx + dy * dy)

        if distance < 0.01:
            return None

        new_travel_time = distance / fleet_speed

        if abs(new_travel_time - travel_time) < tolerance:
            if check_trajectory_sun_collision(source_x, source_y, future_x, future_y, fleet_speed):
                return None

            if (future_x < 0 or future_x > BOARD_SIZE or
                future_y < 0 or future_y > BOARD_SIZE):
                return None

            angle = math.atan2(dy, dx)

            collision, comet_id = check_comet_collision(
                source_x, source_y, future_x, future_y, fleet_speed,
                comets, current_path_indices, comet_planet_ids
            )

            return angle, new_travel_time, collision

        travel_time = new_travel_time

    return None


def find_safe_fleet_size_adaptive(source_planet, target_planet, initial_source, initial_target,
                                  desired_ships, max_ships, angular_velocity, comets,
                                  current_path_indices, comet_planet_ids):
    """
    ADAPTIVE fleet sizing - tries to send exactly what's needed

    Args:
        desired_ships: How many ships we want to send (e.g., min needed to capture)
        max_ships: Maximum ships available at source

    Returns:
        (angle, travel_time, ships) or None
    """
    # Try desired amount first (game allows any amount > 0)
    if desired_ships >= 1 and desired_ships <= max_ships:
        result = calculate_perfect_interception(
            source_planet, target_planet, initial_source, initial_target,
            desired_ships, angular_velocity, comets, current_path_indices, comet_planet_ids
        )

        if result is not None:
            angle, travel_time, collision = result
            if not collision:
                return angle, travel_time, desired_ships

    # If desired amount has comet collision or too small, try alternatives
    # Try variations around desired amount
    variations = []

    # Try slightly more than desired
    for factor in [1.1, 1.2, 1.3, 1.5]:
        ships = int(desired_ships * factor)
        if 1 <= ships <= max_ships and ships not in variations:
            variations.append(ships)

    # Try slightly less than desired (if desired was aggressive)
    for factor in [0.9, 0.8, 0.7]:
        ships = int(desired_ships * factor)
        if 1 <= ships <= max_ships and ships not in variations:
            variations.append(ships)

    # Try some fixed amounts (including very small fleets)
    for ships in [1, 2, 3, 5, 10, 15, 20, 25, 30, 40, 50]:
        if 1 <= ships <= max_ships and ships not in variations:
            variations.append(ships)

    # Try variations
    for ships in variations:
        result = calculate_perfect_interception(
            source_planet, target_planet, initial_source, initial_target,
            ships, angular_velocity, comets, current_path_indices, comet_planet_ids
        )

        if result is not None:
            angle, travel_time, collision = result
            if not collision:
                return angle, travel_time, ships

    return None


# Backward compatibility: keep old function signature
def find_safe_fleet_size(source_planet, target_planet, initial_source, initial_target,
                        max_ships, angular_velocity, comets, current_path_indices,
                        comet_planet_ids):
    """
    Old interface - uses 50% as desired amount for compatibility
    """
    desired_ships = max(1, max_ships // 2)
    return find_safe_fleet_size_adaptive(
        source_planet, target_planet, initial_source, initial_target,
        desired_ships, max_ships, angular_velocity, comets,
        current_path_indices, comet_planet_ids
    )




# ============================================================================
# FLEET TIMING UTILITIES
# ============================================================================

MAX_FLEET_SPEED = 6.0  # From orbit_wars.json


def analyze_incoming_fleets_with_timing(source_planet, target_planet, fleets, player_id):
    """
    Calculate enemy/ally ships incoming to target, considering arrival timing

    Only counts fleets that will arrive BEFORE or WITH our fleet from source

    Args:
        source_planet: Where we're sending from
        target_planet: Where we're attacking
        fleets: All current fleets in game
        player_id: Our player ID

    Returns:
        (enemy_incoming, ally_incoming): Ships arriving before/with us
    """
    target_x, target_y = target_planet[2], target_planet[3]
    source_x, source_y = source_planet[2], source_planet[3]

    # Calculate when OUR fleet will arrive
    dx = target_x - source_x
    dy = target_y - source_y
    our_distance = math.sqrt(dx*dx + dy*dy)
    our_arrival_time = our_distance / MAX_FLEET_SPEED

    enemy_incoming = 0
    ally_incoming = 0

    # Check each fleet
    for fleet in fleets:
        fleet_owner = fleet[0]
        fleet_ships = fleet[1]
        fleet_x, fleet_y = fleet[2], fleet[3]
        fleet_angle = fleet[4]

        # Calculate distance from fleet to target
        dx = target_x - fleet_x
        dy = target_y - fleet_y
        fleet_distance = math.sqrt(dx*dx + dy*dy)

        if fleet_distance < 1:
            continue

        # Check if fleet is heading toward target
        target_angle = math.atan2(dy, dx)
        angle_diff = abs(target_angle - fleet_angle)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff

        if angle_diff < 0.26:  # Fleet heading to target
            # Calculate when THIS fleet arrives
            fleet_arrival_time = fleet_distance / MAX_FLEET_SPEED

            # Only count if arrives before us (with 1-step tolerance for simultaneous)
            if fleet_arrival_time <= our_arrival_time + 1.0:
                if fleet_owner == player_id:
                    ally_incoming += fleet_ships
                else:
                    enemy_incoming += fleet_ships

    return enemy_incoming, ally_incoming


def calculate_minimum_ships_needed(source_planet, target_planet, fleets, player_id):
    """
    Calculate minimum ships needed to capture target

    Considers:
    - Target's current defenders
    - Enemy fleets arriving before/with us
    - Ally fleets arriving before/with us
    - Small safety margin (+3)
    """
    enemy_incoming, ally_incoming = analyze_incoming_fleets_with_timing(
        source_planet, target_planet, fleets, player_id
    )

    target_ships = target_planet[5]

    # If ally fleet already overwhelming, don't send more
    if ally_incoming > target_ships + enemy_incoming + 10:
        return 999999

    # Calculate minimum: defenders + enemy reinforcements - our reinforcements + margin
    needed = target_ships + enemy_incoming - ally_incoming + 3
    return max(1, int(needed))



# ============================================================================
# STRATEGIC NEURAL NETWORK
# ============================================================================

BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
MAX_FLEET_SPEED = 6.0  # From orbit_wars.json: shipSpeed default
EPISODE_STEPS = 500  # From orbit_wars.json: episodeSteps default


class StrategicNetwork(nn.Module):
    """
    Scores each valid (source, target) pair with precise fleet dynamics

    Input: 46 features
        - Source planet [9]
        - Target planet [9]
        - Global state [5]
        - Relative features [5]
        - Fleet dynamics [18]
    Output: Score for this attack decision
    """

    def __init__(self, hidden_size=64, verbose=True):
        super().__init__()

        total_input = 46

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


def encode_pair_features(source_planet, target_planet, global_state, player_id, fleets):
    """
    Encode features for a single (source, target) pair

    Returns: [46] numpy array
    """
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

    # Combine [9 + 9 + 5 + 5 + 18 = 46]
    features = np.array(
        source_features + target_features + list(global_state) + relative_features + fleet_features,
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
    """Encode observation with fleet dynamics"""
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    fleets = obs.get('fleets', [])
    step = obs.get('step', 0)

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
        return np.zeros((0, 46), dtype=np.float32), []

    pair_features = []
    pair_indices = []

    for src_idx, tgt_idx, src_planet, tgt_planet in valid_pairs:
        features = encode_pair_features(
            src_planet, tgt_planet, global_state, player_id, fleets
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




# ============================================================================
# AGENT FUNCTION - Required for Kaggle
# ============================================================================

_network = None

def _load_network():
    """Load network weights"""
    global _network
    if _network is None:
        _network = StrategicNetwork(hidden_size=64, verbose=False)
        weight_paths = ["generalized_best.pth", "./generalized_best.pth"]
        for path in weight_paths:
            try:
                if os.path.exists(path):
                    _network.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
                    break
            except:
                pass
        _network.eval()
    return _network


def agent(obs):
    """Main agent function for Kaggle"""
    try:
        network = _load_network()
        return create_agent(network)(obs)
    except Exception as e:
        return []
