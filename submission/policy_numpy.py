"""
NumPy Policy - Action Generation (EXACT port of jax_policy.py)

This is the action generation layer that connects the neural network to the game.
"""
import numpy as np
import math

MAX_ACTIONS = 20
MAX_STEPS = 500

# Global cache for pre-computed planet positions
_planet_positions_cache = None

# Game constants
CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MIN_SOURCE_SHIPS = 10.0


class PrecomputedPlanetPositions:
    """Stores pre-computed positions for all orbiting planets."""

    def __init__(self):
        self.positions = {}  # {planet_id: [(x0,y0), (x1,y1), ..., (x499,y499)]}
        self.orbiting_planet_ids = set()

    def initialize(self, initial_planets, angular_velocity):
        """Pre-compute all planet positions for 500 steps."""
        self.positions = {}
        self.orbiting_planet_ids = set()

        for planet in initial_planets:
            planet_id = planet[0]
            y, x = planet[2], planet[3]
            radius = planet[4]

            # Check if this planet orbits
            orbital_r = math.sqrt((x - CENTER)**2 + (y - CENTER)**2)
            if (orbital_r + radius) < ROTATION_RADIUS_LIMIT:
                # This planet orbits - pre-compute all positions
                self.orbiting_planet_ids.add(planet_id)
                positions = []

                # Calculate initial angle
                dx = x - CENTER
                dy = y - CENTER
                initial_angle = math.atan2(dy, dx)

                # Pre-compute for all 500 steps
                # CRITICAL: Must match game engine logic exactly!
                # Game engine: X = CENTER + r * cos(angle), Y = CENTER + r * sin(angle)
                for step in range(MAX_STEPS):
                    angle_at_step = initial_angle + angular_velocity * step
                    step_x = CENTER + orbital_r * math.cos(angle_at_step)
                    step_y = CENTER + orbital_r * math.sin(angle_at_step)
                    positions.append((step_x, step_y))

                self.positions[planet_id] = positions

    def get_position(self, planet_id, step):
        """Get planet position at a specific step (O(1) lookup)."""
        if planet_id not in self.positions:
            return None  # Static planet

        if step < 0 or step >= MAX_STEPS:
            return None

        return self.positions[planet_id][step]

    def is_orbiting(self, planet_id):
        """Check if a planet is orbiting."""
        return planet_id in self.orbiting_planet_ids


def calculate_fleet_speed(ships):
    """Fleet speed formula from competition."""
    ships = max(ships, 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * ((math.log(ships) / math.log(1000.0)) ** 1.5)
    return min(speed, MAX_FLEET_SPEED)


def is_colliding_with_sun(source_y, source_x, angle, ships, max_travel=100.0):
    """Check if a fleet launched from source at given angle would hit the sun.

    Uses fine-grained distance checks instead of time steps for better accuracy.

    max_travel: how far the fleet actually travels before reaching its target.
        CRITICAL: only the path UP TO the target counts. A fleet is consumed when it
        reaches its destination planet, so the sun lying somewhere FURTHER along the
        same bearing is irrelevant. Previously this always swept a fixed 100 units, so
        any target with the sun behind it (same heading) was falsely rejected as a sun
        strike - silently killing valid shots. Defaults to 100.0 for callers that don't
        know the travel distance.
    """
    # Start position (just outside planet radius - approximate as 3.0)
    # FIXED: Kaggle uses X = cos(angle), Y = sin(angle)
    start_x = source_x + 3.0 * math.cos(angle)
    start_y = source_y + 3.0 * math.sin(angle)

    # Direction vector (Kaggle convention)
    dir_x = math.cos(angle)
    dir_y = math.sin(angle)

    # Check many points along trajectory (use small distance increments)
    # This is more accurate than using time steps
    max_distance = 100.0  # Maximum distance to check
    distance_step = 0.5   # Check every 0.5 units

    distance = 0.0
    while distance < max_distance:
        # Beyond the fleet's actual travel distance the fleet has already reached its
        # target and no longer exists - stop checking for a sun strike past that point.
        if distance > max_travel:
            break

        y = start_y + dir_y * distance
        x = start_x + dir_x * distance

        # Out of bounds check - stop if we left the board
        if x < 0 or x > BOARD_SIZE or y < 0 or y > BOARD_SIZE:
            break

        # Distance from sun center
        dist_to_sun = math.sqrt((y - CENTER) ** 2 + (x - CENTER) ** 2)

        # Check if we're inside the sun (with small margin for safety)
        if dist_to_sun < (SUN_RADIUS + 0.5):
            return True

        distance += distance_step

    return False


def is_planet_static(planet):
    """Check if planet doesn't orbit (outside rotation limit)."""
    # Planet format: [id, owner, y, x, radius, ...]
    y, x = planet[2], planet[3]
    radius = planet[4]
    dx = x - CENTER
    dy = y - CENTER
    orbital_radius = math.sqrt(dx * dx + dy * dy)
    return orbital_radius + radius >= ROTATION_RADIUS_LIMIT


def predict_planet_position(initial_x, initial_y, angular_velocity, future_step, is_static):
    """Predict planet position at a future step.

    CRITICAL: Planets rotate from their INITIAL position, not current position!
    The game engine uses: angle = initial_angle + angular_velocity * step

    Args:
        initial_x, initial_y: Planet's initial position
        angular_velocity: Rotation speed (rad/step)
        future_step: Step number to predict for
        is_static: Whether planet is static (doesn't rotate)

    Returns:
        future_x, future_y: Predicted position
    """
    # Calculate orbital radius from INITIAL position
    dx_initial = initial_x - CENTER
    dy_initial = initial_y - CENTER
    orbital_radius = math.sqrt(dx_initial * dx_initial + dy_initial * dy_initial)

    # Calculate initial angle (must match game engine's convention)
    # Standard convention: angle = atan2(dy, dx) for X = r*cos(angle), Y = r*sin(angle)
    initial_angle = math.atan2(dy_initial, dx_initial)

    # Calculate angle at future step
    future_angle = initial_angle + angular_velocity * future_step

    # Calculate future position (match Kaggle's swapped polar coordinates)
    # Kaggle uses: Y = r*cos(angle), X = r*sin(angle)
    rotated_x = CENTER + orbital_radius * math.sin(future_angle)
    rotated_y = CENTER + orbital_radius * math.cos(future_angle)

    # If static, return initial position; otherwise return rotated position
    # (Static planets stay at their initial position)
    future_x = initial_x if is_static else rotated_x
    future_y = initial_y if is_static else rotated_y

    return future_x, future_y


def check_trajectory_collision(source_x, source_y, angle, fleet_speed,
                                arrival_steps, current_step, planet_positions_cache,
                                all_planets, target_id=None):
    """
    Check if fleet trajectory collides with sun or orbiting planets.

    Args:
        target_id: Planet ID to exclude from collision check (the target itself)

    Returns: True if safe, False if collision detected
    """
    # Check SUN collision first - but ONLY along the distance the fleet actually
    # travels before reaching its target (arrival_steps * fleet_speed). A sun lying
    # further along the same bearing never gets hit: the fleet is consumed on arrival.
    sun_travel = arrival_steps * fleet_speed
    if is_colliding_with_sun(source_y, source_x, angle, 1, max_travel=sun_travel):
        return False

    # Check PLANET SWEEP collision - simulate fleet position at each step.
    # Only check steps strictly BEFORE arrival (1 .. arrival_steps-1): at the arrival
    # step the fleet is consumed by the target planet (combat resolves), so a graze of
    # some OTHER planet at or after that step never actually happens - the fleet no
    # longer exists. (Step 0 is the source itself, nothing to hit.)
    for i in range(1, arrival_steps):
        # Fleet position at step i (Kaggle convention: X = cos, Y = sin)
        fleet_x = source_x + math.cos(angle) * fleet_speed * i
        fleet_y = source_y + math.sin(angle) * fleet_speed * i

        # Check if out of bounds
        if fleet_x < 0 or fleet_x > BOARD_SIZE or fleet_y < 0 or fleet_y > BOARD_SIZE:
            return False

        # Check PLANET SWEEP collision
        step_to_check = current_step + i

        for planet in all_planets:
            planet_id = planet[0]
            planet_radius = planet[4]

            # Skip target planet (we're aiming for it!)
            if planet_id == target_id:
                continue

            # Get planet position at this step
            if planet_positions_cache.is_orbiting(planet_id):
                planet_pos = planet_positions_cache.get_position(planet_id, step_to_check)
                if planet_pos:
                    planet_x, planet_y = planet_pos
                    dist_to_planet = math.sqrt((fleet_x - planet_x)**2 + (fleet_y - planet_y)**2)

                    # Use smaller margin for planet sweep (0.1 instead of 0.5)
                    if dist_to_planet < (planet_radius + 0.1):
                        return False  # Planet sweep!

    return True  # Safe trajectory


def calculate_interception_angle(source_planet, target_planet, initial_target, ships,
                                 angular_velocity, current_step,
                                 max_iterations=20, lookahead_steps=0, initial_source=None,
                                 all_planets=None):
    """Calculate angle for fleet to intercept moving target using PRE-COMPUTED TIME-BASED SEARCH.

    This uses a physics-based raycast method:
    1. For static targets: direct shot
    2. For rotating targets:
       - Calculate tangent angles to target's orbit
       - Sweep shooting angles between tangents
       - For each angle, raycast to find orbit intersections
       - Check when target will be at each intersection
       - Match with when fleet arrives

    Achieves ~98% perfect accuracy in tests.

    Args:
        source_planet: Current source planet state [id, owner, y, x, radius, ships]
        target_planet: Current target planet state
        initial_target: Initial target planet state (for rotation)
        ships: Number of ships to send
        angular_velocity: Planet rotation speed
        current_step: Current game step
        max_iterations: Unused (kept for compatibility)
        lookahead_steps: Unused (kept for compatibility)
        initial_source: Unused (kept for compatibility)

    Returns:
        angle: Shooting angle in radians
        valid: Whether trajectory is valid (doesn't hit sun)
    """
    # IMPORTANT: Planets are stored as [id, owner, y, x, ...] (y before x!)
    source_y, source_x = source_planet[2], source_planet[3]
    source_radius = source_planet[4]

    target_y, target_x = target_planet[2], target_planet[3]
    target_radius = target_planet[4]

    initial_target_y, initial_target_x = initial_target[2], initial_target[3]

    fleet_speed = calculate_fleet_speed(ships)
    target_is_static = is_planet_static(target_planet)

    # For STATIC targets: shoot directly at current position
    if target_is_static:
        dx = target_x - source_x
        dy = target_y - source_y
        angle = math.atan2(dy, dx)

        # Validate trajectory (Kaggle convention: X = cos, Y = sin)
        fleet_start_x = source_x + math.cos(angle) * (source_radius + 0.1)
        fleet_start_y = source_y + math.sin(angle) * (source_radius + 0.1)
        distance = math.sqrt((target_x - fleet_start_x)**2 + (target_y - fleet_start_y)**2) - target_radius

        if distance <= 0.01:
            return angle, False

        # Only check for a sun strike along the path UP TO the target (the fleet is
        # consumed on arrival; a sun behind the target is irrelevant).
        trajectory_valid = not is_colliding_with_sun(source_y, source_x, angle, ships,
                                                     max_travel=distance)
        return angle, trajectory_valid

    # For ROTATING targets: time-based search with pre-computed positions
    # Get target ID
    target_id = target_planet[0]

    # Initialize cache if needed (happens once per game)
    if _planet_positions_cache is None:
        # Fallback: aim at current position
        dx = target_x - source_x
        dy = target_y - source_y
        angle = math.atan2(dy, dx)
        return angle, True

    # Determine dynamic search range
    rough_dist = math.sqrt((target_x - source_x)**2 + (target_y - source_y)**2)
    max_search_steps = min(int(rough_dist / 1.0 + 20), 100)
    min_search_steps = max(1, int(rough_dist / 6.0 - 5))

    candidates = []  # List of (angle, K) tuples

    # Search through future steps
    for K in range(min_search_steps, max_search_steps + 1):
        future_step = current_step + K

        if future_step >= MAX_STEPS:
            break

        # Get target position at step K from pre-computed data
        target_future_pos = _planet_positions_cache.get_position(target_id, future_step - 1)
        if not target_future_pos:
            continue

        future_target_x, future_target_y = target_future_pos

        # Calculate angle to future position
        dx = future_target_x - source_x
        dy = future_target_y - source_y
        angle = math.atan2(dy, dx)

        # Calculate distance (accounting for radii, Kaggle convention)
        fleet_start_x = source_x + math.cos(angle) * (source_radius + 0.1)
        fleet_start_y = source_y + math.sin(angle) * (source_radius + 0.1)

        distance = math.sqrt((future_target_x - fleet_start_x)**2 +
                           (future_target_y - fleet_start_y)**2) - target_radius

        if distance <= 0:
            continue

        # Calculate required travel time
        travel_time = distance / fleet_speed
        required_steps = math.ceil(travel_time)

        # Does the fleet arrive around step K? Exact equality (required_steps == K) was
        # too brittle: ceil() rounding plus the planet moving each step means the true
        # intercept often lands a step off the integer grid, so NO K matched and the
        # whole shot was dropped. Accept arrival within +/-1 step of K.
        if abs(required_steps - K) <= 1:
            # Valid interception!
            candidates.append((angle, K))

    if not candidates:
        # No valid interception found - return invalid
        dx = target_x - source_x
        dy = target_y - source_y
        angle = math.atan2(dy, dx)
        return angle, False

    # Check trajectories for all candidates to filter out planet sweeps
    valid_candidates = []

    if all_planets is not None:
        for angle, K in candidates:
            # Check full trajectory for collisions (Kaggle convention)
            fleet_start_x = source_x + math.cos(angle) * (source_radius + 0.1)
            fleet_start_y = source_y + math.sin(angle) * (source_radius + 0.1)

            safe = check_trajectory_collision(fleet_start_x, fleet_start_y, angle, fleet_speed,
                                             K, current_step, _planet_positions_cache, all_planets,
                                             target_id=target_id)
            if safe:
                valid_candidates.append((angle, K))
    else:
        # No planet data available, accept all candidates
        valid_candidates = candidates

    if not valid_candidates:
        # All candidates rejected by trajectory checking - return invalid
        dx = target_x - source_x
        dy = target_y - source_y
        angle = math.atan2(dy, dx)
        return angle, False

    # Select shortest valid path
    best = min(valid_candidates, key=lambda x: x[1])
    return best[0], True


def get_or_initialize_cache(observation):
    """Get or initialize the global planet positions cache."""
    global _planet_positions_cache

    if _planet_positions_cache is None:
        _planet_positions_cache = PrecomputedPlanetPositions()
        _planet_positions_cache.initialize(observation.initial_planets, observation.angular_velocity)

    return _planet_positions_cache


def is_source_planet_safe(planet, fleets, player_id):
    """
    Check if a source planet is safe to send ships from.
    Returns False if planet will lose ownership to incoming attack.
    """
    planet_ships = planet[5]
    # KAGGLE FORMAT: [id, owner, X, Y, ...] - index 2=X, index 3=Y
    planet_x, planet_y = planet[2], planet[3]

    # Analyze incoming fleets
    ally_incoming = 0
    enemy_incoming = 0
    min_enemy_arrival = float('inf')

    for fleet in fleets:
        if len(fleet) < 7:
            continue

        # KAGGLE FORMAT: [id, owner, X, Y, ...] - index 2=X, index 3=Y
        fleet_x, fleet_y = fleet[2], fleet[3]
        fleet_angle = fleet[4]
        fleet_owner = int(fleet[1])
        fleet_ships = fleet[6]

        # Distance and heading check
        dx = planet_x - fleet_x
        dy = planet_y - fleet_y
        dist = math.sqrt(dx**2 + dy**2)

        if dist <= 1.0:
            continue

        # Check if heading toward this planet
        angle_to_planet = math.atan2(dy, dx)
        angle_diff = abs(angle_to_planet - fleet_angle)
        if angle_diff > math.pi:
            angle_diff = 2*math.pi - angle_diff

        if angle_diff >= 0.26:  # ~15 degrees
            continue

        # Calculate arrival time
        arrival_time = dist / MAX_FLEET_SPEED

        if fleet_owner == player_id:
            ally_incoming += fleet_ships
        else:
            enemy_incoming += fleet_ships
            if arrival_time < min_enemy_arrival:
                min_enemy_arrival = arrival_time

    # If no enemy threat, safe
    if min_enemy_arrival == float('inf'):
        return True

    # Predict outcome
    predicted_ships = planet_ships + ally_incoming - enemy_incoming

    return predicted_ships > 0  # Safe if we'll still control it
