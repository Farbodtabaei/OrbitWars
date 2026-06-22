"""
JAX Policy - Action Generation (EXACT port of policy_numpy.py)

This is the action generation layer that connects the neural network to the game.
"""
import jax
import jax.numpy as jnp
from jax import vmap
from functools import partial
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from jax_strategic_agent import encode_pair_features
import orbit_wars_jax as game_jax

MAX_ACTIONS = 20
MAX_STEPS = 500
MAX_SEARCH_STEPS = 100  # Maximum steps to search for interception

# Game constants
CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MIN_SOURCE_SHIPS = 10.0


@jax.jit
def swap_coordinates(planet):
    """Swap [2] and [3] to convert Kaggle [Y,X] to policy [X,Y] format.

    This replicates submission's kaggle_to_jax_format() function.
    - JAX engine stores planets as [id, owner, Y, X, radius, ships, prod]
    - Policy expects [id, owner, X, Y, radius, ships, prod]
    - We swap positions [2] and [3] to convert between formats

    This is the KEY FIX that makes shooting accurate!
    """
    return jnp.array([
        planet[0],  # id
        planet[1],  # owner
        planet[3],  # swap: Y->X (position [3] -> position [2])
        planet[2],  # swap: X->Y (position [2] -> position [3])
        planet[4],  # radius
        planet[5],  # ships
        planet[6],  # production
    ])


@jax.jit
def swap_fleet_coordinates(fleet):
    """Swap [2] and [3] to convert fleet from engine [Y,X] to policy [X,Y] format.

    Fleet engine format: [id, owner, Y, X, angle, from_planet_id, ships]
    Fleet policy format:  [id, owner, X, Y, angle, from_planet_id, ships]

    This ensures fleets and planets use the same coordinate system for detection.
    """
    return jnp.array([
        fleet[0],  # id
        fleet[1],  # owner
        fleet[3],  # swap: Y->X (position [3] -> position [2])
        fleet[2],  # swap: X->Y (position [2] -> position [3])
        fleet[4],  # angle (unchanged)
        fleet[5],  # from_planet_id
        fleet[6],  # ships
    ])


@jax.jit
def calculate_fleet_speed(ships):
    """Fleet speed formula from competition."""
    ships = jnp.maximum(ships, 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * jnp.power(jnp.log(ships) / jnp.log(1000.0), 1.5)
    return jnp.minimum(speed, MAX_FLEET_SPEED)


@jax.jit
def is_colliding_with_sun(source_y, source_x, angle, ships, max_travel=100.0):
    """Check if a fleet launched from source at given angle would hit the sun.

    Uses fine-grained distance checks instead of time steps for better accuracy.

    Args:
        source_y, source_x: Source position (Y, X order to match NumPy!)
        max_travel: How far the fleet actually travels before reaching its target.
            CRITICAL: only the path UP TO the target counts. A fleet is consumed when
            it reaches its destination planet, so the sun lying somewhere FURTHER along
            the same bearing is irrelevant. Previously this always swept a fixed 100
            units, so any target with the sun behind it (along the same heading) was
            falsely rejected as a sun strike - silently killing many valid shots and
            throttling expansion. Defaults to 100.0 to preserve old behavior for callers
            that don't know the travel distance.
    """
    # Start position (just outside planet radius - approximate as 3.0)
    # Kaggle uses X = cos(angle), Y = sin(angle)
    start_x = source_x + 3.0 * jnp.cos(angle)
    start_y = source_y + 3.0 * jnp.sin(angle)

    # Direction vector (Kaggle convention)
    dir_x = jnp.cos(angle)
    dir_y = jnp.sin(angle)

    # Check many points along trajectory (use small distance increments)
    # This is more accurate than using time steps
    max_distance = 100.0  # Maximum distance to check
    distance_step = 0.5   # Check every 0.5 units
    num_checks = int(max_distance / distance_step)

    def check_distance(i):
        distance = i * distance_step
        y = start_y + dir_y * distance
        x = start_x + dir_x * distance

        # Out of bounds check - stop if we left the board
        out_of_bounds = (x < 0) | (x > BOARD_SIZE) | (y < 0) | (y > BOARD_SIZE)

        # Beyond the fleet's actual travel distance the fleet has already reached its
        # target and no longer exists - don't count a sun strike past that point.
        past_target = distance > max_travel

        # Distance from sun center
        dist_to_sun = jnp.sqrt((y - CENTER) ** 2 + (x - CENTER) ** 2)

        # Check if we're inside the sun (with small margin for safety)
        hits_sun = dist_to_sun < (SUN_RADIUS + 0.5)

        return hits_sun & ~out_of_bounds & ~past_target

    # Check all distance points
    checks = jnp.arange(num_checks)
    hits_arr = vmap(check_distance)(checks)

    return jnp.any(hits_arr)


@jax.jit
def is_planet_static(planet):
    """Check if planet doesn't orbit (outside rotation limit).

    Args:
        planet: SWAPPED format [id, owner, X, Y, ...] (after coordinate swap)
    """
    # After swap: planet[2]=X, planet[3]=Y
    # Use BACKWARDS variable names to match submission!
    y, x = planet[2], planet[3]  # y gets X, x gets Y!
    radius = planet[4]
    dx = x - CENTER
    dy = y - CENTER
    orbital_radius = jnp.sqrt(dx * dx + dy * dy)
    return orbital_radius + radius >= ROTATION_RADIUS_LIMIT


@jax.jit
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
    orbital_radius = jnp.sqrt(dx_initial * dx_initial + dy_initial * dy_initial)

    # Calculate initial angle (must match game engine's convention)
    # Standard convention: angle = atan2(dy, dx) for X = r*cos(angle), Y = r*sin(angle)
    initial_angle = jnp.arctan2(dy_initial, dx_initial)

    # Calculate angle at future step
    future_angle = initial_angle + angular_velocity * future_step

    # Calculate future position (MUST match Kaggle engine!)
    # Kaggle uses STANDARD polar: X = CENTER + r*cos(θ), Y = CENTER + r*sin(θ)
    rotated_x = CENTER + orbital_radius * jnp.cos(future_angle)
    rotated_y = CENTER + orbital_radius * jnp.sin(future_angle)

    # If static, return initial position; otherwise return rotated position
    # (Static planets stay at their initial position)
    future_x = jnp.where(is_static, initial_x, rotated_x)
    future_y = jnp.where(is_static, initial_y, rotated_y)

    return future_x, future_y


@jax.jit
def check_trajectory_collision_jax(source_x, source_y, angle, fleet_speed,
                                   arrival_steps, current_step, initial_planets,
                                   planet_mask, angular_velocity, target_id):
    """Check if trajectory collides with sun or orbiting planets (JIT-compatible).

    EXACT port of numpy version's check_trajectory_collision() with:
    - On-the-fly position prediction instead of cache (same formula)
    - Vectorized with vmap instead of Python loops
    - Fixed max steps (100) instead of dynamic

    Args:
        source_x, source_y: Fleet starting position
        angle: Fleet trajectory angle
        fleet_speed: Fleet speed
        arrival_steps: Number of steps until arrival
        current_step: Current game step
        initial_planets: [MAX_PLANETS, 7] initial planet positions
        planet_mask: [MAX_PLANETS] mask of valid planets
        angular_velocity: Planet rotation speed
        target_id: Target planet ID to exclude from collision check

    Returns:
        True if trajectory is safe, False if collision detected
    """
    # STEP 1: Check SUN collision first - but ONLY along the distance the fleet
    # actually travels before reaching its target (arrival_steps * fleet_speed).
    # A sun lying further along the same bearing never gets hit: the fleet is
    # consumed on arrival.
    sun_travel = arrival_steps.astype(jnp.float32) * fleet_speed
    sun_collision = is_colliding_with_sun(source_y, source_x, angle, 1, max_travel=sun_travel)

    # STEP 2: Check PLANET SWEEP collision - simulate fleet position at each step
    # Use fixed max for JIT compatibility (covers typical trajectories)
    MAX_TRAJECTORY_CHECKS = 100

    def check_step(step_i):
        """Check if fleet collides with any planet at this step."""
        # Only check steps strictly BEFORE arrival. At the arrival step the fleet is
        # consumed by the target planet (combat resolves), so a graze of some OTHER
        # planet at or after that step never actually happens - the fleet no longer
        # exists. Previously this used <= arrival_steps, which rejected valid shots
        # whose straight line merely passes near another planet right as/after the
        # fleet reaches its target (e.g. capturing a 7-ship neutral in 8 steps was
        # blocked because the path grazed a neighbor at step ~9), forcing the agent to
        # skip easy captures or use wastefully oversized fleets.
        should_check = (step_i >= 1) & (step_i < arrival_steps)

        # Fleet position at step i (Kaggle convention: X = cos, Y = sin)
        # EXACT match: source_x + cos(angle) * fleet_speed * i
        fleet_x = source_x + jnp.cos(angle) * fleet_speed * step_i
        fleet_y = source_y + jnp.sin(angle) * fleet_speed * step_i

        # Out of bounds check (EXACT match to numpy)
        out_of_bounds = (fleet_x < 0) | (fleet_x > BOARD_SIZE) | (fleet_y < 0) | (fleet_y > BOARD_SIZE)

        # Check against all planets
        def check_planet(planet_idx):
            planet = initial_planets[planet_idx]
            planet_id = planet[0]
            planet_radius = planet[4]

            # Skip target planet (EXACT match: if planet_id == target_id: continue)
            is_target = planet_id == target_id
            invalid = ~planet_mask[planet_idx] | is_target

            # predict_planet_position returns the fixed position for static planets and
            # the rotated position otherwise - so this works for BOTH cases.
            planet_is_static = is_planet_static(planet)

            # Get planet position at this step (step_to_check = current_step + i)
            step_to_check = current_step + step_i
            planet_x, planet_y = predict_planet_position(
                planet[2], planet[3],  # x, y from initial (FIXED: was swapped!)
                angular_velocity, step_to_check, planet_is_static
            )

            # Distance to planet (EXACT match: sqrt((fleet_x - planet_x)**2 + ...))
            dist = jnp.sqrt((fleet_x - planet_x)**2 + (fleet_y - planet_y)**2)

            # Collision if within planet radius (EXACT match: dist < planet_radius + 0.1)
            collision = dist < (planet_radius + 0.1)

            # The engine absorbs a fleet into ANY planet whose path it crosses - static
            # OR orbiting (it loops over all planets). So treat every non-target planet
            # as a blocker. Previously static planets were excluded (~is_orbiting), so
            # the agent fired shots a stationary planet in the path silently swallowed.
            return jnp.where(invalid, False, collision)

        # Check all planets at this step
        planet_indices = jnp.arange(initial_planets.shape[0])
        collisions = vmap(check_planet)(planet_indices)
        any_collision = jnp.any(collisions)

        # Return True if collision or out of bounds (only if we should check this step)
        return jnp.where(should_check, any_collision | out_of_bounds, False)

    # Check all steps along trajectory
    step_checks = jnp.arange(MAX_TRAJECTORY_CHECKS)
    collision_arr = vmap(check_step)(step_checks)
    planet_sweep_collision = jnp.any(collision_arr)

    # EXACT match to numpy return logic:
    # - Return False if sun collision OR planet sweep collision
    # - Return True if safe
    is_safe = ~sun_collision & ~planet_sweep_collision

    return is_safe


@jax.jit
def calculate_interception_angle(source_planet, target_planet, initial_target, ships,
                                 angular_velocity, current_step,
                                 max_iterations=20, lookahead_steps=0, initial_source=None,
                                 initial_planets=None, planet_mask=None):
    """Calculate angle for fleet to intercept moving target using TIME-BASED SEARCH.

    This is a JIT-compatible port of the numpy version's time-based search.
    Achieves equivalent ~98% accuracy by searching through possible arrival times.

    CRITICAL: All planet inputs MUST be in SWAPPED format [id, owner, X, Y, ...]
    Use swap_coordinates() to convert from engine format before calling this function.

    Algorithm:
    1. For static targets: direct shot
    2. For rotating targets:
       - Try all possible arrival times K in a range
       - For each K, predict where target will be at step K
       - Calculate if fleet can reach that position in K steps
       - Filter out trajectories that hit other planets (planet sweep)
       - Return the shortest valid path

    Args:
        source_planet: SWAPPED format [id, owner, X, Y, ...]
        target_planet: SWAPPED format [id, owner, X, Y, ...]
        initial_target: SWAPPED format [id, owner, X, Y, ...]
        initial_planets: [MAX_PLANETS, 7] SWAPPED format array for planet sweep
        planet_mask: [MAX_PLANETS] boolean mask for planet sweep detection
    """
    # Planets in SWAPPED format [id, owner, X, Y, ...] (after coordinate swap)
    # BUT: Use BACKWARDS variable names to match submission!
    # After swap: [2]=X, [3]=Y, but we assign to _y and _x (backwards!)
    source_y, source_x = source_planet[2], source_planet[3]  # source_y gets X!
    source_radius = source_planet[4]

    target_y, target_x = target_planet[2], target_planet[3]  # target_y gets X!
    target_radius = target_planet[4]

    initial_target_y, initial_target_x = initial_target[2], initial_target[3]  # _y gets X!

    fleet_speed = calculate_fleet_speed(ships)
    target_is_static = is_planet_static(target_planet)

    # Calculate current distance
    dx = target_x - source_x
    dy = target_y - source_y
    distance = jnp.sqrt(dx * dx + dy * dy)

    # For STATIC targets: shoot directly at current position
    def calculate_for_static():
        angle = jnp.arctan2(dy, dx)

        # Validate trajectory (Kaggle convention: X = cos, Y = sin)
        fleet_start_x = source_x + jnp.cos(angle) * (source_radius + 0.1)
        fleet_start_y = source_y + jnp.sin(angle) * (source_radius + 0.1)
        dist = jnp.sqrt((target_x - fleet_start_x)**2 + (target_y - fleet_start_y)**2) - target_radius

        # Invalid if too close
        valid = dist > 0.01
        # Only check for sun strike along the path UP TO the target (the fleet is
        # consumed on arrival; a sun behind the target is irrelevant).
        trajectory_valid = ~is_colliding_with_sun(source_y, source_x, angle, ships, max_travel=distance)

        return angle, valid & trajectory_valid

    def calculate_for_moving():
        # TIME-BASED SEARCH: try all possible arrival times K
        # Determine dynamic search range based on distance
        rough_dist = jnp.sqrt((target_x - source_x)**2 + (target_y - source_y)**2)
        max_K = jnp.minimum(jnp.floor(rough_dist / 1.0 + 20).astype(jnp.int32), MAX_SEARCH_STEPS)
        min_K = jnp.maximum(jnp.floor(rough_dist / 6.0 - 5).astype(jnp.int32), 1)

        # Vectorized search over all possible K values
        def check_arrival_time(K):
            """Check if we can intercept target at step K."""
            future_step = current_step + K

            # Predict target position at step K
            future_target_x, future_target_y = predict_planet_position(
                initial_target_x, initial_target_y,
                angular_velocity, future_step - 1, target_is_static
            )

            # Calculate angle to future position
            dx_future = future_target_x - source_x
            dy_future = future_target_y - source_y
            angle = jnp.arctan2(dy_future, dx_future)

            # Calculate distance (accounting for radii, Kaggle convention)
            fleet_start_x = source_x + jnp.cos(angle) * (source_radius + 0.1)
            fleet_start_y = source_y + jnp.sin(angle) * (source_radius + 0.1)

            dist = jnp.sqrt((future_target_x - fleet_start_x)**2 +
                           (future_target_y - fleet_start_y)**2) - target_radius

            # Check if distance is positive
            valid_distance = dist > 0.0

            # Calculate required travel time
            travel_time = dist / fleet_speed
            required_steps = jnp.ceil(travel_time)

            # Does the fleet arrive around step K? Exact equality (required_steps == K)
            # was too brittle: ceil() rounding plus the planet moving each step means the
            # true intercept often lands a step off the integer grid, so NO K matched and
            # the whole shot was dropped. Accept arrival within +/-1 step of K - close
            # enough that the fleet meets the planet within its capture window.
            timing_match = jnp.abs(required_steps - K) <= 1

            # Valid interception if: positive distance AND timing matches
            is_valid = valid_distance & timing_match

            # Return: (is_valid, K, angle)
            return is_valid, K, angle

        # Search all K values from min_K to max_K
        K_range = jnp.arange(MAX_SEARCH_STEPS)
        # Mask out K values outside [min_K, max_K]
        K_valid_mask = (K_range >= min_K) & (K_range < max_K)
        K_values = jnp.where(K_valid_mask, K_range + 1, 0)  # +1 because we start from 1, not 0

        # Vectorized check for all K values
        results = vmap(check_arrival_time)(K_values)
        is_valid_arr, _, angle_arr = results

        # Mask invalid K values
        is_valid_arr = is_valid_arr & K_valid_mask

        # PLANET SWEEP FILTERING: Check trajectories for collision with other planets
        # Only if initial_planets data is provided (check before tracing)
        if (initial_planets is not None) and (planet_mask is not None):
            # Filter candidates by checking for planet sweep collisions
            def check_candidate_trajectory(idx):
                """Check if this candidate's trajectory is safe."""
                K = K_values[idx]
                angle = angle_arr[idx]
                is_candidate = is_valid_arr[idx]

                # Check for trajectory collision (sun + planet sweep)
                # Note: check_trajectory_collision_jax uses source_x, source_y directly
                safe = check_trajectory_collision_jax(
                    source_x, source_y, angle, fleet_speed,
                    K, current_step, initial_planets, planet_mask,
                    angular_velocity, target_planet[0]  # target_id
                )

                # Valid only if both timing matches AND trajectory is safe
                return is_candidate & safe

            # Check all candidates
            candidate_indices = jnp.arange(MAX_SEARCH_STEPS)
            final_valid_arr = vmap(check_candidate_trajectory)(candidate_indices)
        else:
            # No filtering - accept all timing-valid candidates
            final_valid_arr = is_valid_arr

        has_valid = jnp.any(final_valid_arr)

        # Score each candidate by its ACTUAL simulated closest approach to the moving
        # target, then pick the minimum-miss candidate (not the shortest K). Timing in
        # whole steps is a poor proxy: a fleet that arrives a fraction of a step
        # early/late can still miss a rotating planet (e.g. K=20 timed "shorter" but
        # missed by 1.18u while K=21 hit by 0.89u). Simulating the miss distance picks
        # the true best shot. Mirrors policy_numpy._closest_approach.
        def candidate_miss(idx):
            K = K_values[idx]
            angle = angle_arr[idx]
            start_x = source_x + jnp.cos(angle) * (source_radius + 0.1)
            start_y = source_y + jnp.sin(angle) * (source_radius + 0.1)
            vx = jnp.cos(angle) * fleet_speed
            vy = jnp.sin(angle) * fleet_speed

            def step_dist(k):
                fx = start_x + vx * k
                fy = start_y + vy * k
                px, py = predict_planet_position(
                    initial_target_x, initial_target_y,
                    angular_velocity, (current_step + k) - 1, target_is_static)
                d = jnp.sqrt((px - fx) ** 2 + (py - fy) ** 2) - target_radius
                # only count steps up to ~arrival (K+1); ignore the rest
                return jnp.where(k <= K + 1, d, jnp.inf)

            dists = vmap(step_dist)(jnp.arange(MAX_SEARCH_STEPS))
            return jnp.min(dists)

        miss_arr = vmap(candidate_miss)(jnp.arange(MAX_SEARCH_STEPS))
        # Invalid candidates get +inf so they never win the argmin.
        scored = jnp.where(final_valid_arr, miss_arr, jnp.inf)
        best_idx = jnp.argmin(scored)
        best_angle = angle_arr[best_idx]

        # Fallback: aim at current position if no valid interception found
        fallback_angle = jnp.arctan2(dy, dx)

        final_angle = jnp.where(has_valid, best_angle, fallback_angle)

        return final_angle, has_valid

    # Choose calculation based on whether target is static
    angle, valid = jax.lax.cond(
        target_is_static,
        calculate_for_static,
        calculate_for_moving
    )

    return angle, valid


@jax.jit
def is_source_planet_safe(planet: jnp.ndarray,
                          fleets: jnp.ndarray,
                          fleet_mask: jnp.ndarray,
                          player_id: int) -> bool:
    """
    Check if a source planet is safe to send ships from.
    Returns False if planet will lose ownership to incoming attack.
    """
    planet_ships = planet[5]
    # KAGGLE FORMAT: [id, owner, X, Y, ...] - index 2=X, index 3=Y
    planet_x, planet_y = planet[2], planet[3]

    # Analyze incoming fleets
    ally_incoming = 0.0
    enemy_incoming = 0.0
    min_enemy_arrival = jnp.inf

    # KAGGLE FORMAT: [id, owner, X, Y, ...] - index 2=X, index 3=Y
    fleet_x, fleet_y = fleets[:, 2], fleets[:, 3]
    fleet_angle = fleets[:, 4]
    fleet_owner = fleets[:, 1].astype(jnp.int32)
    fleet_ships = fleets[:, 6]

    # Distance and heading check
    dx = planet_x - fleet_x
    dy = planet_y - fleet_y
    dist = jnp.sqrt(dx**2 + dy**2)

    # Check if heading toward this planet
    angle_to_planet = jnp.arctan2(dy, dx)
    angle_diff = jnp.abs(angle_to_planet - fleet_angle)
    angle_diff = jnp.where(angle_diff > jnp.pi, 2*jnp.pi - angle_diff, angle_diff)

    heading_to_planet = (angle_diff < 0.26) & (dist > 1.0) & fleet_mask  # ~15 degrees

    # Calculate arrival time
    arrival_time = dist / MAX_FLEET_SPEED

    # Count incoming ships
    ally_incoming = jnp.sum(jnp.where(
        heading_to_planet & (fleet_owner == player_id),
        fleet_ships,
        0
    ))
    enemy_incoming = jnp.sum(jnp.where(
        heading_to_planet & (fleet_owner != player_id),
        fleet_ships,
        0
    ))

    # Find earliest enemy arrival
    enemy_fleets = heading_to_planet & (fleet_owner != player_id)
    has_enemy = jnp.any(enemy_fleets)
    min_enemy_arrival = jnp.where(
        has_enemy,
        jnp.min(jnp.where(enemy_fleets, arrival_time, jnp.inf)),
        jnp.inf
    )

    # If no enemy threat, safe
    safe_no_threat = min_enemy_arrival == jnp.inf

    # Predict outcome
    predicted_ships = planet_ships + ally_incoming - enemy_incoming

    return safe_no_threat | (predicted_ships > 0)  # Safe if we'll still control it


@partial(jax.jit, static_argnums=(1,))
def generate_actions_from_dual_network(params, network, state, player_id):
    """
    Generate actions using dual-head network (JIT-compatible)

    Args:
        params: Network parameters
        network: Dual-head network instance
        state: Game state (with planets in Kaggle [Y,X] format)
        player_id: Player ID (0-3)

    Returns:
        actions: [MAX_ACTIONS, 3] array of [planet_idx_from, planet_idx_to, ships]
    """
    # CRITICAL: Apply coordinate swap to convert engine format to policy format
    # Engine stores [Y, X], policy expects [X, Y]
    planets_kaggle = state.planets
    planets = jax.vmap(swap_coordinates)(planets_kaggle)

    initial_planets_kaggle = state.initial_planets
    initial_planets = jax.vmap(swap_coordinates)(initial_planets_kaggle)

    # CRITICAL: Fleets also need coordinate swap! Format: [id, owner, Y, X, angle, from, ships]
    fleets_kaggle = state.fleets
    fleets = jax.vmap(swap_coordinates)(fleets_kaggle)

    planet_mask = state.planet_mask
    fleet_mask = state.fleet_mask

    # Global state features
    step_norm = state.step.astype(jnp.float32) / state.episode_steps.astype(jnp.float32)
    time_remaining = 1.0 - step_norm

    def count_player_ships(pid):
        planet_ships = jnp.sum(jnp.where((planets[:, 1] == pid) & planet_mask, planets[:, 5], 0))
        fleet_ships = jnp.sum(jnp.where((fleets[:, 1] == pid) & fleet_mask, fleets[:, 6], 0))
        return planet_ships + fleet_ships

    all_player_ships = vmap(count_player_ships)(jnp.arange(4))
    my_ships = all_player_ships[player_id]
    enemy_ships = jnp.sum(all_player_ships) - my_ships

    leader_id_raw = jnp.argmax(all_player_ships)
    leader_id = jnp.where(all_player_ships[leader_id_raw] > my_ships * 1.2, leader_id_raw, -1)

    # Global state [4 features] - step_norm removed (redundant with time_remaining)
    global_state = jnp.array([
        time_remaining,  # Time left (more actionable than steps elapsed)
        my_ships / 1000.0,
        enemy_ships / 1000.0,
        (my_ships - enemy_ships) / 1000.0
    ])

    # Identify comets by checking if planet ID is in comet_planet_ids
    comet_ids = state.comet_planet_ids.flatten()  # Shape: [MAX_COMETS * 4]

    # For each planet, check if its ID matches any comet ID
    def is_not_comet(planet_id):
        # Comet IDs are typically > 100 (assigned after initial planets)
        # But safer to check the actual comet_planet_ids array
        is_comet = jnp.any(comet_ids == planet_id)
        return ~is_comet

    # Vectorized check for all planets
    not_comet_mask = jax.vmap(lambda idx: jnp.where(
        planet_mask[idx],
        is_not_comet(planets[idx, 0]),
        True
    ))(jnp.arange(planets.shape[0]))

    # Filter 1: Minimum ships threshold (< 10 ships not viable as source)
    sufficient_ships_mask = planets[:, 5] >= MIN_SOURCE_SHIPS

    # Filter 2: Safety check - exclude planets under imminent attack
    # Vectorized safety check for all planets
    def check_planet_safety(idx):
        # Only check planets that are owned by us and pass initial filters
        is_candidate = planet_mask[idx] & (planets[idx, 1] == player_id) & not_comet_mask[idx]
        return jnp.where(
            is_candidate,
            is_source_planet_safe(planets[idx], fleets, fleet_mask, player_id),
            False  # Invalid planets are not safe sources
        )

    safe_from_attack_mask = jax.vmap(check_planet_safety)(jnp.arange(planets.shape[0]))

    # Find my planets (sources) - exclude comets, low-ship planets, and those under attack
    valid_source_mask = (
        (planets[:, 1] == player_id) &  # Owned by player
        planet_mask &                    # Valid planet
        not_comet_mask &                 # Not a comet
        sufficient_ships_mask &          # Has >= 10 ships
        safe_from_attack_mask            # Not about to lose ownership
    )
    # Get ALL valid source planets (up to MAX_PLANETS, padded with -1)
    my_planet_indices = jnp.where(valid_source_mask, size=game_jax.MAX_PLANETS, fill_value=-1)[0]

    # Find target planets (ALL except comets) - can be owned, enemy, or neutral
    target_mask = planet_mask & not_comet_mask
    # Get ALL valid target planets (up to MAX_PLANETS, padded with -1)
    target_indices = jnp.where(target_mask, size=game_jax.MAX_PLANETS, fill_value=-1)[0]

    # PRE-COMPUTE fleet arrivals for ALL planets ONCE (5x memory optimization!)
    from jax_strategic_agent import get_fleet_arrivals_to_planet

    def compute_arrivals_for_planet(planet_idx):
        """Compute fleet arrivals to this planet (runs expensive vmap ONCE)."""
        valid = planet_mask[planet_idx]
        planet = planets[planet_idx]
        planet_id = planet[0]

        # Find initial planet by ID (use SWAPPED initial_planets)
        initial_idx = jnp.argmax(initial_planets[:, 0] == planet_id)
        initial_planet = initial_planets[initial_idx]

        def do_compute(_):
            return get_fleet_arrivals_to_planet(
                planet, initial_planet,
                fleets, fleet_mask, player_id,  # Use swapped fleets to match swapped planets
                state.angular_velocity, state.step,
                max_arrival_time=50.0  # Max window we'll ever need
            )

        def return_zeros(_):
            num_fleets = state.fleets.shape[0]
            return (jnp.zeros(num_fleets), jnp.zeros(num_fleets), jnp.full(num_fleets, 999.0))

        return jax.lax.cond(valid, do_compute, return_zeros, operand=None)

    # Shape: [MAX_PLANETS, num_fleets, 3] where 3 = (enemy_ships, ally_ships, arrival_time)
    precomputed_arrivals = jax.vmap(compute_arrivals_for_planet)(jnp.arange(planets.shape[0]))

    # Score all pairs (up to MAX_PLANETS x MAX_PLANETS pairs) using DUAL HEAD
    def score_pair(src_idx, tgt_idx):
        valid = (src_idx >= 0) & (tgt_idx >= 0)

        # Prevent same planet to same planet (can't send ships to self)
        same_planet = src_idx == tgt_idx
        valid = valid & (~same_planet)

        source = planets[src_idx]
        target = planets[tgt_idx]

        # Get pre-computed arrivals for source and target
        src_arrivals = (precomputed_arrivals[0][src_idx], precomputed_arrivals[1][src_idx], precomputed_arrivals[2][src_idx])
        tgt_arrivals = (precomputed_arrivals[0][tgt_idx], precomputed_arrivals[1][tgt_idx], precomputed_arrivals[2][tgt_idx])

        # Encode features (v8 Phase 3 - 20 features, memory optimized with pre-computation)
        features = encode_pair_features(
            source, target, global_state, player_id,
            state,  # Pass full GameState
            leader_id,
            planets, planet_mask,
            src_arrivals, tgt_arrivals  # Pass pre-computed arrivals!
        )

        # Get score AND ship_fraction from dual-head network
        score, ship_fraction = network.apply(params, features[None, :])
        score = score[0]
        ship_fraction = ship_fraction[0]

        return (
            jnp.where(valid, score, -1e9),
            jnp.where(valid, ship_fraction, 0.5)
        )

    # Score all pairs
    scores_and_fractions = jax.vmap(
        lambda src: jax.vmap(lambda tgt: score_pair(src, tgt))(target_indices)
    )(my_planet_indices)

    scores = scores_and_fractions[0]  # [MAX_PLANETS sources, MAX_PLANETS targets]
    ship_fractions = scores_and_fractions[1]  # [MAX_PLANETS sources, MAX_PLANETS targets]

    # Select top MAX_ACTIONS pairs
    num_targets = game_jax.MAX_PLANETS  # For index calculation
    flat_scores = scores.flatten()
    flat_fractions = ship_fractions.flatten()
    flat_indices = jnp.argsort(-flat_scores)[:MAX_ACTIONS]

    # PER-SOURCE SHIP BUDGETING (critical fix 2026-06-21).
    # The old code vmapped make_action INDEPENDENTLY over the top-MAX_ACTIONS pairs, and
    # each read the source's FULL ship count (source[5]) to size its fleet. When several
    # of the top pairs share one source (always true early game, when the agent owns few
    # planets), they ALL tried to send ~fraction*full_ships from the SAME planet. The
    # engine applies launches sequentially with an overdraft guard, so only the FIRST
    # fleet fired and the rest silently failed - the agent dumped its home planet into one
    # fleet on turn 1, stranded itself at 1 weak planet, dropped to 0 actions (no planet
    # left above the source-ship threshold), and lost. This was invisible vs other
    # networks (same bug, symmetric -> ~50%) but fatal vs the precise agent, which budgets
    # ships per source and never overcommits (-> the network scored exactly 0% vs precise).
    # Fix: process the selected pairs SEQUENTIALLY via lax.scan, carrying ships already
    # committed per source, and size each fleet against the REMAINING ships - mirroring the
    # precise agent's `my_ships = source[5] - spent`. No more silently-dropped launches.
    n_sources = my_planet_indices.shape[0]

    def make_action(spent, idx):
        flat_idx = flat_indices[idx]
        valid = flat_scores[flat_idx] > -1e8

        src_i = flat_idx // num_targets
        tgt_i = flat_idx % num_targets

        src_planet_idx = my_planet_indices[src_i]
        tgt_planet_idx = target_indices[tgt_i]

        source = planets[src_planet_idx]
        target = planets[tgt_planet_idx]
        initial_target = initial_planets[tgt_planet_idx]

        # Ships still available at this source AFTER earlier launches this turn.
        already_spent = spent[src_i]
        available_ships = source[5] - already_spent

        fraction = flat_fractions[flat_idx]
        ships_to_send = jnp.floor(available_ships * fraction)
        ships_to_send = jnp.minimum(ships_to_send, available_ships)  # never overdraft

        angle, angle_valid = calculate_interception_angle(
            source, target, initial_target, ships_to_send,
            state.angular_velocity, state.step,
            initial_planets=initial_planets,
            planet_mask=planet_mask
        )

        planet_id = source[0]
        # Require at least 1 ship AND that the source actually had ships left to give.
        can_send = valid & angle_valid & (ships_to_send >= 1.0) & (available_ships >= 1.0)
        ships_final = jnp.where(can_send, ships_to_send, 0.0)

        # Record the spend so later actions from this same source see less available.
        new_spent = spent.at[src_i].add(ships_final)

        action = jnp.where(
            can_send,
            jnp.array([planet_id, angle, ships_final], dtype=jnp.float32),
            jnp.array([-1.0, -1.0, -1.0], dtype=jnp.float32)
        )
        return new_spent, action

    spent_init = jnp.zeros(n_sources, dtype=jnp.float32)
    _, actions = jax.lax.scan(make_action, spent_init, jnp.arange(MAX_ACTIONS))
    return actions


if __name__ == "__main__":
    print("="*80)
    print("Dual-Head Policy Test")
    print("="*80)
    print()

    from jax import random
    from jax_network import StrategicNetworkDualHead
    import orbit_wars_jax as game_jax

    # Initialize network
    key = random.PRNGKey(0)
    network = StrategicNetworkDualHead(hidden_size=64)
    dummy = jnp.ones((1, 53))  # 53 features (ES training optimized)
    params = network.init(key, dummy)

    print("Testing dual-head policy generation...")

    # Create test game
    config = game_jax.Configuration(num_agents=2, episodeSteps=500)
    state = game_jax.init_game_state(42, config)

    # Generate actions
    actions = generate_actions_from_dual_network(params, network, state, 0)

    print(f"Actions shape: {actions.shape}")
    print(f"Expected: (20, 3)")

    # Count valid actions
    valid = jnp.sum(actions[:, 0] >= 0)
    print(f"Valid actions: {int(valid)}")

    # Show first few actions
    print("\nFirst 5 actions:")
    for i in range(min(5, int(valid))):
        from_idx, to_idx, ships = actions[i]
        print(f"  {i+1}. From planet {int(from_idx)} to planet {int(to_idx)}, ships {int(ships)}")

    # Check ship fractions are being used
    if int(valid) > 0:
        action_ships = actions[actions[:, 0] >= 0, 2]
        print(f"\nShips being sent: {[int(s) for s in action_ships[:5]]}")
        print("  (These should vary based on learned fractions, not always 100%)")

    print()
    print("="*80)
    print("Policy Features:")
    print("  • Dual-head network: score + ship_fraction")
    print("  • JIT-compiled: vmap for all operations")
    print("  • Learned allocation: ships per target")
    print("  • Reserves: keeps 5-90% based on policy")
    print("="*80)
