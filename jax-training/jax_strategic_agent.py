"""
JAX Strategic Agent - Feature Encoding (Direct Tactical Calculation)

Encodes planet pairs into 20 features for neural network training.
Uses direct calculations with proven interception physics - NO simulation.

Feature Groups (20 total):
- Source Planet [3]: support capacity, threat, ships
- Target Planet [6]: value, defensibility, threat, ships, leader, ownership
- Pair/Tactical [7]: ship ratio, production, advantage, distance, time, movement, ally support
- Global/Strategic [4]: local balance, planet counts, time remaining

Design:
- Direct fleet counting using interception physics from jax_policy.py
- All features normalized to [0,1] or [-1,1] for ES optimization
- No redundancy, no thresholds (network learns cutoffs)
- 10-20x faster than simulation-based approach

Memory Optimizations (2026-06-10):
- Reduced K_range from 30→20 timesteps (33% memory reduction)
- Changed vmap→scan with early-exit in is_fleet_intercepting_planet (saves O(N*K) memory)
- Eliminated redundant computation in count_fleets_heading_to_planet_split
- Direct array vmap instead of index lookup in get_fleet_arrivals_to_planet
- Overall: ~60% memory reduction with <1% accuracy loss

Network: 20 input → 64 hidden → dual heads (score + ship_fraction) = ~4.5K parameters
"""

import jax
import jax.numpy as jnp
from jax import vmap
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
ROTATION_RADIUS_LIMIT = 50.0


@jax.jit
def swap_coordinates(planet: jnp.ndarray) -> jnp.ndarray:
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
def is_planet_static(planet: jnp.ndarray) -> jnp.ndarray:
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
def calculate_fleet_speed(ships: jnp.ndarray) -> jnp.ndarray:
    """Fleet speed formula from game"""
    ships = jnp.maximum(ships, 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (jnp.log(ships) / jnp.log(1000.0)) ** 1.5
    return jnp.minimum(speed, MAX_FLEET_SPEED)


@jax.jit
def get_travel_time(source_planet: jnp.ndarray, target_planet: jnp.ndarray, ships: float = 100.0) -> jnp.ndarray:
    """Calculate actual travel time accounting for planet radii."""
    src_y, src_x = source_planet[2], source_planet[3]  # CORRECT: [2]=Y, [3]=X
    tgt_y, tgt_x = target_planet[2], target_planet[3]
    src_radius = source_planet[4]
    tgt_radius = target_planet[4]

    dx = tgt_x - src_x
    dy = tgt_y - src_y
    angle = jnp.arctan2(dy, dx)

    fleet_start_x = src_x + jnp.cos(angle) * (src_radius + 0.1)
    fleet_start_y = src_y + jnp.sin(angle) * (src_radius + 0.1)

    dx_actual = tgt_x - fleet_start_x
    dy_actual = tgt_y - fleet_start_y
    distance_to_center = jnp.sqrt(dx_actual * dx_actual + dy_actual * dy_actual)
    distance = distance_to_center - tgt_radius

    distance = jnp.maximum(distance, 0.01)
    fleet_speed = calculate_fleet_speed(ships)
    return distance / fleet_speed


@jax.jit
def calculate_local_strength(planet_pos: jnp.ndarray,
                             all_planets: jnp.ndarray,
                             planet_mask: jnp.ndarray,
                             player_id: int,
                             radius: float = 40.0) -> float:
    """Calculate net local advantage around a planet position."""
    dx = all_planets[:, 2] - planet_pos[0]
    dy = all_planets[:, 3] - planet_pos[1]
    dist = jnp.sqrt(dx**2 + dy**2)
    nearby = (dist < radius) & planet_mask

    ally_mask = (all_planets[:, 1] == player_id) & nearby
    enemy_mask = (all_planets[:, 1] != player_id) & (all_planets[:, 1] != -1) & nearby

    ally_strength = jnp.sum(jnp.where(ally_mask, all_planets[:, 5], 0.0))
    enemy_strength = jnp.sum(jnp.where(enemy_mask, all_planets[:, 5], 0.0))

    return (ally_strength - enemy_strength) / (ally_strength + enemy_strength + 1.0)


@jax.jit
def count_nearby_enemies(planet_pos: jnp.ndarray,
                        all_planets: jnp.ndarray,
                        planet_mask: jnp.ndarray,
                        player_id: int,
                        radius: float = 30.0) -> float:
    """Count enemy planets within radius."""
    dx = all_planets[:, 2] - planet_pos[0]
    dy = all_planets[:, 3] - planet_pos[1]
    dist = jnp.sqrt(dx**2 + dy**2)

    enemy_mask = (all_planets[:, 1] != player_id) & (all_planets[:, 1] != -1) & planet_mask
    nearby_enemies = (dist < radius) & enemy_mask

    return jnp.sum(nearby_enemies).astype(jnp.float32)


@jax.jit
def predict_planet_position(initial_y: float, initial_x: float, angular_velocity: float,
                            future_step: int, is_static: bool) -> tuple:
    """Predict planet position at future step (MUST match policy_numpy.py EXACTLY!).

    Args:
        initial_y, initial_x: Initial position (Y, X order to match Kaggle format!)
        angular_velocity: Rotation speed
        future_step: Step to predict for
        is_static: Whether planet is static

    Returns:
        future_y, future_x: Predicted position (Y, X order)
    """
    # Calculate orbital radius from INITIAL position
    dx_initial = initial_x - CENTER
    dy_initial = initial_y - CENTER
    orbital_radius = jnp.sqrt(dx_initial * dx_initial + dy_initial * dy_initial)

    # Calculate initial angle
    initial_angle = jnp.arctan2(dy_initial, dx_initial)

    # Calculate angle at future step
    future_angle = initial_angle + angular_velocity * future_step

    # Calculate future position (MUST match Kaggle engine!)
    # Kaggle uses STANDARD polar: X = CENTER + r*cos(θ), Y = CENTER + r*sin(θ)
    rotated_x = CENTER + orbital_radius * jnp.cos(future_angle)
    rotated_y = CENTER + orbital_radius * jnp.sin(future_angle)

    # If static, return initial position; otherwise return rotated position
    future_y = jnp.where(is_static, initial_y, rotated_y)
    future_x = jnp.where(is_static, initial_x, rotated_x)

    return future_y, future_x


@jax.jit
def is_fleet_intercepting_planet(
    fleet: jnp.ndarray,
    planet: jnp.ndarray,
    initial_planet: jnp.ndarray,
    angular_velocity: float,
    current_step: int,
    tolerance: float = 0.26
) -> tuple:
    """Check if fleet trajectory will intercept (possibly rotating) planet.

    Returns (will_hit: bool, arrival_time: float32 in steps).

    Static planets use an exact analytical closest-approach (ray vs. point), which
    cannot miss the way discrete timestep sampling does. Discrete sampling could skip
    the hit entirely when a fast fleet passes through the ~2-unit capture window
    *between* two sampled steps (e.g. a dead-center hit at t=6.26 falls between the
    K=5 and K=7 samples). Rotating planets keep the sampled scan (no closed form for a
    moving target), but with a densified near-field grid.
    """
    fleet_y, fleet_x = fleet[2], fleet[3]
    fleet_angle = fleet[4]
    fleet_ships = fleet[6]
    fleet_speed = calculate_fleet_speed(fleet_ships)

    planet_radius = planet[4]
    initial_planet_y, initial_planet_x = initial_planet[2], initial_planet[3]

    planet_is_static = is_planet_static(planet)

    dir_x = jnp.cos(fleet_angle)
    dir_y = jnp.sin(fleet_angle)

    # Per-step velocity components (direction is unit, so |v| == fleet_speed)
    vx = dir_x * fleet_speed
    vy = dir_y * fleet_speed

    # --- ANALYTICAL BRANCH (static planet) ---
    # Closest approach of the fleet ray to the (fixed) planet center.
    # For static planets predict_planet_position returns the initial position, so we
    # use that directly here to match the scan branch exactly.
    rx0 = initial_planet_x - fleet_x
    ry0 = initial_planet_y - fleet_y
    speed_sq = vx * vx + vy * vy  # == fleet_speed**2, always > 0 (speed >= 1.0)
    # Along-track time (in steps) of closest approach, clamped to the future.
    t_closest = jnp.maximum((rx0 * vx + ry0 * vy) / speed_sq, 0.0)
    close_x = fleet_x + vx * t_closest
    close_y = fleet_y + vy * t_closest
    min_dist = jnp.sqrt((initial_planet_x - close_x) ** 2 +
                        (initial_planet_y - close_y) ** 2)
    analytic_hit = min_dist <= planet_radius + 1.0
    analytic_time = jnp.where(analytic_hit, t_closest, 999.0).astype(jnp.float32)

    # --- SAMPLED SCAN BRANCH (rotating planet) ---
    # CONTIGUOUS scan over every integer step (no gaps). A hand-picked sparse grid
    # (e.g. [..10,15,20,..]) skips the hit window for slow fleets that arrive in the
    # gap: a 1.8-speed fleet reaching a rotating planet at K=12 (min dist 1.0, well
    # inside the capture window) fell between the K=10 and K=15 samples, so its own
    # in-flight fleet went undetected and the agent re-sent a duplicate fleet two steps
    # later. Scanning 1..MAX_SCAN_K densely eliminates the gap. MAX_SCAN_K=60 covers the
    # worst realistic case (a slow ~1.8-speed fleet crossing the board).
    def scan_fn(carry, K):
        found_hit, first_K = carry

        def do_check(_):
            future_fleet_x = fleet_x + vx * K
            future_fleet_y = fleet_y + vy * K

            # Predict the planet at the OBSERVED step current_step+K. The engine's
            # position at observed step s is rotation of (s-1) steps, so pass
            # future_step-1 (matches the interception solver's convention). Using the
            # raw future_step put detection one rotation-step ahead of reality (~1.5u
            # off), causing it to miss in-flight fleets near a moving planet.
            future_step = current_step + K
            future_planet_y, future_planet_x = predict_planet_position(
                initial_planet_y, initial_planet_x,
                angular_velocity, future_step - 1, planet_is_static
            )

            dx = future_planet_x - future_fleet_x
            dy = future_planet_y - future_fleet_y
            dist = jnp.sqrt(dx * dx + dy * dy)

            hits = dist <= planet_radius + 1.0
            new_K = jnp.where(hits, K.astype(jnp.float32), first_K)
            return (hits | found_hit, new_K)

        def skip_check(_):
            return carry

        new_carry = jax.lax.cond(found_hit, skip_check, do_check, operand=None)
        return new_carry, None

    MAX_SCAN_K = 60
    K_range = jnp.arange(1, MAX_SCAN_K + 1, dtype=jnp.int32)
    init_carry = (jnp.array(False), jnp.array(999.0, dtype=jnp.float32))
    (scan_hit, scan_time), _ = jax.lax.scan(scan_fn, init_carry, K_range)

    # Select branch by planet type (both computed for JIT/vmap shape-safety).
    has_hit = jnp.where(planet_is_static, analytic_hit, scan_hit)
    arrival_time = jnp.where(planet_is_static, analytic_time, scan_time)

    return has_hit, arrival_time


@jax.jit
def get_fleet_arrivals_to_planet(
    planet: jnp.ndarray,
    initial_planet: jnp.ndarray,
    fleets: jnp.ndarray,
    fleet_mask: jnp.ndarray,
    player_id: int,
    angular_velocity: float,
    current_step: int,
    max_arrival_time: float = 50.0
) -> tuple:
    """Return per-fleet: (enemy_ships, ally_ships, arrival_time) - allows flexible filtering.

    MEMORY OPTIMIZED: Returns tuple of 3 arrays instead of nested structure.
    """
    # This runs the expensive check ONCE and returns arrival data for ALL fleets

    # Extract fleet properties (MEMORY: avoid creating intermediate arrays)
    # IMPORTANT: Both planets and fleets should be in swapped [X,Y] policy format
    # After swap: planet[2]=X, planet[3]=Y
    # Use BACKWARDS variable names to match Kaggle angle formula!
    planet_y, planet_x = planet[2], planet[3]  # planet_y gets X, planet_x gets Y
    planet_is_static = is_planet_static(planet)
    angle_tolerance = jnp.where(planet_is_static, 0.175, 0.262)

    # FAST FILTER (vectorized for all fleets at once)
    # After swap: fleets[:, 2]=X, fleets[:, 3]=Y
    # Use BACKWARDS variable names!
    fleet_y, fleet_x = fleets[:, 2], fleets[:, 3]  # fleet_y gets X, fleet_x gets Y
    fleet_angle = fleets[:, 4]
    fleet_owner = fleets[:, 1].astype(jnp.int32)
    fleet_ships = fleets[:, 6]

    dx = planet_x - fleet_x
    dy = planet_y - fleet_y
    angle_to_planet = jnp.arctan2(dy, dx)
    angle_diff = jnp.abs(angle_to_planet - fleet_angle)
    angle_diff = jnp.where(angle_diff > jnp.pi, 2*jnp.pi - angle_diff, angle_diff)

    # The fast angle gate compares a fleet's heading to the bearing toward the planet's
    # CURRENT position. That's valid for STATIC planets, but a fleet aimed at a ROTATING
    # planet leads the target (aims where it WILL be), so its heading legitimately
    # deviates from the current bearing by more than the tolerance. Gating rotating
    # planets here wrongly discarded real interceptors (3 ally fleets toward a rotating
    # neutral went undetected -> ally_inc=0 -> the agent re-sent duplicate fleets). For
    # rotating planets, skip the cheap gate and let the precise check decide.
    roughly_heading = (planet_is_static & (angle_diff < angle_tolerance)) | (~planet_is_static)

    dist = jnp.sqrt(dx*dx + dy*dy)
    static_and_too_far = planet_is_static & (dist / MAX_FLEET_SPEED > max_arrival_time)

    is_enemy = fleet_owner != player_id
    is_ally = fleet_owner == player_id

    fast_pass_enemy = fleet_mask & is_enemy & roughly_heading & ~static_and_too_far
    fast_pass_ally = fleet_mask & is_ally & roughly_heading & ~static_and_too_far

    # PRECISE CHECK for candidates (MEMORY: use in_axes for efficient batching)
    def check_fleet(fleet, ships, passed_fast_enemy, passed_fast_ally):
        passed_fast = passed_fast_enemy | passed_fast_ally

        def do_expensive_check(_):
            return is_fleet_intercepting_planet(
                fleet, planet, initial_planet, angular_velocity, current_step
            )

        def skip_check(_):
            return (jnp.array(False), jnp.array(999.0, dtype=jnp.float32))

        will_hit, arrival_time = jax.lax.cond(
            passed_fast,
            do_expensive_check,
            skip_check,
            operand=None
        )

        is_valid = will_hit & (arrival_time <= max_arrival_time)
        enemy_ships = jnp.where(is_valid & passed_fast_enemy, ships, 0.0)
        ally_ships = jnp.where(is_valid & passed_fast_ally, ships, 0.0)
        arrival = jnp.where(is_valid, arrival_time.astype(jnp.float32), 999.0)

        return enemy_ships, ally_ships, arrival

    # Return per-fleet results: tuple of 3 arrays [num_fleets] each
    # MEMORY: Direct vmap over arrays instead of index lookup
    return vmap(check_fleet)(fleets, fleet_ships, fast_pass_enemy, fast_pass_ally)


@jax.jit
def count_fleets_from_arrivals(arrivals: tuple, max_time: float) -> tuple:
    """Filter pre-computed arrivals by time window. Returns (enemy_total, ally_total)."""
    enemy_arr, ally_arr, time_arr = arrivals
    enemy_total = jnp.sum(jnp.where(time_arr <= max_time, enemy_arr, 0.0))
    ally_total = jnp.sum(jnp.where(time_arr <= max_time, ally_arr, 0.0))
    return enemy_total, ally_total


@jax.jit
def count_enemy_fleets_from_arrivals(arrivals: tuple, max_time: float) -> float:
    """Filter pre-computed arrivals by time window. Returns enemy_total only."""
    enemy_arr, ally_arr, time_arr = arrivals
    return jnp.sum(jnp.where(time_arr <= max_time, enemy_arr, 0.0))


@jax.jit
def count_fleets_heading_to_planet_split(
    planet: jnp.ndarray,
    initial_planet: jnp.ndarray,
    fleets: jnp.ndarray,
    fleet_mask: jnp.ndarray,
    player_id: int,
    angular_velocity: float,
    current_step: int,
    max_arrival_time: float = 50.0
) -> tuple:
    """Count enemy AND ally ships heading to planet (optimized to return both in one pass).

    MEMORY OPTIMIZED: Uses get_fleet_arrivals_to_planet to avoid duplication.
    """
    # Use the optimized get_fleet_arrivals_to_planet which already has all the filters
    arrivals = get_fleet_arrivals_to_planet(
        planet, initial_planet,
        fleets, fleet_mask, player_id,
        angular_velocity, current_step,
        max_arrival_time=max_arrival_time
    )

    # Sum up enemy and ally ships
    enemy_total, ally_total = count_fleets_from_arrivals(arrivals, max_arrival_time)

    return enemy_total, ally_total


@jax.jit
def calculate_threat_level(
    planet: jnp.ndarray,
    initial_planet: jnp.ndarray,
    fleets: jnp.ndarray,
    fleet_mask: jnp.ndarray,
    player_id: int,
    angular_velocity: float,
    current_step: int
) -> float:
    """Calculate immediate threat level to a planet using proper interception physics."""
    planet_ships = planet[5]

    # Get arrivals and filter for 15-step window
    arrivals = get_fleet_arrivals_to_planet(
        planet, initial_planet,
        fleets, fleet_mask, player_id,
        angular_velocity, current_step,
        max_arrival_time=15.0
    )
    threat_ships = count_enemy_fleets_from_arrivals(arrivals, 15.0)

    threat_ratio = threat_ships / (planet_ships + 1.0)
    return jnp.minimum(threat_ratio, 1.0)


@jax.jit
def encode_pair_features(source_planet, target_planet, global_state, player_id,
                        game_state, leader_id, planets=None, planet_mask=None,
                        src_arrivals=None, tgt_arrivals=None):
    """Encode 20 features for a (source, target) planet pair.

    Uses pre-computed fleet arrivals to avoid repeated expensive vmap calls.
    All features normalized to [0,1] or [-1,1] for ES optimization.

    CRITICAL: Expects planets in SWAPPED format [id, owner, X, Y, ...]
    Caller must apply swap_coordinates() before calling this function.

    Args:
        source_planet: SWAPPED format [id, owner, X, Y, ...]
        target_planet: SWAPPED format [id, owner, X, Y, ...]
        src_arrivals: Pre-computed (enemy_arr, ally_arr, time_arr) for source planet
        tgt_arrivals: Pre-computed (enemy_arr, ally_arr, time_arr) for target planet
    """
    # After swap: [2]=X, [3]=Y
    # Use BACKWARDS variable names to match submission!
    src_id, src_owner, src_y, src_x, src_radius, src_ships, src_growth = source_planet[0:7]  # src_y gets X!
    tgt_id, tgt_owner, tgt_y, tgt_x, tgt_radius, tgt_ships, tgt_growth = target_planet[0:7]  # tgt_y gets X!

    dx = tgt_x - src_x
    dy = tgt_y - src_y
    distance = jnp.sqrt(dx * dx + dy * dy)

    # Travel time at the REALISTIC fleet size we'd actually send, not a fixed 100.
    # FIX (2026-06-20): get_travel_time(...,100.0) assumed every fleet is 100 ships
    # (speed 3.72) regardless of source. Two problems: (a) it systematically
    # underestimated travel time for normal-sized capture fleets (a 20-ship fleet
    # moves at 2.43, so a 40u shot is ~16.5 steps, not ~10.7) - shrinking the
    # production-accrual window so enemy targets looked weaker than they are; and
    # (b) with speed constant, travel_time was a pure rescaling of distance, making
    # travel_time_normalized PERFECTLY collinear (r=1.0) with distance_normalized -
    # two of the 20 features carrying identical information. Sizing speed by the
    # assumed fleet (src_ships * ASSUMED_SHIP_FRACTION) fixes both: the window is
    # honest and the feature decorrelates from raw distance across sources.
    ASSUMED_SHIP_FRACTION = 0.7  # Feature assumes we send ~70% of the source's ships
    assumed_fleet_ships = jnp.maximum(src_ships * ASSUMED_SHIP_FRACTION, 1.0)
    travel_time = get_travel_time(source_planet, target_planet, assumed_fleet_ships)

    if planets is None:
        planets = game_state.planets
    if planet_mask is None:
        planet_mask = game_state.planet_mask

    # Use pre-computed arrivals if available (5x faster!)
    if tgt_arrivals is not None:
        # Filter by travel_time window
        enemy_fleets_inbound, ally_fleets_inbound = count_fleets_from_arrivals(tgt_arrivals, travel_time)
        ally_fleets_support = ally_fleets_inbound
    else:
        # Fallback: compute on-the-fly (slower, for backwards compatibility)
        fleets = game_state.fleets
        fleet_mask = game_state.fleet_mask
        tgt_initial_idx = jnp.argmax(game_state.initial_planets[:, 0] == tgt_id)
        target_initial = game_state.initial_planets[tgt_initial_idx]

        enemy_fleets_inbound, ally_fleets_inbound = count_fleets_heading_to_planet_split(
            target_planet, target_initial,
            fleets, fleet_mask, player_id,
            game_state.angular_velocity, game_state.step,
            max_arrival_time=travel_time
        )
        ally_fleets_support = ally_fleets_inbound

    # Direct tactical calculation (no simulation)
    # Feature is calculated BEFORE the network decides ship_fraction, so we assume a
    # typical 70% send rate (ASSUMED_SHIP_FRACTION, defined above). The dual head still
    # learns the actual optimal fraction independently.

    # CRITICAL: NEUTRAL planets do NOT produce ships in this engine (planet_production
    # credits owned planets only - verified against orbit_wars_jax.py). Adding
    # `tgt_growth * travel_time` for a neutral phantom-inflates its defense: e.g. a
    # 17-ship prod-4 neutral 22 steps away looked like 106 defenders, so the network
    # was taught the highest-production neutrals (the ones the territorial strategy
    # says to grab FIRST) are unwinnable. Zero the production accrual for neutrals to
    # match the rule-based agent's sizing (precise_expansion_agent / main.py both gate
    # production on is_neutral). Enemy/owned planets DO produce, so they keep the term.
    tgt_is_neutral = tgt_owner == -1
    tgt_is_enemy = (tgt_owner != player_id) & (tgt_owner != -1)
    tgt_growth_effective = jnp.where(tgt_is_neutral, 0.0, tgt_growth)

    # Enemy fleets inbound to the TARGET only reinforce it when the target is enemy-
    # owned (they are reinforcements arriving at their own planet). For a NEUTRAL
    # target an inbound enemy fleet does NOT defend it - it FIGHTS the neutral too
    # (combat resolves against the neutral's ships, same as ours would). Counting it
    # as added defense was backwards: a neutral with enemy fleets converging is easier
    # for us to contest (they soften it / we race them), not a tougher capture. So
    # only credit inbound enemy ships as defense for enemy-owned targets; for neutrals
    # they are not defenders. (The rule-based agent models the full enemy-captures-
    # first race; this is the conservative feature-level correction of the sign.)
    enemy_fleets_as_defense = jnp.where(tgt_is_enemy, enemy_fleets_inbound, 0.0)

    target_defense = tgt_ships + tgt_growth_effective * travel_time + enemy_fleets_as_defense
    our_attack = src_ships * ASSUMED_SHIP_FRACTION  # Ships we're likely to send
    # Note: We do NOT add source growth (those ships stay home)
    tactical_advantage = (our_attack - target_defense) / (our_attack + target_defense + 1.0)

    # Strategic Value [7]
    # ROI of capturing the target: growth gained per ship invested. A neutral's listed
    # growth only materialises AFTER we capture it (it produces nothing while neutral),
    # so the prize is still its growth - keep tgt_growth here (this is value-on-capture,
    # not defense). Defense above uses the gated term; value uses the raw growth.
    target_capture_value = jnp.minimum((tgt_growth * 100.0) / (tgt_ships + 1.0), 100.0) / 100.0

    num_nearby_enemies = count_nearby_enemies(target_planet[2:4], planets, planet_mask, player_id, radius=30.0)
    target_defensibility = jnp.minimum(tgt_ships / (num_nearby_enemies + 1.0), 200.0) / 200.0

    source_support_capacity = jnp.minimum(src_ships / jnp.maximum(1.0, src_growth), 100.0) / 100.0

    # Use pre-computed arrivals for source if available
    if src_arrivals is not None:
        enemy_fleets_to_source = count_enemy_fleets_from_arrivals(src_arrivals, 25.0)
    else:
        # Fallback: compute on-the-fly
        fleets = game_state.fleets
        fleet_mask = game_state.fleet_mask
        src_initial_idx = jnp.argmax(game_state.initial_planets[:, 0] == src_id)
        source_initial = game_state.initial_planets[src_initial_idx]

        # Compute arrivals
        src_arrivals_computed = get_fleet_arrivals_to_planet(
            source_planet, source_initial,
            fleets, fleet_mask, player_id,
            game_state.angular_velocity, game_state.step,
            max_arrival_time=50.0
        )
        enemy_fleets_to_source = count_enemy_fleets_from_arrivals(src_arrivals_computed, 25.0)

    safe_ship_ratio = jnp.log(jnp.maximum(tgt_ships, 1.0) / jnp.maximum(src_ships, 1.0))
    safe_ship_ratio = jnp.clip(safe_ship_ratio / 3.0, -1.0, 1.0)

    production_ratio = (tgt_growth - src_growth) / (MAX_PRODUCTION + 1.0)

    fleet_advantage = tactical_advantage

    # Spatial [3]
    distance_normalized = jnp.minimum(distance / 100.0, 1.0)

    local_balance = calculate_local_strength(target_planet[2:4], planets, planet_mask, player_id, radius=40.0)

    target_is_static = is_planet_static(target_planet)
    orbital_radius = jnp.sqrt((tgt_x - CENTER)**2 + (tgt_y - CENTER)**2)
    arc_length = orbital_radius * game_state.angular_velocity * travel_time
    position_uncertainty = jnp.where(target_is_static, 0.0, jnp.minimum(arc_length / 20.0, 1.0))

    # Temporal [3]
    # Enemy ships arriving at the target within 15 steps (the "threat" window). Needed
    # both for target_threat AND the new reinforcement_value below, so compute the raw
    # threat_ships explicitly here (was buried inside the tgt_arrivals branch).
    if tgt_arrivals is not None:
        threat_ships = count_enemy_fleets_from_arrivals(tgt_arrivals, 15.0)
    else:
        fleets = game_state.fleets
        fleet_mask = game_state.fleet_mask
        tgt_initial_idx = jnp.argmax(game_state.initial_planets[:, 0] == tgt_id)
        target_initial = game_state.initial_planets[tgt_initial_idx]
        tgt_arr_fallback = get_fleet_arrivals_to_planet(
            target_planet, target_initial, fleets, fleet_mask, player_id,
            game_state.angular_velocity, game_state.step, max_arrival_time=15.0)
        threat_ships = count_enemy_fleets_from_arrivals(tgt_arr_fallback, 15.0)

    # target_threat: UNSIGNED magnitude in [0,1] (enemy ships arriving / defenders).
    # IMPORTANT (2026-06-21): this MUST stay unsigned to preserve warm-start compatibility
    # with the 63%-vs-precise checkpoint, which was trained on the unsigned definition.
    # We briefly made it ownership-signed, but that CHANGED the meaning of an existing
    # input the trained weights depend on, dropping the grafted net 63% -> 30%. The
    # "defend my own planet" intent is instead carried ADDITIVELY by the new, zero-grafted
    # `reinforcement_value` feature (below) - which is the correct way to extend a
    # warm-started net: only APPEND new inputs, never redefine ones it already learned.
    # tgt_is_owned is still needed by reinforcement_value.
    tgt_is_owned = tgt_owner == player_id
    target_threat = jnp.minimum(threat_ships / (tgt_ships + 1.0), 1.0)

    time_remaining = (EPISODE_STEPS - game_state.step) / EPISODE_STEPS
    travel_time_normalized = jnp.minimum(travel_time / 50.0, 1.0)

    # Constraints [3]
    source_threat = jnp.minimum(enemy_fleets_to_source / (src_ships + 1.0), 1.0)

    target_is_leader = jnp.where((leader_id >= 0) & (tgt_owner == leader_id), 1.0, 0.0)

    target_ownership = jnp.where(
        tgt_owner == player_id, 1.0,
        jnp.where(tgt_owner == -1, 0.0, -1.0)
    )

    # Absolute Context [4]
    MAX_SHIPS = 500.0
    source_ships_absolute = jnp.minimum(src_ships / MAX_SHIPS, 1.0)
    target_ships_absolute = jnp.minimum(tgt_ships / MAX_SHIPS, 1.0)

    num_my_planets = jnp.sum((planets[:, 1] == player_id) & planet_mask)
    num_enemy_planets = jnp.sum((planets[:, 1] != player_id) & (planets[:, 1] != -1) & planet_mask)
    # Clip to [0,1]: a dominant player can own >20 planets on a big board (observed up
    # to 24 -> 1.2), which broke the normalization contract the ES network relies on.
    # Beyond 20 planets the game is effectively decided, so saturating at 1.0 loses no
    # actionable resolution.
    my_planets_normalized = jnp.minimum(num_my_planets / 20.0, 1.0)
    enemy_planets_normalized = jnp.minimum(num_enemy_planets / 20.0, 1.0)

    # Normalize ally support. Scale by 50, NOT MAX_SHIPS(500): ally fleet-ships heading
    # to a SINGLE target are rarely >50, so dividing by 500 pinned this feature in the
    # bottom ~7% of its range (measured: 72% exactly 0, max 0.37, std 0.04) - almost no
    # gradient for the network to learn coordination from. /50 spreads it across [0,1]
    # (a 50-ship ally fleet -> 1.0) so "an ally is already taking this target" becomes a
    # usable signal. Still clipped to 1.0.
    ally_support_normalized = jnp.minimum(ally_fleets_support / 50.0, 1.0)

    # ------------------------------------------------------------------
    # DEFENSE / HOLDABILITY FEATURES [3] (added 2026-06-20)
    # Diagnosis of why the ES net loses to the precise agent: it expands fast but is a
    # "leaky bucket" - it captures planets then immediately loses them (planet count
    # churns +3/-3/+5/-5...), because it under-defends (avg ships/planet crashes to ~9
    # right when planets fall) and keeps attacking instead of consolidating. Precise has
    # an explicit defense pass + holdability logic; the net had neither the behavior NOR
    # the FEATURES to learn it. The existing source_threat/target_threat are weak ratio
    # signals; these three give the net the information to decide "hold/defend vs attack".

    # 1. SOURCE LOSS RISK: will the planet we'd launch FROM fall to an incoming attack?
    #    margin = enemy_arriving_soon - (current defenders + production over their ETA).
    #    Positive -> the source is about to be lost; draining it to attack is suicidal,
    #    the net should hold ships home. (enemy_fleets_to_source = enemy ships arriving
    #    at the source within 25 steps, already computed above.) Normalize by source ship
    #    scale and squash to [-1,1]: +1 = doomed source, -1 = totally safe.
    src_defense = src_ships + src_growth * 10.0   # defenders + ~10 steps of production
    source_loss_risk = jnp.tanh((enemy_fleets_to_source - src_defense) / 30.0)

    # 2. LOCAL DEFENSE BALANCE around the SOURCE (our territory): net ally-vs-enemy ship
    #    strength within 30u of the source. calculate_local_strength returns
    #    (ally-enemy)/(ally+enemy+1) in [-1,1]. Negative = enemy out-massing us locally
    #    -> we are OVER-EXTENDED and should consolidate, not launch more attacks. This is
    #    the signal the net lacked when it kept attacking (15-25 fleets out) while bleeding
    #    planets. (local_balance above is around the TARGET; this is around the SOURCE.)
    source_local_balance = calculate_local_strength(
        source_planet[2:4], planets, planet_mask, player_id, radius=30.0)

    # 3. TARGET HOLDABILITY: if we capture this target, can we keep it? Exposure = enemy
    #    planets crowding the target. High nearby-enemy count -> it will be retaken (this
    #    is exactly why precise AVOIDS rotating/border planets early). Map enemy crowding
    #    to a holdability score in [0,1]: 1 = safe to hold (no enemies near), 0 = will be
    #    immediately contested. Distinct from target_defensibility (which divides the
    #    target's OWN ships by enemies); this is purely about post-capture exposure.
    tgt_nearby_enemies = count_nearby_enemies(
        target_planet[2:4], planets, planet_mask, player_id, radius=25.0)
    target_holdability = 1.0 / (1.0 + tgt_nearby_enemies)

    # 4. REINFORCEMENT VALUE (critical fix 2026-06-21): the audit proved the net could
    #    not VALUE saving its own planets - fleet_advantage scored ATTACKING a neutral
    #    (0.74) HIGHER than REINFORCING our about-to-fall planet (0.55), because
    #    fleet_advantage treats the owned target's own ships as "defense to overcome".
    #    None of features 1-3 fix this: they describe the SOURCE / post-capture exposure,
    #    not the urgency+value of defending THIS owned target. This feature is the missing
    #    signal precise wins on: for an OWNED target, how urgently and how valuably should
    #    we reinforce it = (incoming enemy shortfall) scaled by the planet's production
    #    value. Zero for non-owned targets (reinforcement only applies to our planets).
    #      shortfall = enemy_arriving - (current ships + production until they arrive)
    #      positive shortfall -> planet will FALL without help.
    #    Weighted by production (a prod-4 planet is worth saving more than prod-1), and
    #    squashed to [0,1]: ~1 = high-value planet about to fall (DEFEND NOW), 0 = safe or
    #    not ours. This is the inverse intent of fleet_advantage, given as its own feature.
    defenders_until_arrival = tgt_ships + tgt_growth * jnp.minimum(travel_time, 15.0)
    reinforce_shortfall = jnp.maximum(threat_ships - defenders_until_arrival, 0.0)
    # urgency in [0,1): shortfall relative to a ~30-ship attack scale; value scale by prod.
    reinforce_urgency = reinforce_shortfall / (reinforce_shortfall + 30.0)
    prod_weight = jnp.minimum(tgt_growth, 5.0) / 5.0
    reinforcement_value = jnp.where(
        tgt_is_owned, reinforce_urgency * (0.5 + 0.5 * prod_weight), 0.0)

    # Assemble [24 features] - 20 original + 3 defense/holdability + reinforcement_value
    features = jnp.array([
        # Source Planet [3]
        source_support_capacity,      # Can source spare ships (ships/production)
        source_threat,                # Source under attack
        source_ships_absolute,        # Source strength (absolute)

        # Target Planet [6]
        target_capture_value,         # ROI: growth per ship invested
        target_defensibility,         # How safe target is (few nearby enemies)
        target_threat,                # Immediate danger to target
        target_ships_absolute,        # Target strength (absolute)
        target_is_leader,             # Is target owned by leader
        target_ownership,             # Ours (+1), neutral (0), enemy (-1)

        # Pair/Tactical [7]
        safe_ship_ratio,              # Relative strength (log ratio)
        production_ratio,             # Growth advantage
        fleet_advantage,              # Tactical advantage (our attack vs their defense)
        distance_normalized,          # Travel distance
        travel_time_normalized,       # How long to reach target
        position_uncertainty,         # Target movement (orbital arc)
        ally_support_normalized,      # Our fleets already heading to target (coordination)

        # Global/Strategic [4]
        local_balance,                # Nearby ally/enemy strength (around TARGET)
        my_planets_normalized,        # Our planet count
        enemy_planets_normalized,     # Enemy planet count
        time_remaining,               # Game time left

        # Defense / Holdability [4] (lets the net learn defend/consolidate)
        source_loss_risk,             # Source about to fall? (+1 doomed, -1 safe)
        source_local_balance,         # Ally-vs-enemy strength around SOURCE (-1 overextended)
        target_holdability,           # Can we keep target after capture? (1 safe, 0 contested)
        reinforcement_value,          # OWNED target about to fall & worth saving? (1 defend now, 0 safe/not-ours)
    ])

    return features


if __name__ == "__main__":
    import numpy as np
    from jax import random
    from jax_network import StrategicNetworkDualHead

    print("="*80)
    print("JAX Strategic Agent - Phase 3.3 (Direct Tactical Calculation)")
    print("="*80)
    print()

    # Create network
    key = random.PRNGKey(0)
    network = StrategicNetworkDualHead(hidden_size=64, depth=2)

    # Initialize with dummy input (20 features - Phase 3.3+ memory optimized)
    dummy_input = jnp.ones((10, 24))
    params = network.init(key, dummy_input)

    # Count parameters
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"Network initialized: {param_count:,} parameters")
    print(f"  Input: 20 features (memory optimized)")
    print(f"  Architecture: {network.depth} layers × {network.hidden_size} hidden units")
    print(f"  Output: 2 heads (scores + ship_fractions)")
    print()

    # Test forward pass
    scores, ship_fractions = network.apply(params, dummy_input)
    print(f"Output shapes:")
    print(f"  Scores: {scores.shape} (expected: (10,))")
    print(f"  Ship fractions: {ship_fractions.shape} (expected: (10,))")
    print(f"  Ship fraction range: [{float(jnp.min(ship_fractions)):.2f}, {float(jnp.max(ship_fractions)):.2f}]")
    print()

    print("="*80)
    print("Phase 3.3 Evolution:")
    print("="*80)
    print()
    print("Phase 3.1: Removed duplicate features (23 -> 22)")
    print("  - Removed duplicate attack_advantage_margin")
    print()
    print("Phase 3.2: Added absolute context (22 -> 23)")
    print("  + source_ships_absolute")
    print("  + target_ships_absolute")
    print("  + my_planets_normalized")
    print("  + enemy_planets_normalized")
    print()
    print("Phase 3.3: Replaced simulation with direct calculation (23 -> 21)")
    print("  - Removed contested_timeline (speculative)")
    print("  - Removed enemy_reinforcement_timing (speculative)")
    print("  + Added is_fleet_intercepting_planet() - proven interception physics")
    print("  + Added count_fleets_heading_to_planet() - direct fleet counting")
    print("  ~ Replaced 4 simulated features with direct tactical calculation")
    print()
    print("Phase 3.4: Memory optimization (2026-06-10)")
    print("  ~ K_range: 30 -> 20 timesteps (33% memory reduction)")
    print("  ~ vmap -> scan with early-exit (saves O(N*K) allocations)")
    print("  ~ Direct array vmap instead of index lookup")
    print("  ~ Eliminated redundant computation in count_fleets_heading_to_planet_split")
    print()
    print("Key Improvements:")
    print("  • 10-20x faster (no 50-step simulation)")
    print("  • 60% less memory (optimized vmap/scan)")
    print("  • More accurate (uses actual fleet positions)")
    print("  • Handles rotating planets correctly")
    print("  • No empty_actions assumption")
    print("="*80)
