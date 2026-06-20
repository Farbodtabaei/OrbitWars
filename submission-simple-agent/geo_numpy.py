"""
NumPy Policy - Interception / trajectory physics (port of jax_policy.py).

Pure-NumPy, no JAX. Provides the angle-calculation layer the precise-expansion
agent needs: coordinate swaps, fleet speed, sun/planet trajectory collision, and
the time-based interception solver. Behaviourally identical to jax_policy.py
(including the sun-travel-bound and +/-1 timing-tolerance fixes).
"""
import math
import numpy as np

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


def swap_coordinates(planet):
    """Swap [2] and [3] to convert engine [id,owner,Y,X,...] to policy [id,owner,X,Y,...]."""
    return np.array([
        planet[0],  # id
        planet[1],  # owner
        planet[3],  # swap: Y->X
        planet[2],  # swap: X->Y
        planet[4],  # radius
        planet[5],  # ships
        planet[6],  # production
    ], dtype=np.float32)


def swap_fleet_coordinates(fleet):
    """Swap [2] and [3] to convert fleet engine [Y,X] -> policy [X,Y] format.

    Fleet engine format: [id, owner, Y, X, angle, from_planet_id, ships]
    Fleet policy format:  [id, owner, X, Y, angle, from_planet_id, ships]
    """
    return np.array([
        fleet[0],  # id
        fleet[1],  # owner
        fleet[3],  # swap: Y->X
        fleet[2],  # swap: X->Y
        fleet[4],  # angle (unchanged)
        fleet[5],  # from_planet_id
        fleet[6],  # ships
    ], dtype=np.float32)


def calculate_fleet_speed(ships):
    """Fleet speed formula from competition."""
    ships = max(float(ships), 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * ((math.log(ships) / math.log(1000.0)) ** 1.5)
    return min(speed, MAX_FLEET_SPEED)


def is_planet_static(planet):
    """Check if planet doesn't orbit (outside rotation limit).

    Args: planet in SWAPPED format [id, owner, X, Y, ...]
    """
    # After swap: planet[2]=X, planet[3]=Y. BACKWARDS variable names to match submission.
    y, x = planet[2], planet[3]  # y gets X, x gets Y!
    radius = planet[4]
    dx = x - CENTER
    dy = y - CENTER
    orbital_radius = math.sqrt(dx * dx + dy * dy)
    return (orbital_radius + radius) >= ROTATION_RADIUS_LIMIT


def is_colliding_with_sun(source_y, source_x, angle, ships, max_travel=100.0):
    """Check if a fleet launched from source at given angle would hit the sun.

    max_travel: how far the fleet actually travels before reaching its target. Only
        the path UP TO the target counts - a fleet is consumed when it reaches its
        destination planet, so a sun lying FURTHER along the same bearing is
        irrelevant. (Fixing this stopped valid shots being silently rejected.)
    """
    # Kaggle uses X = cos(angle), Y = sin(angle)
    start_x = source_x + 3.0 * math.cos(angle)
    start_y = source_y + 3.0 * math.sin(angle)

    dir_x = math.cos(angle)
    dir_y = math.sin(angle)

    max_distance = 100.0
    distance_step = 0.5

    distance = 0.0
    while distance < max_distance:
        # Beyond the fleet's actual travel distance the fleet has already reached its
        # target and no longer exists - stop checking for a sun strike past that point.
        if distance > max_travel:
            break

        y = start_y + dir_y * distance
        x = start_x + dir_x * distance

        if x < 0 or x > BOARD_SIZE or y < 0 or y > BOARD_SIZE:
            break

        dist_to_sun = math.sqrt((y - CENTER) ** 2 + (x - CENTER) ** 2)
        if dist_to_sun < (SUN_RADIUS + 0.5):
            return True

        distance += distance_step

    return False


def predict_planet_position(initial_x, initial_y, angular_velocity, future_step, is_static):
    """Predict planet position at a future step (policy convention: returns (x, y)).

    Planets rotate from their INITIAL position: angle = initial_angle + av * step.
    Kaggle engine uses STANDARD polar: X = CENTER + r*cos(theta), Y = CENTER + r*sin(theta).
    """
    dx_initial = initial_x - CENTER
    dy_initial = initial_y - CENTER
    orbital_radius = math.sqrt(dx_initial * dx_initial + dy_initial * dy_initial)
    initial_angle = math.atan2(dy_initial, dx_initial)
    future_angle = initial_angle + angular_velocity * future_step

    rotated_x = CENTER + orbital_radius * math.cos(future_angle)
    rotated_y = CENTER + orbital_radius * math.sin(future_angle)

    future_x = initial_x if is_static else rotated_x
    future_y = initial_y if is_static else rotated_y
    return future_x, future_y


def check_trajectory_collision(source_x, source_y, angle, fleet_speed,
                               arrival_steps, current_step, initial_planets,
                               planet_mask, angular_velocity, target_id):
    """Check if trajectory collides with sun or orbiting planets.

    Port of jax_policy.check_trajectory_collision_jax. Returns True if SAFE.

    Args:
        initial_planets: array [N, 7] of initial planet states (SWAPPED format)
        planet_mask: bool array [N] of valid planets
        target_id: planet id to exclude (we're aiming for it)
    """
    # SUN: only along the distance actually travelled (consumed on arrival).
    sun_travel = arrival_steps * fleet_speed
    if is_colliding_with_sun(source_y, source_x, angle, 1, max_travel=sun_travel):
        return False

    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    n = len(initial_planets)

    # Only check steps strictly BEFORE arrival (1 .. arrival_steps-1): at the arrival
    # step the fleet is consumed by the target (combat resolves), so a graze of some
    # OTHER planet at/after that step never actually happens. (Step 0 is the source.)
    for i in range(1, int(arrival_steps)):
        fleet_x = source_x + cos_a * fleet_speed * i
        fleet_y = source_y + sin_a * fleet_speed * i

        if fleet_x < 0 or fleet_x > BOARD_SIZE or fleet_y < 0 or fleet_y > BOARD_SIZE:
            return False

        step_to_check = current_step + i

        for pidx in range(n):
            if not planet_mask[pidx]:
                continue
            planet = initial_planets[pidx]
            if planet[0] == target_id:
                continue
            # The engine absorbs a fleet into ANY planet whose path it crosses - static
            # OR orbiting, friendly OR enemy (orbit_wars.py loops over all obs0.planets
            # and routes the fleet into that planet's combat). So we must treat EVERY
            # non-target planet as a blocker, not just orbiting ones. Previously static
            # planets were skipped, so the agent fired shots that a stationary friendly
            # planet sitting in the path silently swallowed.
            static = is_planet_static(planet)
            if static:
                planet_x, planet_y = planet[2], planet[3]
            else:
                planet_x, planet_y = predict_planet_position(
                    planet[2], planet[3], angular_velocity, step_to_check, False
                )
            dist = math.sqrt((fleet_x - planet_x) ** 2 + (fleet_y - planet_y) ** 2)
            if dist < (planet[4] + 0.1):
                return False  # Planet sweep!

    return True  # Safe trajectory


def _closest_approach(source_x, source_y, src_radius, angle, fleet_speed,
                      initial_target_x, initial_target_y, target_radius,
                      angular_velocity, current_step, target_is_static, max_k):
    """Simulate a straight fleet shot and return its min surface distance to the
    (rotating) target over the flight. Matches the solver's convention exactly:
    fleet moves x += cos(angle), y += sin(angle); predict_planet_position returns
    (x, y); target rotation is evaluated at (observed_step - 1).
    """
    start_x = source_x + math.cos(angle) * (src_radius + 0.1)
    start_y = source_y + math.sin(angle) * (src_radius + 0.1)
    vx = math.cos(angle) * fleet_speed
    vy = math.sin(angle) * fleet_speed
    best = 1e9
    for k in range(0, max_k + 2):
        fx = start_x + vx * k
        fy = start_y + vy * k
        px, py = predict_planet_position(
            initial_target_x, initial_target_y, angular_velocity,
            (current_step + k) - 1, target_is_static)
        d = math.sqrt((px - fx) ** 2 + (py - fy) ** 2) - target_radius
        if d < best:
            best = d
    return best


def calculate_interception_angle(source_planet, target_planet, initial_target, ships,
                                 angular_velocity, current_step,
                                 max_iterations=20, lookahead_steps=0, initial_source=None,
                                 initial_planets=None, planet_mask=None):
    """Calculate angle for fleet to intercept a (possibly rotating) target.

    Port of jax_policy.calculate_interception_angle (time-based search). Returns
    (angle, valid). All planet inputs MUST be in SWAPPED format [id, owner, X, Y, ...].
    """
    # BACKWARDS variable names to match submission (after swap [2]=X, [3]=Y).
    source_y, source_x = source_planet[2], source_planet[3]
    source_radius = source_planet[4]

    target_y, target_x = target_planet[2], target_planet[3]
    target_radius = target_planet[4]

    initial_target_y, initial_target_x = initial_target[2], initial_target[3]

    fleet_speed = calculate_fleet_speed(ships)
    target_is_static = is_planet_static(target_planet)

    dx = target_x - source_x
    dy = target_y - source_y
    distance = math.sqrt(dx * dx + dy * dy)

    # --- STATIC targets: shoot directly at current position ---
    if target_is_static:
        angle = math.atan2(dy, dx)
        fleet_start_x = source_x + math.cos(angle) * (source_radius + 0.1)
        fleet_start_y = source_y + math.sin(angle) * (source_radius + 0.1)
        dist = math.sqrt((target_x - fleet_start_x) ** 2 +
                         (target_y - fleet_start_y) ** 2) - target_radius
        valid = dist > 0.01
        # Only check sun strike along the path UP TO the target.
        trajectory_valid = not is_colliding_with_sun(source_y, source_x, angle, ships,
                                                     max_travel=distance)
        return angle, (valid and trajectory_valid)

    # --- ROTATING targets: time-based search ---
    fallback_angle = math.atan2(dy, dx)

    rough_dist = math.sqrt((target_x - source_x) ** 2 + (target_y - source_y) ** 2)
    max_K = min(int(math.floor(rough_dist / 1.0 + 20)), MAX_SEARCH_STEPS)
    min_K = max(int(math.floor(rough_dist / 6.0 - 5)), 1)

    candidates = []  # (timing_err, K, angle)
    for k in range(min_K, max_K):
        K = k + 1  # search starts from 1, not 0 (matches JAX K_values = K_range + 1)
        future_step = current_step + K

        future_target_x, future_target_y = predict_planet_position(
            initial_target_x, initial_target_y, angular_velocity, future_step - 1,
            target_is_static
        )

        dx_future = future_target_x - source_x
        dy_future = future_target_y - source_y
        angle = math.atan2(dy_future, dx_future)

        fleet_start_x = source_x + math.cos(angle) * (source_radius + 0.1)
        fleet_start_y = source_y + math.sin(angle) * (source_radius + 0.1)
        dd = math.sqrt((future_target_x - fleet_start_x) ** 2 +
                       (future_target_y - fleet_start_y) ** 2) - target_radius

        if dd <= 0.0:
            continue

        travel_time = dd / fleet_speed
        required_steps = math.ceil(travel_time)

        # Accept arrival within +/-1 step of K (exact equality was too brittle).
        if abs(required_steps - K) <= 1:
            # Score this candidate by its ACTUAL closest approach to the moving target
            # over the flight, not by timing error. Timing-in-steps is a poor proxy:
            # a fleet that arrives a fraction of a step early/late can still miss a
            # rotating planet (e.g. K=20 timed "tighter" but missed by 1.18u while
            # K=21 hit by 0.89u). Simulating the miss distance picks the true best shot.
            miss = _closest_approach(
                source_x, source_y, source_radius, angle, fleet_speed,
                initial_target_x, initial_target_y, target_radius,
                angular_velocity, current_step, target_is_static, K,
            )
            candidates.append((miss, K, angle))

    if not candidates:
        return fallback_angle, False

    # Prefer the candidate with the smallest simulated miss distance (then shortest K),
    # and among those the first whose trajectory is sweep-safe.
    candidates.sort(key=lambda c: (c[0], c[1]))
    for miss, K, angle in candidates:
        # REFINE: the discrete-K angle aims at the target's predicted position but, for a
        # rotating target, can graze 1-2u outside the capture radius (the "missing shot"
        # symptom). Do a fine local angular sweep to minimise the actual simulated miss
        # distance before committing - this turns near-grazes into clean hits.
        best_angle, best_miss = angle, miss
        step_sz = 0.04
        for _ in range(3):  # progressively finer: 0.04, 0.02, 0.01 rad
            improved = False
            for delta in (-step_sz, step_sz, -2 * step_sz, 2 * step_sz):
                cand = best_angle + delta
                m = _closest_approach(
                    source_x, source_y, source_radius, cand, fleet_speed,
                    initial_target_x, initial_target_y, target_radius,
                    angular_velocity, current_step, target_is_static, K)
                if m < best_miss:
                    best_miss, best_angle, improved = m, cand, True
            if not improved:
                step_sz *= 0.5
        angle = best_angle

        if initial_planets is not None and planet_mask is not None:
            safe = check_trajectory_collision(
                source_x, source_y, angle, fleet_speed,
                K, current_step, initial_planets, planet_mask,
                angular_velocity, target_planet[0]
            )
        else:
            safe = True
        if safe:
            return angle, True

    return fallback_angle, False
