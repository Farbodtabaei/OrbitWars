"""
NumPy Fleet Detection - interception & threat analysis (port of jax_strategic_agent.py).

Pure-NumPy, no JAX. Determines which in-flight fleets will intercept a (possibly
rotating) planet and when, so the agent can size capture fleets, avoid duplicate
sends, and gauge threats. Behaviourally identical to the JAX version, including the
contiguous-K scan for rotating targets and the analytical closest-approach for
static targets.

All planet/fleet inputs are in SWAPPED policy format [id, owner, X, Y, ...].
"""
import math
import numpy as np

# Game constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
MAX_FLEET_SPEED = 6.0
ROTATION_RADIUS_LIMIT = 50.0

# Contiguous scan horizon for rotating-target interception (covers a slow ~1.8-speed
# fleet crossing the board). A sparse grid would skip the hit window for slow fleets.
MAX_SCAN_K = 60


def is_planet_static(planet):
    """Check if planet doesn't orbit (outside rotation limit). SWAPPED format."""
    # After swap planet[2]=X, planet[3]=Y; BACKWARDS names to match submission.
    y, x = planet[2], planet[3]
    radius = planet[4]
    dx = x - CENTER
    dy = y - CENTER
    orbital_radius = math.sqrt(dx * dx + dy * dy)
    return (orbital_radius + radius) >= ROTATION_RADIUS_LIMIT


def calculate_fleet_speed(ships):
    """Fleet speed formula from game."""
    ships = max(float(ships), 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * ((math.log(ships) / math.log(1000.0)) ** 1.5)
    return min(speed, MAX_FLEET_SPEED)


def predict_planet_position(initial_y, initial_x, angular_velocity, future_step, is_static):
    """Predict planet position at future step (Y, X order to match Kaggle format).

    Returns (future_y, future_x). Kaggle uses STANDARD polar:
    X = CENTER + r*cos(theta), Y = CENTER + r*sin(theta).
    """
    dx_initial = initial_x - CENTER
    dy_initial = initial_y - CENTER
    orbital_radius = math.sqrt(dx_initial * dx_initial + dy_initial * dy_initial)
    initial_angle = math.atan2(dy_initial, dx_initial)
    future_angle = initial_angle + angular_velocity * future_step

    rotated_x = CENTER + orbital_radius * math.cos(future_angle)
    rotated_y = CENTER + orbital_radius * math.sin(future_angle)

    future_y = initial_y if is_static else rotated_y
    future_x = initial_x if is_static else rotated_x
    return future_y, future_x


def is_fleet_intercepting_planet(fleet, planet, initial_planet,
                                 angular_velocity, current_step, tolerance=0.26):
    """Check if a fleet trajectory will intercept a (possibly rotating) planet.

    Returns (will_hit: bool, arrival_time: float in steps).

    Static planets use an exact analytical closest-approach (ray vs. point) that
    cannot miss. Rotating planets use a CONTIGUOUS scan over every integer step up to
    MAX_SCAN_K - a sparse grid would skip the hit window for slow fleets (causing the
    agent to miss its own in-flight fleet and send duplicates).
    """
    fleet_y, fleet_x = fleet[2], fleet[3]
    fleet_angle = fleet[4]
    fleet_ships = fleet[6]
    fleet_speed = calculate_fleet_speed(fleet_ships)

    planet_radius = planet[4]
    initial_planet_y, initial_planet_x = initial_planet[2], initial_planet[3]
    planet_is_static = is_planet_static(planet)

    dir_x = math.cos(fleet_angle)
    dir_y = math.sin(fleet_angle)
    vx = dir_x * fleet_speed
    vy = dir_y * fleet_speed

    if planet_is_static:
        # Closest approach of the fleet ray to the fixed planet center.
        rx0 = initial_planet_x - fleet_x
        ry0 = initial_planet_y - fleet_y
        speed_sq = vx * vx + vy * vy  # == fleet_speed**2 > 0
        t_closest = max((rx0 * vx + ry0 * vy) / speed_sq, 0.0)
        close_x = fleet_x + vx * t_closest
        close_y = fleet_y + vy * t_closest
        min_dist = math.sqrt((initial_planet_x - close_x) ** 2 +
                             (initial_planet_y - close_y) ** 2)
        if min_dist <= planet_radius + 1.0:
            return True, float(t_closest)
        return False, 999.0

    # Rotating: contiguous scan, take the FIRST hit (shortest arrival).
    for K in range(1, MAX_SCAN_K + 1):
        future_fleet_x = fleet_x + vx * K
        future_fleet_y = fleet_y + vy * K
        # Predict the planet at the OBSERVED step current_step+K. The engine's position
        # at observed step s is rotation of (s-1) steps, so pass future_step-1 (matches
        # the interception solver). Using the raw future_step put detection one rotation
        # step ahead of reality (~1.5u off) -> it missed in-flight ally fleets near a
        # moving planet, so the agent re-sent duplicate fleets (3x10 at a 9-ship neutral).
        future_step = current_step + K
        fut_py, fut_px = predict_planet_position(
            initial_planet_y, initial_planet_x, angular_velocity, future_step - 1,
            planet_is_static
        )
        dx = fut_px - future_fleet_x
        dy = fut_py - future_fleet_y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist <= planet_radius + 1.0:
            return True, float(K)

    return False, 999.0


def get_fleet_arrivals_to_planet(planet, initial_planet, fleets, fleet_mask,
                                 player_id, angular_velocity, current_step,
                                 max_arrival_time=50.0):
    """Return per-fleet (enemy_ships, ally_ships, arrival_time) arrays.

    Runs the interception check once for every candidate fleet. A fast angle filter
    skips fleets clearly not heading toward the planet (matches the JAX version).
    """
    planet_y, planet_x = planet[2], planet[3]  # BACKWARDS: planet_y holds X
    planet_is_static = is_planet_static(planet)
    angle_tolerance = 0.175 if planet_is_static else 0.262

    n = len(fleets)
    # The fast angle gate compares a fleet's heading to the bearing toward the planet's
    # CURRENT position. That's valid for static planets, but a fleet aimed at a ROTATING
    # planet leads the target (aims where it WILL be), so its heading can deviate from
    # the current bearing by far more than the tolerance. Gating rotating planets here
    # wrongly discards real interceptors (e.g. 3 ally fleets heading to a rotating
    # neutral went undetected -> ally_inc=0 -> the agent re-sent duplicates forever).
    # For rotating planets, skip the cheap gate and let the precise check decide.
    enemy_arr = np.zeros(n, dtype=np.float32)
    ally_arr = np.zeros(n, dtype=np.float32)
    time_arr = np.full(n, 999.0, dtype=np.float32)

    for i in range(n):
        if not fleet_mask[i]:
            continue
        fleet = fleets[i]
        fleet_y, fleet_x = fleet[2], fleet[3]
        fleet_angle = fleet[4]
        fleet_owner = int(fleet[1])
        fleet_ships = fleet[6]

        dx = planet_x - fleet_x
        dy = planet_y - fleet_y
        if planet_is_static:
            angle_to_planet = math.atan2(dy, dx)
            angle_diff = abs(angle_to_planet - fleet_angle)
            if angle_diff > math.pi:
                angle_diff = 2 * math.pi - angle_diff
            if angle_diff >= angle_tolerance:
                continue  # not roughly heading here (reliable only for static targets)

            dist = math.sqrt(dx * dx + dy * dy)
            if dist / MAX_FLEET_SPEED > max_arrival_time:
                continue  # static & too far

        will_hit, arrival_time = is_fleet_intercepting_planet(
            fleet, planet, initial_planet, angular_velocity, current_step
        )
        if not (will_hit and arrival_time <= max_arrival_time):
            continue

        if fleet_owner == player_id:
            ally_arr[i] = fleet_ships
        else:
            enemy_arr[i] = fleet_ships
        time_arr[i] = arrival_time

    return enemy_arr, ally_arr, time_arr


def count_fleets_from_arrivals(arrivals, max_time):
    """Filter pre-computed arrivals by time window. Returns (enemy_total, ally_total)."""
    enemy_arr, ally_arr, time_arr = arrivals
    mask = time_arr <= max_time
    enemy_total = float(np.sum(np.where(mask, enemy_arr, 0.0)))
    ally_total = float(np.sum(np.where(mask, ally_arr, 0.0)))
    return enemy_total, ally_total


def count_enemy_fleets_from_arrivals(arrivals, max_time):
    """Filter pre-computed arrivals by time window. Returns enemy_total only."""
    enemy_arr, _ally_arr, time_arr = arrivals
    return float(np.sum(np.where(time_arr <= max_time, enemy_arr, 0.0)))


def count_fleets_heading_to_planet_split(planet, initial_planet, fleets, fleet_mask,
                                         player_id, angular_velocity, current_step,
                                         max_arrival_time=50.0):
    """Count enemy AND ally ships heading to a planet (both in one pass)."""
    arrivals = get_fleet_arrivals_to_planet(
        planet, initial_planet, fleets, fleet_mask, player_id,
        angular_velocity, current_step, max_arrival_time=max_arrival_time
    )
    return count_fleets_from_arrivals(arrivals, max_arrival_time)


def calculate_threat_level(planet, initial_planet, fleets, fleet_mask,
                           player_id, angular_velocity, current_step):
    """Immediate threat to a planet (enemy ships arriving within 15 steps / defenders)."""
    planet_ships = planet[5]
    arrivals = get_fleet_arrivals_to_planet(
        planet, initial_planet, fleets, fleet_mask, player_id,
        angular_velocity, current_step, max_arrival_time=15.0
    )
    threat_ships = count_enemy_fleets_from_arrivals(arrivals, 15.0)
    threat_ratio = threat_ships / (planet_ships + 1.0)
    return min(threat_ratio, 1.0)
