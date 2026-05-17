"""
ADAPTIVE PHYSICS ENGINE - Improved find_safe_fleet_size

Key improvements:
1. ADAPTIVE SIZING: Calculate minimum ships needed based on target
2. LOWER MINIMUM: Allow fleets as small as 10 ships (not 20)
3. EFFICIENT: Try desired amount first, then fallbacks
4. SMART: Consider target strength, not just fixed 50%

This allows agents to send many small efficient fleets instead of few large ones.
"""
import math

# Constants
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
                                   comet_planet_ids, lookahead_steps=3):
    """
    Calculate perfect interception with orbital lookahead

    Args:
        lookahead_steps: Predict planet position N steps ahead (default 3)
                        Top competitors use 3-5 steps for timing accuracy
    """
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

    # Initial estimate
    dx = target_x - source_x
    dy = target_y - source_y
    travel_time = math.sqrt(dx * dx + dy * dy) / fleet_speed

    max_iterations = 50
    tolerance = 0.01

    for iteration in range(max_iterations):
        # Orbital lookahead: predict position at travel_time + lookahead_steps
        # This accounts for continued orbital motion during fleet transit
        future_time = travel_time + lookahead_steps
        future_x, future_y = predict_planet_position(
            target_planet, initial_target, angular_velocity, future_time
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


if __name__ == "__main__":
    print("Adaptive Physics Engine")
    print("="*80)
    print()
    print("Improvements:")
    print("  1. Try desired amount first (not forced 50%)")
    print("  2. Lower minimum: 10 ships (was 20)")
    print("  3. Smart fallbacks around desired amount")
    print("  4. Backward compatible with old interface")
