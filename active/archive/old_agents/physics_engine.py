"""
PERFECT INTERCEPTION V4 - IMPROVED SUN COLLISION DETECTION
Fixes: Check sun collision along the ENTIRE fleet trajectory, not just endpoint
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
    """
    Check if fleet trajectory passes too close to sun
    Uses analytical point-to-line distance calculation
    """
    dx = target_x - source_x
    dy = target_y - source_y

    if dx == 0 and dy == 0:
        return False

    # Vector from source to sun
    fx = CENTER - source_x
    fy = CENTER - source_y

    # Project sun onto trajectory line
    t = (fx * dx + fy * dy) / (dx * dx + dy * dy)

    # Only check if sun is along the path (0 <= t <= 1)
    if t < 0 or t > 1:
        return False

    # Find closest point on trajectory to sun
    closest_x = source_x + t * dx
    closest_y = source_y + t * dy

    # Distance from sun to trajectory
    dist_to_sun = math.sqrt((closest_x - CENTER)**2 + (closest_y - CENTER)**2)

    # Block if within sun radius + safety margin of 5 units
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
    """
    Calculate perfect interception with improved sun collision detection
    """
    source_x = source_planet[2]
    source_y = source_planet[3]

    fleet_speed = calculate_fleet_speed(ships)

    target_x = target_planet[2]
    target_y = target_planet[3]
    target_is_static = is_planet_static(target_planet)

    # Case 1: Static target
    if target_is_static:
        # Check sun collision along trajectory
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

    # Case 2: Moving target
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
            # Converged - check sun collision along the trajectory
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


def find_safe_fleet_size(source_planet, target_planet, initial_source, initial_target,
                        max_ships, angular_velocity, comets, current_path_indices,
                        comet_planet_ids):
    """Find a fleet size that avoids comet collision"""
    default_ships = max_ships // 2

    if default_ships < 20:
        return None

    result = calculate_perfect_interception(
        source_planet, target_planet, initial_source, initial_target,
        default_ships, angular_velocity, comets, current_path_indices, comet_planet_ids
    )

    if result is None:
        return None

    angle, travel_time, collision = result

    if not collision:
        return angle, travel_time, default_ships

    # Try different sizes
    ship_variations = []

    for factor in [0.8, 0.6, 0.4, 0.3]:
        ships = int(max_ships * factor)
        if ships >= 20:
            ship_variations.append(ships)

    for factor in [0.9, 0.95]:
        ships = int(max_ships * factor)
        if ships >= 20 and ships != default_ships:
            ship_variations.append(ships)

    for ships in ship_variations:
        result = calculate_perfect_interception(
            source_planet, target_planet, initial_source, initial_target,
            ships, angular_velocity, comets, current_path_indices, comet_planet_ids
        )

        if result is None:
            continue

        angle, travel_time, collision = result

        if not collision:
            return angle, travel_time, ships

    return None


def agent(obs):
    """Agent with improved sun avoidance and comet avoidance"""
    player_id = obs.get("player", 0)
    planets = obs.get("planets", [])
    initial_planets = obs.get("initial_planets", [])
    angular_velocity = obs.get("angular_velocity", 0.03)
    comet_planet_ids = obs.get("comet_planet_ids", [])
    comets = obs.get("comets", [])

    current_path_indices = [group['path_index'] for group in comets]
    initial_by_id = {p[0]: p for p in initial_planets}

    my_planets = [p for p in planets if p[1] == player_id]

    if not my_planets:
        return []

    # Exclude comets from targets
    targets = [p for p in planets if p[1] != player_id and p[0] not in comet_planet_ids]

    if not targets:
        return []

    moves = []

    for source in my_planets:
        if source[5] < 40:
            continue

        source_x, source_y = source[2], source[3]
        closest_target = None
        min_distance = float('inf')

        for target in targets:
            tx, ty = target[2], target[3]
            dist = math.sqrt((tx - source_x) ** 2 + (ty - source_y) ** 2)
            if dist < min_distance:
                min_distance = dist
                closest_target = target

        if closest_target is None:
            continue

        initial_source = initial_by_id.get(source[0], source)
        initial_target = initial_by_id.get(closest_target[0], closest_target)

        result = find_safe_fleet_size(
            source, closest_target, initial_source, initial_target,
            source[5], angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result is None:
            continue

        angle, travel_time, ships = result
        moves.append([source[0], angle, ships])

    return moves


# Test
if __name__ == "__main__":
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'kaggle-environments'))

    from kaggle_environments import make
    from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent

    print("="*80)
    print("TESTING PERFECT INTERCEPTION V4 - IMPROVED SUN AVOIDANCE")
    print("="*80)
    print("\nImprovements:")
    print("  - Samples trajectory points to detect sun collision")
    print("  - Adds safety margin (sun radius + 2)")
    print("  - Still avoids comets")
    print()

    def passive(obs):
        return []

    env = make('orbit_wars', configuration={'episodeSteps': 500, 'seed': 42}, debug=False)
    result = env.run([agent, passive])

    print(f"Game result: {result[-1][0]['reward']}")

    # Count captures
    initial_obs = result[0][0].get('observation', {})
    comet_ids = set(initial_obs.get('comet_planet_ids', []))

    for step_idx in range(len(result)):
        obs = result[step_idx][0].get('observation', {})
        step_comet_ids = obs.get('comet_planet_ids', [])
        comet_ids.update(step_comet_ids)

    total_targets = sum(1 for p in initial_obs['planets'] if p[1] != 0 and p[0] not in comet_ids)

    captures = 0
    for step_idx in range(1, len(result)):
        if step_idx >= len(result):
            break

        obs_curr = result[step_idx][0].get('observation', {})
        obs_prev = result[step_idx-1][0].get('observation', {})

        planets_curr = obs_curr.get('planets', [])
        planets_prev = obs_prev.get('planets', [])

        for i, p_curr in enumerate(planets_curr):
            if p_curr[0] in comet_ids:
                continue
            if i < len(planets_prev):
                p_prev = planets_prev[i]
                if p_prev[1] != 0 and p_curr[1] == 0:
                    captures += 1

    print(f"Planets captured: {captures}/{total_targets}")

    # Check sun safety
    CENTER = 50.0
    SUN_RADIUS = 5.0
    min_sun_dist = float('inf')

    for step_idx in range(len(result)):
        obs = result[step_idx][0].get('observation', {})
        fleets = obs.get('fleets', [])

        for fleet in fleets:
            if fleet[1] == 0:
                fx, fy = fleet[2], fleet[3]
                dist = math.sqrt((fx - CENTER)**2 + (fy - CENTER)**2)
                min_sun_dist = min(min_sun_dist, dist)

    print(f"Closest approach to sun: {min_sun_dist:.2f} (radius = {SUN_RADIUS})")
    print()
    print("Testing vs starter_agent:")
    wins = 0
    for i in range(10):
        env = make('orbit_wars', configuration={'episodeSteps': 500}, debug=False)
        result = env.run([agent, starter_agent])

        r1 = result[-1][0]['reward']
        r2 = result[-1][1]['reward']

        if r1 > r2:
            wins += 1

    print(f"Win rate: {wins}/10 ({wins*10}%)")
