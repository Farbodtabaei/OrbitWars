import math
import numpy as np

MAX_AGENTS = 4
MAX_PRODUCTION = 5
MAX_STEPS = 500
MAX_SEARCH_STEPS = 100 # Maximum steps to search for interception

CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MIN_SOURCE_SHIPS = 10.0

ROTATING_PLANETS_ID = set()
STATIC_PLANETS_ID = set()

def _get_planet_orbital_radius(planet):
    """Get the orbital radius of a planet."""
    x, y = planet[2], planet[3]
    dx = x - CENTER
    dy = y - CENTER
    return math.hypot(dx, dy)

def _is_planet_static(planet_id):
    """Check if planet doesn't orbit (outside rotation limit). SWAPPED format."""
    return planet_id in STATIC_PLANETS_ID

def _predict_all_comet_positions(obs, turns_in_future=0):
    """
    Predicts the (x, y) coordinates of all active comets 'turns_in_future' steps from now.
    
    Returns:
        A list of comets future positions: [(future_x, future_y), ...]
    """
    comets_data = obs.get("comets", {})
    paths = comets_data.get("paths", [])
    
    path_index = comets_data.get("path_index", 0)
    predicted_idx = path_index + turns_in_future
    
    # Check the first path once; if the index doesn't exist, exit immediately
    if not paths or predicted_idx >= len(paths[0]):
        return []
    
    predictions = []
    for path in paths:
        future_pos = path[predicted_idx]
        predictions.append((future_pos[0], future_pos[1]))
        
    return predictions

def _calculate_fleet_speed(ships):
    """Fleet speed formula from game."""
    ships = max(float(ships), 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * ((math.log(ships) / math.log(1000.0)) ** 1.5)
    return min(speed, MAX_FLEET_SPEED)

def _predict_rotating_planet_position(center_x, center_y, orbital_radius, initial_angle, angular_velocity, future_step):
    """Super fast position prediction using pre-calculated polar coordinates."""
    future_angle = initial_angle + (angular_velocity * future_step)
    
    rotated_x = center_x + (orbital_radius * math.cos(future_angle))
    rotated_y = center_y + (orbital_radius * math.sin(future_angle))
    
    return rotated_x, rotated_y

def _is_trajectory_blocked_by_planets(start_x, start_y, cos_ta, sin_ta, fleet_speed, 
                                      total_time, planets_to_check, angular_velocity, tgt_id=None):
    """Vectorized check to see if intermediate rotating planets block a fleet path."""
    if not planets_to_check:
        return False

    num_segments = max(int(total_time * 2), 10)
    t_array = np.linspace(0, 1, num_segments + 1)
    time_array = total_time * t_array

    fleet_all_x = start_x + cos_ta * fleet_speed * time_array
    fleet_all_y = start_y + sin_ta * fleet_speed * time_array

    fleet_old_x = fleet_all_x[:-1]
    fleet_old_y = fleet_all_y[:-1]
    fleet_new_x = fleet_all_x[1:]
    fleet_new_y = fleet_all_y[1:]

    planets_only = [p for p in planets_to_check if not p.get('is_comet', False)]
    comets_only = [p for p in planets_to_check if p.get('is_comet', False)]

    all_p_old_x = []
    all_p_old_y = []
    all_p_new_x = []
    all_p_new_y = []
    all_p_radii = []
    obstacle_ids = []

    # 3. Extract obstacle attributes for regular planets
    if planets_only:
        p_orbit_radii = np.array([p['orbital_radius'] for p in planets_only])[:, np.newaxis]
        p_init_angles = np.array([p['initial_angle'] for p in planets_only])[:, np.newaxis]
        p_radii = np.array([p['radius'] for p in planets_only])[:, np.newaxis]
        
        # ⚠️ FIX HERE: Extract individual planet velocities instead of assuming global angular_velocity
        p_velocities = np.array([p['velocity'] for p in planets_only])[:, np.newaxis]

        # Broadcast custom row velocities across time array segments
        p_angles = p_init_angles + p_velocities * time_array

        p_all_x = CENTER + p_orbit_radii * np.cos(p_angles)
        p_all_y = CENTER + p_orbit_radii * np.sin(p_angles)

        all_p_old_x.append(p_all_x[:, :-1])
        all_p_old_y.append(p_all_y[:, :-1])
        all_p_new_x.append(p_all_x[:, 1:])
        all_p_new_y.append(p_all_y[:, 1:])
        all_p_radii.append(p_radii)
        obstacle_ids.extend([p['pid'] for p in planets_only])

    # 4. Extract obstacle attributes for comets (Interpolate Pre-computed Elliptical Points)
    if comets_only:
        c_radii = np.array([c['radius'] for c in comets_only])[:, np.newaxis]
        c_all_x = []
        c_all_y = []
        
        for c in comets_only:
            f_positions = c['future_positions']
            num_positions = len(f_positions)

            comet_step_indices = np.arange(0, num_positions)

            f_xs = np.array([pos[0] for pos in f_positions], dtype=np.float32)
            f_ys = np.array([pos[1] for pos in f_positions], dtype=np.float32)
            
            interp_x = np.interp(time_array, comet_step_indices, f_xs)
            interp_y = np.interp(time_array, comet_step_indices, f_ys)
            
            c_all_x.append(interp_x)
            c_all_y.append(interp_y)
            
        c_all_x = np.array(c_all_x, dtype=np.float32)
        c_all_y = np.array(c_all_y, dtype=np.float32)

        if c_all_x.size > 0:
            all_p_old_x.append(c_all_x[:, :-1])
            all_p_old_y.append(c_all_y[:, :-1])
            all_p_new_x.append(c_all_x[:, 1:])
            all_p_new_y.append(c_all_y[:, 1:])
            all_p_radii.append(c_radii)
            obstacle_ids.extend([c['pid'] for c in comets_only])

    p_old_x = np.vstack(all_p_old_x)
    p_old_y = np.vstack(all_p_old_y)
    p_new_x = np.vstack(all_p_new_x)
    p_new_y = np.vstack(all_p_new_y)
    p_radii = np.vstack(all_p_radii)

    rel_old_x = fleet_old_x - p_old_x
    rel_old_y = fleet_old_y - p_old_y
    
    rel_dx = (fleet_new_x - p_new_x) - rel_old_x
    rel_dy = (fleet_new_y - p_new_y) - rel_old_y
    rel_len_sq = rel_dx**2 + rel_dy**2

    mask = rel_len_sq > 0
    t_closest = np.zeros_like(rel_len_sq)
    t_closest[mask] = np.clip(-(rel_old_x[mask] * rel_dx[mask] + rel_old_y[mask] * rel_dy[mask]) / rel_len_sq[mask], 0.0, 1.0)

    closest_dist_sq = (rel_old_x + t_closest * rel_dx)**2 + (rel_old_y + t_closest * rel_dy)**2
    collision_matrix = closest_dist_sq < (p_radii)**2

    if tgt_id is not None:
        p_ids_in_matrix = np.array(obstacle_ids)[:, np.newaxis]
        real_collisions = collision_matrix & (p_ids_in_matrix != tgt_id)
        return np.any(real_collisions)

    return np.any(collision_matrix)

def _calculate_vectorized_fleet_arrivals(obs, target_planet, planets_to_check, angular_velocity):
    """
    Vectorizes all fleet trajectory projections across a 50-step lookahead matrix,
    accounting for target planet rotation. Filtered hits are processed through
    swept-circle geometry to check for mid-way planet/comet obstructions.
    
    Returns:
        dict: A dictionary split by player ownership containing maps of {steps_from_now: total_ships}
              Example: { 'friendly': {4: 120, 7: 45}, 'enemy': {5: 300} }
    """
    fleets = obs.get("fleets", [])
    if not fleets or target_planet is None:
        return {'friendly': {}, 'enemy': {}}

    # 1. Structural Extractions for the Target Planet
    tgt_id, tgt_owner, tgt_x, tgt_y, tgt_radius = target_planet[0], target_planet[1], target_planet[2], target_planet[3], target_planet[4]

    # Calculate target planet orbital parameters relative to the map center
    tgt_dx = tgt_x - CENTER
    tgt_dy = tgt_y - CENTER
    tgt_orbital_radius = np.hypot(tgt_dx, tgt_dy)
    tgt_current_angle = np.arctan2(tgt_dy, tgt_dx)
    
    # Static target verification
    is_static = tgt_id in STATIC_PLANETS_ID
    eff_angular_velocity = 0.0 if is_static else angular_velocity

    # 2. Vectorized Lookahead Projections for Target Planet Rotation (Shape: (50,))
    future_steps = np.arange(1, 31)
    planet_angles = tgt_current_angle + eff_angular_velocity * future_steps
    tgt_hist_x = CENTER + tgt_orbital_radius * np.cos(planet_angles)
    tgt_hist_y = CENTER + tgt_orbital_radius * np.sin(planet_angles)

    # 3. Convert Fleets List to 2D Columns for Broadcasting (Shape: (num_fleets, 1))
    fleets_arr = np.asarray(fleets)
    f_ids = fleets_arr[:, 0][:, np.newaxis]
    f_owners = fleets_arr[:, 1][:, np.newaxis]
    f_xs = fleets_arr[:, 2][:, np.newaxis]
    f_ys = fleets_arr[:, 3][:, np.newaxis]
    f_angles = fleets_arr[:, 4][:, np.newaxis]
    f_from_ids = fleets_arr[:, 5][:, np.newaxis]
    f_ships = fleets_arr[:, 6][:, np.newaxis]

    # Clean up fleets sitting inside or launched by the target planet itself
    dist_to_target_now = np.hypot(tgt_x - fleets_arr[:, 2], tgt_y - fleets_arr[:, 3])
    valid_fleets_mask = (fleets_arr[:, 5] != tgt_id) & (dist_to_target_now > tgt_radius)
    if not np.any(valid_fleets_mask):
        return {'friendly': {}, 'enemy': {}}

    # Apply spatial pruning across fleet dimension variables
    f_owners = f_owners[valid_fleets_mask]
    f_xs = f_xs[valid_fleets_mask]
    f_ys = f_ys[valid_fleets_mask]
    f_angles = f_angles[valid_fleets_mask]
    f_ships = f_ships[valid_fleets_mask]
    f_ids = f_ids[valid_fleets_mask]

    cos_ta = np.cos(f_angles)
    sin_ta = np.sin(f_angles)

    f_speeds = 1.0 + 5.0 * (np.log(f_ships) / np.log(1000.0))**1.5

    # 2. Synchronized continuous space-time tracking mesh
    fleet_future_xs = f_xs + cos_ta * f_speeds * future_steps
    fleet_future_ys = f_ys + sin_ta * f_speeds * future_steps

    dx_matrix = tgt_hist_x - fleet_future_xs
    dy_matrix = tgt_hist_y - fleet_future_ys
    dist_to_planet_sq = dx_matrix**2 + dy_matrix**2

    true_hit_mask = dist_to_planet_sq <= (tgt_radius + 0.1)**2
    if not np.any(true_hit_mask):
        return {'friendly': {}, 'enemy': {}}

    fleet_indices, step_indices = np.where(true_hit_mask)

    friendly_arrivals = {}
    enemy_arrivals = {}
    processed_fleets = set()

    for f_idx, s_idx in zip(fleet_indices, step_indices):
        fleet_id = int(f_ids[f_idx, 0])
        if fleet_id in processed_fleets:
            continue
            
        steps_away = int(future_steps[s_idx])
        owner = int(f_owners[f_idx, 0])
        ship_count = int(f_ships[f_idx, 0])
        
        s_x, s_y = float(f_xs[f_idx, 0]), float(f_ys[f_idx, 0])
        c_t, s_t = float(cos_ta[f_idx, 0]), float(sin_ta[f_idx, 0])
        speed = float(f_speeds[f_idx, 0])

        # is_blocked = _is_trajectory_blocked_by_planets(
        #     s_x, s_y, c_t, s_t, speed, float(steps_away), planets_to_check, angular_velocity, tgt_id=tgt_id
        # )
        is_blocked = False  # Temporarily disable blocking check for debugging

        if is_blocked:
            continue

        processed_fleets.add(fleet_id)

        if owner == 0:
            friendly_arrivals[steps_away] = friendly_arrivals.get(steps_away, 0) + ship_count
        else:
            enemy_arrivals[steps_away] = enemy_arrivals.get(steps_away, 0) + ship_count

    return {
        'friendly': friendly_arrivals,
        'enemy': enemy_arrivals
    }

def _get_fleet_spawn_position(source_planet, angle):
    """Get the spawn position of a fleet leaving a planet at a given angle.

    The fleet spawns just outside the planet's radius, along the given angle.
    """
    radius = source_planet[4]
    spawn_x = source_planet[2] + math.cos(angle) * (radius + 0.1)
    spawn_y = source_planet[3] + math.sin(angle) * (radius + 0.1)
    return spawn_x, spawn_y

def _swept_pair_hit(a_old, a_new, b_old, b_new, radius_b):
    """
    Continuous collision detection between two moving circles.
    Returns True if the circles collide at any point during the step.
    This matches the engine's implementation.
    """
    # Vector from A to B at start
    vx = (b_old[0] - a_old[0])
    vy = (b_old[1] - a_old[1])
    
    # Relative velocity (B moving relative to A)
    dvx = (b_new[0] - b_old[0]) - (a_new[0] - a_old[0])
    dvy = (b_new[1] - b_old[1]) - (a_new[1] - a_old[1])
    
    # Quadratic equation coefficients: |v + t*dv|^2 = radius_b^2
    a = dvx*dvx + dvy*dvy
    b = 2 * (vx*dvx + vy*dvy)
    c = vx*vx + vy*vy - radius_b*radius_b
    
    if a == 0:
        # No relative movement, check if they're already overlapping
        return c <= 0
    
    # Solve quadratic
    discriminant = b*b - 4*a*c
    if discriminant < 0:
        return False
    
    sqrt_disc = math.sqrt(discriminant)
    t1 = (-b - sqrt_disc) / (2*a)
    t2 = (-b + sqrt_disc) / (2*a)
    
    # Check if collision occurs within [0, 1]
    if t1 > t2:
        t1, t2 = t2, t1
    
    # Collision occurs if t1 <= 1 and t2 >= 0
    return t1 <= 1 and t2 >= 0 and t2 > 0

def _line_intersects_circle(x1, y1, x2, y2, cx, cy, radius):
    """Check if line segment intersects a circle (continuous collision with static circle)."""
    # Vector from segment start to circle center
    dx = cx - x1
    dy = cy - y1
    
    # Segment vector
    ex = x2 - x1
    ey = y2 - y1
    
    # Project circle center onto segment
    t = (dx*ex + dy*ey) / (ex*ex + ey*ey)
    
    # Clamp to segment
    t = max(0, min(1, t))
    
    # Closest point on segment to circle center
    closest_x = x1 + t * ex
    closest_y = y1 + t * ey
    
    # Distance from closest point to circle center
    dist = math.hypot(closest_x - cx, closest_y - cy)
    
    return dist <= radius

def _prepare_obstacle_planets(planets, source_planet, target_planet, obs=None):
    """Vectorized pre-filtering of candidate obstacle planets and active comets."""
    src_x, src_y = source_planet[2], source_planet[3]
    src_id, tgt_id = source_planet[0], target_planet[0]

    # 1. Standard Vectorized Planet Processing
    planets_arr = np.asarray(planets)
    p_ids = planets_arr[:, 0]
    p_xs = planets_arr[:, 2]
    p_ys = planets_arr[:, 3]
    p_radii = planets_arr[:, 4] + 0.1  # Add small buffer to planet radius for safety

    not_src_or_tgt = (p_ids != src_id) & (p_ids != tgt_id)

    dist_to_source = np.hypot(p_xs - src_x, p_ys - src_y)
    is_static_planet = np.isin(p_ids, STATIC_PLANETS_ID)
    not_distant_static = ~(is_static_planet & (dist_to_source > 50.0))

    valid_mask = not_src_or_tgt & not_distant_static

    filtered_ids = p_ids[valid_mask]
    filtered_xs = p_xs[valid_mask]
    filtered_ys = p_ys[valid_mask]
    filtered_radii = p_radii[valid_mask]

    dx_center = filtered_xs - CENTER
    dy_center = filtered_ys - CENTER
    
    orbit_radii_arr = np.hypot(dx_center, dy_center)
    init_angles_arr = np.arctan2(dy_center, dx_center)

    # Gather the global velocity flag context
    angular_velocity = obs.get("angular_velocity", 0.0) if obs else 0.0

    planets_payload = [
        {
            'pid': int(pid),
            'orbital_radius': float(orad),
            'radius': float(rad),
            'initial_angle': float(iang),
            'velocity': 0.0 if int(pid) in STATIC_PLANETS_ID else float(angular_velocity),
            'is_comet': False
        }
        for pid, orad, rad, iang in zip(filtered_ids, orbit_radii_arr, filtered_radii, init_angles_arr)
    ]

    # 2. Extract Comet Trajectories for the Next 50 Steps
    comets_payload = []
    if obs is not None:
        comets_data = obs.get("comets", [])
        comet_ids = comets_data[0].get("planet_ids", []) if len(comets_data) > 0 else []
        paths = comets_data[0].get("paths", []) if len(comets_data) > 0 else []
        path_index = comets_data[0].get("path_index", 0) if len(comets_data) > 0 else 0

        for c_id, path in zip(comet_ids, paths):
            # Skip if the comet is somehow the source or target planet
            if c_id == tgt_id or c_id == src_id:
                continue
            
            # Extract the next 50 steps of coordinates for this specific comet
            future_positions = []
            for step in range(0, 32):
                pred_idx = path_index + step
                if pred_idx < len(path):
                    future_positions.append(path[pred_idx])
                else:
                    # If it exits the board, place it far away so it doesn't collide
                    future_positions.append((-999.0, -999.0))
            
            comets_payload.append({
                'pid': int(c_id),
                'future_positions': future_positions, # List of 50 (x, y) tuples
                'radius': 1.1,                         # Fixed comet radius
                'is_comet': True
            })

    # Return both datasets combined into a single check registry
    return planets_payload + comets_payload

def _calculate_interception_angle(source_planet, target_planet, ships,
                                 angular_velocity, planets_to_check):
    """Calculate angle for fleet to intercept a (possibly rotating) target.
    
    Returns (angle, success_boolean)
    """
    # 1. Structural extractions
    src_x, src_y, src_radius = source_planet[2], source_planet[3], source_planet[4]
    tgt_x, tgt_y, tgt_radius = target_planet[2], target_planet[3], target_planet[4]
    tgt_id = target_planet[0]
    
    fleet_speed = _calculate_fleet_speed(ships)
    src_radius_plus = src_radius + 0.1
    fallback_angle = math.atan2(tgt_y - src_y, tgt_x - src_x)

    # 2. Target trajectory configuration
    tgt_orbital_radius = _get_planet_orbital_radius(target_planet) if target_planet else 0.0
    tgt_dx = target_planet[2] - CENTER
    tgt_dy = target_planet[3] - CENTER
    tgt_current_angle = math.atan2(tgt_dy, tgt_dx)

    is_static = _is_planet_static(tgt_id)
    eff_angular_velocity = 0.0 if is_static else angular_velocity

    # 3. Vectorize ALL steps simultaneously (Shape: (50,))
    steps = np.arange(1, 51)
    angles = tgt_current_angle + eff_angular_velocity * steps
    tgt_hist_x = CENTER + tgt_orbital_radius * np.cos(angles)
    tgt_hist_y = CENTER + tgt_orbital_radius * np.sin(angles)
    
    # Calculate candidate test angles and launch offsets for all steps
    dx = tgt_hist_x - src_x
    dy = tgt_hist_y - src_y
    test_angles = np.arctan2(dy, dx)
    
    cos_ta = np.cos(test_angles)
    sin_ta = np.sin(test_angles)
    
    start_xs = src_x + cos_ta * src_radius_plus
    start_ys = src_y + sin_ta * src_radius_plus
    
    # Predict terminal fleet positions at their designated arrival step
    fleet_xs = start_xs + cos_ta * fleet_speed * steps
    fleet_ys = start_ys + sin_ta * fleet_speed * steps
    
    # Distance from fleet arrivals to target boundaries at step i
    dist_to_target_sq = (fleet_xs - tgt_hist_x)**2 + (fleet_ys - tgt_hist_y)**2
    
    # Filter 1: Valid arrival intersection bounds
    valid_arrival = dist_to_target_sq <= tgt_radius**2
    
    # If no step can physically reach the target, exit early
    if not np.any(valid_arrival):
        return fallback_angle, False

    # 4. Process valid candidate indices sequentially to enforce spatial checks
    # While we evaluate validations, we only test indices that passed Filter 1
    valid_indices = np.where(valid_arrival)[0]
    
    for idx in valid_indices:
        i = int(steps[idx])
        angle = float(test_angles[idx])
        s_x, s_y = float(start_xs[idx]), float(start_ys[idx])
        f_x, f_y = float(fleet_xs[idx]), float(fleet_ys[idx])
        c_ta, s_ta = float(cos_ta[idx]), float(sin_ta[idx])

        # Validation A: Vectorized Point-to-Point Early-Exit Lookback
        if i > 1:
            past_tgt_x = tgt_hist_x[:i - 1]
            past_tgt_y = tgt_hist_y[:i - 1]
            past_steps = np.arange(1, i)
            
            past_fleet_x = s_x + c_ta * fleet_speed * past_steps
            past_fleet_y = s_y + s_ta * fleet_speed * past_steps
            
            dist_sq = (past_tgt_x - past_fleet_x)**2 + (past_tgt_y - past_fleet_y)**2
            if np.any(dist_sq < tgt_radius**2):
                continue

        # Validation B: Sun Collision Check
        if _line_intersects_circle(s_x, s_y, f_x, f_y, CENTER, CENTER, SUN_RADIUS + 0.5):
            continue

        # Validation C: Intermediate Obstacle Blocked Test
        if _is_trajectory_blocked_by_planets(s_x, s_y, c_ta, s_ta, fleet_speed, float(i), planets_to_check, angular_velocity):
            continue

        # Earliest passing match found
        return angle, True

    return fallback_angle, False
