"""
Fully JAX/JIT-compatible physics/obstacle prediction, ported from the
original physics_masking.py's dict/NumPy bridge functions to operate
directly on GameState arrays. No Python loops, no global mutable sets,
no dict-based obs.
"""
import jax
import jax.numpy as jnp

MAX_PLANETS = 40
MAX_FLEETS = 500
MAX_COMETS = 4
MAX_COMET_PATH_LENGTH = 33
HORIZON_STEPS = 101

CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0


def _is_trajectory_blocked_by_planets(start_x, start_y, cos_ta, sin_ta, fleet_speed,
                                       total_time, obstacle_data, src_id, tgt_id):
    """Single-fleet trajectory collision check. Batched via vmap below. Unchanged
    from the original — already fully JAX-compatible."""
    eval_times = jnp.arange(HORIZON_STEPS + 1, dtype=jnp.float32)

    fleet_all_x = start_x + cos_ta * fleet_speed * eval_times
    fleet_all_y = start_y + sin_ta * fleet_speed * eval_times

    fleet_old_x, fleet_new_x = fleet_all_x[:-1], fleet_all_x[1:]
    fleet_old_y, fleet_new_y = fleet_all_y[:-1], fleet_all_y[1:]

    time_mask = jnp.arange(HORIZON_STEPS) < total_time

    # --- planet collisions ---
    p_obs = obstacle_data['planets']
    p_mask = obstacle_data['planets_mask']
    p_ids = p_obs[:, 0]
    p_orbit_radii = p_obs[:, 1:2]
    p_radii = p_obs[:, 2:3]
    p_init_angles = p_obs[:, 3:4]
    p_velocities = p_obs[:, 4:5]

    p_angles = p_init_angles + p_velocities * eval_times[None, :]
    p_all_x = CENTER + p_orbit_radii * jnp.cos(p_angles)
    p_all_y = CENTER + p_orbit_radii * jnp.sin(p_angles)

    p_old_x, p_new_x = p_all_x[:, :-1], p_all_x[:, 1:]
    p_old_y, p_new_y = p_all_y[:, :-1], p_all_y[:, 1:]

    rel_old_x = fleet_old_x[None, :] - p_old_x
    rel_old_y = fleet_old_y[None, :] - p_old_y
    rel_dx = (fleet_new_x[None, :] - p_new_x) - rel_old_x
    rel_dy = (fleet_new_y[None, :] - p_new_y) - rel_old_y
    rel_len_sq = rel_dx ** 2 + rel_dy ** 2

    rel_len_sq_safe = jnp.where(rel_len_sq > 0, rel_len_sq, 1e-8)
    t_closest = jnp.clip(-(rel_old_x * rel_dx + rel_old_y * rel_dy) / rel_len_sq_safe, 0.0, 1.0)
    t_closest = jnp.where(rel_len_sq > 0, t_closest, 0.0)

    closest_dist_sq = (rel_old_x + t_closest * rel_dx) ** 2 + (rel_old_y + t_closest * rel_dy) ** 2
    p_collision_matrix = closest_dist_sq < (p_radii ** 2)

    valid_planet_collision = (
        p_collision_matrix & time_mask[None, :] & p_mask[:, None] &
        (p_ids[:, None] != src_id) & (p_ids[:, None] != tgt_id)
    )
    has_planet_hit = jnp.any(valid_planet_collision)

    # --- comet collisions ---
    c_obs = obstacle_data['comets']
    c_mask = obstacle_data['comets_mask']
    c_all_x, c_all_y = c_obs[:, :, 0], c_obs[:, :, 1]
    c_old_x, c_new_x = c_all_x[:, :-1], c_all_x[:, 1:]
    c_old_y, c_new_y = c_all_y[:, :-1], c_all_y[:, 1:]

    c_rel_old_x = fleet_old_x[None, :] - c_old_x
    c_rel_old_y = fleet_old_y[None, :] - c_old_y
    c_rel_dx = (fleet_new_x[None, :] - c_new_x) - c_rel_old_x
    c_rel_dy = (fleet_new_y[None, :] - c_new_y) - c_rel_old_y
    c_rel_len_sq = c_rel_dx ** 2 + c_rel_dy ** 2

    c_rel_len_sq_safe = jnp.where(c_rel_len_sq > 0, c_rel_len_sq, 1e-8)
    c_t_closest = jnp.clip(-(c_rel_old_x * c_rel_dx + c_rel_old_y * c_rel_dy) / c_rel_len_sq_safe, 0.0, 1.0)
    c_t_closest = jnp.where(c_rel_len_sq > 0, c_t_closest, 0.0)

    c_closest_dist_sq = (c_rel_old_x + c_t_closest * c_rel_dx) ** 2 + (c_rel_old_y + c_t_closest * c_rel_dy) ** 2
    c_collision_matrix = c_closest_dist_sq < (1.1 ** 2)

    valid_comet_collision = c_collision_matrix & time_mask[None, :] & c_mask[:, None]
    has_comet_hit = jnp.any(valid_comet_collision)

    return jnp.logical_or(has_planet_hit, has_comet_hit)


batch_collision_check = jax.vmap(
    _is_trajectory_blocked_by_planets,
    in_axes=(0, 0, 0, 0, 0, 0, None, 0, 0)
)


@jax.jit
def _fleet_arrivals_jax_core(tgt_data, self_player, eff_angular_velocity, padded_fleets, global_obstacle_data):
    """Unchanged from original — already fully JAX/jit/vmap compatible.
    fleets columns: [id, owner, x, y, angle, from_planet_id, ships]."""
    tgt_id = tgt_data[0]
    tgt_x, tgt_y, tgt_radius = tgt_data[2], tgt_data[3], tgt_data[4]

    tgt_dx = tgt_x - CENTER
    tgt_dy = tgt_y - CENTER
    tgt_orbital_radius = jnp.hypot(tgt_dx, tgt_dy)
    tgt_current_angle = jnp.arctan2(tgt_dy, tgt_dx)

    future_steps = jnp.arange(1, HORIZON_STEPS + 1, dtype=jnp.float32)
    planet_angles = tgt_current_angle + eff_angular_velocity * future_steps
    tgt_hist_x = CENTER + tgt_orbital_radius * jnp.cos(planet_angles)
    tgt_hist_y = CENTER + tgt_orbital_radius * jnp.sin(planet_angles)

    f_owners = padded_fleets[:, 1]
    f_xs = padded_fleets[:, 2]
    f_ys = padded_fleets[:, 3]
    f_angles = padded_fleets[:, 4]
    f_src_ids = padded_fleets[:, 5]   # from_planet_id
    f_ships = padded_fleets[:, 6]

    dist_to_target_now = jnp.hypot(tgt_x - f_xs, tgt_y - f_ys)
    valid_mask = (f_ships > 0) & (f_src_ids != tgt_id) & (dist_to_target_now > tgt_radius)

    cos_ta = jnp.cos(f_angles)
    sin_ta = jnp.sin(f_angles)
    f_speeds = 1.0 + 5.0 * (jnp.log(jnp.maximum(f_ships, 1.0)) / jnp.log(1000.0)) ** 1.5

    fleet_future_xs = f_xs[:, None] + cos_ta[:, None] * f_speeds[:, None] * future_steps[None, :]
    fleet_future_ys = f_ys[:, None] + sin_ta[:, None] * f_speeds[:, None] * future_steps[None, :]

    dx_matrix = tgt_hist_x[None, :] - fleet_future_xs
    dy_matrix = tgt_hist_y[None, :] - fleet_future_ys
    dist_to_planet_sq = dx_matrix ** 2 + dy_matrix ** 2

    true_hit_mask = dist_to_planet_sq <= (tgt_radius + 0.1) ** 2
    hit_exists = jnp.any(true_hit_mask, axis=1)
    first_step_indices = jnp.argmax(true_hit_mask, axis=1)
    total_times = jnp.where(hit_exists & valid_mask, first_step_indices + 1.0, 0.0).astype(jnp.float32)

    padded_tgt_ids = jnp.full(MAX_FLEETS, tgt_id, dtype=jnp.float32)

    raw_blocked = batch_collision_check(
        f_xs, f_ys, cos_ta, sin_ta, f_speeds, total_times, global_obstacle_data, f_src_ids, padded_tgt_ids
    )

    actual_arrivals_mask = hit_exists & valid_mask & (~raw_blocked)

    friendly_mask = actual_arrivals_mask & (f_owners == self_player)
    enemy_mask = actual_arrivals_mask & (f_owners != self_player) & (f_owners >= 0)

    friendly_ships_to_add = jnp.where(friendly_mask, f_ships, 0.0)
    enemy_ships_to_add = jnp.where(enemy_mask, f_ships, 0.0)

    arrival_indices = total_times.astype(jnp.int32)

    friendly_arr = jnp.bincount(arrival_indices, weights=friendly_ships_to_add, length=HORIZON_STEPS + 1)
    enemy_arr = jnp.bincount(arrival_indices, weights=enemy_ships_to_add, length=HORIZON_STEPS + 1)

    return friendly_arr, enemy_arr


def _prepare_obstacles_from_state(state) -> dict:
    planets = state.planets
    planet_mask = state.planet_mask

    p_ids = planets[:, 0]
    dx_center = planets[:, 2] - CENTER
    dy_center = planets[:, 3] - CENTER
    orbit_radii = jnp.hypot(dx_center, dy_center)
    init_angles = jnp.arctan2(dy_center, dx_center)
    radii = planets[:, 4] + 0.1

    is_static = ((orbit_radii + planets[:, 4]) >= ROTATION_RADIUS_LIMIT) & planet_mask
    velocities = jnp.where(is_static, 0.0, state.angular_velocity)

    planet_obstacles = jnp.stack([p_ids, orbit_radii, radii, init_angles, velocities], axis=1)

    num_comet_slots, num_sym, path_len, _ = state.comet_paths.shape

    # FIX: window length must be HORIZON_STEPS + 1 to match fleet_old_x/fleet_new_x
    # (each length HORIZON_STEPS after the [:-1]/[1:] split), not HORIZON_STEPS.
    WINDOW_LEN = HORIZON_STEPS + 1

    def extract_horizon(path_group, cur_idx, active):
        safe_idx = jnp.clip(cur_idx, 0, MAX_COMET_PATH_LENGTH - 1)

        def slice_one_sym(p):
            padded = jnp.concatenate(
                [p, jnp.full((WINDOW_LEN, 2), -999.0, dtype=p.dtype)], axis=0
            )  # buffer covers worst-case start index safely
            return jax.lax.dynamic_slice(padded, (safe_idx, 0), (WINDOW_LEN, 2))

        windows = jax.vmap(slice_one_sym)(path_group)  # (4, WINDOW_LEN, 2)
        return jnp.where(active, windows, -999.0)

    comet_windows = jax.vmap(extract_horizon)(
        state.comet_paths, state.comet_path_indices, state.comet_active
    )  # (MAX_COMETS, 4, WINDOW_LEN, 2)

    comet_obstacles = comet_windows.reshape(num_comet_slots * num_sym, WINDOW_LEN, 2)
    comet_valid_mask = jnp.repeat(state.comet_active, num_sym)

    return {
        'planets': planet_obstacles,
        'planets_mask': planet_mask,
        'comets': comet_obstacles,       # now (16, HORIZON_STEPS+1, 2)
        'comets_mask': comet_valid_mask,
    }


def predict_fleet_arrivals_for_target(state, tgt_data, self_player, global_obstacle_data):
    """Returns (friendly_arr, enemy_arr), each shape (HORIZON_STEPS+1,), indexed
    by steps-away-from-now. Index 0 is always zero (can't arrive in 0 steps)."""
    padded_fleets = state.fleets  # (MAX_FLEETS, 7): id, owner, x, y, angle, from_planet_id, ships
    dx_c = tgt_data[2] - CENTER
    dy_c = tgt_data[3] - CENTER
    orbit_r = jnp.hypot(dx_c, dy_c)
    is_static_tgt = (orbit_r + tgt_data[4]) >= ROTATION_RADIUS_LIMIT
    eff_angular_velocity = jnp.where(is_static_tgt, 0.0, state.angular_velocity)

    return _fleet_arrivals_jax_core(tgt_data, self_player, eff_angular_velocity, padded_fleets, global_obstacle_data)


def predict_all_fleet_arrivals(state, self_player) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Vmapped over all MAX_PLANETS targets at once.
    Returns friendly_incoming, enemy_incoming — each (MAX_PLANETS,), total ships
    in flight toward each planet, summed across all future horizon steps."""
    global_obstacles = _prepare_obstacles_from_state(state)
    friendly_timeline, enemy_timeline = jax.vmap(
        lambda tgt: predict_fleet_arrivals_for_target(state, tgt, self_player, global_obstacles)
    )(state.planets)  # each (MAX_PLANETS, HORIZON_STEPS+1)

    return jnp.sum(friendly_timeline, axis=1), jnp.sum(enemy_timeline, axis=1)