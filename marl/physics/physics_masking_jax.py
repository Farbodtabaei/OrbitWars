"""JAX/JIT physics and obstacle prediction over GameState arrays."""
import jax
import jax.numpy as jnp

from physics.lead_angle import point_to_segment_dist_sq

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

# Half-width, in steps, of the window over which an arrival counts as co-arriving.
ARRIVAL_WINDOW_HALF = 8

# Ledger bucket width; WIDTH-1 keeps same-bucket claims inside ARRIVAL_WINDOW_HALF.
CLAIM_BUCKET_WIDTH = ARRIVAL_WINDOW_HALF
NUM_CLAIM_BUCKETS = HORIZON_STEPS // CLAIM_BUCKET_WIDTH + 1   # 13

# Horizon for source-side "am I about to be attacked" signals.
NEAR_TERM_WINDOW = 20


def _fleet_obstacle_hits(start_x, start_y, cos_ta, sin_ta, fleet_speed, obstacle_data):
    """Target-independent (hit, first_step) per fleet against every planet and comet."""
    eval_times = jnp.arange(HORIZON_STEPS + 1, dtype=jnp.float32)

    fleet_all_x = start_x + cos_ta * fleet_speed * eval_times
    fleet_all_y = start_y + sin_ta * fleet_speed * eval_times

    fleet_old_x, fleet_new_x = fleet_all_x[:-1], fleet_all_x[1:]
    fleet_old_y, fleet_new_y = fleet_all_y[:-1], fleet_all_y[1:]

    def sweep(o_old_x, o_old_y, o_new_x, o_new_y, radius_sq):
        rel_old_x = fleet_old_x[None, :] - o_old_x
        rel_old_y = fleet_old_y[None, :] - o_old_y
        rel_dx = (fleet_new_x[None, :] - o_new_x) - rel_old_x
        rel_dy = (fleet_new_y[None, :] - o_new_y) - rel_old_y
        rel_len_sq = rel_dx ** 2 + rel_dy ** 2

        rel_len_sq_safe = jnp.where(rel_len_sq > 0, rel_len_sq, 1e-8)
        t_closest = jnp.clip(-(rel_old_x * rel_dx + rel_old_y * rel_dy) / rel_len_sq_safe, 0.0, 1.0)
        t_closest = jnp.where(rel_len_sq > 0, t_closest, 0.0)

        closest_dist_sq = (rel_old_x + t_closest * rel_dx) ** 2 + (rel_old_y + t_closest * rel_dy) ** 2
        collision = closest_dist_sq < radius_sq
        # Reduce the HORIZON axis before any target-dependent mask can widen it.
        return jnp.any(collision, axis=1), jnp.argmax(collision, axis=1)

    p_obs = obstacle_data['planets']
    p_orbit_radii = p_obs[:, 1:2]
    p_radii = p_obs[:, 2:3]
    p_angles = p_obs[:, 3:4] + p_obs[:, 4:5] * eval_times[None, :]
    p_all_x = CENTER + p_orbit_radii * jnp.cos(p_angles)
    p_all_y = CENTER + p_orbit_radii * jnp.sin(p_angles)
    p_hit, p_step = sweep(p_all_x[:, :-1], p_all_y[:, :-1],
                          p_all_x[:, 1:], p_all_y[:, 1:], p_radii ** 2)

    c_obs = obstacle_data['comets']
    c_all_x, c_all_y = c_obs[:, :, 0], c_obs[:, :, 1]
    c_hit, c_step = sweep(c_all_x[:, :-1], c_all_y[:, :-1],
                          c_all_x[:, 1:], c_all_y[:, 1:], 1.1 ** 2)

    return p_hit, p_step, c_hit, c_step


batch_obstacle_hits = jax.vmap(
    _fleet_obstacle_hits, in_axes=(0, 0, 0, 0, 0, None)
)


def _blocked_from_hits(obstacle_hits, total_times, src_ids, tgt_id, obstacle_data):
    # `first_step < total_time` equals `any(collision & time_mask)`: the mask is a prefix.
    """(MAX_FLEETS,) blocked flag for one target, from the precomputed hit steps."""
    p_hit, p_step, c_hit, c_step = obstacle_hits
    p_ids = obstacle_data['planets'][:, 0]
    p_mask = obstacle_data['planets_mask']

    t = total_times[:, None]
    planet_hit = jnp.any(
        p_hit & (p_step < t) & p_mask[None, :] &
        (p_ids[None, :] != src_ids[:, None]) & (p_ids[None, :] != tgt_id),
        axis=1,
    )
    comet_hit = jnp.any(
        c_hit & (c_step < t) & obstacle_data['comets_mask'][None, :], axis=1
    )
    return planet_hit | comet_hit


def _fleet_arrivals_jax_core(tgt_data, self_player, eff_angular_velocity, padded_fleets,
                             fleet_mask, global_obstacle_data, obstacle_hits):
    """fleets columns: [id, owner, x, y, angle, from_planet_id, ships]."""
    tgt_id = tgt_data[0]
    tgt_x, tgt_y, tgt_radius = tgt_data[2], tgt_data[3], tgt_data[4]

    tgt_dx = tgt_x - CENTER
    tgt_dy = tgt_y - CENTER
    tgt_orbital_radius = jnp.hypot(tgt_dx, tgt_dy)
    tgt_current_angle = jnp.arctan2(tgt_dy, tgt_dx)

    # The engine rotates after movement, so column k-1 is the planet met on step k.
    eval_times = jnp.arange(HORIZON_STEPS + 1, dtype=jnp.float32)
    planet_angles = tgt_current_angle + eff_angular_velocity * eval_times
    tgt_all_x = CENTER + tgt_orbital_radius * jnp.cos(planet_angles)
    tgt_all_y = CENTER + tgt_orbital_radius * jnp.sin(planet_angles)

    f_owners = padded_fleets[:, 1]
    f_xs = padded_fleets[:, 2]
    f_ys = padded_fleets[:, 3]
    f_angles = padded_fleets[:, 4]
    f_src_ids = padded_fleets[:, 5]   # from_planet_id
    f_ships = padded_fleets[:, 6]

    dist_to_target_now = jnp.hypot(tgt_x - f_xs, tgt_y - f_ys)
    # fleet_mask is not redundant: a retired fleet keeps its stale ships/position.
    valid_mask = (fleet_mask & (f_ships > 0) & (f_src_ids != tgt_id)
                  & (dist_to_target_now > tgt_radius))

    cos_ta = jnp.cos(f_angles)
    sin_ta = jnp.sin(f_angles)
    f_speeds = 1.0 + 5.0 * (jnp.log(jnp.maximum(f_ships, 1.0)) / jnp.log(1000.0)) ** 1.5

    fleet_all_xs = f_xs[:, None] + cos_ta[:, None] * f_speeds[:, None] * eval_times[None, :]
    fleet_all_ys = f_ys[:, None] + sin_ta[:, None] * f_speeds[:, None] * eval_times[None, :]
    f_old_x, f_new_x = fleet_all_xs[:, :-1], fleet_all_xs[:, 1:]
    f_old_y, f_new_y = fleet_all_ys[:, :-1], fleet_all_ys[:, 1:]
    p_x, p_y = tgt_all_x[None, :-1], tgt_all_y[None, :-1]
    p_next_x, p_next_y = tgt_all_x[None, 1:], tgt_all_y[None, 1:]

    # The engine's two removal sweeps in its order: fleet step vs frozen planet,
    # then survivor vs the planet's rotation arc.
    r_sq = tgt_radius ** 2
    true_hit_mask = (
        (point_to_segment_dist_sq(p_x, p_y, f_old_x, f_old_y, f_new_x, f_new_y) < r_sq)
        | (point_to_segment_dist_sq(f_new_x, f_new_y, p_x, p_y, p_next_x, p_next_y) < r_sq)
    )
    hit_exists = jnp.any(true_hit_mask, axis=1)
    first_step_indices = jnp.argmax(true_hit_mask, axis=1)
    total_times = jnp.where(hit_exists & valid_mask, first_step_indices + 1.0, 0.0).astype(jnp.float32)

    raw_blocked = _blocked_from_hits(
        obstacle_hits, total_times, f_src_ids, tgt_id, global_obstacle_data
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

    # HORIZON_STEPS + 1 to match fleet_old_x/fleet_new_x after the [:-1]/[1:] split.
    WINDOW_LEN = HORIZON_STEPS + 1

    def extract_horizon(path_group, cur_idx, active):
        safe_idx = jnp.clip(cur_idx, 0, MAX_COMET_PATH_LENGTH - 1)

        def slice_one_sym(p):
            padded = jnp.concatenate(
                [p, jnp.full((WINDOW_LEN, 2), -999.0, dtype=p.dtype)], axis=0
            )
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


def _obstacle_hits_for_state(state, global_obstacle_data):
    f = state.fleets
    speeds = 1.0 + 5.0 * (jnp.log(jnp.maximum(f[:, 6], 1.0)) / jnp.log(1000.0)) ** 1.5
    return batch_obstacle_hits(
        f[:, 2], f[:, 3], jnp.cos(f[:, 4]), jnp.sin(f[:, 4]), speeds, global_obstacle_data
    )


def predict_fleet_arrivals_for_target(state, tgt_data, self_player, global_obstacle_data,
                                      obstacle_hits=None):
    """(friendly_arr, enemy_arr), each (HORIZON_STEPS+1,), indexed by steps from now."""
    padded_fleets = state.fleets  # (MAX_FLEETS, 7): id, owner, x, y, angle, from_planet_id, ships
    dx_c = tgt_data[2] - CENTER
    dy_c = tgt_data[3] - CENTER
    orbit_r = jnp.hypot(dx_c, dy_c)
    is_static_tgt = (orbit_r + tgt_data[4]) >= ROTATION_RADIUS_LIMIT
    eff_angular_velocity = jnp.where(is_static_tgt, 0.0, state.angular_velocity)

    if obstacle_hits is None:
        obstacle_hits = _obstacle_hits_for_state(state, global_obstacle_data)
    return _fleet_arrivals_jax_core(tgt_data, self_player, eff_angular_velocity, padded_fleets,
                                    state.fleet_mask, global_obstacle_data, obstacle_hits)


def predict_all_fleet_arrival_timelines(state, self_player) -> tuple[jnp.ndarray, jnp.ndarray]:
    """(friendly, enemy) each (MAX_PLANETS, HORIZON_STEPS+1): ships landing at step k."""
    global_obstacles = _prepare_obstacles_from_state(state)
    # Hoisted out of the target vmap; otherwise this materializes (T, F, P, steps).
    obstacle_hits = _obstacle_hits_for_state(state, global_obstacles)
    return jax.vmap(
        lambda tgt: predict_fleet_arrivals_for_target(
            state, tgt, self_player, global_obstacles, obstacle_hits
        )
    )(state.planets)


def arrival_cumulative(timeline: jnp.ndarray) -> jnp.ndarray:
    """Exclusive prefix sums over the step axis: cum[..., k] = ships arriving before k."""
    lead = jnp.zeros(timeline.shape[:-1] + (1,), dtype=timeline.dtype)
    return jnp.concatenate([lead, jnp.cumsum(timeline, axis=-1)], axis=-1)


def window_bounds(eta: jnp.ndarray, half_width: float = ARRIVAL_WINDOW_HALF):
    """Integer [lo, hi) index pair covering arrival steps within +-half_width of `eta`."""
    lo = jnp.clip(jnp.floor(eta - half_width), 0.0, HORIZON_STEPS + 1).astype(jnp.int32)
    hi = jnp.clip(jnp.floor(eta + half_width) + 1.0, 0.0, HORIZON_STEPS + 1).astype(jnp.int32)
    return lo, hi


def claim_bucket(eta: jnp.ndarray) -> jnp.ndarray:
    """Fixed-width arrival-time bucket for the sibling-commitment ledger; ETAs clip."""
    return jnp.clip(
        jnp.floor(eta / CLAIM_BUCKET_WIDTH), 0.0, float(NUM_CLAIM_BUCKETS - 1)
    ).astype(jnp.int32)


def arrivals_within(timeline: jnp.ndarray, horizon: float = NEAR_TERM_WINDOW) -> jnp.ndarray:
    """Ships arriving at each planet within the next `horizon` steps."""
    steps = jnp.arange(HORIZON_STEPS + 1, dtype=timeline.dtype)
    return jnp.sum(jnp.where(steps <= horizon, timeline, 0.0), axis=-1)


def predict_all_fleet_arrivals(state, self_player) -> tuple[jnp.ndarray, jnp.ndarray]:
    """DEPRECATED time-blind form; use predict_all_fleet_arrival_timelines plus a window."""
    friendly_timeline, enemy_timeline = predict_all_fleet_arrival_timelines(state, self_player)
    return jnp.sum(friendly_timeline, axis=1), jnp.sum(enemy_timeline, axis=1)