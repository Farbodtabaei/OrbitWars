"""
Fully JAX/JIT-compatible physics/obstacle prediction, ported from the
original physics_masking.py's dict/NumPy bridge functions to operate
directly on GameState arrays. No Python loops, no global mutable sets,
no dict-based obs.
"""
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

# How far either side of a fleet's own ETA another arrival still counts as
# "stacking with us". Combat is resolved per-step, so an allied fleet landing
# 60 steps later does NOT help us take the planet now — collapsing the whole
# HORIZON_STEPS window into one sum (the old behaviour) is what made send-size
# estimates simultaneously undersized (friendly subtracted from far in the
# future) and oversized (all future enemy traffic treated as present defenders).
ARRIVAL_WINDOW_HALF = 8

# Sibling-commitment ledger resolution. The rollout's claim scan books each
# planned launch so later planets can see what earlier ones already committed;
# bucketing that ledger by arrival time is what keeps "we are massing on this
# target" distinct from "we are dribbling at it for 60 steps".
#
# Width is ARRIVAL_WINDOW_HALF, not 2x it. Two claims in the same bucket are then
# at most WIDTH-1 = 7 steps apart, which is inside the +-8 window
# compute_required_to_take integrates arrivals over — so same-bucket really does
# imply "the requirement counted these together". Doubling the width to 16 would
# make same-bucket pairs up to 15 steps apart, outside that window, and measured
# ETAs on this board run 0.6-40 (median 16): at width 16 that puts 89% of all
# launches into buckets 0-1, i.e. barely distinguishable from the time-blind
# ledger this replaces. Precision matters more than recall here, because a false
# "already covered" reading makes planets skip live targets and sit still.
CLAIM_BUCKET_WIDTH = ARRIVAL_WINDOW_HALF
NUM_CLAIM_BUCKETS = HORIZON_STEPS // CLAIM_BUCKET_WIDTH + 1   # 13

# Horizon for source-side "am I about to be attacked" signals. A threat 90
# steps out is not a reason to keep ships home now.
NEAR_TERM_WINDOW = 20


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
def _fleet_arrivals_jax_core(tgt_data, self_player, eff_angular_velocity, padded_fleets,
                             fleet_mask, global_obstacle_data):
    """fleets columns: [id, owner, x, y, angle, from_planet_id, ships]."""
    tgt_id = tgt_data[0]
    tgt_x, tgt_y, tgt_radius = tgt_data[2], tgt_data[3], tgt_data[4]

    tgt_dx = tgt_x - CENTER
    tgt_dy = tgt_y - CENTER
    tgt_orbital_radius = jnp.hypot(tgt_dx, tgt_dy)
    tgt_current_angle = jnp.arctan2(tgt_dy, tgt_dx)

    # Step k of flight spans eval_times[k-1] -> eval_times[k], and the engine
    # freezes the planet where it was when the step began (rotation runs AFTER
    # movement), so column k-1 is the planet a fleet meets on step k.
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
    # fleet_mask is not redundant: the engine retires a fleet by flipping its mask bit
    # and leaves the row's ships/position untouched, so a dead slot still looks like a
    # live fleet on its way somewhere. On seed 2 one such stale row put a phantom 21
    # enemy ships on planet 14's timeline.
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

    # Both of the engine's two removal tests, in its order: the fleet's whole step
    # is swept against the frozen planet (move_fleets_and_detect_collisions), then a
    # survivor is swept by the planet's own rotation (sweep_fleets_with_planets).
    #
    # A point sample at integer steps -- what this was -- misses a fleet that
    # straddles the planet between two samples, and it dropped the arrival ENTIRELY
    # rather than mistiming it: the engine capture test flew a neutral target that an
    # enemy fleet took while the timeline said nothing was coming, so we sized
    # against a neutral garrison and landed on a producing enemy planet.
    r_sq = tgt_radius ** 2
    true_hit_mask = (
        (point_to_segment_dist_sq(p_x, p_y, f_old_x, f_old_y, f_new_x, f_new_y) < r_sq)
        | (point_to_segment_dist_sq(f_new_x, f_new_y, p_x, p_y, p_next_x, p_next_y) < r_sq)
    )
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

    return _fleet_arrivals_jax_core(tgt_data, self_player, eff_angular_velocity, padded_fleets,
                                    state.fleet_mask, global_obstacle_data)


def predict_all_fleet_arrival_timelines(state, self_player) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Vmapped over all MAX_PLANETS targets at once, WITHOUT collapsing time.

    Returns friendly_timeline, enemy_timeline — each (MAX_PLANETS, HORIZON_STEPS+1):
    ships arriving at planet p exactly `k` steps from now. This is the primitive
    every caller should use; the time axis is what lets a caller ask "who lands
    around the same moment I do" instead of "who lands at all, ever".
    """
    global_obstacles = _prepare_obstacles_from_state(state)
    return jax.vmap(
        lambda tgt: predict_fleet_arrivals_for_target(state, tgt, self_player, global_obstacles)
    )(state.planets)


def arrival_cumulative(timeline: jnp.ndarray) -> jnp.ndarray:
    """Exclusive prefix sums along the step axis, with a leading zero:
    (..., HORIZON_STEPS+2), where cum[..., k] = ships arriving strictly before
    step k. Any window sum is then a two-element gather (cum[hi] - cum[lo]),
    which avoids ever materializing a (source, target, step) tensor."""
    lead = jnp.zeros(timeline.shape[:-1] + (1,), dtype=timeline.dtype)
    return jnp.concatenate([lead, jnp.cumsum(timeline, axis=-1)], axis=-1)


def window_bounds(eta: jnp.ndarray, half_width: float = ARRIVAL_WINDOW_HALF):
    """Integer [lo, hi) index pair into an arrival_cumulative array covering
    arrival steps within +-half_width of `eta`. Shapes follow `eta`."""
    lo = jnp.clip(jnp.floor(eta - half_width), 0.0, HORIZON_STEPS + 1).astype(jnp.int32)
    hi = jnp.clip(jnp.floor(eta + half_width) + 1.0, 0.0, HORIZON_STEPS + 1).astype(jnp.int32)
    return lo, hi


def claim_bucket(eta: jnp.ndarray) -> jnp.ndarray:
    """Arrival-time bucket index for the sibling-commitment ledger. Shape follows
    `eta`; values in [0, NUM_CLAIM_BUCKETS-1].

    Fixed-width bucketing rather than a true +-ARRIVAL_WINDOW_HALF neighbourhood
    per claim, because the exact form would need every claim's ETA kept in the
    scan carry and compared pairwise. The cost is a hard boundary: fleets due at
    steps 7 and 9 land in different buckets and will not see each other, so some
    genuine co-arrivals go uncounted and a little overkill leaks through. That is
    the safe direction of error — the opposite one (a target wrongly reading as
    covered) makes planets skip live targets, which is the failure this mechanism
    is supposed to prevent, inverted.

    ETAs past the horizon clip into the last bucket. Measured ETAs on a 100x100
    board top out near 40, so the clip is a guard rather than a live path; it
    matters only for a 1-ship fleet crossing the diagonal at speed 1."""
    return jnp.clip(
        jnp.floor(eta / CLAIM_BUCKET_WIDTH), 0.0, float(NUM_CLAIM_BUCKETS - 1)
    ).astype(jnp.int32)


def arrivals_within(timeline: jnp.ndarray, horizon: float = NEAR_TERM_WINDOW) -> jnp.ndarray:
    """Ships arriving at each planet within the next `horizon` steps.
    timeline: (..., HORIZON_STEPS+1) -> (...,). Use for source-side "am I about
    to be hit" signals, where the relevant question is near-term, not eventual."""
    steps = jnp.arange(HORIZON_STEPS + 1, dtype=timeline.dtype)
    return jnp.sum(jnp.where(steps <= horizon, timeline, 0.0), axis=-1)


def predict_all_fleet_arrivals(state, self_player) -> tuple[jnp.ndarray, jnp.ndarray]:
    """DEPRECATED time-blind form: total ships in flight toward each planet
    summed over the WHOLE horizon. Kept only so external scripts/tests keep
    working — production code should use predict_all_fleet_arrival_timelines
    plus a window, since collapsing 100 steps into one number treats a fleet
    landing 90 steps from now as if it were landing alongside yours."""
    friendly_timeline, enemy_timeline = predict_all_fleet_arrival_timelines(state, self_player)
    return jnp.sum(friendly_timeline, axis=1), jnp.sum(enemy_timeline, axis=1)