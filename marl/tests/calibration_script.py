"""
Calibration script for generate_comet_paths_jax's num_candidates parameter.

Same idea as the earlier MAX_STATIC_ATTEMPTS/MAX_DYNAMIC_ATTEMPTS planet
calibration: the function generates num_candidates=300 candidate comet
orbits and picks the FIRST one that passes all validity checks (geometry,
sun collision, planet collision). 300 was never measured against real
data — it may be a large safety margin over what's actually needed. This
script measures, across many seeds/spawn configurations, what index the
first valid candidate actually appears at, so we can right-size
num_candidates down (directly reducing the OOM-causing memory footprint)
instead of guessing.

Uses an INSTRUMENTED copy of generate_comet_paths_jax (identical logic,
plus returning the position of the first successful candidate and whether
any candidate succeeded at all) — run with num_candidates=300 (current
default) so we observe the true distribution, not one already truncated
by a smaller candidate pool.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
from jax import lax
import numpy as np
from functools import partial

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.orbit_wars_jax import generate_planets_jax, Configuration

# --- mirror real constants ---
CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0          # VERIFY against your real orbit_wars_jax.py constant
ROTATION_RADIUS_LIMIT = 50.0
COMET_RADIUS = 1.0          # VERIFY — used in original function, placeholder if not confirmed
MAX_RESAMPLE_STEPS = 150    # VERIFY — must match your real constant
MAX_COMET_PATH_LENGTH = 33


@partial(jax.jit, static_argnames=("num_candidates",))
def generate_comet_paths_jax_instrumented(key, initial_planets, planet_mask, angular_velocity,
                                            spawn_step, comet_speed, num_candidates=300):
    """Identical to your real generate_comet_paths_jax, but ALSO returns
    first_valid_candidate_idx directly (your original already computes this
    internally — this instrumented copy just also returns it instead of
    only using it for indexing), plus a found flag."""
    key_e, key_a, key_phi, _ = jax.random.split(key, 4)

    e = jax.random.uniform(key_e, (num_candidates,), minval=0.75, maxval=0.93)
    a = jax.random.uniform(key_a, (num_candidates,), minval=60.0, maxval=150.0)
    phi = jax.random.uniform(key_phi, (num_candidates,), minval=jnp.pi / 6.0, maxval=jnp.pi / 3.0)

    perihelion = a * (1.0 - e)
    geometric_valid_mask = perihelion >= (SUN_RADIUS + COMET_RADIUS)

    b = a * jnp.sqrt(1.0 - e**2)
    c_val = a * e

    t_steps = jnp.linspace(0.3 * jnp.pi, 1.7 * jnp.pi, 5000)
    ex = c_val[:, None] + a[:, None] * jnp.cos(t_steps)[None, :]
    ey = b[:, None] * jnp.sin(t_steps)[None, :]

    cos_phi = jnp.cos(phi)[:, None]
    sin_phi = jnp.sin(phi)[:, None]
    dense_x = CENTER + ex * cos_phi - ey * sin_phi
    dense_y = CENTER + ex * sin_phi + ey * cos_phi

    dx = jnp.diff(dense_x, axis=1)
    dy = jnp.diff(dense_y, axis=1)
    step_dists = jnp.sqrt(dx**2 + dy**2)
    step_dists = jnp.concatenate([jnp.zeros((num_candidates, 1)), step_dists], axis=1)
    cum_dists = jnp.cumsum(step_dists, axis=1)

    target_dists = jnp.arange(MAX_RESAMPLE_STEPS, dtype=jnp.float32) * comet_speed
    resample_indices = jax.vmap(lambda c: jnp.searchsorted(c, target_dists))(cum_dists)
    resample_indices = jnp.clip(resample_indices, 0, 4999)

    path_x = jnp.take_along_axis(dense_x, resample_indices, axis=1)
    path_y = jnp.take_along_axis(dense_y, resample_indices, axis=1)

    on_board = (path_x >= 0.0) & (path_x <= BOARD_SIZE) & (path_y >= 0.0) & (path_y <= BOARD_SIZE)
    first_on_board_idx = jnp.argmax(on_board, axis=1)
    last_on_board_idx = MAX_RESAMPLE_STEPS - 1 - jnp.argmax(on_board[:, ::-1], axis=1)
    any_on_board = jnp.any(on_board, axis=1)
    segment_lengths = jnp.where(any_on_board, last_on_board_idx - first_on_board_idx + 1, 0)
    window_valid = (segment_lengths >= 5) & (segment_lengths <= 40) & any_on_board

    idx_grid = jnp.arange(MAX_COMET_PATH_LENGTH)[None, :]
    shifted_idx = idx_grid + first_on_board_idx[:, None]
    clipped_idx = jnp.clip(shifted_idx, 0, MAX_RESAMPLE_STEPS - 1)
    visible_x = jnp.take_along_axis(path_x, clipped_idx, axis=1)
    visible_y = jnp.take_along_axis(path_y, clipped_idx, axis=1)
    valid_node_mask = idx_grid < segment_lengths[:, None]
    visible_x = jnp.where(valid_node_mask, visible_x, 0.0)
    visible_y = jnp.where(valid_node_mask, visible_y, 0.0)

    comet_x_positions = jnp.stack([visible_x, BOARD_SIZE - visible_x, visible_x, BOARD_SIZE - visible_x], axis=1)
    comet_y_positions = jnp.stack([visible_y, visible_y, BOARD_SIZE - visible_y, BOARD_SIZE - visible_y], axis=1)

    sun_dist_sq = (comet_x_positions - CENTER)**2 + (comet_y_positions - CENTER)**2
    sun_thresh_sq = (SUN_RADIUS + COMET_RADIUS)**2
    sun_collision = jnp.any((sun_dist_sq < sun_thresh_sq) & valid_node_mask[:, None, :], axis=(1, 2))

    dx_p = initial_planets[:, 2] - CENTER
    dy_p = initial_planets[:, 3] - CENTER
    pr = jnp.hypot(dx_p, dy_p)
    initial_angle = jnp.arctan2(dy_p, dx_p)
    is_orbiting = ((pr + initial_planets[:, 4]) < ROTATION_RADIUS_LIMIT) & planet_mask
    is_static = (~is_orbiting) & planet_mask

    idx_grid_timeline = jnp.arange(MAX_COMET_PATH_LENGTH)
    s_px, s_py = initial_planets[:, 2], initial_planets[:, 3]
    static_thresh_sq = (initial_planets[:, 4] + COMET_RADIUS + 0.5)**2
    orb_thresh_sq = (initial_planets[:, 4] + COMET_RADIUS)**2

    def evaluate_candidate(c_idx):
        cx_slice = comet_x_positions[c_idx]
        cy_slice = comet_y_positions[c_idx]
        v_mask = valid_node_mask[c_idx]

        dx_stat = cx_slice[..., None] - s_px[None, None, :]
        dy_stat = cy_slice[..., None] - s_py[None, None, :]
        d_stat_sq = dx_stat**2 + dy_stat**2
        s_hit = (d_stat_sq < static_thresh_sq[None, None, :]) & is_static[None, None, :]
        hit_static = jnp.any(s_hit & v_mask[None, :, None])

        t_start = first_on_board_idx[c_idx]
        steps = spawn_step - 1 + idx_grid_timeline + t_start
        c_angles = initial_angle[None, :] + angular_velocity * steps[:, None]
        o_px = CENTER + pr[None, :] * jnp.cos(c_angles)
        o_py = CENTER + pr[None, :] * jnp.sin(c_angles)

        dx_orb = cx_slice[..., None] - o_px[None, :, :]
        dy_orb = cy_slice[..., None] - o_py[None, :, :]
        d_orb_sq = dx_orb**2 + dy_orb**2
        o_hit = (d_orb_sq < orb_thresh_sq[None, None, :]) & is_orbiting[None, None, :]
        hit_orb = jnp.any(o_hit & v_mask[None, :, None])

        return hit_static | hit_orb

    any_planet_collision = jax.vmap(evaluate_candidate)(jnp.arange(num_candidates))
    all_valid = geometric_valid_mask & window_valid & (~sun_collision) & (~any_planet_collision)

    valid_indices = jnp.where(all_valid, size=1, fill_value=-1)[0]
    first_valid_candidate_idx = valid_indices[0]

    return first_valid_candidate_idx  # -1 if none found among num_candidates


def run_calibration(num_seeds: int = 300, base_seed: int = 0):
    """For each seed, generate a realistic planet layout, then test comet
    generation across all 5 scheduled spawn steps (51,151,251,351,451),
    recording the index of the first valid candidate each time."""
    first_valid_positions = []
    total_failures = 0
    total_trials = 0

    spawn_schedule = [51, 151, 251, 351, 451]

    for i in range(num_seeds):
        key = jax.random.PRNGKey(base_seed + i)
        key, planet_key, av_key = jax.random.split(key, 3)

        planets, num_planets = generate_planets_jax(planet_key)
        planet_mask = jnp.arange(planets.shape[0]) < num_planets
        angular_velocity = jax.random.uniform(av_key, (), minval=0.025, maxval=0.05)

        for spawn_step in spawn_schedule:
            key, trial_key = jax.random.split(key)
            scheduled_spawn_step = jnp.int32(spawn_step + 1)  # matches init_game_state_jax's convention

            first_idx = generate_comet_paths_jax_instrumented(
                trial_key, planets, planet_mask, angular_velocity,
                scheduled_spawn_step, jnp.float32(4.0), num_candidates=300,
            )
            first_idx = int(first_idx)
            total_trials += 1

            if first_idx == -1:
                total_failures += 1
            else:
                first_valid_positions.append(first_idx)

        if (i + 1) % 50 == 0:
            print(f"  ...{i + 1}/{num_seeds} seeds done "
                  f"({total_trials} trials, {total_failures} failures so far)")

    arr = np.array(first_valid_positions)
    print(f"\n--- generate_comet_paths_jax candidate-position calibration ---")
    print(f"Total trials: {total_trials} ({num_seeds} seeds x {len(spawn_schedule)} spawn steps)")
    print(f"Failures (no valid candidate found among 300): {total_failures} "
          f"({100.0 * total_failures / total_trials:.2f}%)")
    if len(arr) > 0:
        print(f"First-valid-candidate index: min={arr.min()} mean={arr.mean():.1f} "
              f"median={np.median(arr):.1f}")
        print(f"  p95={np.percentile(arr, 95):.1f}  p99={np.percentile(arr, 99):.1f}  "
              f"p99.9={np.percentile(arr, 99.9):.1f}  max={arr.max()}")
    else:
        print("No successful candidates found at all — check constants (SUN_RADIUS, "
              "COMET_RADIUS, MAX_RESAMPLE_STEPS) against your real orbit_wars_jax.py, "
              "they may be placeholder/incorrect in this instrumented copy.")


if __name__ == "__main__":
    run_calibration(num_seeds=300)