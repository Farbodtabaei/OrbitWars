


import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""
Sweeps (num_candidates, dense_resolution) combinations for
generate_comet_paths_jax, measuring failure rate at each combination.

Since generate_comet_paths_jax's failure mode is CONFIRMED SAFE (traced via
init_game_state_jax -> spawn_comet's path_found check -> can_spawn gating,
verified in the previous message), we can trade some failure rate for
memory savings, rather than needing near-zero failures.

Uses fewer seeds per cell (100 instead of 300) than the single-point
calibration, to keep total runtime reasonable across a 4x3=12 cell grid
(1200 seeds x 5 spawn steps = 6000 trials total, vs 1500 for one point).
Increase NUM_SEEDS_PER_CELL for a final decision once you've narrowed the
range with this coarser sweep.
"""
import time
from functools import partial
import jax
import jax.numpy as jnp
import numpy as np

from engine.orbit_wars_jax import generate_planets_jax

CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0            # VERIFY against real orbit_wars_jax.py
ROTATION_RADIUS_LIMIT = 50.0
COMET_RADIUS = 1.0            # VERIFY
MAX_RESAMPLE_STEPS = 150       # VERIFY
MAX_COMET_PATH_LENGTH = 33

NUM_CANDIDATES_VALUES = [300, 200, 150, 100]
DENSE_RESOLUTION_VALUES = [5000, 3000, 2000]
NUM_SEEDS_PER_CELL = 100
SPAWN_SCHEDULE = [51, 151, 251, 351, 451]


@partial(jax.jit, static_argnames=("num_candidates", "dense_resolution"))
def generate_comet_paths_jax_sweep(key, initial_planets, planet_mask, angular_velocity,
                                     spawn_step, comet_speed, num_candidates, dense_resolution):
    """Same as the earlier instrumented version, but dense_resolution
    (formerly hardcoded 5000 in jnp.linspace) is now also parameterized
    and static, alongside num_candidates."""
    key_e, key_a, key_phi, _ = jax.random.split(key, 4)

    e = jax.random.uniform(key_e, (num_candidates,), minval=0.75, maxval=0.93)
    a = jax.random.uniform(key_a, (num_candidates,), minval=60.0, maxval=150.0)
    phi = jax.random.uniform(key_phi, (num_candidates,), minval=jnp.pi / 6.0, maxval=jnp.pi / 3.0)

    perihelion = a * (1.0 - e)
    geometric_valid_mask = perihelion >= (SUN_RADIUS + COMET_RADIUS)

    b = a * jnp.sqrt(1.0 - e**2)
    c_val = a * e

    t_steps = jnp.linspace(0.3 * jnp.pi, 1.7 * jnp.pi, dense_resolution)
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
    resample_indices = jnp.clip(resample_indices, 0, dense_resolution - 1)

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

    return first_valid_candidate_idx


def run_sweep():
    print(f"Sweeping num_candidates={NUM_CANDIDATES_VALUES} x "
          f"dense_resolution={DENSE_RESOLUTION_VALUES}, "
          f"{NUM_SEEDS_PER_CELL} seeds/cell x {len(SPAWN_SCHEDULE)} spawn steps\n")

    # Pre-generate the SAME set of planet layouts once, reused across every
    # cell, so differences in failure rate reflect the parameter change,
    # not different random boards between cells.
    planet_layouts = []
    for i in range(NUM_SEEDS_PER_CELL):
        key = jax.random.PRNGKey(i)
        key, planet_key, av_key = jax.random.split(key, 3)
        planets, num_planets = generate_planets_jax(planet_key)
        planet_mask = jnp.arange(planets.shape[0]) < num_planets
        angular_velocity = jax.random.uniform(av_key, (), minval=0.025, maxval=0.05)
        planet_layouts.append((key, planets, planet_mask, angular_velocity))

    results = {}

    for num_candidates in NUM_CANDIDATES_VALUES:
        for dense_resolution in DENSE_RESOLUTION_VALUES:
            t0 = time.time()
            failures = 0
            total = 0

            for key, planets, planet_mask, angular_velocity in planet_layouts:
                for spawn_step in SPAWN_SCHEDULE:
                    key, trial_key = jax.random.split(key)
                    scheduled_spawn_step = jnp.int32(spawn_step + 1)

                    first_idx = generate_comet_paths_jax_sweep(
                        trial_key, planets, planet_mask, angular_velocity,
                        scheduled_spawn_step, jnp.float32(4.0),
                        num_candidates=num_candidates, dense_resolution=dense_resolution,
                    )
                    total += 1
                    if int(first_idx) == -1:
                        failures += 1

            elapsed = time.time() - t0
            failure_rate = 100.0 * failures / total
            results[(num_candidates, dense_resolution)] = failure_rate
            print(f"  num_candidates={num_candidates:4d}  dense_resolution={dense_resolution:5d}  "
                  f"failure_rate={failure_rate:5.2f}%  ({failures}/{total})  [{elapsed:.1f}s]")

    print(f"\n{'='*70}")
    print("SUMMARY TABLE (failure rate %)")
    print(f"{'='*70}")
    header = "num_candidates \\ dense_res".ljust(28) + "".join(f"{d:>10}" for d in DENSE_RESOLUTION_VALUES)
    print(header)
    for nc in NUM_CANDIDATES_VALUES:
        row = f"{nc:<28}" + "".join(f"{results[(nc, dr)]:>9.2f}%" for dr in DENSE_RESOLUTION_VALUES)
        print(row)

    print(f"\n{'='*70}")
    print("Pick a cell balancing acceptable failure rate against memory budget.")
    print("Memory scales roughly proportionally with num_candidates x dense_resolution")
    print("(the dominant dense_x/dense_y arrays are shape (num_candidates, dense_resolution)).")
    print("Remember: failure is SAFE (verified) — it just means that scheduled")
    print("comet spawn silently doesn't happen that cycle, not a crash/corruption.")
    print(f"{'='*70}")


if __name__ == "__main__":
    run_sweep()