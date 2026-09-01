"""
Pure-geometry lead-angle computation for aiming a fleet at a (possibly
rotating) target. No obstruction/interception checking — per the design
decision to rely on the real engine's own collision physics + PPO reward
signal to teach the policy which launches are wasteful, rather than a
separate feasibility pre-check.
"""
import jax
import jax.numpy as jnp

from training.config import (
    CENTER, ROTATION_RADIUS_LIMIT, CANDIDATE_HORIZON, SUN_RADIUS, SUN_BUFFER,
    MAX_FLEET_SPEED, MAX_COMET_PATH_LENGTH,
)

def _segment_dist_to_sun(px, py, qx, qy):
    """Perpendicular distance from CENTER to the segment p->q, clamped to
    the segment's endpoints (not the infinite line)."""
    dx, dy = qx - px, qy - py
    len_sq = dx * dx + dy * dy
    len_sq_safe = jnp.where(len_sq > 0, len_sq, 1e-8)
    t = jnp.clip(((CENTER - px) * dx + (CENTER - py) * dy) / len_sq_safe, 0.0, 1.0)
    closest_x, closest_y = px + t * dx, py + t * dy
    return jnp.hypot(closest_x - CENTER, closest_y - CENTER)

def _check_planet_obstruction(state, src_x, src_y, path_x, path_y, exclude_ids):
    """
    Checks whether the straight-line src->path segment passes within any
    OTHER planet's radius. Only meaningful for STATIC obstacles (a moving
    obstacle would need per-step position tracking, out of scope here —
    orbiting planets as obstacles are a separate, rarer case not addressed
    by this fix). exclude_ids: (2,) the source and intended target's own
    ids, so a planet doesn't "block" a shot at itself or falsely flag the
    source's own body.
    """
    obs_x, obs_y, obs_r = state.planets[:, 2], state.planets[:, 3], state.planets[:, 4]
    obs_id = state.planets[:, 0]
    orbital_r = jnp.hypot(obs_x - CENTER, obs_y - CENTER)
    is_static_obstacle = (orbital_r + obs_r) >= ROTATION_RADIUS_LIMIT
    is_excluded = (obs_id[:, None] == exclude_ids[None, :]).any(axis=1)
    relevant = is_static_obstacle & (~is_excluded) & state.planet_mask

    def seg_dist(px, py, qx, qy, ox, oy):
        dx, dy = qx - px, qy - py
        len_sq = jnp.maximum(dx * dx + dy * dy, 1e-8)
        t = jnp.clip(((ox - px) * dx + (oy - py) * dy) / len_sq, 0.0, 1.0)
        cx, cy = px + t * dx, py + t * dy
        return jnp.hypot(cx - ox, cy - oy)

    dists = jax.vmap(lambda ox, oy: seg_dist(src_x, src_y, path_x, path_y, ox, oy))(obs_x, obs_y)
    blocked = jnp.any((dists < obs_r) & relevant)
    return blocked

def _find_comet_slot(state, tgt_planet_id):
    """Returns (comet_slot_idx, symmetry_idx, is_comet). comet_planet_ids
    has shape (MAX_COMETS, 4) — 4 rotationally-symmetric planet-array
    entries per active comet. Finds which (slot, symmetry) pair, if any,
    matches tgt_planet_id."""
    matches = (state.comet_planet_ids.astype(jnp.float32) == tgt_planet_id) & state.comet_active[:, None]
    is_comet = jnp.any(matches)
    flat_idx = jnp.argmax(matches.reshape(-1))  # first True in flattened (MAX_COMETS*4,)
    comet_slot = flat_idx // 4
    sym_idx = flat_idx % 4
    return comet_slot, sym_idx, is_comet

def _comet_future_positions(state, comet_slot, sym_idx, steps: jnp.ndarray):
    """
    Looks up the comet's actual path positions at `steps` real engine steps
    ahead of its current comet_path_indices. Out-of-range lookups (beyond
    the comet's remaining path length) are marked invalid via a large
    sentinel distance rather than wrapping/clamping into garbage data.
    """
    path = state.comet_paths[comet_slot, sym_idx]        # (MAX_COMET_PATH_LENGTH, 2)
    path_len = state.comet_path_lengths[comet_slot, sym_idx]  # scalar int
    cur_idx = state.comet_path_indices[comet_slot]

    future_idx = cur_idx + steps.astype(jnp.int32)
    in_range = (future_idx >= 0) & (future_idx < path_len) & (future_idx < MAX_COMET_PATH_LENGTH)
    safe_idx = jnp.clip(future_idx, 0, MAX_COMET_PATH_LENGTH - 1)

    pos = path[safe_idx]  # (len(steps), 2)
    x = jnp.where(in_range, pos[:, 0], jnp.float32(-999.0))
    y = jnp.where(in_range, pos[:, 1], jnp.float32(-999.0))
    return x, y, in_range

def compute_lead_angle(state, src_data, tgt_data, ships, angular_velocity):
    """
    Now takes `state` as the first argument (needed for comet path lookup).
    Returns (angle, found_valid) — found_valid=False means no real intercept
    exists; caller must treat this as "do not launch."
    """
    src_x, src_y = src_data[2], src_data[3]
    tgt_id, tgt_radius = tgt_data[0], tgt_data[4]

    comet_slot, sym_idx, is_comet = _find_comet_slot(state, tgt_id)

    fleet_speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (jnp.log(jnp.maximum(ships, 1.0)) / jnp.log(1000.0)) ** 1.5
    fleet_speed = jnp.minimum(fleet_speed, MAX_FLEET_SPEED)

    # --- PLANET path: existing sub-step search, unchanged logic ---
    tgt_x0, tgt_y0 = tgt_data[2], tgt_data[3]
    tgt_dx, tgt_dy = tgt_x0 - CENTER, tgt_y0 - CENTER
    tgt_orbital_radius = jnp.hypot(tgt_dx, tgt_dy)
    tgt_current_angle = jnp.arctan2(tgt_dy, tgt_dx)
    is_static = (tgt_orbital_radius + tgt_radius) >= ROTATION_RADIUS_LIMIT
    eff_angular_velocity = jnp.where(is_static, 0.0, angular_velocity)

    SUBSTEPS_PER_STEP = 4
    planet_steps = jnp.arange(1, CANDIDATE_HORIZON * SUBSTEPS_PER_STEP + 1, dtype=jnp.float32) / SUBSTEPS_PER_STEP
    planet_future_angle = tgt_current_angle + eff_angular_velocity * planet_steps
    planet_hist_x = CENTER + tgt_orbital_radius * jnp.cos(planet_future_angle)
    planet_hist_y = CENTER + tgt_orbital_radius * jnp.sin(planet_future_angle)
    planet_dist_to_tgt = jnp.hypot(planet_hist_x - src_x, planet_hist_y - src_y)
    planet_max_fleet_dist = fleet_speed * planet_steps
    planet_valid_intercept = (planet_dist_to_tgt - tgt_radius) <= planet_max_fleet_dist
    planet_test_angles = jnp.arctan2(planet_hist_y - src_y, planet_hist_x - src_x)
    planet_fleet_x = src_x + jnp.cos(planet_test_angles) * planet_max_fleet_dist
    planet_fleet_y = src_y + jnp.sin(planet_test_angles) * planet_max_fleet_dist
    planet_sun_blocked = _segment_dist_to_sun(src_x, src_y, planet_fleet_x, planet_fleet_y) < (SUN_RADIUS + SUN_BUFFER)
    planet_blocked = jax.vmap(
    lambda px, py: _check_planet_obstruction(state, src_x, src_y, px, py, jnp.array([src_data[0], tgt_data[0]]))
    )(planet_fleet_x, planet_fleet_y)  # vmapped over the candidate steps array
    planet_valid = planet_valid_intercept & (~planet_sun_blocked) & (~planet_blocked)

    # --- COMET path: real-step-only search over actual path lookups ---
    # Padded to the SAME array length as planet_steps so jnp.where can pick
    # between them elementwise without shape mismatches — comet steps only
    # fill the first CANDIDATE_HORIZON slots (real integer steps), rest are
    # sentinel-invalid.
    comet_steps_real = jnp.arange(1, CANDIDATE_HORIZON + 1, dtype=jnp.float32)
    comet_x, comet_y, comet_in_range = _comet_future_positions(state, comet_slot, sym_idx, comet_steps_real)
    comet_dist_to_tgt = jnp.hypot(comet_x - src_x, comet_y - src_y)
    comet_max_fleet_dist = fleet_speed * comet_steps_real
    comet_valid_intercept = (comet_dist_to_tgt - tgt_radius) <= comet_max_fleet_dist
    comet_test_angles = jnp.arctan2(comet_y - src_y, comet_x - src_x)
    comet_fleet_x = src_x + jnp.cos(comet_test_angles) * comet_max_fleet_dist
    comet_fleet_y = src_y + jnp.sin(comet_test_angles) * comet_max_fleet_dist
    comet_sun_blocked = _segment_dist_to_sun(src_x, src_y, comet_fleet_x, comet_fleet_y) < (SUN_RADIUS + SUN_BUFFER)
    comet_valid = comet_valid_intercept & comet_in_range & (~comet_sun_blocked)

    # Pad comet arrays out to match planet array length (fill invalid)
    pad_len = len(planet_steps) - len(comet_steps_real)
    comet_steps_padded = jnp.concatenate([comet_steps_real, jnp.full((pad_len,), 1e9)])
    comet_test_angles_padded = jnp.concatenate([comet_test_angles, jnp.zeros((pad_len,))])
    comet_valid_padded = jnp.concatenate([comet_valid, jnp.zeros((pad_len,), dtype=bool)])

    # --- Select which search space applies ---
    steps = jnp.where(is_comet, comet_steps_padded, planet_steps)
    test_angles = jnp.where(is_comet, comet_test_angles_padded, planet_test_angles)
    valid = jnp.where(is_comet, comet_valid_padded, planet_valid)

    sort_key = jnp.where(valid, steps, jnp.float32(1e9))
    best_idx = jnp.argmin(sort_key)
    found_valid = valid[best_idx]

    angle = jnp.where(found_valid, test_angles[best_idx], 0.0)
    return angle, found_valid


def compute_lead_angles_batched(state, source_indices, target_indices, ships):
    def one(src_idx, tgt_idx, s):
        return compute_lead_angle(
            state, state.planets[src_idx], state.planets[tgt_idx], s, state.angular_velocity
        )
    return jax.vmap(one)(source_indices, target_indices, ships)