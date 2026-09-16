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

SUBSTEPS_PER_STEP = 4

LAUNCH_OFFSET = 0.1


def head_start(src_radius):
    """Free distance a launch gets before its first step of flight.

    The engine creates the fleet on the source's SURFACE, not at its centre
    (`process_fleet_launches`: `radius + 0.1` along the launch angle), and that offset
    points down the flight path, so it is distance the fleet never has to fly. Every
    distance here is measured from the source CENTRE, so it belongs on the reach side.

    Not a detail: over 421 real engine landings, reach = speed * t predicted the
    arrival step correctly in 159 of them (37.8%); reach = speed * t + head_start in
    388 (92.2%). A source with radius 5 and a fleet at speed 3 was arriving a step and
    a half before it was expected to.
    """
    return jnp.asarray(src_radius) + LAUNCH_OFFSET


def point_to_segment_dist_sq(px, py, ax, ay, bx, by):
    """Squared distance from (px, py) to the segment a->b. Broadcasts.

    The engine's `point_to_segment_distance`, squared to skip the root. Lives here
    because both the in-flight arrival timeline and the arrival-step predictor need
    exactly it, and two copies of a physics formula is how they drift apart.
    """
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    safe = jnp.where(len_sq > 0, len_sq, 1e-8)
    t = jnp.clip(((px - ax) * dx + (py - ay) * dy) / safe, 0.0, 1.0)
    t = jnp.where(len_sq > 0, t, 0.0)
    cx, cy = ax + t * dx, ay + t * dy
    return (px - cx) ** 2 + (py - cy) ** 2


def fleet_speed(ships):
    """The engine's fleet speed law (orbit_wars_jax.step_game), on a ship count.
    Monotonically increasing in `ships`: a bigger fleet flies faster."""
    s = 1.0 + (MAX_FLEET_SPEED - 1.0) * (
        jnp.log(jnp.maximum(ships, 1.0)) / jnp.log(1000.0)) ** 1.5
    return jnp.clip(s, 1.0, MAX_FLEET_SPEED)


def ships_for_speed(speed):
    """Inverse of `fleet_speed`: the (real-valued) ship count whose fleet speed is
    exactly `speed`. Exact because fleet_speed is strictly increasing on
    [1, MAX_FLEET_SPEED]; ceil it to get a launchable size."""
    frac = jnp.clip((speed - 1.0) / (MAX_FLEET_SPEED - 1.0), 0.0, 1.0)
    return jnp.exp(jnp.log(1000.0) * frac ** (2.0 / 3.0))


def substep_times():
    """(CANDIDATE_HORIZON * SUBSTEPS_PER_STEP,) the intercept search grid.

    Every arrival time this module can return is one of these, which is what lets
    `rollout.resolve_capture_size` enumerate arrival times instead of approximating.
    """
    return jnp.arange(
        1, CANDIDATE_HORIZON * SUBSTEPS_PER_STEP + 1, dtype=jnp.float32
    ) / SUBSTEPS_PER_STEP


def surface_distance_at(src_x, src_y, tgt_x, tgt_y, tgt_radius, times,
                        angular_velocity):
    """Distance from the launch point to the target's SURFACE at each of `times`,
    following the target's orbit. `times` is appended as the last axis."""
    src_x, src_y = jnp.asarray(src_x), jnp.asarray(src_y)
    tgt_x, tgt_y = jnp.asarray(tgt_x), jnp.asarray(tgt_y)
    tgt_radius = jnp.asarray(tgt_radius)

    dx, dy = tgt_x - CENTER, tgt_y - CENTER
    orbital_r = jnp.hypot(dx, dy)
    angle0 = jnp.arctan2(dy, dx)
    is_static = (orbital_r + tgt_radius) >= ROTATION_RADIUS_LIMIT
    omega = jnp.where(is_static, 0.0, angular_velocity)

    future_angle = angle0[..., None] + omega[..., None] * times
    fx = CENTER + orbital_r[..., None] * jnp.cos(future_angle)
    fy = CENTER + orbital_r[..., None] * jnp.sin(future_angle)
    return jnp.hypot(fx - src_x[..., None], fy - src_y[..., None]) - tgt_radius[..., None]


def min_ships_to_arrive_by(src_x, src_y, tgt_x, tgt_y, tgt_radius, times,
                            angular_velocity, src_radius):
    """(ships, reachable) — the smallest fleet that can be AT the target at each of
    `times`, inverting the speed law instead of searching over sizes.

    `reachable` is False where not even MAX_FLEET_SPEED covers the distance in time.
    A fleet this size may well arrive EARLIER than the time it was solved for (it
    could catch the planet sooner), so the caller must re-check it at its own
    `intercept_eta_steps` before trusting a requirement computed at `times`.
    """
    need = surface_distance_at(src_x, src_y, tgt_x, tgt_y, tgt_radius, times,
                               angular_velocity) - head_start(src_radius)[..., None]
    speed_needed = jnp.maximum(need, 0.0) / times
    reachable = speed_needed <= MAX_FLEET_SPEED
    ships = jnp.ceil(ships_for_speed(speed_needed))
    # ceil of the inverse can land one short through float rounding; the launchable
    # size is the one the forward law actually confirms.
    ships = jnp.where(fleet_speed(ships) * times >= need, ships, ships + 1.0)
    return jnp.maximum(ships, 1.0), reachable


def intercept_eta_steps(src_x, src_y, tgt_x, tgt_y, tgt_radius, ships,
                         angular_velocity, src_radius):
    """Steps until a fleet of `ships` launched now can intercept an orbiting target.

    This is NOT the same quantity as `distance / speed`, and the difference is not
    small: the target ORBITS, so the fleet flies to where the planet WILL be. Real
    flights measured against the engine run 3-5x the straight-line estimate for a
    slow fleet chasing a planet around the sun, and since a target's garrison grows
    the whole time it is in the air, sizing a capture against the straight-line
    number under-sends badly.

    Same substep search as `compute_lead_angle`, minus the sun and planet
    obstruction tests. Those decide WHETHER to launch and are resolved once per
    launch there; sizing needs only the arrival TIME. Comet targets fall back to
    the planet path here — compute_lead_angle still aims them correctly.

    Shape-polymorphic: every argument broadcasts to a common shape S, and the
    substep axis is appended internally, so this serves both the (P, T) candidate
    grid and a single scalar decision inside the claim scan.

    Returns (steps, found); `found` False means no intercept inside
    CANDIDATE_HORIZON, and `steps` is then the horizon itself.
    """
    substeps = substep_times()
    need = surface_distance_at(src_x, src_y, tgt_x, tgt_y, tgt_radius, substeps,
                               angular_velocity)
    reach = (fleet_speed(jnp.asarray(ships))[..., None] * substeps
             + head_start(src_radius)[..., None])

    feasible = need <= reach
    best = jnp.min(jnp.where(feasible, substeps, jnp.inf), axis=-1)
    found = jnp.isfinite(best)
    return jnp.where(found, best, jnp.float32(CANDIDATE_HORIZON)), found


def arrival_step(src_x, src_y, tgt_x, tgt_y, tgt_radius, ships, angular_velocity,
                 src_radius):
    """(step, exact) — the integer engine step on which this fleet first hits the target.

    `intercept_eta_steps` answers a different question: the earliest CONTINUOUS time at
    which a fleet of this size could be at the target's surface. The engine does not
    resolve arrivals continuously. It moves a fleet one whole step, sweeps that step's
    segment against the target frozen where it stood when the step began, then sweeps
    the survivor against the arc the target rotates through. So the step a fleet lands
    on is the first k at which one of those two sweeps fires, and rounding a continuous
    time up is only an approximation of it.

    The difference is small but one-sided and it is what the capture size is keyed on:
    over 630 real engine landings `ceil(intercept_eta_steps)` named the right step in
    613 (97.3%), always LATE, never early; the two sweeps named it in 630 of 630. Late
    means the requirement is read a step or two into the target's future and the size
    comes out above the true minimum -- safe, but no longer minimal, which is the whole
    point of solving this exactly.

    It is also cheaper: CANDIDATE_HORIZON integer steps of arithmetic against
    CANDIDATE_HORIZON * SUBSTEPS_PER_STEP substeps of trigonometry.

    The launch angle is DERIVED rather than taken from `compute_lead_angle`, which aims
    at the target's position at its own first feasible substep -- the same substep this
    reads out of `intercept_eta_steps`. Measured against the real launch angle on those
    630 landings the two differ in 7 cases (obstruction pushing the aim to a later
    substep) and the predicted step was right in all 630 either way, so the cheap
    derivation costs nothing and skips the obstruction vmap.

    `exact` is False where neither sweep fires inside CANDIDATE_HORIZON -- a fleet aimed
    so that it sails past. `step` then falls back to `ceil(intercept_eta_steps)`, which
    is what every caller used before, so an inconclusive geometry keeps the old answer
    instead of becoming a silent "never arrives".

    Shape-polymorphic: arguments broadcast to a common shape and the step axis is
    appended internally.
    """
    eta, found = intercept_eta_steps(src_x, src_y, tgt_x, tgt_y, tgt_radius, ships,
                                     angular_velocity, src_radius)

    src_x, src_y = jnp.asarray(src_x), jnp.asarray(src_y)
    tgt_radius = jnp.asarray(tgt_radius)
    dx, dy = jnp.asarray(tgt_x) - CENTER, jnp.asarray(tgt_y) - CENTER
    orbital_r = jnp.hypot(dx, dy)
    angle0 = jnp.arctan2(dy, dx)
    omega = jnp.where((orbital_r + tgt_radius) >= ROTATION_RADIUS_LIMIT,
                      0.0, jnp.asarray(angular_velocity))

    aim_angle = angle0 + omega * eta
    aim = jnp.arctan2(CENTER + orbital_r * jnp.sin(aim_angle) - src_y,
                      CENTER + orbital_r * jnp.cos(aim_angle) - src_x)
    cos_a, sin_a = jnp.cos(aim), jnp.sin(aim)

    # The fleet is created on the source's SURFACE, along the launch angle.
    offset = head_start(src_radius)
    launch_x = src_x + cos_a * offset
    launch_y = src_y + sin_a * offset

    speed = fleet_speed(jnp.asarray(ships))
    steps = jnp.arange(1, CANDIDATE_HORIZON + 1, dtype=jnp.float32)

    def at(t):
        return (launch_x[..., None] + cos_a[..., None] * speed[..., None] * t,
                launch_y[..., None] + sin_a[..., None] * speed[..., None] * t)

    f_old_x, f_old_y = at(steps - 1.0)
    f_new_x, f_new_y = at(steps)

    # Rotation runs AFTER movement, so during step k the target sits where it was at
    # the start of step k, which is k-1 rotations from now.
    frozen = angle0[..., None] + omega[..., None] * (steps - 1.0)
    p_x = CENTER + orbital_r[..., None] * jnp.cos(frozen)
    p_y = CENTER + orbital_r[..., None] * jnp.sin(frozen)
    rotated = frozen + omega[..., None]
    p_next_x = CENTER + orbital_r[..., None] * jnp.cos(rotated)
    p_next_y = CENTER + orbital_r[..., None] * jnp.sin(rotated)

    r_sq = (tgt_radius ** 2)[..., None]
    hit = (
        (point_to_segment_dist_sq(p_x, p_y, f_old_x, f_old_y, f_new_x, f_new_y) < r_sq)
        | (point_to_segment_dist_sq(f_new_x, f_new_y, p_x, p_y, p_next_x, p_next_y) < r_sq)
    )
    exact = jnp.any(hit, axis=-1)
    swept = jnp.argmax(hit, axis=-1) + 1.0
    return jnp.where(exact, swept, jnp.ceil(eta)), exact & found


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
    lead = head_start(src_data[4])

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
    planet_max_fleet_dist = fleet_speed * planet_steps + lead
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
    comet_max_fleet_dist = fleet_speed * comet_steps_real + lead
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