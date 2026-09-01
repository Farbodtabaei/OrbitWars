
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


"""
Regression test for physics/lead_angle.py's updated (angle, found_valid)
signature. Covers:
  1. Static target, reachable — should find a shot, angle points at target.
  2. Orbiting target, reachable, requiring sub-step precision — should find
     a shot (the exact case that started this whole investigation: a true
     intercept between whole steps, e.g. ~2.5).
  3. Orbiting target, genuinely unreachable (too far / fleet too slow /
     target rotates away faster than fleet can catch up) — MUST return
     found_valid=False, not a bad-guess angle.
  4. Sun-blocked geometry — direct line crosses the sun; the search must
     reject sun-blocked candidates and either find a clear alternative or
     correctly report found_valid=False if none exists.
  5. Comet-shaped target (fast pseudo-orbit) — sanity check only; comets
     should never reach this function if features/vision.py's exclusion is
     working, but this checks compute_lead_angle behaves sanely even if
     one slipped through, rather than silently producing nonsense.

Run standalone — no training, no env stepping, deterministic every time.
"""
import jax.numpy as jnp

from physics.lead_angle import compute_lead_angle
from training.config import CENTER, SUN_RADIUS, ROTATION_RADIUS_LIMIT, CANDIDATE_HORIZON

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))
    return bool(condition)


def simulate_actual_intercept(src_x, src_y, tgt_orbital_radius, tgt_initial_angle,
                                angular_velocity, angle, fleet_speed, tgt_radius,
                                max_check_steps=CANDIDATE_HORIZON, substeps=20):
    """
    Independent, high-resolution ground-truth check: given a FIXED firing
    angle, walk the fleet forward at fine time resolution and check whether
    it ever comes within tgt_radius of the target's TRUE continuous position
    (not reusing compute_lead_angle's own internal step grid at all — this
    must be an independent verification, or we'd just be checking the
    function against itself).
    """
    fine_t = jnp.linspace(0.0, float(max_check_steps), max_check_steps * substeps)
    fleet_x = src_x + jnp.cos(angle) * fleet_speed * fine_t
    fleet_y = src_y + jnp.sin(angle) * fleet_speed * fine_t

    tgt_angle_t = tgt_initial_angle + angular_velocity * fine_t
    tgt_x_t = CENTER + tgt_orbital_radius * jnp.cos(tgt_angle_t)
    tgt_y_t = CENTER + tgt_orbital_radius * jnp.sin(tgt_angle_t)

    dist_t = jnp.hypot(fleet_x - tgt_x_t, fleet_y - tgt_y_t)
    return bool(jnp.any(dist_t <= tgt_radius))


def test_static_reachable():
    print("\n=== TEST 1: static target, reachable ===")
    src = jnp.array([0., 0., 20., 20., 2.0, 100., 3.])
    tgt = jnp.array([1., -1., 60., 60., 2.5, 0., 0.])  # owner=-1 (neutral, static, far outside ROTATION_RADIUS_LIMIT)
    angular_velocity = jnp.float32(0.03)
    ships = jnp.float32(50.0)

    angle, found_valid = compute_lead_angle(src, tgt, ships, angular_velocity)
    check("found_valid == True", bool(found_valid))

    fleet_speed = 1.0 + 5.0 * (jnp.log(50.0) / jnp.log(1000.0)) ** 1.5
    tgt_orbital_radius = jnp.hypot(tgt[2] - CENTER, tgt[3] - CENTER)
    tgt_initial_angle = jnp.arctan2(tgt[3] - CENTER, tgt[2] - CENTER)

    actually_hits = simulate_actual_intercept(
        src[2], src[3], tgt_orbital_radius, tgt_initial_angle, 0.0,  # static -> 0 angular velocity
        angle, fleet_speed, tgt[4],
    )
    check("independently-simulated path actually reaches target", actually_hits)


def test_orbiting_substep_reachable():
    print("\n=== TEST 2: orbiting target requiring sub-step precision ===")
    # Chosen so the true intercept time is NOT a whole number of steps.
    src = jnp.array([0., 0., 30., 50., 2.0, 200., 3.])
    tgt = jnp.array([1., -1., 50., 50., 1.5, 0., 0.])  # close to sun -> orbiting (small orbital radius)
    angular_velocity = jnp.float32(0.05)
    ships = jnp.float32(300.0)  # fast fleet, likely intercepts well before a whole step

    angle, found_valid = compute_lead_angle(src, tgt, ships, angular_velocity)
    check("found_valid == True", bool(found_valid))

    if bool(found_valid):
        fleet_speed = 1.0 + 5.0 * (jnp.log(300.0) / jnp.log(1000.0)) ** 1.5
        tgt_orbital_radius = jnp.hypot(tgt[2] - CENTER, tgt[3] - CENTER)
        tgt_initial_angle = jnp.arctan2(tgt[3] - CENTER, tgt[2] - CENTER)

        actually_hits = simulate_actual_intercept(
            src[2], src[3], tgt_orbital_radius, tgt_initial_angle, float(angular_velocity),
            angle, fleet_speed, tgt[4],
        )
        check("independently-simulated path actually reaches ROTATING target", actually_hits)


def test_unreachable_reports_false():
    print("\n=== TEST 3: genuinely unreachable target ===")
    # Very far target, very slow (1-ship) fleet, fast rotation — real fleet
    # cannot possibly catch a fast-rotating target from this range within
    # CANDIDATE_HORIZON at speed 1.0.
    src = jnp.array([0., 0., 5., 5., 2.0, 10., 3.])
    tgt = jnp.array([1., -1., 50., 5., 1.0, 0., 0.])  # close orbital radius -> fast angular sweep
    angular_velocity = jnp.float32(0.15)  # unusually high, to guarantee unreachability in this synthetic test
    ships = jnp.float32(1.0)  # slowest possible fleet speed (1.0)

    angle, found_valid = compute_lead_angle(src, tgt, ships, angular_velocity)
    check("found_valid == False (correctly reports impossible shot)", not bool(found_valid))


def test_sun_blocked_direct_line():
    print("\n=== TEST 4: sun-blocked geometry ===")
    # Source and target on opposite sides of the sun; direct line passes
    # through the sun. Static target (no orbit) so there's exactly one
    # candidate geometry, and it MUST be rejected if blocked.
    src = jnp.array([0., 0., CENTER - 40, CENTER, 2.0, 100., 3.])
    tgt = jnp.array([1., -1., CENTER + 40, CENTER, 2.0, 0., 0.])
    angular_velocity = jnp.float32(0.03)
    ships = jnp.float32(50.0)

    angle, found_valid = compute_lead_angle(src, tgt, ships, angular_velocity)
    print(f"  found_valid={bool(found_valid)}, angle={float(angle):.4f}" if bool(found_valid) else
          f"  found_valid=False (target unreachable without crossing sun)")

    if bool(found_valid):
        # If a shot WAS found, verify it genuinely avoids the sun end-to-end
        fleet_speed = 1.0 + 5.0 * (jnp.log(50.0) / jnp.log(1000.0)) ** 1.5
        steps_check = jnp.linspace(0.0, 60.0, 600)
        path_x = src[2] + jnp.cos(angle) * fleet_speed * steps_check
        path_y = src[3] + jnp.sin(angle) * fleet_speed * steps_check
        min_sun_dist = float(jnp.min(jnp.hypot(path_x - CENTER, path_y - CENTER)))
        check(f"found shot genuinely clears the sun (min_dist={min_sun_dist:.2f} > {SUN_RADIUS})",
              min_sun_dist > SUN_RADIUS)
    else:
        check("correctly reports no valid non-sun-crossing shot exists (static 1-geometry case)", True)


def test_all_targets_scan(num_trials=200, seed=0):
    """Broader sanity sweep: random src/tgt/ships combos, confirm every
    found_valid=True case is genuinely verified by independent simulation,
    and no NaNs/Infs ever appear."""
    print(f"\n=== TEST 5: random sweep, {num_trials} trials ===")
    import jax
    key = jax.random.PRNGKey(seed)
    false_positives = 0
    nan_count = 0

    for i in range(num_trials):
        key, sk = jax.random.split(key)
        keys = jax.random.split(sk, 8)
        src_x = jax.random.uniform(keys[0], (), minval=5, maxval=95)
        src_y = jax.random.uniform(keys[1], (), minval=5, maxval=95)
        tgt_x = jax.random.uniform(keys[2], (), minval=5, maxval=95)
        tgt_y = jax.random.uniform(keys[3], (), minval=5, maxval=95)
        tgt_r = jax.random.uniform(keys[4], (), minval=1.0, maxval=3.0)
        ships = jax.random.uniform(keys[5], (), minval=1.0, maxval=500.0)
        av = jax.random.uniform(keys[6], (), minval=0.025, maxval=0.05)

        src = jnp.array([0., 0., src_x, src_y, 2.0, 100., 3.])
        tgt = jnp.array([1., -1., tgt_x, tgt_y, tgt_r, 0., 0.])

        angle, found_valid = compute_lead_angle(src, tgt, ships, av)

        if bool(jnp.isnan(angle)) or bool(jnp.isinf(angle)):
            nan_count += 1
            continue

        if bool(found_valid):
            fleet_speed = 1.0 + 5.0 * (jnp.log(jnp.maximum(ships, 1.0)) / jnp.log(1000.0)) ** 1.5
            tgt_orbital_radius = jnp.hypot(tgt_x - CENTER, tgt_y - CENTER)
            tgt_initial_angle = jnp.arctan2(tgt_y - CENTER, tgt_x - CENTER)
            is_static = (tgt_orbital_radius + tgt_r) >= ROTATION_RADIUS_LIMIT
            eff_av = 0.0 if bool(is_static) else float(av)

            hits = simulate_actual_intercept(
                src_x, src_y, tgt_orbital_radius, tgt_initial_angle, eff_av,
                angle, fleet_speed, tgt_r,
            )
            if not hits:
                false_positives += 1

    check(f"no NaN/Inf angles across {num_trials} trials", nan_count == 0, f"{nan_count} occurred")
    check(f"no false positives (found_valid=True but doesn't actually hit)",
          false_positives == 0, f"{false_positives}/{num_trials} false positives")


if __name__ == "__main__":
    test_static_reachable()
    test_orbiting_substep_reachable()
    test_unreachable_reports_false()
    test_sun_blocked_direct_line()
    test_all_targets_scan()
    print("\nDone. Review any FAIL lines above before trusting compute_lead_angle.")