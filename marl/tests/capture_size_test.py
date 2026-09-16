"""CAPTURE send size: enumerated over the whole (src, gap) domain.

compute_send_sizes and compute_ship_action_mask are pure functions of a few
scalars, so correctness here is decidable by enumeration rather than inferable
from a rollout aggregate. Every check below runs the real functions over a dense
grid of (src, gap) and asserts a property of the LEGAL actions only -- an illegal
action's size is not a claim the code makes.

The load-bearing property is INTEGRALITY. The engine truncates the requested
count (`ships = flat_actions[:, 2].astype(jnp.int32)` in step_game), so a
fractional send silently loses its fraction. CAPTURE is the only size that could
be fractional, because it is the only one derived from `required` rather than
from the garrison, and it is also the one action whose whole purpose is to land
EXACTLY the missing ships -- losing a fraction there is the difference between
flipping a planet and bouncing off it.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import itertools
import jax.numpy as jnp
import numpy as np

from training.rollout import (
    compute_send_sizes, resolve_capture_size, eta_for_size, forecast_targets,
)
from physics.lead_angle import fleet_speed
from training.mappo import compute_ship_action_mask
from training.config import (
    MIN_SOURCE_SHIPS, SHIP_ACTION_HALF, SHIP_ACTION_ALL, SHIP_ACTION_CAPTURE,
    MAX_FLEET_SPEED, CENTER, ROTATION_RADIUS_LIMIT, CANDIDATE_HORIZON,
)
from physics.physics_masking_jax import (
    arrival_cumulative, NUM_CLAIM_BUCKETS, HORIZON_STEPS, ARRIVAL_WINDOW_HALF,
    CLAIM_BUCKET_WIDTH,
)

PASS, FAIL = "PASS", "FAIL"
_n_fail = 0


def check(name, cond, detail=""):
    global _n_fail
    ok = bool(cond)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


# Integral garrisons (src is floor(planet ships)) and integral gaps, which is what
# the callers actually produce; the fractional case is probed separately below.
SRCS = list(range(0, 61))
GAPS = list(range(0, 61))
DOMAIN = list(itertools.product(SRCS, GAPS))


def _sizes_and_mask(src, gap, tgt_is_mine, has_free=True):
    sizes = compute_send_sizes(jnp.float32(src), jnp.float32(gap))
    mask = compute_ship_action_mask(jnp.bool_(tgt_is_mine), jnp.bool_(has_free), sizes)
    return np.array(sizes), np.array(mask)


def test_every_legal_size_is_integral():
    print("\n=== Every legal send size survives the engine's int32 truncation ===")
    worst = None
    for src, gap in DOMAIN:
        for mine in (False, True):
            sizes, mask = _sizes_and_mask(src, gap, mine)
            for a in (SHIP_ACTION_HALF, SHIP_ACTION_ALL, SHIP_ACTION_CAPTURE):
                if not mask[a]:
                    continue
                s = float(sizes[a])
                if s != float(int(s)):
                    worst = (src, gap, mine, a, s)
    check("no legal action has a fractional size (engine casts to int32)",
          worst is None, f"src={worst[0]} gap={worst[1]} mine={worst[2]} "
                         f"action={worst[3]} size={worst[4]}" if worst else "")


def test_capture_lands_exactly_the_gap():
    print("\n=== A legal CAPTURE sends exactly the missing ships, never fewer ===")
    n_legal = 0
    bad_short, bad_over = None, None
    for src, gap in DOMAIN:
        sizes, mask = _sizes_and_mask(src, gap, False)
        if not mask[SHIP_ACTION_CAPTURE]:
            continue
        n_legal += 1
        s = float(sizes[SHIP_ACTION_CAPTURE])
        if s < gap:
            bad_short = (src, gap, s)
        if s > src:
            bad_over = (src, gap, s)
    check("VACUITY GUARD: CAPTURE is legal somewhere in the grid", n_legal > 0,
          f"n_legal={n_legal}")
    check("a legal CAPTURE never UNDER-sends (would bounce off the target)",
          bad_short is None,
          f"src={bad_short[0]} gap={bad_short[1]} sent={bad_short[2]}" if bad_short else "")
    check("a legal CAPTURE never exceeds the garrison (engine rejects an overdraft)",
          bad_over is None,
          f"src={bad_over[0]} gap={bad_over[1]} sent={bad_over[2]}" if bad_over else "")
    print(f"    CAPTURE legal in {n_legal} of {len(DOMAIN)} (src, gap) cells")


def test_capture_legality_band():
    print("\n=== CAPTURE's legal band is exactly {gap >= FLOOR} & {gap < src} minus HALF ties ===")
    mismatch = None
    for src, gap in DOMAIN:
        _, mask = _sizes_and_mask(src, gap, False)
        got = bool(mask[SHIP_ACTION_CAPTURE])
        # Independent restatement of the intended rule, in gap/src terms rather
        # than in size terms, so a size-side bug cannot hide behind it.
        expect = (gap >= MIN_SOURCE_SHIPS) and (gap < src) and (gap != int(src * 0.5))
        if got != expect:
            mismatch = (src, gap, got, expect)
    check("size-distinctness form agrees with the gap/src form on every cell",
          mismatch is None,
          f"src={mismatch[0]} gap={mismatch[1]} got={mismatch[2]} "
          f"expected={mismatch[3]}" if mismatch else "")


def test_capture_is_never_a_duplicate():
    print("\n=== A legal CAPTURE's size differs from every other legal action's ===")
    dup = None
    for src, gap in DOMAIN:
        for mine in (False, True):
            sizes, mask = _sizes_and_mask(src, gap, mine)
            if not mask[SHIP_ACTION_CAPTURE]:
                continue
            for a in (SHIP_ACTION_HALF, SHIP_ACTION_ALL):
                if mask[a] and float(sizes[a]) == float(sizes[SHIP_ACTION_CAPTURE]):
                    dup = (src, gap, mine, a)
    check("no legal (CAPTURE, other) pair shares a send size", dup is None,
          f"src={dup[0]} gap={dup[1]} mine={dup[2]} collides with action {dup[3]}"
          if dup else "")


def test_capture_illegal_on_own_targets_and_when_covered():
    print("\n=== CAPTURE's two categorical exclusions ===")
    own_legal = [(s, g) for s, g in DOMAIN if _sizes_and_mask(s, g, True)[1][SHIP_ACTION_CAPTURE]]
    check("CAPTURE is illegal against an own target everywhere in the grid",
          not own_legal, f"legal at {own_legal[:3]}")
    covered = [(s, g) for s, g in DOMAIN
               if _sizes_and_mask(s, g, False)[1][SHIP_ACTION_CAPTURE] and g == 0]
    check("CAPTURE is illegal at a fully covered target (gap == 0)",
          not covered, f"legal at {covered[:3]}")
    _, mask_nofree = _sizes_and_mask(40, 20, False, has_free=False)
    check("has_free_target=False leaves only WAIT",
          not bool(mask_nofree[:3].any()) and bool(mask_nofree[3]),
          f"mask={mask_nofree}")


def test_fractional_gap_is_rejected_not_truncated():
    """The guard on the invariant above. If `required` ever becomes fractional --
    a new term in compute_required_to_take without a floor, say -- CAPTURE must
    not quietly send a size the engine will truncate. Enumerated over fractions."""
    print("\n=== A fractional gap must not produce a truncatable legal CAPTURE ===")
    offenders = []
    for src in range(11, 61):
        for gap_i in range(10, src):
            for frac in (0.1, 0.25, 0.5, 0.75, 0.9):
                gap = gap_i + frac
                sizes, mask = _sizes_and_mask(src, gap, False)
                if not mask[SHIP_ACTION_CAPTURE]:
                    continue
                s = float(sizes[SHIP_ACTION_CAPTURE])
                if s != float(int(s)):
                    offenders.append((src, round(gap, 2), s))
    check("a fractional gap yields no fractional legal CAPTURE size",
          not offenders,
          f"{len(offenders)} cells, e.g. src={offenders[0][0]} gap={offenders[0][1]} "
          f"-> sends {offenders[0][2]} but engine flies "
          f"{int(offenders[0][2])}" if offenders else "")


# ---------------------------------------------------------------------------
# The capture SOLVE. Above enumerates the size given a gap; this enumerates the
# gap itself, which is the self-referential half: a fleet's speed depends on its
# size, so its ETA does, so the target's growth during the flight does, so
# `required` does -- so the size does.
# ---------------------------------------------------------------------------

SRC_ORBITAL_R = 30.0
TGT_RADIUS = 2.0
OMEGA = 0.04          # engine draws angular_velocity from U(0.025, 0.05)


class _Board:
    """A two-planet stand-in: planet 0 the source, planet 1 the target.

    Carries everything the solve reads -- positions (cols 2, 3), radius (4), owner
    (1), ships (5), production (6) -- plus angular_velocity, because the arrival
    time is an ORBITAL intercept and not distance over speed.
    """
    def __init__(self, tgt_ships, tgt_prod, tgt_orbital_r, tgt_angle, owner=1.0):
        p = np.zeros((2, 7), dtype=np.float32)
        p[0, 0], p[1, 0] = 0.0, 1.0
        p[0, 1], p[1, 1] = 0.0, owner
        p[0, 2], p[0, 3], p[0, 4] = CENTER + SRC_ORBITAL_R, CENTER, TGT_RADIUS
        p[1, 2] = CENTER + tgt_orbital_r * np.cos(tgt_angle)
        p[1, 3] = CENTER + tgt_orbital_r * np.sin(tgt_angle)
        p[1, 4] = TGT_RADIUS
        p[1, 5], p[1, 6] = tgt_ships, tgt_prod
        self.planets = jnp.asarray(p)
        self.planet_mask = jnp.ones(2, dtype=bool)
        self.angular_velocity = jnp.float32(OMEGA)


def _engine_speed(n):
    """The engine's literal expression (orbit_wars_jax.step_game lines 973-974),
    restated here so fleet_speed is checked against the engine and not itself."""
    n = max(float(n), 1.0)
    return float(np.clip(1.0 + (MAX_FLEET_SPEED - 1.0)
                         * (np.log(n) / np.log(1000.0)) ** 1.5, 1.0, MAX_FLEET_SPEED))


def _seg_dist_sq(px, py, ax, ay, bx, by):
    """Squared point-to-segment distance, written out in numpy -- the engine's
    `point_to_segment_distance`, so the sweeps below do not borrow the model's helper."""
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    t = 0.0 if len_sq <= 0 else min(max(((px - ax) * dx + (py - ay) * dy) / len_sq, 0.0), 1.0)
    return float((px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2)


def _independent_eta(board, ships):
    """(step, found) — the engine step `ships` lands on, restated in numpy.

    `found` False means this fleet never catches the target inside CANDIDATE_HORIZON,
    and `step` is then the horizon as a sentinel. It has to be returned separately:
    a slow fleet that never arrives otherwise reads as one arriving at step 60, and
    the requirement AT step 60 can be trivially small -- which is exactly how the
    brute force below came to call a 1-ship fleet feasible against a target it can
    never reach.

    Two stages, matching what the engine does rather than approximating it. First the
    continuous orbital intercept, whose time is only used to pick the launch angle --
    the aim is at where the target will be. Then the arrival itself: the engine moves a
    fleet one whole step and sweeps that segment against the target frozen where it
    stood when the step began (rotation runs after movement), then sweeps the survivor
    against the arc the target rotates through. The landing step is the first integer k
    at which one of those fires. Rounding the continuous time up instead is a step late
    in about 3% of real flights, which is enough to read the requirement off the wrong
    row of the forecast.

    Independent of `arrival_step` in implementation, not in MODEL: whether these sweeps
    match a real flight is a question only the engine can answer, and
    tests/capture_engine_test.py is where it is asked (630 of 630 landings, at the time
    of writing). What this buys here is that the fixed-point solve is checked against a
    separately written arrival, so a bug in the solve cannot cancel against a bug in the
    arrival it calls.
    """
    p = np.asarray(board.planets)
    sx, sy, src_r = float(p[0, 2]), float(p[0, 3]), float(p[0, 4])
    dx, dy = float(p[1, 2]) - CENTER, float(p[1, 3]) - CENTER
    orb, r = float(np.hypot(dx, dy)), float(p[1, 4])
    a0 = np.arctan2(dy, dx)
    omega = 0.0 if orb + r >= ROTATION_RADIUS_LIMIT else float(board.angular_velocity)
    speed = _engine_speed(ships)

    substeps = np.arange(1, CANDIDATE_HORIZON * 4 + 1, dtype=np.float64) / 4.0
    ang = a0 + omega * substeps
    dist_then = np.hypot(CENTER + orb * np.cos(ang) - sx,
                         CENTER + orb * np.sin(ang) - sy)
    # The engine puts the fleet on the source's surface, so radius + 0.1 of the
    # distance is already behind it before it flies a single step.
    reachable = (dist_then - r) <= speed * substeps + (src_r + 0.1)
    if not reachable.any():
        return float(CANDIDATE_HORIZON), False
    aim_t = float(substeps[np.argmax(reachable)])

    aim_ang = a0 + omega * aim_t
    aim = float(np.arctan2(CENTER + orb * np.sin(aim_ang) - sy,
                           CENTER + orb * np.cos(aim_ang) - sx))
    ca, sa = float(np.cos(aim)), float(np.sin(aim))
    lx, ly = sx + ca * (src_r + 0.1), sy + sa * (src_r + 0.1)

    for k in range(1, CANDIDATE_HORIZON + 1):
        fox, foy = lx + ca * speed * (k - 1), ly + sa * speed * (k - 1)
        fnx, fny = lx + ca * speed * k, ly + sa * speed * k
        pa = a0 + omega * (k - 1)
        px, py = CENTER + orb * np.cos(pa), CENTER + orb * np.sin(pa)
        qx, qy = CENTER + orb * np.cos(pa + omega), CENTER + orb * np.sin(pa + omega)
        if (_seg_dist_sq(px, py, fox, foy, fnx, fny) < r * r
                or _seg_dist_sq(fnx, fny, px, py, qx, qy) < r * r):
            return float(k), True
    # Aimed so that it sails past: fall back to the rounded intercept time, which is
    # what the model does, and say so with found=False.
    return float(np.ceil(aim_t)), False


def _np_window(eta):
    """The OLD symmetric arrival window. Kept only to reconstruct the estimate this
    work replaced, in test_solve_beats_the_old_estimate."""
    lo = int(np.clip(np.floor(eta - ARRIVAL_WINDOW_HALF), 0, HORIZON_STEPS + 1))
    hi = int(np.clip(np.floor(eta + ARRIVAL_WINDOW_HALF) + 1, 0, HORIZON_STEPS + 1))
    return lo, hi


def _np_bucket(eta):
    return int(np.clip(np.floor(eta / CLAIM_BUCKET_WIDTH), 0, NUM_CLAIM_BUCKETS - 1))


# One in-flight friendly and one enemy arrival, so the sliding arrival window is
# live rather than a no-op -- that is what makes `required` non-monotone in size.
def _timelines(friendly_at=None, enemy_at=None, width=HORIZON_STEPS + 1):
    f = np.zeros(width, dtype=np.float32)
    e = np.zeros(width, dtype=np.float32)
    if friendly_at is not None:
        f[friendly_at] = 8.0
    if enemy_at is not None:
        e[enemy_at] = 5.0
    # numpy, not jnp: the numpy restatements below index these hundreds of thousands
    # of times and a device round-trip per read dominates the run.
    return (np.asarray(arrival_cumulative(jnp.asarray(np.stack([np.zeros_like(f), f])))),
            np.asarray(arrival_cumulative(jnp.asarray(np.stack([np.zeros_like(e), e])))))


# tgt_orbital_r 48.5 puts the target's outer edge past ROTATION_RADIUS_LIMIT, so it
# is STATIC -- the branch where the intercept degenerates to a straight line. The
# other two orbit, which is where the straight-line estimate went wrong.
#
# owner covers both combat branches: at an ENEMY-owned target an earlier enemy
# arrival reinforces the garrison, at a NEUTRAL one it attacks it. Only the first
# was exercised before, and the second is where the engine test found a 12-ship
# over-send.
SOLVE_CASES = [
    (src, tgt_r, tgt_ang, tgt_ships, tgt_prod, f_at, e_at, owner)
    for src in (12, 30, 80, 200)
    for tgt_r in (8.0, 25.0, 48.5)
    for tgt_ang in (0.5, 2.5)
    for tgt_ships in (3.0, 15.0, 40.0)
    for tgt_prod in (0.0, 0.3, 1.0)
    for f_at in (None, 6, 18)
    for e_at in (None, 12)
    for owner in (1.0, -1.0)
]

_SOLVE_CACHE = {}


def _solve(src, tgt_r, tgt_ang, tgt_ships, tgt_prod, f_at, e_at, owner=1.0,
           committed_ships=0.0):
    key = (src, tgt_r, tgt_ang, tgt_ships, tgt_prod, f_at, e_at, owner,
           committed_ships)
    if key not in _SOLVE_CACHE:
        board = _Board(tgt_ships, tgt_prod, tgt_r, tgt_ang, owner=owner)
        fc, ec = _timelines(f_at, e_at)
        committed = np.zeros((2, NUM_CLAIM_BUCKETS), dtype=np.float32)
        if committed_ships:
            committed[1, :] = committed_ships
        forecast = forecast_targets(board, jnp.int32(0), jnp.asarray(fc),
                                    jnp.asarray(ec))
        ships, eta, suff = resolve_capture_size(
            board, jnp.int32(0), jnp.int32(1), forecast, jnp.asarray(fc),
            jnp.asarray(ec), jnp.asarray(committed), jnp.float32(src),
        )
        _SOLVE_CACHE[key] = (board, fc, ec, committed, float(ships), float(eta),
                             bool(suff))
    return _SOLVE_CACHE[key]


def _replay_target(board, fc, ec, upto, drop_friendly=False):
    """(garrison, ours) the target shows at step `upto`, replayed one step at a time.

    A plain transcription of the engine's per-step order (orbit_wars_jax:
    planet_production, then movement, then resolve_combat), written as a loop so it
    shares no structure with the vectorised scan it is checking:

      * production lands on OWNED planets only, once per step, before combat;
      * same-step arrivals annihilate 1:1 across the two sides and only the surplus
        touches the planet (`survivor_ships = top - second`);
      * that surplus reinforces a planet of its own side and attacks anyone else's;
      * a capture needs STRICTLY more than the garrison (`captured = new_ships < 0`),
        so an exact tie leaves the planet in its owner's hands with zero ships.

    Read at the point our own fleet resolves: every earlier step complete, plus step
    `upto`'s production, before step `upto`'s combat. `drop_friendly` deletes our
    in-flight fleets, which is the baseline `required_alone` is measured against.

    The whole timeline is built once and memoised on the board, because it does not
    depend on our fleet at all -- only which row we read does. The brute force asks
    for hundreds of sizes per case and each would otherwise re-walk the horizon.
    """
    cache = getattr(board, "_replay", None)
    if cache is None:
        cache = board._replay = {}
    table = cache.get(drop_friendly)
    if table is None:
        ships = float(board.planets[1, 5])
        prod = float(board.planets[1, 6])
        owner = float(board.planets[1, 1])
        side = 0 if owner < -0.5 else (-1 if owner > 0.5 else 1)
        rows = []
        for k in range(HORIZON_STEPS + 1):
            if k >= 1 and side != 0:
                ships += prod
            rows.append((ships, side == 1))
            f = 0.0 if drop_friendly else float(fc[1, k + 1] - fc[1, k])
            e = float(ec[1, k + 1] - ec[1, k])
            survivor = abs(f - e)
            if survivor == 0.0:
                continue
            s_side = 1 if f > e else -1
            if s_side == side:
                ships += survivor
            elif ships - survivor < 0.0:
                side, ships = s_side, survivor - ships
            else:
                ships -= survivor
        table = cache[drop_friendly] = rows
    return table[upto]


def _required_independently(board, fc, ec, ships):
    """Recompute the requirement from scratch at the ETA of `ships`, in numpy, from
    the engine's speed law, an independently written intercept, and an independently
    written replay of the target (`_replay_target`).

    Arrivals in our own step pool with us and cancel 1:1; arrivals before us have
    already fought, and arrivals after us cannot defend it at all.

    Returns (required, eta, found); `found` False means the fleet never arrives, so
    no requirement can be met however small the number looks.
    """
    eta, found = _independent_eta(board, ships)
    step = int(np.clip(np.ceil(eta), 0, HORIZON_STEPS))

    f_at = float(fc[1, step + 1] - fc[1, step])
    e_at = float(ec[1, step + 1] - ec[1, step])

    garrison, already_ours = _replay_target(board, fc, ec, step)
    if already_ours:
        return 1.0, eta, found
    return max(np.floor(garrison + e_at) + 1.0 - f_at, 1.0), eta, found


def test_fleet_speed_matches_the_engine():
    print("\n=== fleet_speed reproduces the engine's speed law exactly ===")
    worst, at = 0.0, None
    for n in list(range(0, 1200)) + [2000, 5000]:
        d = abs(float(fleet_speed(jnp.float32(n))) - _engine_speed(n))
        if d > worst:
            worst, at = d, n
    check("fleet_speed == engine speed over n in [0, 5000]", worst < 1e-5,
          f"worst deviation {worst:.3e} at n={at}")


def test_eta_solves_the_orbital_intercept():
    """The ETA used for sizing must be the time the fleet is really in the air. The
    earlier version divided the target's CURRENT distance by the fleet speed; the
    target orbits, so real flights ran several times longer and the target grew for
    all of it. Checked against the independently written intercept, and against the
    straight-line number to show the two are not the same quantity."""
    print("\n=== The sizing ETA is an orbital intercept, not distance/speed ===")
    worst_dev, at = 0.0, None
    worst_ratio, ratio_at = 1.0, None
    for src, tgt_r, tgt_ang in [(s, r, a) for s in (1, 12, 200)
                                for r in (8.0, 25.0, 48.5) for a in (0.5, 2.5)]:
        board = _Board(10.0, 0.0, tgt_r, tgt_ang)
        got = float(eta_for_size(board, jnp.int32(0), jnp.int32(1), jnp.float32(src)))
        want, _ = _independent_eta(board, src)
        if abs(got - want) > worst_dev:
            worst_dev, at = abs(got - want), (src, tgt_r, tgt_ang, got, want)
        dist = float(jnp.hypot(board.planets[1, 2] - board.planets[0, 2],
                               board.planets[1, 3] - board.planets[0, 3]))
        straight = dist / _engine_speed(src)
        if straight > 0 and got / straight > worst_ratio:
            worst_ratio, ratio_at = got / straight, (src, tgt_r, tgt_ang,
                                                     round(got, 1), round(straight, 1))
    check("eta_for_size agrees with the independent intercept search",
          worst_dev < 0.26, f"worst deviation {worst_dev:.3f} at {at}")
    check("VACUITY GUARD: the intercept differs from distance/speed somewhere "
          "(otherwise this test would pass on the old buggy ETA too)",
          worst_ratio > 1.5, f"worst ratio {worst_ratio:.2f} at {ratio_at}")
    print(f"    worst intercept/straight-line ratio {worst_ratio:.2f}x at {ratio_at}")


def test_solved_size_is_integral_and_within_the_garrison():
    print("\n=== The solved CAPTURE size is a size the engine will actually fly ===")
    bad_int, bad_range = None, None
    for c in SOLVE_CASES:
        _, _, _, _, ships, _, _ = _solve(*c)
        if ships != float(int(ships)):
            bad_int = (c, ships)
        if not (0.0 <= ships <= c[0]):
            bad_range = (c, ships)
    check("solved size is integral (engine casts to int32)", bad_int is None,
          f"{bad_int}")
    check("solved size is within [0, garrison] (engine rejects an overdraft)",
          bad_range is None, f"{bad_range}")
    print(f"    {len(SOLVE_CASES)} (garrison, orbit radius, orbit angle, target, "
          f"production, in-flight) cases")


def test_sufficiency_verdict_never_lies():
    """The load-bearing property. `suffices` is what the ship mask trusts, so a
    False positive is a fleet that bounces off a target the code promised."""
    print("\n=== `suffices` is exact at the size actually launched ===")
    lies, n_suff = [], 0
    for c in SOLVE_CASES:
        board, fc, ec, committed, ships, eta, suff = _solve(*c)
        req, _, found = _required_independently(board, fc, ec, ships)
        already = float(committed[1, _np_bucket(eta)])
        landed_enough = found and (ships + already) >= req
        if suff:
            n_suff += 1
            if not landed_enough:
                lies.append((c, ships, req))
        elif landed_enough:
            lies.append(("false negative", c, ships, req))
    check("no case where suffices=True but the fleet lands short",
          not [l for l in lies if l[0] != "false negative"],
          f"{lies[:2]}")
    check("no case where suffices=False but the fleet would have landed enough",
          not [l for l in lies if l[0] == "false negative"], f"{lies[:2]}")
    print(f"    suffices=True in {n_suff} of {len(SOLVE_CASES)} cases")


def test_solve_matches_brute_force():
    """Ground truth by exhausting every integer fleet size. `required` is not
    monotone in size, so neither bisection nor climbing from an estimate is sound --
    the solve enumerates arrival times instead, and this is where the claim that it
    lands on the true minimum is settled."""
    print("\n=== The solve vs brute force over every integer fleet size ===")
    exact = over = under = infeasible = 0
    worst_excess, worst_case = 0.0, None
    for c in SOLVE_CASES:
        src = c[0]
        board, fc, ec, committed, ships, eta, suff = _solve(*c)
        best = None
        for n in range(1, int(src) + 1):
            req, e, found = _required_independently(board, fc, ec, n)
            if not found:
                continue          # never reaches the target; not a feasible size
            already = float(committed[1, _np_bucket(e)])
            if n + already >= req:
                best = n
                break
        if best is None:
            infeasible += 1
            continue
        if not suff:
            under += 1
        elif ships == best:
            exact += 1
        else:
            over += 1
            if ships - best > worst_excess:
                worst_excess, worst_case = ships - best, (c, ships, best)
    feasible = exact + over + under
    check("every feasible case is solved at or above the true minimum",
          exact + over == feasible, f"under={under} of {feasible}")
    print(f"    feasible {feasible}, infeasible {infeasible} "
          f"(no fleet in [1, garrison] suffices)")
    print(f"    exactly the true minimum: {exact} ({100*exact/max(feasible,1):.1f}%)")
    print(f"    sufficient but over-sends: {over}, worst excess "
          f"+{worst_excess:.0f} at {worst_case[0] if worst_case else '-'}")


def test_solve_beats_the_old_estimate():
    """The two regressions this replaced, together: the size was `required` evaluated
    at a STRAIGHT-LINE ETA (distance / speed, ignoring the orbit) for a HALF-GARRISON
    fleet. Both errors point the same way -- a real flight takes longer, so the target
    grows more than the estimate allowed and the fleet bounces off it."""
    print("\n=== The solve fixes cases the old straight-line estimate got wrong ===")
    old_short = new_short = differed = 0
    for c in SOLVE_CASES:
        src = c[0]
        board, fc, ec, committed, ships, eta, suff = _solve(*c)
        dist = float(jnp.hypot(board.planets[1, 2] - board.planets[0, 2],
                               board.planets[1, 3] - board.planets[0, 3]))
        half = max(src // 2, 1)
        old_eta = dist / _engine_speed(half)
        lo, hi = _np_window(old_eta)
        neutral = float(board.planets[1, 1]) < -0.5
        growth = 0.0 if neutral else float(board.planets[1, 6]) * old_eta
        req_ref = max(np.floor(float(board.planets[1, 5]) + growth
                               + float(ec[1, hi] - ec[1, lo])) + 1.0
                      - float(fc[1, hi] - fc[1, lo]), 1.0)
        old = min(np.ceil(req_ref), src)
        if old != ships:
            differed += 1
        req_at_old, _, found_old = _required_independently(board, fc, ec, old)
        if found_old and old < req_at_old:
            old_short += 1
        if suff:
            req_at_new, _, found_new = _required_independently(board, fc, ec, ships)
            if found_new and ships < req_at_new:
                new_short += 1
    check("the old estimate does send short in this domain "
          "(the bug is reachable, so this test is not vacuous)", old_short > 0,
          f"old_short={old_short}")
    check("the solve sends short in ZERO cases it calls sufficient",
          new_short == 0, f"new_short={new_short}")
    print(f"    old estimate under-sends in {old_short} of "
          f"{len(SOLVE_CASES)} cases; solve differs from it in {differed}")


if __name__ == "__main__":
    test_every_legal_size_is_integral()
    test_capture_lands_exactly_the_gap()
    test_capture_legality_band()
    test_capture_is_never_a_duplicate()
    test_capture_illegal_on_own_targets_and_when_covered()
    test_fractional_gap_is_rejected_not_truncated()
    test_fleet_speed_matches_the_engine()
    test_eta_solves_the_orbital_intercept()
    test_solved_size_is_integral_and_within_the_garrison()
    test_sufficiency_verdict_never_lies()
    test_solve_matches_brute_force()
    test_solve_beats_the_old_estimate()
    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} CHECK(S) FAILED."))
    sys.exit(1 if _n_fail else 0)
