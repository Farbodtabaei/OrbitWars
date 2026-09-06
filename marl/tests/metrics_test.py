"""
Unit tests for the training diagnostic metrics (training/metrics.py). Pure
functions -> no model / env / wandb needed. Follows the marl/tests check()
convention.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp

import jax

from training.metrics import compute_double_targeting, compute_termination_stats
from training.config import MAX_AGENTS, MAX_PLANETS
from physics.physics_masking_jax import (
    ARRIVAL_WINDOW_HALF, CLAIM_BUCKET_WIDTH, claim_bucket,
)

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

_n_fail = 0


def check(name, condition, detail=""):
    global _n_fail
    ok = bool(condition)
    if not ok:
        _n_fail += 1
    status = PASS if ok else FAIL
    print(f"[{status}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


def _empty():
    """targets/buckets/etas/launch/redundant_inbound. `redundant_inbound` flags a
    launch as redundant against fleets ALREADY IN FLIGHT (the cross-step case a
    within-step comparison cannot see); it is all-False here so these tests
    isolate the same-step duplicate counter.

    `buckets` and `etas` are all-zeros, i.e. every launch lands at the same
    instant. Both window counters then collapse onto same_target_extra, which is
    what lets the tests below assert one number against all three; the arrival
    axis gets its own tests in test_double_targeting_bucket_split,
    test_double_targeting_straddle and test_double_targeting_nontransitive."""
    targets = jnp.zeros((MAX_AGENTS, MAX_PLANETS), dtype=jnp.int32)
    buckets = jnp.zeros((MAX_AGENTS, MAX_PLANETS), dtype=jnp.int32)
    etas = jnp.zeros((MAX_AGENTS, MAX_PLANETS), dtype=jnp.float32)
    launch = jnp.zeros((MAX_AGENTS, MAX_PLANETS), dtype=bool)
    redundant = jnp.zeros((MAX_AGENTS, MAX_PLANETS), dtype=bool)
    return targets, buckets, etas, launch, redundant


def _set_etas(etas, buckets, player, assignments):
    """Set (planet -> eta) for one player and derive `buckets` from those ETAs with
    the REAL claim_bucket, rather than hand-writing bucket indices. Hand-written
    buckets can silently contradict the ETAs, and the bucketed-subset-of-exact
    invariant only holds when the two agree."""
    for planet, eta in assignments.items():
        etas = etas.at[player, planet].set(float(eta))
    return etas, buckets.at[player].set(claim_bucket(etas[player]).astype(jnp.int32))


def test_double_targeting_two_on_one():
    print("\n=== double-targeting: two planets share a target, one is unique ===")
    targets, buckets, etas, launch, redundant = _empty()
    # Player 0: planets 0,1 -> target 5 (collision); planet 2 -> target 7 (unique).
    targets = targets.at[0, 0].set(5).at[0, 1].set(5).at[0, 2].set(7)
    launch = launch.at[0, 0].set(True).at[0, 1].set(True).at[0, 2].set(True)
    extra, bucketed, exact, cross, total = compute_double_targeting(
        targets, buckets, etas, launch, redundant)
    check("same_target_extra == 1.0 (one redundant duplicate on target 5)",
          abs(float(extra) - 1.0) < 1e-6, f"got {float(extra)}")
    check("same_window_bucketed == 1.0 (both land in bucket 0)",
          abs(float(bucketed) - 1.0) < 1e-6, f"got {float(bucketed)}")
    check("same_window_exact == 1.0 (identical ETAs)",
          abs(float(exact) - 1.0) < 1e-6, f"got {float(exact)}")
    check("total == 3.0 launches", abs(float(total) - 3.0) < 1e-6, f"got {float(total)}")


def test_double_targeting_three_on_one():
    print("\n=== double-targeting: three planets pile onto one target ===")
    targets, buckets, etas, launch, redundant = _empty()
    targets = targets.at[1, 0].set(9).at[1, 1].set(9).at[1, 2].set(9)
    launch = launch.at[1, 0].set(True).at[1, 1].set(True).at[1, 2].set(True)
    extra, bucketed, exact, cross, total = compute_double_targeting(
        targets, buckets, etas, launch, redundant)
    # All three ETAs are equal, so this is a true CLIQUE and sum(1 - 1/c)
    # telescopes to c-1 = 2 on every counter. Contrast with the chain case in
    # test_double_targeting_nontransitive, where the exact counter gives 1.667.
    check("same_target_extra == 2.0 (c-1 wasted of a 3-fleet pile-up)",
          abs(float(extra) - 2.0) < 1e-6, f"got {float(extra)}")
    check("same_window_bucketed == 2.0 (all three co-arrive)",
          abs(float(bucketed) - 2.0) < 1e-6, f"got {float(bucketed)}")
    check("same_window_exact == 2.0 (equal ETAs -> a clique, so it telescopes)",
          abs(float(exact) - 2.0) < 1e-6, f"got {float(exact)}")
    check("total == 3.0", abs(float(total) - 3.0) < 1e-6, f"got {float(total)}")


def test_double_targeting_cross_player_not_counted():
    print("\n=== double-targeting: same target across DIFFERENT players is not a collision ===")
    targets, buckets, etas, launch, redundant = _empty()
    # Player 0 and player 1 both launch at target 5 — that is NOT double-targeting
    # (different players); each is a unique launch within its own player.
    targets = targets.at[0, 0].set(5).at[1, 0].set(5)
    launch = launch.at[0, 0].set(True).at[1, 0].set(True)
    extra, bucketed, exact, cross, total = compute_double_targeting(
        targets, buckets, etas, launch, redundant)
    check("same_target_extra == 0.0 (cross-player overlap ignored)",
          abs(float(extra)) < 1e-6, f"got {float(extra)}")
    check("same_window_bucketed == 0.0 (same bucket, but different players)",
          abs(float(bucketed)) < 1e-6, f"got {float(bucketed)}")
    check("same_window_exact == 0.0 (same ETA, but different players)",
          abs(float(exact)) < 1e-6, f"got {float(exact)}")
    check("total == 2.0", abs(float(total) - 2.0) < 1e-6, f"got {float(total)}")


def test_double_targeting_no_launches():
    print("\n=== double-targeting: no launches -> zero extra, zero total ===")
    targets, buckets, etas, launch, redundant = _empty()
    extra, bucketed, exact, cross, total = compute_double_targeting(
        targets, buckets, etas, launch, redundant)
    check("all five counters == 0.0",
          all(abs(float(v)) < 1e-6 for v in (extra, bucketed, exact, cross, total)),
          f"extra={float(extra)}, bucketed={float(bucketed)}, exact={float(exact)}, "
          f"cross={float(cross)}, total={float(total)}")


def test_double_targeting_cross_step():
    print("\n=== double-targeting: cross-step redundancy is counted separately ===")
    targets, buckets, etas, launch, redundant = _empty()
    # Two launches at DIFFERENT targets -> no same-step duplicate, but the second
    # one is aimed at a target already covered by a fleet in flight.
    targets = targets.at[0, 0].set(5).at[0, 1].set(7)
    launch = launch.at[0, 0].set(True).at[0, 1].set(True)
    redundant = redundant.at[0, 1].set(True)
    extra, bucketed, exact, cross, total = compute_double_targeting(
        targets, buckets, etas, launch, redundant)
    check("same_target_extra == 0 (distinct targets)", abs(float(extra)) < 1e-6,
          f"got {float(extra)}")
    check("same_window_bucketed == 0 (distinct targets)", abs(float(bucketed)) < 1e-6,
          f"got {float(bucketed)}")
    check("same_window_exact == 0 (distinct targets, despite identical ETAs)",
          abs(float(exact)) < 1e-6, f"got {float(exact)}")
    check("cross-step extra == 1", abs(float(cross) - 1.0) < 1e-6, f"got {float(cross)}")
    check("total == 2", abs(float(total) - 2.0) < 1e-6, f"got {float(total)}")

    # A redundant flag on a planet that did NOT launch must not be counted.
    *_, cross_noop, _ = compute_double_targeting(
        targets, buckets, etas, launch, jnp.zeros_like(redundant).at[0, 9].set(True)
    )
    check("redundant_inbound on a non-launching planet is ignored",
          abs(float(cross_noop)) < 1e-6, f"got {float(cross_noop)}")


def _three_at_one_target(eta_a, eta_b, eta_c):
    """Player 0, planets 0/1/2 all launch at target 5 with the given ETAs.
    Returns (same_target, bucketed, exact, total)."""
    targets, buckets, etas, launch, redundant = _empty()
    targets = targets.at[0, 0].set(5).at[0, 1].set(5).at[0, 2].set(5)
    launch = launch.at[0, 0].set(True).at[0, 1].set(True).at[0, 2].set(True)
    etas, buckets = _set_etas(etas, buckets, 0, {0: eta_a, 1: eta_b, 2: eta_c})
    extra, bucketed, exact, _, total = compute_double_targeting(
        targets, buckets, etas, launch, redundant)
    return float(extra), float(bucketed), float(exact), float(total)


def test_double_targeting_bucket_split():
    print("\n=== double-targeting: same target, genuinely SEQUENCED arrival is not overkill ===")
    # Three fleets at target 5: two co-arrive at eta 4, the third lands at eta 28.
    # The undivided count sees a 3-fleet pile-up (2 wasted); both window counters
    # see only the real co-arriving pair. The gap is the sequenced assault the
    # bucketed ledger deliberately permits.
    extra, bucketed, exact, total = _three_at_one_target(4.0, 4.0, 28.0)
    check("same_target_extra == 2.0 (undivided: 3 fleets on one target)",
          abs(extra - 2.0) < 1e-6, f"got {extra}")
    check("same_window_bucketed == 1.0 (the eta-4 pair shares bucket 0)",
          abs(bucketed - 1.0) < 1e-6, f"got {bucketed}")
    check("same_window_exact == 1.0 (|4-28| = 24 > window, so no third pairing)",
          abs(exact - 1.0) < 1e-6, f"got {exact}")
    check("both window counters are STRICTLY below the undivided count",
          bucketed < extra and exact < extra,
          f"bucketed={bucketed}, exact={exact}, target={extra}")
    check("total == 3.0", abs(total - 3.0) < 1e-6, f"got {total}")

    # NEG CONTROL: stagger all three well apart -> no co-arrival at all, so BOTH
    # window counters go to zero while same_target holds at 2.
    extra_s, bucketed_s, exact_s, _ = _three_at_one_target(1.0, 20.0, 39.0)
    check("NEG CONTROL: fully staggered arrivals -> both window counters == 0",
          abs(bucketed_s) < 1e-6 and abs(exact_s) < 1e-6,
          f"bucketed={bucketed_s}, exact={exact_s}")
    check("NEG CONTROL: same_target_extra unchanged at 2.0",
          abs(extra_s - 2.0) < 1e-6, f"got {extra_s}")


def test_double_targeting_straddle():
    print("\n=== double-targeting: a bucket-edge straddle is invisible to the ledger ===")
    print("    This is the case the whole exact/bucketed split exists for: two")
    print("    fleets 2 steps apart that the ledger cannot see because they fall")
    print("    on opposite sides of a fixed bucket edge.")
    # eta 7 and 9 -> buckets 0 and 1 at CLAIM_BUCKET_WIDTH=8, yet |7-9| = 2, far
    # inside the +-8 window. Real overkill; structurally unsuppressable.
    targets, buckets, etas, launch, redundant = _empty()
    targets = targets.at[0, 0].set(5).at[0, 1].set(5)
    launch = launch.at[0, 0].set(True).at[0, 1].set(True)
    etas, buckets = _set_etas(etas, buckets, 0, {0: 7.0, 1: 9.0})
    extra, bucketed, exact, _, total = compute_double_targeting(
        targets, buckets, etas, launch, redundant)
    check("VACUITY GUARD: the two ETAs really do land in different buckets",
          int(buckets[0, 0]) != int(buckets[0, 1]),
          f"buckets={int(buckets[0, 0])}, {int(buckets[0, 1])}")
    check("same_window_bucketed == 0 (the ledger is blind to this)",
          abs(float(bucketed)) < 1e-6, f"got {float(bucketed)}")
    check("same_window_exact == 1.0 (the metric sees it)",
          abs(float(exact) - 1.0) < 1e-6, f"got {float(exact)}")
    check("leakage (exact - bucketed) == 1.0", abs(float(exact) - float(bucketed) - 1.0) < 1e-6,
          f"got {float(exact) - float(bucketed)}")
    check("same_target_extra == 1.0", abs(float(extra) - 1.0) < 1e-6, f"got {float(extra)}")
    check("total == 2.0", abs(float(total) - 2.0) < 1e-6, f"got {float(total)}")


def test_double_targeting_nontransitive():
    print("\n=== double-targeting: exact co-arrival is a CHAIN, not a clique ===")
    print("    |eta_i - eta_j| <= h is not transitive, so sum(1 - 1/c) does NOT")
    print("    telescope to c-1. This pins the documented 5/3 so nobody 'fixes'")
    print("    it into an integer later.")
    # ETAs 0/8/16 with h=8: pairs (0,8) and (8,16) hold, (0,16) does not.
    # Rows see c = 2, 3, 2 -> (1 - 1/2) + (1 - 1/3) + (1 - 1/2) = 5/3.
    extra, bucketed, exact, total = _three_at_one_target(
        0.0, float(ARRIVAL_WINDOW_HALF), float(2 * ARRIVAL_WINDOW_HALF))
    check("same_target_extra == 2.0 (target equality IS transitive)",
          abs(extra - 2.0) < 1e-6, f"got {extra}")
    check("same_window_exact == 5/3 (chain, not clique)",
          abs(exact - 5.0 / 3.0) < 1e-5, f"got {exact:.6f}, expected {5.0/3.0:.6f}")
    check("same_window_exact is NOT an integer -> it is a soft overlap score",
          abs(exact - round(exact)) > 1e-3, f"got {exact}")
    check("same_window_bucketed == 0 (three distinct buckets)",
          abs(bucketed) < 1e-6, f"got {bucketed}")
    check("total == 3.0", abs(total - 3.0) < 1e-6, f"got {total}")


def test_double_targeting_monotonicity():
    print("\n=== double-targeting: bucketed <= exact <= same_target on random configs ===")
    print("    Ties CLAIM_BUCKET_WIDTH to ARRIVAL_WINDOW_HALF: same-bucket implies")
    print("    |d_eta| <= WIDTH-1, so the bucketed pair mask is a SUBSET of the")
    print("    exact one only while WIDTH-1 <= ARRIVAL_WINDOW_HALF. Widening the")
    print("    bucket past that silently inverts the leakage number, and this is")
    print("    the check that catches it.")
    check("PRECONDITION: CLAIM_BUCKET_WIDTH - 1 <= ARRIVAL_WINDOW_HALF",
          CLAIM_BUCKET_WIDTH - 1 <= ARRIVAL_WINDOW_HALF,
          f"width={CLAIM_BUCKET_WIDTH}, half={ARRIVAL_WINDOW_HALF}")

    N = 512
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    shape = (N, MAX_AGENTS, MAX_PLANETS)
    # Only 6 distinct targets, so collisions are common rather than rare.
    targets = jax.random.randint(keys[0], shape, 0, 6)
    etas = jax.random.uniform(keys[1], shape, minval=0.0, maxval=40.0)
    # Buckets MUST be derived from the ETAs, not drawn independently — the subset
    # property is a statement about a consistent pair, not about any two arrays.
    buckets = claim_bucket(etas).astype(jnp.int32)
    launch = jax.random.bernoulli(keys[2], 0.5, shape)
    redundant = jax.random.bernoulli(keys[3], 0.2, shape)

    extra, bucketed, exact, _, total = jax.vmap(compute_double_targeting)(
        targets, buckets, etas, launch, redundant)
    check("VACUITY GUARD: configs actually produce shared targets",
          float(jnp.min(jnp.max(extra))) > 0.0 and float(jnp.mean(extra)) > 1.0,
          f"mean same_target_extra={float(jnp.mean(extra)):.3f}")
    check(f"bucketed <= exact on all {N} configs",
          bool(jnp.all(bucketed <= exact + 1e-5)),
          f"worst violation {float(jnp.max(bucketed - exact)):.6f}")
    check(f"exact <= same_target on all {N} configs",
          bool(jnp.all(exact <= extra + 1e-5)),
          f"worst violation {float(jnp.max(exact - extra)):.6f}")
    check("counters never exceed total_launches",
          bool(jnp.all(extra <= total + 1e-5)),
          f"worst violation {float(jnp.max(extra - total)):.6f}")
    print(f"    mean over {N} configs: same_target={float(jnp.mean(extra)):.3f}  "
          f"bucketed={float(jnp.mean(bucketed)):.3f}  exact={float(jnp.mean(exact)):.3f}  "
          f"max leakage={float(jnp.max(exact - bucketed)):.4f}")


def test_termination_elimination_early():
    print("\n=== termination: early elimination reports frac_left ===")
    terminated_f, elim_f, elim_frac = compute_termination_stats(
        jnp.bool_(True), jnp.bool_(True), jnp.int32(100), jnp.int32(500)
    )
    check("terminated_f == 1", abs(float(terminated_f) - 1.0) < 1e-6)
    check("elim_f == 1", abs(float(elim_f) - 1.0) < 1e-6)
    check("elim_frac_left == 0.8 (400/500 clock left)",
          abs(float(elim_frac) - 0.8) < 1e-6, f"got {float(elim_frac)}")


def test_termination_timeout_not_elim():
    print("\n=== termination: timeout end is not an elimination ===")
    terminated_f, elim_f, elim_frac = compute_termination_stats(
        jnp.bool_(True), jnp.bool_(False), jnp.int32(500), jnp.int32(500)
    )
    check("terminated_f == 1", abs(float(terminated_f) - 1.0) < 1e-6)
    check("elim_f == 0", abs(float(elim_f)) < 1e-6)
    check("elim_frac_left == 0 (not an elimination)", abs(float(elim_frac)) < 1e-6)


def test_termination_ongoing():
    print("\n=== termination: mid-episode step contributes nothing ===")
    terminated_f, elim_f, elim_frac = compute_termination_stats(
        jnp.bool_(False), jnp.bool_(False), jnp.int32(42), jnp.int32(500)
    )
    check("all three are 0 on a non-terminal step",
          abs(float(terminated_f)) < 1e-6 and abs(float(elim_f)) < 1e-6
          and abs(float(elim_frac)) < 1e-6)


if __name__ == "__main__":
    test_double_targeting_two_on_one()
    test_double_targeting_three_on_one()
    test_double_targeting_cross_player_not_counted()
    test_double_targeting_no_launches()
    test_double_targeting_cross_step()
    test_double_targeting_bucket_split()
    test_double_targeting_straddle()
    test_double_targeting_nontransitive()
    test_double_targeting_monotonicity()
    test_termination_elimination_early()
    test_termination_timeout_not_elim()
    test_termination_ongoing()

    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} check(s) FAILED."))
    sys.exit(1 if _n_fail else 0)
