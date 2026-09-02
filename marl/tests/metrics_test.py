"""
Unit tests for the training diagnostic metrics (training/metrics.py). Pure
functions -> no model / env / wandb needed. Follows the marl/tests check()
convention.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp

from training.metrics import compute_double_targeting, compute_termination_stats
from training.config import MAX_AGENTS, MAX_PLANETS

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
    targets = jnp.zeros((MAX_AGENTS, MAX_PLANETS), dtype=jnp.int32)
    launch = jnp.zeros((MAX_AGENTS, MAX_PLANETS), dtype=bool)
    return targets, launch


def test_double_targeting_two_on_one():
    print("\n=== double-targeting: two planets share a target, one is unique ===")
    targets, launch = _empty()
    # Player 0: planets 0,1 -> target 5 (collision); planet 2 -> target 7 (unique).
    targets = targets.at[0, 0].set(5).at[0, 1].set(5).at[0, 2].set(7)
    launch = launch.at[0, 0].set(True).at[0, 1].set(True).at[0, 2].set(True)
    extra, total = compute_double_targeting(targets, launch)
    check("extra == 1.0 (one redundant duplicate on target 5)",
          abs(float(extra) - 1.0) < 1e-6, f"got {float(extra)}")
    check("total == 3.0 launches", abs(float(total) - 3.0) < 1e-6, f"got {float(total)}")


def test_double_targeting_three_on_one():
    print("\n=== double-targeting: three planets pile onto one target ===")
    targets, launch = _empty()
    targets = targets.at[1, 0].set(9).at[1, 1].set(9).at[1, 2].set(9)
    launch = launch.at[1, 0].set(True).at[1, 1].set(True).at[1, 2].set(True)
    extra, total = compute_double_targeting(targets, launch)
    check("extra == 2.0 (c-1 wasted of a 3-fleet pile-up)",
          abs(float(extra) - 2.0) < 1e-6, f"got {float(extra)}")
    check("total == 3.0", abs(float(total) - 3.0) < 1e-6, f"got {float(total)}")


def test_double_targeting_cross_player_not_counted():
    print("\n=== double-targeting: same target across DIFFERENT players is not a collision ===")
    targets, launch = _empty()
    # Player 0 and player 1 both launch at target 5 — that is NOT double-targeting
    # (different players); each is a unique launch within its own player.
    targets = targets.at[0, 0].set(5).at[1, 0].set(5)
    launch = launch.at[0, 0].set(True).at[1, 0].set(True)
    extra, total = compute_double_targeting(targets, launch)
    check("extra == 0.0 (cross-player overlap ignored)",
          abs(float(extra)) < 1e-6, f"got {float(extra)}")
    check("total == 2.0", abs(float(total) - 2.0) < 1e-6, f"got {float(total)}")


def test_double_targeting_no_launches():
    print("\n=== double-targeting: no launches -> zero extra, zero total ===")
    targets, launch = _empty()
    extra, total = compute_double_targeting(targets, launch)
    check("extra == 0.0 and total == 0.0",
          abs(float(extra)) < 1e-6 and abs(float(total)) < 1e-6,
          f"extra={float(extra)}, total={float(total)}")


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
    test_termination_elimination_early()
    test_termination_timeout_not_elim()
    test_termination_ongoing()

    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} check(s) FAILED."))
    sys.exit(1 if _n_fail else 0)
