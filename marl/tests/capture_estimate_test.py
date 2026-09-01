"""
Regression test: CAPTURE sizing must account for target growth during
flight, not just the target's current garrison. This directly tests the
fix for the undersized-capture-failure bug.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp
from typing import NamedTuple

from training.rollout import resolve_ship_count, estimate_travel_steps_conservative
from training.config import SHIP_ACTION_CAPTURE

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))
    return bool(condition)


class FakeState(NamedTuple):
    planets: jnp.ndarray
    planet_mask: jnp.ndarray


def make_state(src_pos, tgt_pos, tgt_ships, tgt_production):
    planets = jnp.zeros((2, 7), dtype=jnp.float32)
    planets = planets.at[0, 2].set(src_pos[0]).at[0, 3].set(src_pos[1]).at[0, 5].set(500.0)
    planets = planets.at[1, 2].set(tgt_pos[0]).at[1, 3].set(tgt_pos[1])
    planets = planets.at[1, 5].set(tgt_ships).at[1, 6].set(tgt_production)
    return FakeState(planets=planets, planet_mask=jnp.ones(2, dtype=bool))


def test_capture_sizing_accounts_for_growth():
    print("\n=== CAPTURE sizing accounts for target growth during flight ===")

    # Close target: minimal travel time, minimal projected growth
    close_state = make_state(src_pos=(10., 10.), tgt_pos=(12., 10.), tgt_ships=50.0, tgt_production=5.0)
    close_capture = resolve_ship_count(close_state, 0, 1, jnp.int32(SHIP_ACTION_CAPTURE))

    # Far target, SAME current ships/production: should require MORE ships
    # than the close case, since more growth is projected during the longer flight
    far_state = make_state(src_pos=(10., 10.), tgt_pos=(100., 100.), tgt_ships=50.0, tgt_production=5.0)
    far_capture = resolve_ship_count(far_state, 0, 1, jnp.int32(SHIP_ACTION_CAPTURE))

    check("far target requires strictly MORE ships than close target (growth projected)",
          float(far_capture) > float(close_capture),
          f"close={float(close_capture)}, far={float(far_capture)}")

    # Zero-production target: distance should NOT matter, sizing should be
    # identical regardless of travel time (nothing to project growth for)
    close_noprod = make_state(src_pos=(10., 10.), tgt_pos=(12., 10.), tgt_ships=50.0, tgt_production=0.0)
    far_noprod = make_state(src_pos=(10., 10.), tgt_pos=(100., 100.), tgt_ships=50.0, tgt_production=0.0)
    close_np_capture = resolve_ship_count(close_noprod, 0, 1, jnp.int32(SHIP_ACTION_CAPTURE))
    far_np_capture = resolve_ship_count(far_noprod, 0, 1, jnp.int32(SHIP_ACTION_CAPTURE))
    check("zero-production target: sizing UNCHANGED regardless of distance",
          float(close_np_capture) == float(far_np_capture),
          f"close={float(close_np_capture)}, far={float(far_np_capture)}")
    check("zero-production sizing equals exactly tgt_ships + 1 (baseline, no growth)",
          float(close_np_capture) == 51.0, f"got {float(close_np_capture)}")

    # Sanity: the far, growing-target capture size should be enough to
    # actually beat the projected garrison at estimated arrival
    est_steps = float(estimate_travel_steps_conservative(far_state, 0, 1))
    projected_garrison = 50.0 + 5.0 * est_steps
    check(f"far capture size ({float(far_capture)}) exceeds projected garrison ({projected_garrison:.1f})",
          float(far_capture) > projected_garrison - 1e-3)


if __name__ == "__main__":
    test_capture_sizing_accounts_for_growth()
    print("\nDone.")