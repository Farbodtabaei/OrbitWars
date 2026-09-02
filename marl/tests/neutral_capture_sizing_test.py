"""
Regression test: CAPTURE sizing must NOT project production-growth for
NEUTRAL targets, because neutral planets never produce ships in the engine
(orbit_wars_jax.py: owned_mask = (planets[:,1] != -1); only owned planets
gain production each step).

The bug this catches: projected_capture_ships adds `tgt_production *
est_travel_steps` growth for EVERY target. For an empty, productive neutral
that phantom growth balloons the required send and clamps it to the source's
ENTIRE garrison — to take a planet that will still have 0 ships on arrival.
That over-commit is what trains the policy to avoid free (0-ship) neutrals.

These checks assert the CORRECT (post-fix) behavior, so they FAIL against the
pre-fix code — that failure is the confirmation of the bug.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp
from typing import NamedTuple

from training.rollout import projected_capture_ships, resolve_ship_count
from training.config import SHIP_ACTION_CAPTURE, MAX_PLANETS

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))
    return bool(condition)


class FakeState(NamedTuple):
    planets: jnp.ndarray
    planet_mask: jnp.ndarray


def make_state(src_pos, src_ships, tgt_pos, tgt_owner, tgt_ships, tgt_production):
    """Planet columns: [id, owner, x, y, radius, ships, production].
    Source is planet 0 (owner 0); target is planet 1."""
    planets = jnp.zeros((2, 7), dtype=jnp.float32)
    # source: owner 0
    planets = planets.at[0, 0].set(0.0).at[0, 1].set(0.0)
    planets = planets.at[0, 2].set(src_pos[0]).at[0, 3].set(src_pos[1]).at[0, 5].set(src_ships)
    # target
    planets = planets.at[1, 0].set(1.0).at[1, 1].set(tgt_owner)
    planets = planets.at[1, 2].set(tgt_pos[0]).at[1, 3].set(tgt_pos[1])
    planets = planets.at[1, 5].set(tgt_ships).at[1, 6].set(tgt_production)
    return FakeState(planets=planets, planet_mask=jnp.ones(2, dtype=bool))


# incoming arrays are (MAX_PLANETS,), indexed at tgt_idx inside the helper
ZERO_INCOMING = jnp.zeros(MAX_PLANETS, dtype=jnp.float32)

NEUTRAL = -1.0


def test_neutral_capture_sizing():
    print("\n=== CAPTURE sizing must not add phantom growth for neutral targets ===")

    # --- Empty productive neutral: a free planet. Should cost ~1 ship, since
    # a neutral doesn't grow. Distance/production must not inflate the send. ---
    empty_neutral = make_state(
        src_pos=(50., 50.), src_ships=500.0,
        tgt_pos=(50., 90.), tgt_owner=NEUTRAL, tgt_ships=0.0, tgt_production=5.0,
    )
    size = float(projected_capture_ships(empty_neutral, 0, 1, ZERO_INCOMING, ZERO_INCOMING))
    check("empty productive neutral costs exactly 1 ship (no phantom growth)",
          size == 1.0, f"got {size} (pre-fix returns the whole garrison, 500)")

    # Same through the rollout entry point (resolve_ship_count CAPTURE branch).
    size_rs = float(resolve_ship_count(empty_neutral, 0, 1, jnp.int32(SHIP_ACTION_CAPTURE),
                                        ZERO_INCOMING, ZERO_INCOMING))
    check("resolve_ship_count CAPTURE on empty neutral costs 1 ship",
          size_rs == 1.0, f"got {size_rs}")

    # --- Distance invariance for neutrals: no growth term => same size ---
    near = make_state(src_pos=(50., 50.), src_ships=500.0,
                      tgt_pos=(50., 52.), tgt_owner=NEUTRAL, tgt_ships=0.0, tgt_production=5.0)
    far = make_state(src_pos=(50., 50.), src_ships=500.0,
                     tgt_pos=(50., 100.), tgt_owner=NEUTRAL, tgt_ships=0.0, tgt_production=5.0)
    near_size = float(projected_capture_ships(near, 0, 1, ZERO_INCOMING, ZERO_INCOMING))
    far_size = float(projected_capture_ships(far, 0, 1, ZERO_INCOMING, ZERO_INCOMING))
    check("neutral capture size is distance-invariant (no growth projected)",
          near_size == far_size, f"near={near_size}, far={far_size}")

    # --- Populated neutral: costs current garrison + 1, no growth ---
    pop_neutral = make_state(src_pos=(50., 50.), src_ships=500.0,
                             tgt_pos=(50., 100.), tgt_owner=NEUTRAL, tgt_ships=30.0, tgt_production=5.0)
    pop_size = float(projected_capture_ships(pop_neutral, 0, 1, ZERO_INCOMING, ZERO_INCOMING))
    check("populated neutral costs current garrison + 1 (no growth)",
          pop_size == 31.0, f"got {pop_size}")


def test_enemy_growth_control():
    """Control: OWNED (enemy) targets DO grow during flight, so their capture
    size must still increase with distance. This must keep passing after the
    neutral fix — guards against over-correcting the growth projection away
    for legitimate targets."""
    print("\n=== Control: enemy-target growth projection is preserved ===")

    close_enemy = make_state(src_pos=(10., 10.), src_ships=500.0,
                             tgt_pos=(12., 10.), tgt_owner=1.0, tgt_ships=50.0, tgt_production=5.0)
    far_enemy = make_state(src_pos=(10., 10.), src_ships=500.0,
                           tgt_pos=(100., 100.), tgt_owner=1.0, tgt_ships=50.0, tgt_production=5.0)
    close_size = float(projected_capture_ships(close_enemy, 0, 1, ZERO_INCOMING, ZERO_INCOMING))
    far_size = float(projected_capture_ships(far_enemy, 0, 1, ZERO_INCOMING, ZERO_INCOMING))
    check("enemy target: far requires strictly MORE ships than close (growth kept)",
          far_size > close_size, f"close={close_size}, far={far_size}")


if __name__ == "__main__":
    test_neutral_capture_sizing()
    test_enemy_growth_control()
    print("\nDone. Pre-fix: the neutral checks FAIL (whole garrison / distance-"
          "dependent). Post-fix: all checks PASS.")