"""
Regression test: confirms compute_reinforcement_credit's penalty/bonus is
ACTUALLY applied inside compute_player_reward — this exact class of bug
(a correctly-written function that never gets called due to a dead gate
or wrong call signature) is exactly what this test is designed to catch.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax.numpy as jnp
from typing import NamedTuple

from training.config import MAX_PLANETS, MAX_FLEETS, MAX_COMETS, MAX_COMET_PATH_LENGTH, REINFORCEMENT_WASTE_PENALTY_COEF, SHIP_VALUE_NORM
from training.reward import compute_player_reward, compute_reinforcement_credit

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"


def check(name, condition, detail=""):
    status = PASS if condition else FAIL
    print(f"[{status}] {name}" + (f" — {detail}" if detail and not condition else ""))
    return bool(condition)




NUM_SYM = 4
MAX_COMET_PATH_LENGTH = 33  # match your real config

class FakeState(NamedTuple):
    planets: jnp.ndarray
    planet_mask: jnp.ndarray
    fleets: jnp.ndarray
    fleet_mask: jnp.ndarray
    angular_velocity: jnp.ndarray
    comet_paths: jnp.ndarray
    comet_path_indices: jnp.ndarray
    comet_active: jnp.ndarray

def make_state(owners, ships, productions, fleet_owners=(), fleet_ships=()):
    # --- planets: pad to MAX_PLANETS ---
    planets = jnp.zeros((MAX_PLANETS, 7), dtype=jnp.float32)
    n = len(owners)
    planets = planets.at[:n, 0].set(jnp.arange(n, dtype=jnp.float32))
    planets = planets.at[:n, 1].set(jnp.array(owners, dtype=jnp.float32))
    planets = planets.at[:n, 5].set(jnp.array(ships, dtype=jnp.float32))
    planets = planets.at[:n, 6].set(jnp.array(productions, dtype=jnp.float32))
    planet_mask = jnp.zeros(MAX_PLANETS, dtype=bool).at[:n].set(True)

    # --- fleets: pad to MAX_FLEETS ---
    fleets = jnp.zeros((MAX_FLEETS, 7), dtype=jnp.float32)
    fleet_mask = jnp.zeros(MAX_FLEETS, dtype=bool)
    for i, (fo, fs) in enumerate(zip(fleet_owners, fleet_ships)):
        fleets = fleets.at[i, 1].set(float(fo))
        fleets = fleets.at[i, 6].set(float(fs))
        fleet_mask = fleet_mask.at[i].set(True)

    # comets already match MAX_COMETS / MAX_COMET_PATH_LENGTH
    return FakeState(
        planets=planets,
        planet_mask=planet_mask,
        fleets=fleets,
        fleet_mask=fleet_mask,
        angular_velocity=jnp.float32(0.03),
        comet_paths=jnp.zeros((MAX_COMETS, NUM_SYM, MAX_COMET_PATH_LENGTH, 2), dtype=jnp.float32),
        comet_path_indices=jnp.full((MAX_COMETS,), -1, dtype=jnp.int32),
        comet_active=jnp.zeros((MAX_COMETS,), dtype=bool),
    )


def test_reinforcement_credit_directly():
    print("\n=== compute_reinforcement_credit — direct check ===")
    player0 = jnp.int32(0)

    # planet 1 (mine) has an ENEMY fleet (owner=1) actually en route toward
    # it — positioned near planet 1, angled toward it, giving
    # predict_all_fleet_arrivals a genuine incoming-threat signal.
    prev_threatened = make_state(
        owners=[0, 0, 1, -1, -1, -1], ships=[50, 10, 30, 5, 5, 5],
        productions=[2, 2, 2, 0, 0, 0],
    )
    # manually place an enemy fleet heading toward planet 1's position
    p1_x, p1_y = float(prev_threatened.planets[1, 2]), float(prev_threatened.planets[1, 3])
    fleets = prev_threatened.fleets.at[0].set(
        jnp.array([99., 1., p1_x - 5.0, p1_y, 0.0, 2., 40.])  # owner=1, near p1, moving toward it (angle=0 => +x)
    )
    fleet_mask = prev_threatened.fleet_mask.at[0].set(True)
    prev_threatened = prev_threatened._replace(fleets=fleets, fleet_mask=fleet_mask)

    new_threatened = prev_threatened._replace(
        planets=prev_threatened.planets.at[0, 5].set(30.0).at[1, 5].set(30.0)  # +20 ships to planet 1
    )

    credit_threatened = compute_reinforcement_credit(prev_threatened, new_threatened, player0)
    check("threatened same-owner ship gain produces a POSITIVE credit (bonus)",
          float(credit_threatened) > 0.0, f"got {float(credit_threatened)}")

    # Same transfer, but with NO enemy fleet anywhere — genuinely unthreatened
    prev_safe = make_state(owners=[0, 0, -1, -1, -1, -1], ships=[50, 10, 5, 5, 5, 5],
                            productions=[2, 2, 0, 0, 0, 0])
    new_safe = prev_safe._replace(planets=prev_safe.planets.at[0, 5].set(30.0).at[1, 5].set(30.0))

    credit_safe = compute_reinforcement_credit(prev_safe, new_safe, player0)
    check("unthreatened same-owner ship gain produces a NEGATIVE credit (penalty)",
          float(credit_safe) < 0.0, f"got {float(credit_safe)}")


def test_penalty_actually_reaches_total_reward():
    """THE regression test for this exact bug: compares total reward for a
    churn transfer vs. an equivalent no-op, through the FULL
    compute_player_reward path (not compute_reinforcement_credit directly).
    If the gate/call-signature bug is present, this difference will be ~0
    even though compute_reinforcement_credit works correctly in isolation —
    that mismatch IS the bug this test is designed to catch."""
    print("\n=== End-to-end: does the penalty reach compute_player_reward? ===")
    player0 = jnp.int32(0)
    num_agents = jnp.int32(2)
    terminated = jnp.array(False)

    # Scenario A: no-op, nothing changes
    prev_a = make_state(owners=[0, 0, -1, -1, -1, -1], ships=[50, 10, 5, 5, 5, 5],
                         productions=[2, 2, 0, 0, 0, 0])
    new_a = make_state(owners=[0, 0, -1, -1, -1, -1], ships=[50, 10, 5, 5, 5, 5],
                        productions=[2, 2, 0, 0, 0, 0])
    reward_a = compute_player_reward(prev_a, new_a, player0, num_agents, terminated)

    # Scenario B: same-owner transfer INTO an unthreatened planet — the
    # exact churn pattern observed in the replay. Total ship value is
    # IDENTICAL to scenario A's total (50+10=60 both before and after,
    # just redistributed) so ship_delta/planet_delta/prod_delta are all
    # zero in both — the ONLY thing that should differ is the
    # reinforcement penalty.
    prev_b = make_state(owners=[0, 0, -1, -1, -1, -1], ships=[50, 10, 5, 5, 5, 5],
                         productions=[2, 2, 0, 0, 0, 0])
    new_b = make_state(owners=[0, 0, -1, -1, -1, -1], ships=[30, 30, 5, 5, 5, 5],
                        productions=[2, 2, 0, 0, 0, 0])
    reward_b = compute_player_reward(prev_b, new_b, player0, num_agents, terminated)

    diff = float(reward_a) - float(reward_b)  # a should be HIGHER (no penalty) than b

    check("churn transfer reward is LOWER than doing nothing (penalty applied)",
          diff > 1e-6, f"reward_a={float(reward_a):.5f}, reward_b={float(reward_b):.5f}, diff={diff:.6f}")

    expected_penalty = REINFORCEMENT_WASTE_PENALTY_COEF * (20.0 / SHIP_VALUE_NORM)
    check(f"penalty magnitude matches expected ({expected_penalty:.5f})",
          abs(diff - expected_penalty) < 1e-4,
          f"got diff={diff:.6f}, expected {expected_penalty:.6f}")


if __name__ == "__main__":
    test_reinforcement_credit_directly()
    test_penalty_actually_reaches_total_reward()
    print("\nDone. If test 2 fails while test 1 passes, the function works")
    print("but isn't actually wired into compute_player_reward — exactly")
    print("the bug that was just found and fixed.")