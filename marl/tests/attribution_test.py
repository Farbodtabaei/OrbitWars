"""Guards for the per-planet credit attribution.

1. step_with_arrivals must be bit-identical to the engine's step_game. This is
   the only thing standing between us and silent drift, since attribution.py
   re-composes the engine's step order rather than modifying the engine.
2. The arrival matrix must actually explain every fleet that vanished: a fleet
   either arrived somewhere or was destroyed, never neither.
3. Delivered-ships attribution must be exact and conserve ships.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from engine.orbit_wars_jax import init_game_state_jax, step_game, MAX_ACTIONS_PER_PLAYER
from training.attribution import (
    step_with_arrivals, delivered_ships_matrix, capture_credit_fractions,
    scatter_to_sources,
)
from training.config import MAX_AGENTS, MAX_PLANETS, MAX_STEPS

PASS, FAIL = "PASS", "FAIL"
_n_fail = 0


def check(name, cond, detail=""):
    global _n_fail
    ok = bool(cond)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


def random_actions(key, state, num_agents):
    """Launches from planets each player actually owns, so the step does real work."""
    acts = jnp.full((MAX_AGENTS, MAX_ACTIONS_PER_PLAYER, 3), -1.0)
    for pid in range(num_agents):
        owner = state.planets[:, 1]
        mine = (owner == float(pid)) & state.planet_mask & (state.planets[:, 5] >= 4.0)
        idx = jnp.where(mine, jnp.arange(MAX_PLANETS), -1)
        idx = idx[idx >= 0]
        for slot in range(min(3, int(idx.shape[0]))):
            key, k1, k2 = jax.random.split(key, 3)
            p = int(idx[slot])
            acts = acts.at[pid, slot, 0].set(float(state.planets[p, 0]))
            acts = acts.at[pid, slot, 1].set(float(jax.random.uniform(k1) * 2 * jnp.pi))
            acts = acts.at[pid, slot, 2].set(
                float(jnp.maximum(2.0, state.planets[p, 5] * jax.random.uniform(k2)))
            )
    return acts, key


def rollout_both(seed, n_steps=60, num_agents=2):
    """Advance the engine and the recomposed step in lockstep from a shared state."""
    key = jax.random.PRNGKey(seed)
    state = init_game_state_jax(key, num_agents, MAX_STEPS, 4.0)
    max_state_diff = 0.0
    fleets_unexplained = 0
    ship_conservation_err = 0.0

    for t in range(n_steps):
        key, akey, skey = jax.random.split(key, 3)
        acts, key = random_actions(akey, state, num_agents)

        ref_state, ref_r, ref_term, _ = step_game(state, acts, skey)
        new_state, r, term, arrivals = step_with_arrivals(state, acts, skey)

        # 1. bit-identical states
        for a, b in ((ref_state.planets, new_state.planets),
                     (ref_state.fleets, new_state.fleets)):
            max_state_diff = max(max_state_diff, float(jnp.max(jnp.abs(a - b))))
        assert bool(jnp.all(ref_state.fleet_mask == new_state.fleet_mask))
        assert bool(jnp.all(ref_state.planet_mask == new_state.planet_mask))
        assert float(jnp.max(jnp.abs(ref_r - r))) == 0.0
        assert bool(jnp.all(ref_term == term))

        # 2. every fleet that vanished is explained: arrived, or destroyed.
        arrival_matrix, arr_fleets = arrivals
        vanished = state.fleet_mask & (~new_state.fleet_mask)
        arrived = jnp.any(arrival_matrix, axis=0)
        # arrived => vanished (an arriving fleet is always consumed)
        fleets_unexplained += int(jnp.sum(arrived & (~vanished)))

        # 3. ships conserve: delivered per player == ships on arriving fleets
        for pid in range(num_agents):
            d = delivered_ships_matrix(arrivals, jnp.int32(pid))
            mine = (arr_fleets[:, 1] == float(pid))
            direct = jnp.sum(jnp.where(arrived & mine, arr_fleets[:, 6], 0.0))
            ship_conservation_err = max(
                ship_conservation_err, float(jnp.abs(jnp.sum(d) - direct))
            )
        state = new_state
        if bool(term):
            break
    return max_state_diff, fleets_unexplained, ship_conservation_err


def test_step_equivalence():
    print("\n=== Recomposed step is bit-identical to the engine's step_game ===")
    worst_diff, unexplained, ship_err = 0.0, 0, 0.0
    for seed in (0, 1, 7):
        d, u, s = rollout_both(seed)
        worst_diff, unexplained, ship_err = max(worst_diff, d), unexplained + u, max(ship_err, s)
    check("planets/fleets bit-identical across 3 seeds x 60 steps",
          worst_diff == 0.0, f"max abs diff {worst_diff:.3e}")
    check("every arriving fleet is consumed by the engine",
          unexplained == 0, f"{unexplained} arrived but survived")
    check("delivered_ships_matrix conserves arriving ships exactly",
          ship_err == 0.0, f"max abs error {ship_err:.3e}")


def test_credit_fraction_algebra():
    """Enumerate the attribution's domain rather than sampling it."""
    print("\n=== Credit fractions: closure and edge cases ===")
    P = MAX_PLANETS
    delivered = jnp.zeros((P, P))
    # target 5 taken jointly: source 1 sent 30, source 2 sent 10 -> 75% / 25%
    delivered = delivered.at[5, 1].set(30.0).at[5, 2].set(10.0)
    # target 6 taken solo by source 3
    delivered = delivered.at[6, 3].set(12.0)
    # target 7 taken by source 9, which the player no longer owns -> unattributable
    delivered = delivered.at[7, 9].set(50.0)

    eligible = jnp.zeros((P,), bool).at[jnp.array([1, 2, 3])].set(True)
    frac, unattr = capture_credit_fractions(delivered, eligible)

    check("joint capture splits by ships delivered (30/10 -> .75/.25)",
          abs(float(frac[5, 1]) - 0.75) < 1e-6 and abs(float(frac[5, 2]) - 0.25) < 1e-6,
          f"got {float(frac[5,1]):.4f}/{float(frac[5,2]):.4f}")
    check("solo capture gives its source all of it", abs(float(frac[6, 3]) - 1.0) < 1e-6)
    check("capture by a now-lost source is flagged unattributable",
          bool(unattr[7]) and float(jnp.sum(frac[7])) == 0.0)
    check("targets with no arrivals are flagged, not silently zero-credited",
          bool(unattr[0]) and bool(jnp.all(unattr[jnp.array([0, 1, 2, 8])])))

    value = jnp.zeros((P,)).at[5].set(4.0).at[6].set(2.0).at[7].set(8.0)
    per_source, remainder = scatter_to_sources(value, frac, unattr)
    check("scatter closes exactly: sum(per_source) + remainder == sum(value)",
          abs(float(jnp.sum(per_source) + remainder) - float(jnp.sum(value))) < 1e-6,
          f"{float(jnp.sum(per_source)):.6f} + {float(remainder):.6f} vs {float(jnp.sum(value)):.6f}")
    check("the 8.0 from the lost source lands in the shared remainder",
          abs(float(remainder) - 8.0) < 1e-6, f"remainder {float(remainder):.4f}")
    check("joint capture's 4.0 splits 3.0 / 1.0",
          abs(float(per_source[1]) - 3.0) < 1e-6 and abs(float(per_source[2]) - 1.0) < 1e-6)


if __name__ == "__main__":
    test_step_equivalence()
    test_credit_fraction_algebra()
    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} CHECK(S) FAILED."))
    sys.exit(1 if _n_fail else 0)
