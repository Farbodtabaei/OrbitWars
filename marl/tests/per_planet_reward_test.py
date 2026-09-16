"""The per-planet reward must be a DECOMPOSITION of the team reward, not a
parallel invention. Every check is a closure or semantics check against the
existing scalar reward, which stays the single definition of what a step was worth.

Two invariants matter:
  CLOSURE   sum over planets + shared_remainder == the scalar term (all but step penalty)
  LOCALITY  every non-zero lands on a planet the player owned at prev_state, i.e. on an
            agent that actually acted. Mass landing anywhere else is silently discarded
            by the training-side agent mask, which would break closure downstream.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from engine.orbit_wars_jax import init_game_state_jax, MAX_ACTIONS_PER_PLAYER
from training.attribution import step_with_arrivals
from training.reward import (
    compute_reward_terms, compute_per_planet_reward_terms, is_elimination_terminal,
    REWARD_TERM_KEYS,
)
from training.config import (
    MAX_AGENTS, MAX_PLANETS, MAX_FLEETS, MAX_STEPS, STEP_PENALTY,
    DENIAL_COEF, PLANET_COUNT_COEF, TERMINAL_ELIMINATION_WIN_REWARD, EARLY_WIN_COEF,
    TERMINAL_LOSS_REWARD,
)

PASS, FAIL = "PASS", "FAIL"
_n_fail = 0
ATTR_KEYS = tuple(k for k in REWARD_TERM_KEYS if k != "r_step_penalty")
NOOP = jnp.full((MAX_AGENTS, MAX_ACTIONS_PER_PLAYER, 3), -1.0)
T, F = jnp.bool_(True), jnp.bool_(False)


def check(name, cond, detail=""):
    global _n_fail
    ok = bool(cond)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


def random_actions(key, state, num_agents):
    acts = NOOP
    for pid in range(num_agents):
        mine = (state.planets[:, 1] == float(pid)) & state.planet_mask & (state.planets[:, 5] >= 4.0)
        idx = jnp.where(mine, jnp.arange(MAX_PLANETS), -1)
        idx = idx[idx >= 0]
        for slot in range(min(4, int(idx.shape[0]))):
            key, k1, k2 = jax.random.split(key, 3)
            p = int(idx[slot])
            acts = acts.at[pid, slot, 0].set(float(state.planets[p, 0]))
            acts = acts.at[pid, slot, 1].set(float(jax.random.uniform(k1) * 2 * jnp.pi))
            acts = acts.at[pid, slot, 2].set(
                float(jnp.maximum(2.0, state.planets[p, 5] * jax.random.uniform(k2)))
            )
    return acts, key


def test_closure_on_real_rollouts():
    print("\n=== Per-planet terms sum back to the scalar terms (real rollouts) ===")
    num_agents = 2
    worst_total, worst_per_term, worst_key = 0.0, 0.0, ""
    worst_offagent, offagent_key = 0.0, ""
    n_captures, n_steps, n_rem = 0, 0, 0

    for seed in (0, 5, 11):
        key = jax.random.PRNGKey(seed)
        state = init_game_state_jax(key, num_agents, MAX_STEPS, 4.0)
        for _ in range(80):
            key, akey, skey = jax.random.split(key, 3)
            acts, key = random_actions(akey, state, num_agents)
            new_state, _, engine_term, arrivals = step_with_arrivals(state, acts, skey)
            elim = is_elimination_terminal(new_state, num_agents)
            term = engine_term | elim | (new_state.step >= new_state.episode_steps)

            for pid in range(num_agents):
                p, na = jnp.int32(pid), jnp.int32(num_agents)
                scalar = compute_reward_terms(state, new_state, p, na, term, elim)
                per, rem = compute_per_planet_reward_terms(
                    state, new_state, p, na, term, elim, arrivals
                )
                if float(rem) != 0.0:
                    n_rem += 1

                lhs = sum(float(jnp.sum(per[k])) for k in ATTR_KEYS) + float(rem)
                rhs = sum(float(scalar[k]) for k in ATTR_KEYS)
                worst_total = max(worst_total, abs(lhs - rhs))

                if float(rem) == 0.0:
                    for k in ATTR_KEYS:
                        e = abs(float(jnp.sum(per[k])) - float(scalar[k]))
                        if e > worst_per_term:
                            worst_per_term, worst_key = e, k

                mine_prev = (state.planets[:, 1] == float(pid)) & state.planet_mask
                for k in REWARD_TERM_KEYS:
                    off = float(jnp.sum(jnp.abs(jnp.where(mine_prev, 0.0, per[k]))))
                    if off > worst_offagent:
                        worst_offagent, offagent_key = off, k

                expect_sp = -STEP_PENALTY * float(jnp.sum(mine_prev))
                assert abs(float(jnp.sum(per["r_step_penalty"])) - expect_sp) < 1e-6

            n_captures += int(
                jnp.sum((state.planets[:, 1] != new_state.planets[:, 1]) & new_state.planet_mask)
            )
            n_steps += 1
            state = new_state
            if bool(term):
                break

    check("aggregate closure holds across all steps/players",
          worst_total < 2e-3, f"max abs error {worst_total:.3e}")
    check("every individual term closes when remainder is 0",
          worst_per_term < 2e-3, f"worst term {worst_key} err {worst_per_term:.3e}")
    check("nothing lands on a planet the player did not own at prev_state",
          worst_offagent < 1e-6, f"worst term {offagent_key} leaked {worst_offagent:.6f}")
    check("the rollouts actually contained captures (test is not vacuous)",
          n_captures > 0, f"only {n_captures} ownership changes")
    print(f"       [info] {n_steps} steps, {n_captures} ownership changes, "
          f"{n_rem} player-steps with a nonzero remainder")


def _board(owners, seed=2):
    """Real board with ownership set from scratch: every planet not named is neutral,
    so nothing the generator happened to place can perturb an equal split."""
    state = init_game_state_jax(jax.random.PRNGKey(seed), 2, MAX_STEPS, 4.0)
    owner = jnp.full((MAX_PLANETS,), -1.0)
    for idx, o in owners.items():
        owner = owner.at[idx].set(float(o))
    return state._replace(planets=state.planets.at[:, 1].set(owner))


def _arrivals(pairs, target):
    """pairs: (source_planet_index, ships) delivered to `target` by player 0."""
    am = jnp.zeros((MAX_PLANETS, MAX_FLEETS), bool)
    fleets = jnp.zeros((MAX_FLEETS, 8))
    for f, (src, ships) in enumerate(pairs):
        am = am.at[target, f].set(True)
        fleets = fleets.at[f, 1].set(0.0)
        fleets = fleets.at[f, 5].set(float(src))
        fleets = fleets.at[f, 6].set(float(ships))
    return am, fleets


def test_capture_credits_the_source_not_the_target():
    print("\n=== A capture credits the attacking sources, split by ships ===")
    prev = _board({0: 0, 1: 0, 5: 1})
    new = _board({0: 0, 1: 0, 5: 0})
    arrivals = _arrivals([(0, 30.0), (1, 10.0)], target=5)

    per, rem = compute_per_planet_reward_terms(
        prev, new, jnp.int32(0), jnp.int32(2), F, F, arrivals
    )
    d = per["r_denial"]
    check("captured planet itself gets no denial credit", float(d[5]) == 0.0,
          f"planet 5 got {float(d[5]):.4f}")
    check("credit splits 75/25 by ships delivered",
          abs(float(d[0]) - 0.75 * DENIAL_COEF) < 1e-5
          and abs(float(d[1]) - 0.25 * DENIAL_COEF) < 1e-5,
          f"got {float(d[0]):.4f} / {float(d[1]):.4f}")
    check("planet_count credit also lands on the sources",
          abs(float(jnp.sum(per['r_planet_count'])) - PLANET_COUNT_COEF) < 1e-5,
          f"sum {float(jnp.sum(per['r_planet_count'])):.4f}")
    check("nothing leaked to the shared remainder", float(rem) == 0.0, f"rem {float(rem):.4f}")

    # A source the player no longer owns cannot hold credit: it goes to the remainder.
    prev_l = _board({0: 0, 1: 0, 5: 1})
    new_l = _board({0: 1, 1: 0, 5: 0})   # source 0 fell in the same step it captured 5
    per_l, rem_l = compute_per_planet_reward_terms(
        prev_l, new_l, jnp.int32(0), jnp.int32(2), F, F, _arrivals([(0, 30.0)], target=5)
    )
    check("credit from a source lost this step goes to the shared remainder",
          float(jnp.sum(per_l["r_denial"])) == 0.0 and float(rem_l) != 0.0,
          f"denial {float(jnp.sum(per_l['r_denial'])):.4f}, rem {float(rem_l):.4f}")


def test_terminal_branches():
    print("\n=== Terminal bonus attribution, per branch ===")
    two = jnp.int32(2)

    # elimination WIN: two of my planets mass on the enemy's last planet
    prev = _board({0: 0, 1: 0, 5: 1})
    new = _board({0: 0, 1: 0, 5: 0})
    arrivals = _arrivals([(0, 30.0), (1, 10.0)], target=5)
    per, rem = compute_per_planet_reward_terms(prev, new, jnp.int32(0), two, T, T, arrivals)
    frac_left = 1.0 - float(new.step) / float(new.episode_steps)
    expected = TERMINAL_ELIMINATION_WIN_REWARD + EARLY_WIN_COEF * frac_left
    rt = per["r_terminal"]
    check("elimination bonus goes to the finishing sources, not the taken planet",
          float(rt[5]) == 0.0 and float(rt[0]) > 0.0 and float(rt[1]) > 0.0,
          f"planet5={float(rt[5]):.3f} p0={float(rt[0]):.3f} p1={float(rt[1]):.3f}")
    check("elimination bonus splits 75/25 across the massing sources",
          abs(float(rt[0]) - 0.75 * expected) < 1e-3
          and abs(float(rt[1]) - 0.25 * expected) < 1e-3,
          f"got {float(rt[0]):.3f}/{float(rt[1]):.3f}, expected {expected:.3f} split")
    check("elimination bonus total is preserved",
          abs(float(jnp.sum(rt)) - expected) < 1e-3,
          f"{float(jnp.sum(rt)):.3f} vs {expected:.3f}")

    # elimination LOSS: I own nothing after this step; the planets that fell take it
    prev_l = _board({0: 0, 1: 0, 5: 1})
    new_l = _board({0: 1, 1: 1, 5: 1})
    per_l, rem_l = compute_per_planet_reward_terms(
        prev_l, new_l, jnp.int32(0), two, T, T, _arrivals([], target=5)
    )
    rt_l = per_l["r_terminal"]
    check("elimination loss is booked to the planets that just fell",
          abs(float(rt_l[0]) - TERMINAL_LOSS_REWARD / 2.0) < 1e-4
          and abs(float(rt_l[1]) - TERMINAL_LOSS_REWARD / 2.0) < 1e-4,
          f"p0={float(rt_l[0]):.3f} p1={float(rt_l[1]):.3f}")
    check("elimination loss total is preserved",
          abs(float(jnp.sum(rt_l)) + float(rem_l) - TERMINAL_LOSS_REWARD) < 1e-4)

    # TIMEOUT: equal split over planets still held
    board_t = _board({0: 0, 1: 0, 2: 0, 5: 1})
    per_t, rem_t = compute_per_planet_reward_terms(
        board_t, board_t, jnp.int32(0), two, T, F, _arrivals([], target=5)
    )
    rt_t = per_t["r_terminal"]
    held_vals = [float(rt_t[j]) for j in (0, 1, 2)]
    check("timeout bonus splits equally over held planets",
          max(held_vals) - min(held_vals) < 1e-6
          and abs(float(jnp.sum(rt_t)) - 3 * held_vals[0]) < 1e-5,
          f"{held_vals}, total {float(jnp.sum(rt_t)):.4f}")
    check("timeout bonus does not reach planets we do not own",
          float(rt_t[5]) == 0.0 and float(rt_t[7]) == 0.0)


def test_launch_is_per_planet_neutral():
    print("\n=== Launching is reward-neutral per planet, as it is for the team ===")
    num_agents = 2
    key = jax.random.PRNGKey(4)
    state = init_game_state_jax(key, num_agents, MAX_STEPS, 4.0)
    for _ in range(6):   # let garrisons build up
        key, skey = jax.random.split(key)
        state, _, _, _ = step_with_arrivals(state, NOOP, skey)

    src = int(jnp.where((state.planets[:, 1] == 0.0) & state.planet_mask)[0][0])
    tested = 0
    for angle in (0.0, 0.7, 1.6, 2.9, 4.2, 5.5):
        acts = NOOP.at[0, 0, 0].set(float(state.planets[src, 0]))
        acts = acts.at[0, 0, 1].set(angle)
        acts = acts.at[0, 0, 2].set(float(jnp.maximum(2.0, state.planets[src, 5] * 0.5)))
        key, skey = jax.random.split(key)
        new_state, _, _, arrivals = step_with_arrivals(state, acts, skey)
        # Only a clean launch isolates neutrality: nothing may arrive or be swept.
        if int(jnp.sum(new_state.fleet_mask)) != 1 or bool(jnp.any(arrivals[0])):
            continue
        per, _ = compute_per_planet_reward_terms(
            state, new_state, jnp.int32(0), jnp.int32(num_agents), F, F, arrivals
        )
        tested += 1
        check(f"launching planet's ship-event reward is ~0 (angle {angle})",
              abs(float(per["r_ship_events"][src])) < 1e-5,
              f"got {float(per['r_ship_events'][src]):.6f}")
        break
    check("found a clean launch to test", tested > 0, "every launch arrived or was swept")


if __name__ == "__main__":
    test_closure_on_real_rollouts()
    test_capture_credits_the_source_not_the_target()
    test_terminal_branches()
    test_launch_is_per_planet_neutral()
    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} CHECK(S) FAILED."))
    sys.exit(1 if _n_fail else 0)
