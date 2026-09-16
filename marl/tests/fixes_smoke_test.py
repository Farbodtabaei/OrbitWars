"""
SMOKE TEST for the cooperation-fix change set (claim ledger + massing-legal
action space + blended advantage + windowed arrival sizing).

Run this BEFORE spending hours on a training run.

Objectivity rules this file follows (so a green run actually means something):
  * Every check prints its MEASURED VALUE on pass as well as on fail. A check
    that only prints "PASS" can hide a marginal number.
  * Every claim is stated as a falsifiable numeric threshold, never as
    "is finite" alone.
  * NEGATIVE CONTROLS are included: checks that must FAIL if a fix were a
    no-op, and checks that the fix did not over-correct in the other direction.
  * VACUITY GUARDS: the real-state fixtures assert that they actually observed
    active planets and real launches. A test that silently exercises zero
    planets is reported as a FAILURE, not a pass.
  * Sections that cannot be turned into a sound assertion are printed as
    [INFO] and are explicitly NOT counted as passes.

Usage (from marl/ or the repo root):
    python3 marl/tests/fixes_smoke_test.py
"""
import sys
import os
from typing import NamedTuple

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import optax

from engine.orbit_wars_jax import init_game_state_jax, step_game
from physics.forecast import run_discounted_forecast
from physics.physics_masking_jax import arrival_cumulative, HORIZON_STEPS
from models.policy_network import (
    ActorCritic, TRUNK_HIDDEN, mask_target_score, build_pooled_summary,
)
from training.rollout import (
    act_for_player, act_for_all_players, estimate_eta_steps,
    compute_required_to_take, compute_send_sizes,
)
from features.vision import (
    select_visible_targets_all_sources, gather_visible_features,
)
from features.pairwise_features import compute_pairwise_features
from training.mappo import (
    Transition, compute_ship_action_mask, recompute_log_probs_and_value,
    normalize_advantages_masked, ppo_update_step,
)
from training.metrics import compute_double_targeting
from training.config import (
    MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES, MIN_SOURCE_SHIPS,
    SHIP_ACTION_HALF, SHIP_ACTION_ALL, SHIP_ACTION_CAPTURE, SHIP_ACTION_WAIT,
)

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"

NUM_AGENTS_PER_GAME = 2
EPISODE_STEPS = 500
COMET_SPEED = 4.0
# The opening position gives each player ONE planet, so sibling coordination is
# unobservable there. Warm the env up with the policy first.
#
# A FIXED step count is not enough. Since MIN_SOURCE_SHIPS became a real gate the
# early game runs on a cadence -- accumulate to the floor, empty the source,
# sit locked out for ~5 steps -- so whether any launch is legal depends on which
# phase of that cadence you happen to land on. Step 120 lands in a trough and
# every attack is legitimately WAIT, which makes the launch-dependent checks
# vacuous through no fault of the code. So warm until the fixture DEMONSTRABLY
# exercises the paths under test, and fail loudly if that never happens.
WARMUP_MIN_STEPS = 100
WARMUP_MAX_STEPS = 400
# Stop scanning once a state yields this many launches; below it, keep looking for
# a fuller board rather than accepting the first non-vacuous one.
#
# 3 was too few. Since the floor became a LEGALITY condition, a foreign HALF needs
# src >= 2*MIN_SOURCE_SHIPS (floor(src/2) must itself clear the bar), so a thin
# board in the 10-19 band offers only ALL and CAPTURE and the HALF-size check --
# the ONE realized-data falsifier for the deleted round-up, since ALL sends the
# garrison either way -- runs on an empty set. Warm deeper and demand more
# launches so each action under test is actually reachable.
WARMUP_GOOD_LAUNCHES = 6

_n_fail = 0
_n_pass = 0


def check(name, condition, measured=""):
    """Prints the measured value ALWAYS, not just on failure."""
    global _n_fail, _n_pass
    ok = bool(condition)
    if ok:
        _n_pass += 1
    else:
        _n_fail += 1
    status = PASS if ok else FAIL
    print(f"[{status}] {name}" + (f"  ({measured})" if measured else ""))
    return ok


def info(name, measured):
    """A reported number with no sound pass/fail bar. NOT counted as a pass."""
    print(f"[INFO] {name}: {measured}")


# ============================================================
# Fixtures
# ============================================================
def build_model_and_params(rng):
    """Mirrors train.build_model_and_params; kept local so this file never
    imports train.py (which pulls in wandb)."""
    model = ActorCritic()
    h = TRUNK_HIDDEN[-1]
    params = model.init(
        rng,
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES)),
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool),
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool),
        jnp.zeros((2 * NUM_FEATURES,)),
        jnp.zeros((MAX_PLANETS, 2 * h)),
        jnp.zeros((MAX_PLANETS,), dtype=bool),
        jnp.zeros((MAX_PLANETS,), dtype=bool),
        method=model.init_all,
    )
    return model, params


def rollout_one(model, params, state, player, rng):
    """One act_for_player call on a real engine state, plus the state-derived
    quantities the checks need to re-derive requirements independently."""
    instability, loss_risk, _ = run_discounted_forecast(state)
    _, data = act_for_player(
        model, params, state, jnp.int32(player), jnp.int32(NUM_AGENTS_PER_GAME),
        rng, instability, loss_risk,
    )
    return data


def to_transition(data):
    """transition_data carries extra diagnostic keys; keep only Transition
    fields and supply the two the env owns."""
    fields = {k: data[k] for k in Transition._fields if k in data}
    fields["reward"] = jnp.zeros((MAX_PLANETS,))
    fields["done"] = jnp.bool_(False)
    return Transition(**fields)


class FakeState(NamedTuple):
    planets: jnp.ndarray
    planet_mask: jnp.ndarray = None

    @classmethod
    def of(cls, planets):
        return cls(planets, jnp.ones(planets.shape[0], dtype=bool))


def warm_up(model, params, state, rng, probe_rng):
    """Advance the env with the policy itself until the fixture actually exercises
    the paths under test, then stop.

    The opening position gives every player ONE planet, which makes the ratio check
    and the claim ledger nearly vacuous -- a single agent cannot collide with a
    sibling. But "own several planets" is no longer a sufficient target either:
    with MIN_SOURCE_SHIPS enforced, a state can hold five owned planets and still
    have no legal attack because every garrison is below the floor.

    The acceptance condition is the conjunction the checks need:
      * >= 3 active source planets (sibling coordination is observable), and
      * >= 1 real launch under the SAME rng the checks will use.

    Rather than take the FIRST acceptable state, keep scanning and take the one
    with the most launches, stopping early at WARMUP_GOOD_LAUNCHES. One launch
    satisfies the vacuity guards but makes every per-launch number an n=1 anecdote;
    the accumulate/empty cadence means a few more steps usually finds a fuller
    board, and there is no reason to settle for the first hit.

    `probe_rng` must be the rng later passed to rollout_one -- probing with a
    different key would select a state where SOME key launches, which is not the
    claim the checks then make. The cheap state-level predicate gates the expensive
    probe, so this costs ~1 rollout per candidate step rather than one per step."""
    @jax.jit
    def one(state, rng):
        rng, act_rng, step_rng = jax.random.split(rng, 3)
        instability, loss_risk, _ = run_discounted_forecast(state)
        blocks, _ = act_for_all_players(
            model, params, state, jnp.int32(NUM_AGENTS_PER_GAME), act_rng,
            instability, loss_risk,
        )
        next_state, _, _, _ = step_game(state, blocks, step_rng)
        return next_state, rng

    @jax.jit
    def could_launch(state):
        """Necessary (not sufficient) condition for the fixture to exercise the
        whole foreign action space: player 0 owns >= 3 planets, at least one clears
        MIN_SOURCE_SHIPS (so ALL/CAPTURE are legal at a foreign target), and at
        least one clears 2*MIN_SOURCE_SHIPS (so a foreign HALF is legal at all --
        floor(src/2) has to clear the bar on its own now)."""
        mine = (state.planets[:, 1] == 0.0) & state.planet_mask
        garrison = jnp.floor(jnp.where(mine, state.planets[:, 5], 0.0))
        return ((jnp.sum(mine) >= 3)
                & jnp.any(garrison >= MIN_SOURCE_SHIPS)
                & jnp.any(garrison >= 2.0 * MIN_SOURCE_SHIPS))

    best = (0, None, 0)          # (n_launch, state, step)
    for n in range(1, WARMUP_MAX_STEPS + 1):
        state, rng = one(state, rng)
        if n < WARMUP_MIN_STEPS or not bool(could_launch(state)):
            continue
        probe = rollout_one(model, params, state, 0, probe_rng)
        n_launch = int(jnp.sum(probe["can_launch"]))
        if int(jnp.sum(probe["is_active_agent"])) < 3:
            continue
        if n_launch > best[0]:
            best = (n_launch, state, n)
        if n_launch >= WARMUP_GOOD_LAUNCHES:
            break
    if best[1] is None:
        return state, WARMUP_MAX_STEPS, 0
    return best[1], best[2], best[0]


# ============================================================
# A. On-policy ratio invariant  (the check that gates the run)
# ============================================================
def test_ratio_invariant(model, params, state, rng):
    print("\n=== A. PPO ratio == 1 at epoch 0 (autoregressive claim scan) ===")
    print("    The claim scan makes the joint policy autoregressive. If")
    print("    recompute_log_probs_and_value does not replay target_mask /")
    print("    ship_action_mask EXACTLY, every ratio is wrong from step 0 and")
    print("    the whole run is garbage. This is the load-bearing check.")

    data = rollout_one(model, params, state, 0, rng)
    t = to_transition(data)
    new_lp, new_v, entropy = recompute_log_probs_and_value(model, params, t)

    active = data["is_active_agent"]
    n_active = int(jnp.sum(active))
    check("VACUITY GUARD: the fixture exercises >= 3 active planets",
          n_active >= 3, f"n_active={n_active}")
    if n_active == 0:
        return

    diff = jnp.where(active, jnp.abs(new_lp - data["old_log_prob"]), 0.0)
    max_diff = float(jnp.max(diff))
    ratio = jnp.where(active, jnp.exp(new_lp - data["old_log_prob"]), 1.0)
    max_ratio_err = float(jnp.max(jnp.abs(ratio - 1.0)))

    check("max |recomputed - stored| log-prob < 1e-4 on active planets",
          max_diff < 1e-4, f"max_diff={max_diff:.3e}")
    check("max |ratio - 1| < 1e-3 on active planets",
          max_ratio_err < 1e-3, f"max_ratio_err={max_ratio_err:.3e}")

    # Negative control: the stored log-probs must not be trivially zero/uniform,
    # or the check above would pass for a broken policy too.
    lp_spread = float(jnp.max(jnp.where(active, data["old_log_prob"], -jnp.inf))
                      - jnp.min(jnp.where(active, data["old_log_prob"], jnp.inf)))
    check("NEG CONTROL: stored log-probs actually vary across planets "
          "(spread > 0.05, so the match above is non-trivial)",
          lp_spread > 0.05, f"spread={lp_spread:.4f}")

    check("inactive planets carry log_prob exactly 0",
          float(jnp.max(jnp.abs(jnp.where(active, 0.0, data["old_log_prob"])))) == 0.0)
    check("recomputed per-planet value / entropy are all finite",
          bool(jnp.all(jnp.isfinite(new_v)) & jnp.all(jnp.isfinite(entropy))))
    check("recomputed V_i matches the stored V_i on owned planets (ratio's value twin)",
          float(jnp.max(jnp.where(data["is_agent_alive"],
                                  jnp.abs(new_v - data["old_value"]), 0.0))) < 1e-4)
    return data


# ============================================================
# B. Claim-ledger mask coherence
# ============================================================
def test_target_mask_coherence(state, data):
    print("\n=== B. Claim-ledger mask is coherent with what was sampled ===")
    active = data["is_active_agent"]
    tmask = data["target_mask"]
    cmask = data["candidate_mask"]
    smask = data["ship_action_mask"]          # (MAX_PLANETS, NUM_SHIP_ACTIONS) bool
    slot = data["sampled_cand_slot"]

    subset_viol = int(jnp.sum(active[:, None] & tmask & ~cmask))
    check("target_mask is a SUBSET of candidate_mask (never invents a target)",
          subset_viol == 0, f"violations={subset_viol}")

    # No longer conditioned on "has a free target": target_mask falls back to
    # candidate_mask when everything is saturated, so an active planet's mask is
    # never empty and the sampled slot must lie inside it unconditionally.
    picked_in_mask = jnp.take_along_axis(tmask, slot[:, None], axis=1).squeeze(-1)
    bad_pick = int(jnp.sum(active & ~picked_in_mask))
    check("every active planet sampled a slot INSIDE its target_mask "
          "(no finfo.min leakage through categorical)",
          bad_pick == 0, f"violations={bad_pick}")

    # THE REPLAY INVARIANT FOR THE SHIP HEAD. ship_action_mask is stored rather
    # than recomputed precisely because PPO cannot rebuild it (legality depends on
    # the send sizes, hence on the ledger gap at this planet's position in the
    # garrison ordering). So "the stored mask permits the stored action" is the
    # only thing standing between a mis-stored mask and a silently off-policy
    # ratio -- section A would still pass, because it replays the same wrong mask.
    picked_legal = jnp.take_along_axis(
        smask, data["ship_action"][:, None].astype(jnp.int32), axis=1
    ).squeeze(-1)
    n_illegal_action = int(jnp.sum(active & ~picked_legal))
    check("every sampled ship action is LEGAL under the stored ship_action_mask",
          n_illegal_action == 0,
          f"violations={n_illegal_action} of {int(jnp.sum(active))} active planets")
    check("WAIT is legal on every active planet (no row can be fully masked)",
          int(jnp.sum(active & ~smask[:, SHIP_ACTION_WAIT])) == 0)

    # A planet with no legal non-WAIT action must have taken WAIT. Two causes now
    # reach this state and they are different mechanisms: the LEDGER (every
    # reachable target is already covered by siblings or by fleets in flight) and
    # SIZE LEGALITY (no send this source can make clears MIN_SOURCE_SHIPS at a
    # foreign target). The old has_free_target conflated them in one stored bit;
    # the realized mask records the outcome, and the garrison attributes the cause.
    forced = active & ~jnp.any(smask[:, :SHIP_ACTION_WAIT], axis=1)
    n_forced = int(jnp.sum(forced))
    non_wait = int(jnp.sum(forced & (data["ship_action"] != SHIP_ACTION_WAIT)))
    check("a planet with only WAIT legal never acts on its fallback target",
          non_wait == 0, f"n_only_wait={n_forced}, non_wait={non_wait}")

    # Attribution. ALL sends the full garrison and is the LARGEST of the three
    # sizes, so at a foreign target "no size clears the floor" is exactly
    # src < MIN_SOURCE_SHIPS -- which makes the size cause decidable from the
    # state alone. Anything else forced to WAIT is the ledger's doing, so a state
    # where the ledger is inert cannot be mistaken for one where it is working.
    sub_floor = jnp.floor(state.planets[:, 5]) < MIN_SOURCE_SHIPS
    picked_is_mine = data["sampled_tgt_is_mine"]
    size_explains = sub_floor & ~picked_is_mine
    n_floor = int(jnp.sum(forced & size_explains))
    n_ledger = int(jnp.sum(forced & ~size_explains))
    info("planets left with only WAIT, by cause",
         f"{n_floor} where no send clears the {MIN_SOURCE_SHIPS:.0f}-ship floor, "
         f"{n_ledger} with every target already covered")

    n_strict = int(jnp.sum(active[:, None] & cmask & ~tmask))
    info("candidate slots actually EXCLUDED by the ledger this step "
         "(0 would mean the ledger is a no-op on this state)", n_strict)


# ============================================================
# C. Fleet-size floor
# ============================================================
def _sizes(src, gap):
    return compute_send_sizes(jnp.float32(src), jnp.float32(gap))


def _ship_mask(tgt_is_mine, has_free, src, gap):
    return compute_ship_action_mask(
        jnp.bool_(tgt_is_mine), jnp.bool_(has_free), _sizes(src, gap)
    )


def _pool_launches(model, params, state, n_keys=4):
    """Realized launches pooled over several rngs and both real player slots.

    One fixture state under one rng yields ~3 launches, which is not enough to
    give the size-equality claims below a real denominator -- and a check that
    passes on 0 of 0 HALF launches is a fake pass, the exact failure mode this
    file's rules forbid. Pooling is sound here because every claim is per-launch
    and state-local; `src` is a property of the PLANET, not of the player, so the
    same garrison array applies to every slot."""
    src = jnp.floor(state.planets[:, 5])
    cols = {k: [] for k in ("launched", "ships", "action", "foreign", "src")}
    for key in jax.random.split(jax.random.PRNGKey(1234), n_keys):
        for p in (0, 1):
            d = rollout_one(model, params, state, p, key)
            cols["launched"].append(d["can_launch"])
            cols["ships"].append(d["ships_launched"])
            cols["action"].append(d["ship_action"])
            cols["foreign"].append(~d["sampled_tgt_is_mine"])
            cols["src"].append(src)
    return {k: jnp.concatenate(v) for k, v in cols.items()}


def test_fleet_size_floor(model, params, state, data):
    print("\n=== C. The fleet-size floor is LEGALITY, not a round-up ===")
    print("    The distinction is the whole point. Rounding a chosen send up to")
    print("    MIN_SOURCE_SHIPS mapped several actions onto one size (at src=10")
    print("    all three sent 10; HALF and CAPTURE aliased across the 10-20 band")
    print("    whenever the gap was under the floor -- the modal attacking band),")
    print("    and it MANUFACTURED 10-ship fleets out of 3-ship intentions.")
    launched = data["can_launch"]
    ships = data["ships_launched"]
    action = data["ship_action"]
    src = jnp.floor(state.planets[:, 5])
    foreign = ~data["sampled_tgt_is_mine"]

    n_launch = int(jnp.sum(launched))
    check("VACUITY GUARD: the fixture produced >= 1 real launch",
          n_launch >= 1, f"n_launch={n_launch}")
    if n_launch == 0:
        return

    mean_size = float(jnp.sum(jnp.where(launched, ships, 0.0)) / n_launch)
    check("no launch exceeds its source's garrison",
          int(jnp.sum(launched & (ships > src + 1e-6))) == 0)
    info("mean fleet size this step", f"{mean_size:.1f} ships over {n_launch} launches")

    # Foreign sends must clear the floor ON THEIR OWN. This is now an exact bar
    # (>= MIN_SOURCE_SHIPS), not the old min(FLOOR, src) bar which degenerated to
    # src for any sub-floor source and so asserted nothing about the common case.
    fl = launched & foreign
    n_foreign = int(jnp.sum(fl))
    below = int(jnp.sum(fl & (ships < MIN_SOURCE_SHIPS - 1e-6)))
    smallest_f = float(jnp.min(jnp.where(fl, ships, jnp.inf))) if n_foreign else float("nan")
    check(f"every FOREIGN launch is >= MIN_SOURCE_SHIPS={MIN_SOURCE_SHIPS:.0f}",
          below == 0,
          f"violations={below} of {n_foreign} foreign launches, smallest={smallest_f:.1f}")
    # Own-target transfers stay exempt -- they only have to be non-empty.
    ol = launched & ~foreign
    check("own-target transfers are exempt from the floor but never empty",
          int(jnp.sum(ol & (ships < 1.0))) == 0,
          f"{int(jnp.sum(ol))} own transfers, "
          f"{int(jnp.sum(ol & (ships < MIN_SOURCE_SHIPS)))} legitimately below the floor")

    # THE FALSIFIER FOR THE ROUND-UP, on realized data, pooled over several rngs
    # so the denominators are real. HALF and ALL are pure garrison fractions --
    # they do not read the requirement -- so their sizes are fully predictable from
    # the source garrison alone, with no knowledge of the ledger gap. If any
    # resizing survived anywhere between compute_send_sizes and the engine, these
    # two equalities break. Pre-repair a HALF from a 15-ship source sent 10; here
    # it must send 7.
    pool = _pool_launches(model, params, state)
    p_l, p_ships, p_act = pool["launched"], pool["ships"], pool["action"]
    p_src, p_foreign = pool["src"], pool["foreign"]
    info("pooled launches for the size-equality checks",
         f"{int(jnp.sum(p_l))} launches over 4 rngs x 2 player slots")

    is_half = p_l & (p_act == SHIP_ACTION_HALF)
    is_all = p_l & (p_act == SHIP_ACTION_ALL)
    n_half, n_all = int(jnp.sum(is_half)), int(jnp.sum(is_all))
    half_bad = int(jnp.sum(is_half & (jnp.abs(p_ships - jnp.floor(p_src * 0.5)) > 1e-6)))
    all_bad = int(jnp.sum(is_all & (jnp.abs(p_ships - p_src) > 1e-6)))
    check("VACUITY GUARD: the pool contains >= 1 HALF and >= 1 ALL launch "
          "(a size-equality check on an empty set is a fake pass)",
          n_half >= 1 and n_all >= 1, f"n_half={n_half}, n_all={n_all}")
    check("every HALF launch sent EXACTLY floor(src/2) -- nothing was resized",
          half_bad == 0 and n_half >= 1,
          f"violations={half_bad} of {n_half} HALF launches")
    check("every ALL launch sent EXACTLY the full garrison",
          all_bad == 0 and n_all >= 1, f"violations={all_bad} of {n_all} ALL launches")
    # Consequence of the two above taken together: a foreign HALF now implies a
    # garrison of at least 2*FLOOR, because floor(src/2) itself has to clear the
    # bar. Pre-repair a foreign HALF was legal from src=10.
    n_half_f = int(jnp.sum(is_half & p_foreign))
    if n_half_f:
        thin = int(jnp.sum(is_half & p_foreign & (p_src < 2.0 * MIN_SOURCE_SHIPS)))
        check(f"a FOREIGN HALF implies src >= 2*MIN_SOURCE_SHIPS "
              f"({2 * MIN_SOURCE_SHIPS:.0f}) -- the floor now binds the ACTION, "
              "not the fleet",
              thin == 0, f"violations={thin} of {n_half_f} foreign HALF launches")
    else:
        info("foreign HALF launches in the pool",
             "0 -- not exercised here; the implication is proved for ALL "
             "(src, gap) by the exhaustive grid in section L")

    # The de-aliasing rule, on realized data. CAPTURE is legal only where its size
    # differs from every other legal action's, so a foreign CAPTURE launch can
    # never have sent src (ALL's size) or floor(src/2) (HALF's). No knowledge of
    # the gap is needed, which is what makes this checkable at all.
    is_cap_f = p_l & p_foreign & (p_act == SHIP_ACTION_CAPTURE)
    n_cap_f = int(jnp.sum(is_cap_f))
    if n_cap_f:
        collide = int(jnp.sum(is_cap_f & (
            (jnp.abs(p_ships - p_src) < 1e-6)
            | (jnp.abs(p_ships - jnp.floor(p_src * 0.5)) < 1e-6))))
        check("every FOREIGN CAPTURE launch sent a size distinct from both ALL's "
              "and HALF's (the de-aliasing rule, on realized data)",
              collide == 0, f"violations={collide} of {n_cap_f} foreign CAPTURE launches")
    else:
        info("foreign CAPTURE launches in the pool",
             "0 -- untrained sampling did not reach the FLOOR <= gap < src band; "
             "section L proves the rule over the whole (src, gap) grid")

    # ---- Unit level: one definition of size, legality decided from it ----
    s = _sizes(20.0, 5.0)
    check("compute_send_sizes(src=20, gap=5) == [HALF 10, ALL 20, CAPTURE 5] "
          "(no floor applied anywhere in the size function)",
          [float(v) for v in s] == [10.0, 20.0, 5.0], f"got {[float(v) for v in s]}")

    poor = _sizes(3.0, 500.0)
    check("NEG CONTROL: a 3-ship source produces [1, 3, 3] -- no size is ever "
          f"raised to MIN_SOURCE_SHIPS={MIN_SOURCE_SHIPS:.0f}",
          [float(v) for v in poor] == [1.0, 3.0, 3.0], f"got {[float(v) for v in poor]}")
    m_poor = _ship_mask(False, True, 3.0, 500.0)
    check("...and against a FOREIGN target that source has only WAIT legal "
          "(the intention is refused, not inflated)",
          not bool(jnp.any(m_poor[:SHIP_ACTION_WAIT])) and bool(m_poor[SHIP_ACTION_WAIT]),
          f"mask={[bool(v) for v in m_poor]}")

    # POS CONTROL for de-aliasing: this is the case the round-up destroyed. An
    # own-target HALF at src=6 sends 3 and is legal, so HALF and ALL are two
    # distinct actions; under the round-up both sent 6.
    m_own = _ship_mask(True, True, 6.0, 0.0)
    s_own = _sizes(6.0, 0.0)
    check("POS CONTROL: own-target HALF at src=6 is legal and sends 3, distinct "
          "from ALL's 6 (the round-up collapsed both to 6)",
          bool(m_own[SHIP_ACTION_HALF]) and float(s_own[0]) == 3.0
          and float(s_own[1]) == 6.0,
          f"sizes={[float(v) for v in s_own]}, half_legal={bool(m_own[SHIP_ACTION_HALF])}")

    # THE OLD ALIASING CASE, PINNED. src == FLOOR with the gap under the floor was
    # the modal attacking decision and used to offer three legal actions all
    # sending 10. Now only ALL clears the bar, so a single legal non-WAIT action
    # cannot alias with anything.
    m_modal = _ship_mask(False, True, 10.0, 5.0)
    legal3 = [bool(v) for v in m_modal[:SHIP_ACTION_WAIT]]
    check("REGRESSION GUARD: foreign src=10, gap=5 offers exactly ONE legal "
          "non-WAIT action (ALL); pre-repair all three were legal and all sent 10",
          legal3 == [False, True, False], f"legal HALF/ALL/CAPTURE={legal3}")

    # A zero-ship send must never compete with WAIT for probability mass.
    m_one = _ship_mask(True, True, 1.0, 0.0)
    check("a zero-ship send is illegal (own-target HALF at src=1 sends 0)",
          not bool(m_one[SHIP_ACTION_HALF]) and bool(m_one[SHIP_ACTION_ALL]),
          f"mask={[bool(v) for v in m_one]}")
    m_sat = _ship_mask(False, False, 500.0, 500.0)
    check("NEG CONTROL: has_free_target=False leaves only WAIT even for a "
          "500-ship source (size legality did not swallow the ledger gate)",
          not bool(jnp.any(m_sat[:SHIP_ACTION_WAIT])), f"mask={[bool(v) for v in m_sat]}")

    # THE TWO SIZE COINCIDENCES, still asserted as properties of the SIZES.
    # compute_send_sizes is unchanged by the de-aliasing -- the sizes still
    # collide, it is LEGALITY that now refuses the duplicate. Keeping these as
    # size checks is deliberate: they document WHY the distinctness rule exists,
    # and they are the premise the two legality checks below rest on. Unlike the
    # round-up these are coincidences of the REQUIREMENT, not sizes manufactured
    # by a resize, so they cannot be fixed in the size function.
    check("ALL and CAPTURE necessarily send the same size when gap >= src "
          "(min(gap, src) == src)",
          float(_sizes(12.0, 40.0)[1]) == float(_sizes(12.0, 40.0)[2]),
          f"sizes={[float(v) for v in _sizes(12.0, 40.0)]}")
    check("HALF and CAPTURE necessarily coincide when gap == floor(src/2)",
          float(_sizes(24.0, 12.0)[0]) == float(_sizes(24.0, 12.0)[2]),
          f"sizes={[float(v) for v in _sizes(24.0, 12.0)]}")

    # ...and now the legality consequence, for both coincidences. This was an
    # [INFO] until the size-distinctness rule landed; it is the assertion that
    # rule exists to make true.
    res = [bool(v) for v in _ship_mask(False, True, 12.0, 40.0)[:SHIP_ACTION_WAIT]]
    check("DE-ALIASING: CAPTURE is ILLEGAL at gap >= src, where it merely "
          "duplicates ALL (foreign src=12, gap=40 -> only ALL legal)",
          res == [False, True, False], f"legal HALF/ALL/CAPTURE={res}")
    # src=24, gap=12: HALF and CAPTURE both send 12, both clear the floor, so
    # here the duplicate is HALF's rather than ALL's. HALF is the earlier action
    # so it stays legal and CAPTURE is refused.
    res2 = [bool(v) for v in _ship_mask(False, True, 24.0, 12.0)[:SHIP_ACTION_WAIT]]
    check("DE-ALIASING: CAPTURE is ILLEGAL at gap == floor(src/2) too, where it "
          "duplicates HALF (foreign src=24, gap=12 -> HALF and ALL legal)",
          res2 == [True, True, False], f"legal HALF/ALL/CAPTURE={res2}")
    # The de-aliasing applies to own targets too, where the floor does not gate:
    # HALF sends 6 and is legal, so CAPTURE's equal 6 is the duplicate that goes.
    # (Section L measures whether the "already-legal" qualifier ever changes an
    # outcome -- it does not, which is a fact worth knowing rather than assuming.)
    res3 = [bool(v) for v in _ship_mask(True, True, 12.0, 6.0)[:SHIP_ACTION_WAIT]]
    check("DE-ALIASING applies on OWN targets as well: own src=12, gap=6 keeps "
          "HALF legal at 6 and drops CAPTURE's duplicate 6",
          res3 == [True, True, False], f"legal HALF/ALL/CAPTURE={res3}")


# ============================================================
# D. Massing is inside the action space
# ============================================================
def test_massing_legal():
    print("\n=== D. Massing against an enemy target is expressible ===")
    print("    This is the specific defect the previous mask had: HALF/ALL were")
    print("    legal only on OWN planets, so the only way to attack was CAPTURE")
    print("    under solo sufficiency.")
    print("    Sizes here are deliberately generous (src=100, gap=40) so this")
    print("    tests the TARGET-OWNERSHIP rule in isolation; the size-legality")
    print("    rule is exercised in section C.")

    m = _ship_mask(False, True, 100.0, 40.0)     # enemy target, has a free target
    check("enemy target: HALF legal", bool(m[SHIP_ACTION_HALF]))
    check("enemy target: ALL legal", bool(m[SHIP_ACTION_ALL]))
    check("enemy target: CAPTURE legal", bool(m[SHIP_ACTION_CAPTURE]))

    m_own = _ship_mask(True, True, 100.0, 40.0)  # own target
    check("own target: CAPTURE is ILLEGAL (meaningless on a planet you hold)",
          not bool(m_own[SHIP_ACTION_CAPTURE]))
    check("own target: HALF/ALL legal (reinforcement)",
          bool(m_own[SHIP_ACTION_HALF]) and bool(m_own[SHIP_ACTION_ALL]))

    # Everything reachable is saturated -- no size, however large, buys a launch.
    m_sat = _ship_mask(False, False, 100.0, 40.0)
    check("NEG CONTROL: saturated planet has ONLY WAIT legal",
          (not bool(m_sat[SHIP_ACTION_HALF])) and (not bool(m_sat[SHIP_ACTION_ALL]))
          and (not bool(m_sat[SHIP_ACTION_CAPTURE])) and bool(m_sat[SHIP_ACTION_WAIT]))
    check("WAIT is legal in every case (no all-masked row is possible)",
          bool(m[SHIP_ACTION_WAIT]) and bool(m_own[SHIP_ACTION_WAIT])
          and bool(m_sat[SHIP_ACTION_WAIT]))
    # At generous sizes the three foreign actions are genuinely three distinct
    # sends -- the property the round-up destroyed at the modal garrison.
    big = [float(v) for v in _sizes(100.0, 40.0)]
    check("POS CONTROL: at src=100/gap=40 the three foreign actions send three "
          "DISTINCT sizes [50, 100, 40]",
          big == [50.0, 100.0, 40.0] and len(set(big)) == 3, f"sizes={big}")


# ============================================================
# L. The ship-action mask, proved exhaustively over (src, gap, own)
# ============================================================
def test_ship_action_mask_exhaustive():
    print("\n=== L. compute_ship_action_mask: exhaustive property proof ===")
    print("    The de-aliasing (CAPTURE illegal when its size duplicates an")
    print("    ALREADY-LEGAL action's) is a claim about EVERY decision, so it is")
    print("    checked on every decision the function can face rather than on a")
    print("    fixture's sample. Grid = src, gap in [0,60] x own in {F,T}.")
    print("    This is deliberately NOT an aggregate over a rollout: an aggregate")
    print("    like mean_distinct_sizes_foreign moves between two arms because the")
    print("    arms visit DIFFERENT STATES, so it cannot isolate a per-decision")
    print("    invariance. Enumeration can, and is strictly stronger.")

    GRID = 61                                     # src, gap in 0..60
    axis = jnp.arange(GRID, dtype=jnp.float32)
    src = jnp.repeat(axis, GRID)                  # (GRID^2,)
    gap = jnp.tile(axis, GRID)
    src = jnp.concatenate([src, src])             # own = False block, then True
    gap = jnp.concatenate([gap, gap])
    own = jnp.concatenate([jnp.zeros(GRID * GRID, bool), jnp.ones(GRID * GRID, bool)])
    N = int(src.shape[0])

    sizes = jax.vmap(compute_send_sizes)(src, gap)                    # (N, 3)
    mask = compute_ship_action_mask(own, jnp.ones(N, bool), sizes)    # (N, 4)
    legal = mask[:, :SHIP_ACTION_WAIT]                                # (N, 3)
    print(f"    grid = {N} (src, gap, own) combinations")

    # --- 1. WAIT is always legal: no row can be fully masked (softmax NaN). ---
    check("WAIT is legal in all cases (no all-masked ship row is reachable)",
          bool(jnp.all(mask[:, SHIP_ACTION_WAIT])),
          f"{int(jnp.sum(~mask[:, SHIP_ACTION_WAIT]))} of {N} rows had WAIT masked")

    # --- 2. THE THEOREM: no two legal actions ever send the same size. ---
    pair = jnp.triu(jnp.ones((3, 3), bool), 1)                       # i < j
    same = ((jnp.abs(sizes[:, :, None] - sizes[:, None, :]) < 1e-6)
            & legal[:, :, None] & legal[:, None, :] & pair)
    n_dup_rows = int(jnp.sum(jnp.any(same, axis=(1, 2))))
    check("no two LEGAL actions ever send the same size (aliasing is 0 by "
          "construction, not by measurement)",
          n_dup_rows == 0, f"{n_dup_rows} of {N} combinations had a duplicate pair")

    # --- 3. Every legal action's size respects the floor / non-emptiness. ---
    bad_floor = int(jnp.sum(legal & (sizes < MIN_SOURCE_SHIPS) & ~own[:, None]))
    check(f"every legal FOREIGN action sends >= MIN_SOURCE_SHIPS={MIN_SOURCE_SHIPS:.0f}",
          bad_floor == 0, f"{bad_floor} legal foreign actions were sub-floor")
    bad_empty = int(jnp.sum(legal & (sizes <= 0.0)))
    check("no legal action sends 0 ships (own-target sends need only be non-empty)",
          bad_empty == 0, f"{bad_empty} legal actions sent 0")

    # --- 4. NOTHING EXPRESSIBLE WAS LOST. The de-aliasing may only remove an
    # action whose size another LEGAL action already offers, so the SET of
    # reachable send sizes must be identical to a permissive reference mask that
    # applies only the floor and the ownership rule. This is the check that would
    # catch the rule over-firing and silently shrinking the action space.
    size_ok = (sizes >= MIN_SOURCE_SHIPS) | own[:, None]
    usable = size_ok & (sizes > 0.0)
    own_rule = jnp.stack([jnp.ones(N, bool), jnp.ones(N, bool), ~own], axis=1)
    perm = usable & own_rule                        # permissive: no distinctness
    check("legal is a SUBSET of the permissive reference (the rule only ever "
          "removes actions, never adds one)",
          not bool(jnp.any(legal & ~perm)),
          f"{int(jnp.sum(legal & ~perm))} actions legal but not permissible")
    covered = jnp.any((jnp.abs(sizes[:, :, None] - sizes[:, None, :]) < 1e-6)
                      & legal[:, None, :], axis=2)  # (N,3): size matched by a legal action
    n_lost = int(jnp.sum(perm & ~covered))
    check("every send size the permissive mask allows is still reachable through "
          "SOME legal action (no expressible send was lost)",
          n_lost == 0, f"{n_lost} permissible sizes became unreachable")

    # --- 5. VACUITY GUARD. Checks 2 and 4 are trivially true if the distinctness
    # term never fires on this grid. Count where it actually binds.
    n_bind = int(jnp.sum(jnp.any(perm & ~legal, axis=1)))
    check("NEG CONTROL: the distinctness term actually BINDS on this grid, so the "
          "properties above are not vacuous",
          n_bind > 0, "the rule never fired -- checks 2 and 4 prove nothing")
    info("combinations where distinctness removed an action",
         f"{n_bind} of {N} ({100.0 * n_bind / N:.1f}%)")

    # Does the "already-legal" qualifier ever change an outcome? Compare against
    # the naive rule (distinct from every OTHER action's size, legal or not). If
    # the counts match, the qualifier is non-binding here -- worth measuring
    # rather than assuming, since a change to the floor could make it bite.
    naive_dup = jnp.any((jnp.abs(sizes[:, 2:3] - sizes[:, :2]) < 1e-6), axis=1)
    naive_cap = usable[:, 2] & ~own & ~naive_dup
    n_differ = int(jnp.sum(naive_cap != legal[:, SHIP_ACTION_CAPTURE]))
    info("combinations where 'already-legal' differs from a naive 'every other "
         "action' rule", f"{n_differ} of {N} -- the qualifier is "
         f"{'LOAD-BEARING here' if n_differ else 'non-binding under the current floor'}")

    # --- 6. The ledger gate is upstream of all size reasoning. ---
    sat = compute_ship_action_mask(own, jnp.zeros(N, bool), sizes)
    check("has_free_target=False leaves ONLY WAIT for every (src, gap, own) -- "
          "size legality did not swallow the ledger gate",
          not bool(jnp.any(sat[:, :SHIP_ACTION_WAIT]))
          and bool(jnp.all(sat[:, SHIP_ACTION_WAIT])),
          f"{int(jnp.sum(sat[:, :SHIP_ACTION_WAIT]))} non-WAIT actions survived saturation")


# ============================================================
# E. Windowed arrival sizing (the trickle / garrison-dump regression)
# ============================================================
def _cum_with_arrival(step, ships, n_planets=2, tgt=1):
    tl = jnp.zeros((n_planets, HORIZON_STEPS + 1), dtype=jnp.float32)
    tl = tl.at[tgt, step].set(ships)
    return arrival_cumulative(tl)


def test_windowed_requirement():
    print("\n=== E. Requirement counts arrivals by ORDER, not by proximity ===")
    print("    Two regressions, in sequence. First, both sides were summed over the")
    print("    whole 100-step horizon: a friendly fleet due 80 steps later cancelled")
    print("    the requirement (-> send 1 ship) and a busy lane inflated it past the")
    print("    garrison (-> dump everything). The +-8 window that replaced it was")
    print("    still wrong in a way the engine test caught: combat resolves per STEP,")
    print("    so a fleet landing even ONE step after ours cannot fight for us or")
    print("    against us. Only same-step arrivals pool with us; earlier ones have")
    print("    already fought the planet.")

    # Neutral target with 50 ships, production 5 (must NOT be projected to grow).
    ME = jnp.int32(0)
    planets = jnp.zeros((2, 7), dtype=jnp.float32)
    planets = planets.at[1, 1].set(-1.0).at[1, 5].set(50.0).at[1, 6].set(5.0)
    st = FakeState.of(planets)
    cand = jnp.array([[1]], dtype=jnp.int32)
    eta = jnp.array([[5.0]], dtype=jnp.float32)
    zero = arrival_cumulative(jnp.zeros((2, HORIZON_STEPS + 1), dtype=jnp.float32))

    def req(fc, ec):
        r, rg, fw = compute_required_to_take(st, ME, cand, fc, ec, eta)
        return float(r[0, 0]), float(rg[0, 0]), float(fw[0, 0])

    base, base_gross, _ = req(zero, zero)
    check("baseline: neutral with 50 ships needs 51 (no phantom growth)",
          base == 51.0, f"required={base}, gross={base_gross}")

    far, _, far_credit = req(_cum_with_arrival(90, 1000.0), zero)
    check("a friendly 1000-ship fleet landing at step 90 (eta=5) gives NO "
          "credit -> requirement unchanged",
          far == base and far_credit == 0.0,
          f"required={far} (baseline {base}), credit={far_credit}")

    late, _, late_credit = req(_cum_with_arrival(6, 1000.0), zero)
    check("nor does one landing at step 6 -- ONE step after us is still after us",
          late == base and late_credit == 0.0,
          f"required={late} (baseline {base}), credit={late_credit}")

    same, _, same_credit = req(_cum_with_arrival(5, 1000.0), zero)
    check("POS CONTROL: the same fleet landing in OUR step (5) gives credit "
          "-> requirement floors at 1",
          same == 1.0 and same_credit == 1000.0,
          f"required={same}, credit={same_credit}")

    early, _, early_credit = req(_cum_with_arrival(3, 1000.0), zero)
    check("POS CONTROL: a friendly fleet landing at step 3 takes the neutral "
          "before us, so nothing is left to beat",
          early == 1.0 and early_credit == 1000.0,
          f"required={early}, credit={early_credit}")

    _, gross_far, _ = req(zero, _cum_with_arrival(90, 400.0))
    check("NEG CONTROL: an ENEMY fleet landing at step 90 does not inflate "
          "the requirement either",
          gross_far == base_gross, f"gross={gross_far} (baseline {base_gross})")

    _, gross_late, _ = req(zero, _cum_with_arrival(6, 400.0))
    check("NEG CONTROL: an enemy fleet landing at step 6 cannot defend against "
          "a fleet that resolved at step 5",
          gross_late == base_gross, f"gross={gross_late} (baseline {base_gross})")

    _, gross_same, _ = req(zero, _cum_with_arrival(5, 400.0))
    check("POS CONTROL: an enemy fleet landing in OUR step DOES inflate it "
          "(same-step arrivals cancel 1:1)",
          gross_same == base_gross + 400.0,
          f"gross={gross_same} (baseline {base_gross})")

    _, gross_early, _ = req(zero, _cum_with_arrival(3, 30.0))
    check("an enemy fleet landing at step 3 ATTACKS the neutral instead of "
          "garrisoning it: 50 - 30 = 20 left, so we need 21",
          gross_early == 21.0, f"gross={gross_early} (baseline {base_gross})")

    # Third regression: earlier arrivals were POOLED into a net, which let a
    # friendly fleet cancel an enemy one that it never actually meets. They land on
    # different steps and each fights the planet alone, so the order is the whole
    # answer -- and getting it wrong UNDER-sent, unlike the two above.
    both, _, _ = req(_cum_with_arrival(2, 20.0), _cum_with_arrival(3, 45.0))
    check("ally 20 at step 2 then enemy 45 at step 3, on a neutral 50: the ally "
          "leaves 30, the enemy takes it with 15 and it grows to 25, so we need 26 "
          "(pooling them netted to zero and asked for 1 ship)",
          both == 26.0, f"required={both}")

    fell_early, _, _ = req(zero, _cum_with_arrival(1, 60.0))
    fell_late, _, _ = req(zero, _cum_with_arrival(4, 60.0))
    check("a neutral the enemy takes EARLY has produced longer than one they take "
          "late (31 vs 16), so the requirement is dated from the step it fell",
          fell_early == 31.0 and fell_late == 16.0,
          f"took@1 -> {fell_early}, took@4 -> {fell_late}")

    # Enemy-owned target: growth during flight must still be projected.
    planets_e = planets.at[1, 1].set(1.0)
    st_e = FakeState.of(planets_e)
    r_e, _, _ = compute_required_to_take(st_e, ME, cand, zero, zero, eta)
    check("NEG CONTROL: an OWNED (enemy) target still grows during flight "
          "(50 + 5*5 + 1 = 76)",
          float(r_e[0, 0]) == 76.0, f"required={float(r_e[0, 0])}")


# ============================================================
# G. Dead player slot: no NaN, no gradient contribution
# ============================================================
def test_dead_slot(model, params, state, rng):
    print("\n=== G. Dead player slot (id 3 in a 2-player game) stays finite ===")
    data = rollout_one(model, params, state, 3, rng)
    active = data["is_active_agent"]
    check("dead slot has ZERO active planets", int(jnp.sum(active)) == 0,
          f"n_active={int(jnp.sum(active))}")
    check("dead slot log_probs are all exactly 0",
          float(jnp.max(jnp.abs(data["old_log_prob"]))) == 0.0)
    check("dead slot has ZERO alive planets", int(jnp.sum(data["is_agent_alive"])) == 0,
          f"n_alive={int(jnp.sum(data['is_agent_alive']))}")
    check("dead slot emits no launches", int(jnp.sum(data["can_launch"])) == 0)

    t = to_transition(data)
    new_lp, new_v, ent = recompute_log_probs_and_value(model, params, t)
    check("recompute on a dead slot is NaN-free (finfo.min sentinels, not -inf)",
          bool(jnp.all(jnp.isfinite(new_lp)) & jnp.all(jnp.isfinite(new_v))
               & jnp.all(jnp.isfinite(ent))))


# ============================================================
# H. One real PPO update step
# ============================================================
def test_ppo_step(model, params, state, rng):
    print("\n=== H. A real ppo_update_step produces finite grads ===")
    datas = [rollout_one(model, params, state, p, rng) for p in (0, 1, 2, 3)]
    batch = jax.tree_util.tree_map(
        lambda *xs: jnp.stack(xs), *[to_transition(d) for d in datas]
    )
    # Per-planet advantages and returns, both (BATCH, MAX_PLANETS).
    alive = batch.is_agent_alive.astype(jnp.float32)
    adv = jnp.array([1.0, -0.5, 0.0, 0.0], dtype=jnp.float32)[:, None] * alive
    returns = jnp.array([2.0, -1.0, 0.0, 0.0], dtype=jnp.float32)[:, None] * alive

    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4))
    opt_state = optimizer.init(params)
    new_params, _, inf = ppo_update_step(
        model, params, opt_state, optimizer, batch, adv, returns,
    )
    finite = all(bool(jnp.all(jnp.isfinite(v))) for v in inf.values())
    check("all loss terms finite", finite,
          ", ".join(f"{k}={float(v):.4f}" for k, v in inf.items()))
    leaves = jax.tree_util.tree_leaves(new_params)
    check("all updated params finite",
          all(bool(jnp.all(jnp.isfinite(l))) for l in leaves))
    delta = max(float(jnp.max(jnp.abs(a - b)))
                for a, b in zip(leaves, jax.tree_util.tree_leaves(params)))
    check("NEG CONTROL: params actually moved (the step is not a no-op)",
          delta > 1e-9, f"max|dparam|={delta:.3e}")


# ============================================================
# I. Double-targeting counters: same-target / bucketed / exact / cross-step
# ============================================================
def test_double_targeting_signature():
    print("\n=== I. compute_double_targeting: same-target / bucketed / exact / cross-step ===")
    from physics.physics_masking_jax import claim_bucket
    tgt = jnp.zeros((4, MAX_PLANETS), dtype=jnp.int32)
    eta = jnp.zeros((4, MAX_PLANETS), dtype=jnp.float32)
    lau = jnp.zeros((4, MAX_PLANETS), dtype=bool)
    red = jnp.zeros((4, MAX_PLANETS), dtype=bool)
    # Player 0, all three of planets 0/1/3 launch at target 5:
    #   planet 0 @ eta 7  \ 2 steps apart -> REAL co-arrival overkill, but they
    #   planet 1 @ eta 9  / straddle the bucket-8 edge, so the ledger cannot see it
    #   planet 3 @ eta 35   -> genuinely sequenced, neither counter should fire
    # Planet 2 launches at target 7, flagged redundant against a fleet in flight.
    tgt = tgt.at[0, 0].set(5).at[0, 1].set(5).at[0, 3].set(5).at[0, 2].set(7)
    eta = eta.at[0, 0].set(7.0).at[0, 1].set(9.0).at[0, 3].set(35.0).at[0, 2].set(5.0)
    lau = lau.at[0, 0].set(True).at[0, 1].set(True).at[0, 3].set(True).at[0, 2].set(True)
    red = red.at[0, 2].set(True)
    # Derived, never hand-written: hand-written buckets can contradict the ETAs,
    # and the bucketed-subset-of-exact property only holds when they agree.
    buc = claim_bucket(eta).astype(jnp.int32)
    # Joint-sufficiency inputs: planets 0 and 1 each send 6 at a target needing 10,
    # so neither is sufficient alone but the pair is -> both count as MASSING.
    shp = jnp.zeros((4, MAX_PLANETS), dtype=jnp.float32)
    shp = shp.at[0, 0].set(6.0).at[0, 1].set(6.0).at[0, 3].set(6.0).at[0, 2].set(6.0)
    req = jnp.zeros((4, MAX_PLANETS), dtype=jnp.float32)
    req = req.at[0, 0].set(10.0).at[0, 1].set(10.0).at[0, 3].set(10.0).at[0, 2].set(10.0)

    same_t, same_b, same_x, cross, total, grouped, overkill, massing, insuff =         compute_double_targeting(tgt, buc, eta, lau, red, shp, req)
    # Tolerance, not exact equality: the counter sums (1 - 1/c) per launcher, so a
    # 3-fleet pile-up accumulates 1/3 three times in float32 -> 1.9999999. With the
    # exact counter this matters more, not less — a non-transitive chain makes
    # fractional values like 5/3 legitimate expected results rather than artifacts.
    check("same_target_extra == 2 (3 fleets on target 5, arrival ignored)",
          abs(float(same_t) - 2.0) < 1e-6, f"got {float(same_t)}")
    check("same_window_bucketed == 0 (eta 7 and 9 sit on opposite sides of a bucket edge)",
          abs(float(same_b)) < 1e-6, f"got {float(same_b)}")
    check("same_window_exact == 1 (|7-9| = 2 is well inside the arrival window)",
          abs(float(same_x) - 1.0) < 1e-6, f"got {float(same_x)}")
    check("cross_step_extra == 1", abs(float(cross) - 1.0) < 1e-6, f"got {float(cross)}")
    check("total_launches == 4", abs(float(total) - 4.0) < 1e-6, f"got {float(total)}")
    check("ordering holds: bucketed <= exact <= same_target",
          float(same_b) <= float(same_x) + 1e-6 <= float(same_t) + 2e-6,
          f"bucketed={float(same_b)}, exact={float(same_x)}, target={float(same_t)}")
    print(f"    bucket leakage (exact - bucketed) = {float(same_x) - float(same_b):.4f}")
    print(f"    sequenced-assault volume (same_target - exact) = "
          f"{float(same_t) - float(same_x):.4f}")

    # Joint-sufficiency split: it must PARTITION the co-arriving population.
    check("grouped == 2 (planets 0 and 1; planet 3 is sequenced, planet 2 is alone)",
          abs(float(grouped) - 2.0) < 1e-6, f"got {float(grouped)}")
    check("the split partitions grouped exactly",
          abs(float(overkill) + float(massing) + float(insuff) - float(grouped)) < 1e-6,
          f"{float(overkill)}+{float(massing)}+{float(insuff)} vs {float(grouped)}")
    check("6+6 against a requirement of 10 is MASSING, not overkill",
          abs(float(massing) - 2.0) < 1e-6 and abs(float(overkill)) < 1e-6,
          f"massing={float(massing)}, overkill={float(overkill)}")

    # CONTROL: make planet 1 sufficient on its own -> planet 0 becomes redundant.
    shp_big = shp.at[0, 1].set(20.0)
    *_, g2, ov2, ma2, in2 = compute_double_targeting(tgt, buc, eta, lau, red, shp_big, req)
    check("CONTROL: a sibling already landing >= required makes the other OVERKILL",
          abs(float(ov2) - 1.0) < 1e-6 and abs(float(ma2) - 1.0) < 1e-6
          and abs(float(g2) - 2.0) < 1e-6,
          f"grouped={float(g2)}, overkill={float(ov2)}, massing={float(ma2)}")

    # CONTROL: a pair that still cannot take the target is INSUFFICIENT, not massing.
    shp_small = shp.at[0, 0].set(2.0).at[0, 1].set(2.0)
    *_, g3, ov3, ma3, in3 = compute_double_targeting(tgt, buc, eta, lau, red, shp_small, req)
    check("CONTROL: 2+2 against a requirement of 10 is INSUFFICIENT",
          abs(float(in3) - 2.0) < 1e-6 and abs(float(ma3)) < 1e-6
          and abs(float(ov3)) < 1e-6,
          f"insufficient={float(in3)}, massing={float(ma3)}, overkill={float(ov3)}")

    # NEG CONTROL 1: a redundant flag on a planet that did NOT launch must not count.
    red2 = jnp.zeros((4, MAX_PLANETS), dtype=bool).at[0, 9].set(True)
    _, _, _, cross2, *_ = compute_double_targeting(tgt, buc, eta, lau, red2, shp, req)
    check("NEG CONTROL: redundant_inbound on a non-launching planet is ignored",
          abs(float(cross2)) < 1e-6, f"got {float(cross2)}")

    # The two window counters must each respond to their OWN input and ignore the
    # other's. Collapsing buckets cannot move the exact counter (it reads ETAs) and
    # equalizing ETAs cannot move the bucketed one beyond what its buckets say —
    # so run both controls, not one. A single control here would pass against an
    # implementation that computed one counter and aliased the other to it.
    _, same_b_flat, same_x_flat, *_ = compute_double_targeting(
        tgt, jnp.zeros_like(buc), eta, lau, red, shp, req)
    check("CONTROL A: all-one-bucket -> bucketed rises to same_target",
          abs(float(same_b_flat) - 2.0) < 1e-6, f"got {float(same_b_flat)}")
    check("CONTROL A: all-one-bucket leaves the EXACT counter untouched",
          abs(float(same_x_flat) - float(same_x)) < 1e-6,
          f"{float(same_x)} -> {float(same_x_flat)}")

    eta_eq = jnp.zeros_like(eta)   # every fleet lands at the same instant
    _, same_b_eq, same_x_eq, *_ = compute_double_targeting(
        tgt, buc, eta_eq, lau, red, shp, req)
    check("CONTROL B: all-equal-ETA -> exact rises to same_target",
          abs(float(same_x_eq) - 2.0) < 1e-6, f"got {float(same_x_eq)}")
    check("CONTROL B: all-equal-ETA leaves the BUCKETED counter untouched",
          abs(float(same_b_eq) - float(same_b)) < 1e-6,
          f"{float(same_b)} -> {float(same_b_eq)}")


# ============================================================
# J. INFO-only: how much the ledger is actually constraining
# ============================================================
def test_overcommit_report(model, params, state, data):
    print("\n=== J. Over-commitment against the ledger's own requirement ===")
    print("    Reported, not asserted: the bar differs per source (each uses")
    print("    its own eta), so there is no single sound threshold. A large")
    print("    number here means the ledger is not binding in practice.")
    from physics.physics_masking_jax import predict_all_fleet_arrival_timelines
    cand_idx, cand_mask = select_visible_targets_all_sources(state)
    ft, et = predict_all_fleet_arrival_timelines(state, jnp.float32(0.0))
    eta = estimate_eta_steps(state, cand_idx)
    required, _, _ = compute_required_to_take(
        state, jnp.int32(0), cand_idx, arrival_cumulative(ft), arrival_cumulative(et), eta
    )
    slot = data["sampled_cand_slot"]
    req_chosen = jnp.take_along_axis(required, slot[:, None], axis=1).squeeze(-1)
    launched = data["can_launch"]
    tgt = data["sampled_target_idx"]
    ships = data["ships_launched"]

    is_mine = (state.planets[:, 1] == 0.0) & state.planet_mask
    attack = launched & ~is_mine[tgt]
    n_attack = int(jnp.sum(attack))
    info("attacks on non-owned targets this step", n_attack)
    if n_attack == 0:
        info("over-commitment", "n/a (no attacks on this state)")
        return

    committed = jnp.zeros(MAX_PLANETS).at[tgt].add(jnp.where(attack, ships, 0.0))
    # strictest bar: the smallest requirement any launcher saw for that target
    strict = jnp.full((MAX_PLANETS,), jnp.inf).at[tgt].min(
        jnp.where(attack, req_chosen, jnp.inf))
    hit = jnp.isfinite(strict) & (committed > 0)
    ratio = jnp.where(hit, committed / jnp.maximum(strict, 1.0), jnp.nan)
    n_hit = int(jnp.sum(hit))
    mean_r = float(jnp.nansum(jnp.where(hit, ratio, 0.0)) / max(n_hit, 1))
    max_r = float(jnp.max(jnp.where(hit, ratio, 0.0)))
    info("targets receiving ships", n_hit)
    info("mean committed/required (strictest bar)", f"{mean_r:.2f}x")
    info("worst committed/required", f"{max_r:.2f}x")
    check("no target receives more than 10x the strictest requirement "
          "(loose sanity bound; MIN_SOURCE_SHIPS alone can explain up to ~10x "
          "on a 1-ship target)",
          max_r <= 10.0 + 1e-6, f"worst={max_r:.2f}x")


# ============================================================
# K. The target head can actually become confident
# ============================================================
def test_target_head_expressive(model, params, state):
    print("\n=== K. Target head can express a confident choice ===")
    print("    The head this replaced scored candidates as softmax(3 logits)")
    print("    dotted with [0,1,2], bounding every logit in [0,2]. Over n")
    print("    candidates that caps the top target at e^2/(e^2+n-1) -- no")
    print("    amount of credit assignment could sharpen past it. This fits")
    print("    the REAL head by gradient descent and checks it clears that cap.")

    n = MAX_VISIBLE_TARGETS
    old_cap = float(jnp.exp(2.0) / (jnp.exp(2.0) + n - 1))
    q = jnp.full((n,), (1.0 - old_cap) / (n - 1)).at[0].set(old_cap)
    old_entropy_floor = float(-jnp.sum(q * jnp.log(q)))

    instability, loss_risk, _ = run_discounted_forecast(state)
    feats, valid = compute_pairwise_features(
        state, jnp.int32(0), jnp.int32(NUM_AGENTS_PER_GAME), instability, loss_risk
    )
    cand_idx, cand_mask = select_visible_targets_all_sources(state)
    cand_feats = gather_visible_features(feats, cand_idx, cand_mask)
    pooled = build_pooled_summary(feats, valid)
    active = ((state.planets[:, 1] == 0.0) & state.planet_mask
              & jnp.any(cand_mask, axis=1))
    cap_legal = jnp.zeros_like(cand_mask)

    def score(p):
        s, _, _ = model.apply(p, cand_feats, cand_mask, cap_legal, pooled, active)
        return s

    init_lp = jax.nn.log_softmax(mask_target_score(score(params), cand_mask), axis=-1)
    rows = active & (jnp.sum(cand_mask, axis=1) >= 5)
    n_rows = int(jnp.sum(rows))
    check("VACUITY GUARD: >= 1 source row has >= 5 live candidates to choose "
          "between (otherwise 'confident' is trivial)",
          n_rows >= 1, f"n_rows={n_rows}")
    if n_rows == 0:
        return

    init_p = float(jnp.sum(jnp.where(rows, jnp.exp(init_lp[:, 0]), 0.0)) / n_rows)
    check("at init the head is near-uniform (P(slot 0) < 0.5), so the fit below "
          "measures learned sharpening rather than initialization",
          init_p < 0.5, f"mean P(slot 0) at init = {init_p:.4f}")

    # Supervise every eligible row toward its slot 0 and see how sharp it gets.
    def loss_fn(p):
        lp = jax.nn.log_softmax(mask_target_score(score(p), cand_mask), axis=-1)
        return -jnp.sum(jnp.where(rows, lp[:, 0], 0.0)) / n_rows

    opt = optax.adam(1e-3)
    opt_state = opt.init(params)

    @jax.jit
    def step(p, o):
        g = jax.grad(loss_fn)(p)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o

    fit = params
    for _ in range(400):
        fit, opt_state = step(fit, opt_state)

    lp = jax.nn.log_softmax(mask_target_score(score(fit), cand_mask), axis=-1)
    p0 = float(jnp.sum(jnp.where(rows, jnp.exp(lp[:, 0]), 0.0)) / n_rows)
    ent = float(jnp.sum(jnp.where(rows, -jnp.sum(jnp.exp(lp) * lp, axis=-1), 0.0)) / n_rows)

    check(f"after 400 fit steps the head exceeds the OLD head's arithmetic "
          f"maximum ({old_cap:.4f} over {n} candidates)",
          p0 > old_cap, f"mean P(slot 0) = {p0:.4f} vs old cap {old_cap:.4f}")
    check("the head reaches P > 0.9 -> the score is genuinely unbounded, not "
          "merely wider than before",
          p0 > 0.9, f"mean P(slot 0) = {p0:.4f}")
    check(f"target entropy drops below the OLD head's floor "
          f"({old_entropy_floor:.4f} nats)",
          ent < old_entropy_floor,
          f"entropy = {ent:.4f} nats vs old floor {old_entropy_floor:.4f}")
    info("headroom the old head could never reach",
         f"P {old_cap:.4f} -> {p0:.4f}, entropy {old_entropy_floor:.4f} -> "
         f"{ent:.4f} nats")


def main():
    rng = jax.random.PRNGKey(0)
    rng, mrng, erng, wrng, arng = jax.random.split(rng, 5)
    model, params = build_model_and_params(mrng)

    state = init_game_state_jax(erng, NUM_AGENTS_PER_GAME, EPISODE_STEPS, COMET_SPEED)
    state, warmed, n_launch = warm_up(model, params, state, wrng, arng)
    owned = int(jnp.sum((state.planets[:, 1] == 0.0) & state.planet_mask))
    capable = int(jnp.sum((state.planets[:, 1] == 0.0) & state.planet_mask
                          & (jnp.floor(state.planets[:, 5]) >= MIN_SOURCE_SHIPS)))
    print(f"fixture: step {int(state.step)} (warmed {warmed}), "
          f"{int(jnp.sum(state.planet_mask))} live planets, player 0 owns {owned} "
          f"({capable} at/above the {MIN_SOURCE_SHIPS:.0f}-ship floor), "
          f"{int(jnp.sum(state.fleets[:, 0] >= 0))} fleets in flight")
    check(f"FIXTURE GUARD: warm-up found a launch-exercising state within "
          f"{WARMUP_MAX_STEPS} steps (else everything launch-dependent is vacuous)",
          n_launch >= 1, f"best state: {n_launch} launches at step {warmed}")

    data = test_ratio_invariant(model, params, state, arng)
    if data is not None:
        test_target_mask_coherence(state, data)
        test_fleet_size_floor(model, params, state, data)
    test_massing_legal()
    test_ship_action_mask_exhaustive()
    test_windowed_requirement()
    test_dead_slot(model, params, state, arng)
    test_ppo_step(model, params, state, arng)
    test_double_targeting_signature()
    test_target_head_expressive(model, params, state)
    if data is not None:
        test_overcommit_report(model, params, state, data)

    print("\n" + "=" * 70)
    print(f"{_n_pass} passed, {_n_fail} failed")
    if _n_fail:
        print("DO NOT START THE TRAINING RUN.")
    else:
        print("All asserted invariants hold. Note the [INFO] lines are NOT")
        print("assertions -- read them before committing GPU hours.")
    print("=" * 70)
    sys.exit(1 if _n_fail else 0)


if __name__ == "__main__":
    main()
