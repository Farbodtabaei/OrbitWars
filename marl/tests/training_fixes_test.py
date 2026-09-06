"""
Regression tests for the critical/high PPO-training fixes:

  Finding 1 - value function is scale-coherent: returns are NOT normalized
              (raw value regression), and there is no O(0.2) value clip.
  Finding 2 - dead inactive-player slots (players 2/3 in a 2-player game)
              are masked out of value loss AND out of advantage-normalization
              statistics.
  Finding 3 - loss terms are averaged over active samples only.
  Finding 4 - advantages are normalized exactly once, active-masked.
  Finding 5 - every scalar feature channel is finite and bounded to [-1,1].

Written to FAIL against the pre-fix code (normalize_returns present,
value_loss unmasked, unbounded feature channels) and PASS after the fix.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import optax

import training.mappo as mappo
from training.mappo import (
    Transition, ppo_loss, ppo_update_step, normalize_advantages_masked,
)
from training.rollout import act_for_all_players
from physics.forecast import run_discounted_forecast
from models.policy_network import ActorCritic, TRUNK_HIDDEN
from features.pairwise_features import compute_pairwise_features
from engine.orbit_wars_jax import init_game_state_jax
from training.config import (
    MAX_AGENTS, MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES,
    NUM_SCALAR_FEATURES, MAX_STEPS,
)

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
NUM_AGENTS_PER_GAME = 2

_n_fail = 0


def check(name, condition, detail=""):
    global _n_fail
    ok = bool(condition)
    if not ok:
        _n_fail += 1
    status = PASS if ok else FAIL
    print(f"[{status}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


def build_model_and_params(rng):
    """Local copy of train.build_model_and_params (avoids importing train.py,
    which imports wandb at module load)."""
    model = ActorCritic()
    hidden_dim = TRUNK_HIDDEN[-1]
    params = model.init(
        rng,
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES)),
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool),
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool),
        jnp.zeros((2 * NUM_FEATURES,)),
        jnp.zeros((MAX_PLANETS, 2 * hidden_dim)),   # selected_embedding is now 2H wide
        jnp.zeros((MAX_PLANETS,), dtype=bool),
        jnp.zeros((MAX_PLANETS,), dtype=bool),      # source_active_mask
        jnp.zeros((MAX_PLANETS,), dtype=jnp.int32),  # sampled_cand_slot
        jnp.zeros((MAX_PLANETS,), dtype=jnp.int32),  # ship_action
        method=model.init_all,
    )
    return model, params


def make_real_batch(model, params, rng):
    """One env step -> a (MAX_AGENTS,) batch of real Transitions (2 real
    players + 2 dead slots), the same structure PPO consumes."""
    state = init_game_state_jax(rng, NUM_AGENTS_PER_GAME, MAX_STEPS, 4.0)
    fi, fl, _ = run_discounted_forecast(state)
    _, td = act_for_all_players(
        model, params, state, jnp.int32(NUM_AGENTS_PER_GAME), rng, fi, fl
    )
    return Transition(
        candidate_features=td["candidate_features"],
        candidate_mask=td["candidate_mask"],
        capture_legal_mask=td["capture_legal_mask"],
        # Effective candidate set realized by the rollout claim scan, and the
        # realized ship-action legality mask. PPO must replay both verbatim or
        # the ratio is off-policy from epoch 0. ship_action_mask replaces the
        # old has_free_target scalar: legality now depends on the realized send
        # SIZES, so the mask cannot be rebuilt from the other stored tensors.
        target_mask=td["target_mask"],
        pooled_summary=td["pooled_summary"],
        sampled_cand_slot=td["sampled_cand_slot"],
        ship_action=td["ship_action"],
        is_active_agent=td["is_active_agent"],
        ship_action_mask=td["ship_action_mask"],
        old_log_prob=td["old_log_prob"],
        old_value=td["old_value"],
        old_coma_adv=td["old_coma_adv"],
        sampled_tgt_is_mine=td["sampled_tgt_is_mine"],
        reward=jnp.zeros(MAX_AGENTS),
        done=jnp.zeros(MAX_AGENTS, dtype=bool),
    )


def test_normalize_returns_removed():
    print("\n=== Finding 1: normalize_returns is gone (raw value regression) ===")
    check("mappo has no normalize_returns symbol",
          not hasattr(mappo, "normalize_returns"),
          "normalize_returns still defined -> value target still squashed")


def test_masked_advantage_normalization():
    print("\n=== Finding 2/4: advantage normalization uses ACTIVE samples only ===")
    # Active samples have advantages {10, 20}; dead samples carry garbage that
    # must NOT enter the statistics.
    adv = jnp.array([10.0, 20.0, -1000.0, 500.0])
    mask = jnp.array([True, True, False, False])
    out = normalize_advantages_masked(adv, mask)

    active_vals = jnp.array([10.0, 20.0])
    expected_mean = jnp.mean(active_vals)
    expected_std = jnp.std(active_vals)
    manual = (active_vals - expected_mean) / (expected_std + 1e-8)

    check("active entries standardized by active-only mean/std",
          bool(jnp.allclose(out[:2], manual, atol=1e-4)),
          f"got {out[:2]}, expected {manual}")
    # If the dead garbage had leaked into the stats, the active mean would be
    # far off zero. Confirm the active subset is centered.
    check("active advantages are mean-centered (dead garbage excluded)",
          abs(float(jnp.mean(out[:2]))) < 1e-4,
          f"active mean = {float(jnp.mean(out[:2]))}")


def test_value_loss_raw_scale(model, params):
    print("\n=== Finding 1: value_loss is raw-scale (large returns -> large loss) ===")
    rng = jax.random.PRNGKey(1)
    batch = make_real_batch(model, params, rng)
    adv = jnp.zeros((MAX_AGENTS, MAX_PLANETS))  # zero policy loss -> isolate value/q loss

    # Two active real players; give them small vs large raw returns.
    small_ret = jnp.array([5.0, 5.0, 0.0, 0.0])
    large_ret = jnp.array([50.0, 50.0, 0.0, 0.0])

    _, info_small = ppo_loss(model, params, batch, adv, small_ret)
    _, info_large = ppo_loss(model, params, batch, adv, large_ret)
    vl_small = float(info_small["value_loss"])
    vl_large = float(info_large["value_loss"])

    # Raw MSE grows ~quadratically with the target; normalized returns would
    # make both roughly equal (both squashed toward 0).
    check("larger raw returns give substantially larger value_loss",
          vl_large > vl_small * 5.0,
          f"small={vl_small:.3f}, large={vl_large:.3f} (ratio {vl_large/max(vl_small,1e-9):.2f})")


def test_dead_slots_masked(model, params):
    print("\n=== Finding 2/3: dead player slots contribute nothing to the loss ===")
    rng = jax.random.PRNGKey(2)
    batch = make_real_batch(model, params, rng)

    # Invariant the fix relies on: slots >= NUM_AGENTS_PER_GAME are never active.
    dead = batch.is_active_agent[NUM_AGENTS_PER_GAME:]
    check("slots 2,3 have is_active_agent all-False (dead-slot separator holds)",
          bool(jnp.all(~dead)),
          "a phantom slot was marked active -> player_active mask would misfire")

    # A batch of ONLY dead samples must yield ~zero loss (all terms masked).
    dead_batch = jax.tree_util.tree_map(lambda x: x[NUM_AGENTS_PER_GAME:], batch)
    adv = jnp.zeros((MAX_AGENTS - NUM_AGENTS_PER_GAME, MAX_PLANETS))
    ret = jnp.array([50.0, 50.0])  # large returns; must NOT create value/q loss
    loss, info = ppo_loss(model, params, dead_batch, adv, ret)
    check("all-dead batch has ~zero total loss (value + q loss masked out)",
          abs(float(loss)) < 1e-6 and abs(float(info["value_loss"])) < 1e-6
          and abs(float(info["q_loss"])) < 1e-6,
          f"total={float(loss)}, value_loss={float(info['value_loss'])}, q_loss={float(info['q_loss'])}")


def test_ppo_update_no_nan(model, params):
    print("\n=== Sanity: one full ppo_update_step stays finite ===")
    rng = jax.random.PRNGKey(3)
    batch = make_real_batch(model, params, rng)
    optimizer = optax.adam(3e-4)
    opt_state = optimizer.init(params)
    # ppo_update_step now takes the TEAM GAE advantage (BATCH,) and the
    # per-planet COMA advantage (BATCH, MAX_PLANETS) separately; it blends
    # them internally (mappo.blend_advantages).
    coma_adv = jax.random.normal(jax.random.PRNGKey(4), (MAX_AGENTS, MAX_PLANETS))
    team_adv = jax.random.normal(jax.random.PRNGKey(5), (MAX_AGENTS,))
    ret = jnp.array([12.0, -8.0, 0.0, 0.0])
    new_params, _, info = ppo_update_step(model, params, opt_state, optimizer, batch, team_adv, coma_adv, ret)
    all_finite = all(
        bool(jnp.all(jnp.isfinite(leaf)))
        for leaf in jax.tree_util.tree_leaves(new_params)
    )
    check("updated params are all finite (no NaN/inf)", all_finite)
    check("logged losses are finite",
          all(jnp.isfinite(v) for v in info.values()))


def test_feature_ranges():
    print("\n=== Finding 5: every scalar feature channel is finite and in [-1,1] ===")
    rng = jax.random.PRNGKey(7)
    ok_all = True
    finite_all = True
    worst = 0.0
    # Sample several random boards + a couple of forecast steps of evolution.
    for seed in range(5):
        state = init_game_state_jax(jax.random.PRNGKey(seed), NUM_AGENTS_PER_GAME, MAX_STEPS, 4.0)
        fi, fl, _ = run_discounted_forecast(state)
        features, _ = compute_pairwise_features(
            state, jnp.int32(0), jnp.int32(NUM_AGENTS_PER_GAME), fi, fl
        )
        scalar = features[..., :NUM_SCALAR_FEATURES]
        finite_all = finite_all and bool(jnp.all(jnp.isfinite(scalar)))
        worst = max(worst, float(jnp.max(jnp.abs(scalar))))
        ok_all = ok_all and bool(jnp.max(jnp.abs(scalar)) <= 1.001)

    check("all scalar channels finite across sampled boards", finite_all)
    check("all scalar channels within [-1,1] (max |value| <= 1.001)",
          ok_all, f"max abs value observed = {worst:.4f}")


if __name__ == "__main__":
    rng = jax.random.PRNGKey(0)
    model, params = build_model_and_params(rng)

    test_normalize_returns_removed()
    test_masked_advantage_normalization()
    test_value_loss_raw_scale(model, params)
    test_dead_slots_masked(model, params)
    test_ppo_update_no_nan(model, params)
    test_feature_ranges()

    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} check(s) FAILED."))
    sys.exit(1 if _n_fail else 0)
