"""Regression tests for the attention-enriched actor-critic.

  1 - shapes: __call__ returns enriched embeddings (P, T, 2H), target_score
      (P, T), and a PER-PLANET value (P,).
  2 - RATIO CONSISTENCY (critical): recompute_log_probs_and_value under the same
      params reproduces act-time old_log_prob exactly on active agents, so the
      PPO ratio starts at 1 and stays on-policy.
  3 - no-NaN dead slot: a player slot with zero active sources yields finite
      target_score / log_probs / values (forced-diagonal attention mask).
  4 - masked advantage normalization and a finite end-to-end PPO update.

Builds the model locally (never imports train.py, which imports wandb).
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp
import optax

from training.rollout import act_for_all_players, act_for_player
from training.mappo import (
    Transition, recompute_log_probs_and_value, ppo_update_step,
    normalize_advantages_masked,
)
from physics.forecast import run_discounted_forecast
from models.policy_network import ActorCritic, TRUNK_HIDDEN
from engine.orbit_wars_jax import init_game_state_jax
from training.config import (
    MAX_AGENTS, MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES, MAX_STEPS,
)

PASS, FAIL = "PASS", "FAIL"
NUM_AGENTS_PER_GAME = 2
H = TRUNK_HIDDEN[-1]

_n_fail = 0


def check(name, condition, detail=""):
    global _n_fail
    ok = bool(condition)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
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
        jnp.zeros((MAX_PLANETS, 2 * hidden_dim)),   # selected_embedding is 2H wide
        jnp.zeros((MAX_PLANETS,), dtype=bool),
        jnp.zeros((MAX_PLANETS,), dtype=bool),      # source_active_mask
        method=model.init_all,
    )
    return model, params


def _make_state_and_forecast(seed):
    state = init_game_state_jax(jax.random.PRNGKey(seed), NUM_AGENTS_PER_GAME, MAX_STEPS, 4.0)
    fi, fl, _ = run_discounted_forecast(state)
    return state, fi, fl


def make_real_batch(model, params, rng):
    """One env step -> a (MAX_AGENTS,) batch of real Transitions."""
    state, fi, fl = _make_state_and_forecast(0)
    _, td = act_for_all_players(
        model, params, state, jnp.int32(NUM_AGENTS_PER_GAME), rng, fi, fl
    )
    return Transition(
        candidate_features=td["candidate_features"],
        candidate_mask=td["candidate_mask"],
        capture_sufficiency=td["capture_sufficiency"],
        # Effective candidate set realized by the rollout claim scan, and the
        # realized ship-action legality mask. PPO must replay both verbatim or
        # the ratio is off-policy from epoch 0.
        target_mask=td["target_mask"],
        pooled_summary=td["pooled_summary"],
        sampled_cand_slot=td["sampled_cand_slot"],
        ship_action=td["ship_action"],
        is_active_agent=td["is_active_agent"],
        is_agent_alive=td["is_agent_alive"],
        ship_action_mask=td["ship_action_mask"],
        old_log_prob=td["old_log_prob"],
        old_value=td["old_value"],
        sampled_tgt_is_mine=td["sampled_tgt_is_mine"],
        reward=jnp.zeros((MAX_AGENTS, MAX_PLANETS)),
        done=jnp.zeros(MAX_AGENTS, dtype=bool),
    )


def test_forward_shapes(model, params):
    print("\n=== Attention-enriched forward-pass shapes ===")
    state, fi, fl = _make_state_and_forecast(0)
    from features.pairwise_features import compute_pairwise_features
    from features.vision import select_visible_targets_all_sources, gather_visible_features
    from models.policy_network import build_pooled_summary

    features_full, valid_mask = compute_pairwise_features(
        state, jnp.int32(0), jnp.int32(NUM_AGENTS_PER_GAME), fi, fl
    )
    cand_idx, cand_mask = select_visible_targets_all_sources(state)
    cand_feats = gather_visible_features(features_full, cand_idx, cand_mask)
    cap_legal = jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool)
    pooled = build_pooled_summary(features_full, valid_mask)
    src_active = jnp.zeros((MAX_PLANETS,), dtype=bool).at[0].set(True)

    target_score, embeddings, planet_value = model.apply(
        params, cand_feats, cand_mask, cap_legal, pooled, src_active
    )
    check("embeddings enriched to (P, T, 2H)",
          embeddings.shape == (MAX_PLANETS, MAX_VISIBLE_TARGETS, 2 * H),
          f"got {embeddings.shape}")
    check("target_score is (P, T)",
          target_score.shape == (MAX_PLANETS, MAX_VISIBLE_TARGETS),
          f"got {target_score.shape}")
    check("value is per planet, (P,)", planet_value.shape == (MAX_PLANETS,),
          f"got {planet_value.shape}")


def test_ratio_consistency(model, params):
    print("\n=== Recompute reproduces act-time log-prob (PPO ratio == 1) ===")
    batch = make_real_batch(model, params, jax.random.PRNGKey(5))

    def recompute_one(t):
        new_lp, _, _ = recompute_log_probs_and_value(model, params, t)
        return new_lp

    new_log_probs = jax.vmap(recompute_one)(batch)  # (MAX_AGENTS, MAX_PLANETS)

    diff = jnp.where(batch.is_active_agent, jnp.abs(new_log_probs - batch.old_log_prob), 0.0)
    max_diff = float(jnp.max(diff))
    check("recomputed log-prob == act-time old_log_prob on active agents",
          max_diff < 1e-4, f"max |new-old| = {max_diff}")


def test_value_is_recomputed_consistently(model, params):
    print("\n=== Recompute reproduces act-time per-planet value ===")
    batch = make_real_batch(model, params, jax.random.PRNGKey(5))

    def recompute_one(t):
        _, v, _ = recompute_log_probs_and_value(model, params, t)
        return v

    v_new = jax.vmap(recompute_one)(batch)
    diff = jnp.where(batch.is_agent_alive, jnp.abs(v_new - batch.old_value), 0.0)
    check("recomputed V_i == stored V_i on owned planets",
          float(jnp.max(diff)) < 1e-4, f"max diff = {float(jnp.max(diff))}")


def test_dead_slot_no_nan(model, params):
    print("\n=== Dead player slot (no active sources) stays finite ===")
    state, fi, fl = _make_state_and_forecast(0)
    # Player slot 3 owns no planet in a 2-player game -> is_active_agent all-False.
    action_block, td = act_for_player(
        model, params, state, jnp.int32(3), jnp.int32(NUM_AGENTS_PER_GAME),
        jax.random.PRNGKey(1), fi, fl,
    )
    check("dead-slot is_active_agent all-False",
          bool(jnp.all(~td["is_active_agent"])))
    check("dead-slot is_agent_alive all-False",
          bool(jnp.all(~td["is_agent_alive"])))
    check("dead-slot log_probs finite (no all-masked-softmax NaN)",
          bool(jnp.all(jnp.isfinite(td["old_log_prob"]))))
    check("dead-slot per-planet values finite",
          bool(jnp.all(jnp.isfinite(td["old_value"]))))


def test_alive_is_wider_than_active(model, params):
    print("\n=== is_agent_alive is the critic's mask, is_active_agent the actor's ===")
    state, fi, fl = _make_state_and_forecast(0)
    _, td = act_for_player(
        model, params, state, jnp.int32(0), jnp.int32(NUM_AGENTS_PER_GAME),
        jax.random.PRNGKey(1), fi, fl,
    )
    alive, active = td["is_agent_alive"], td["is_active_agent"]
    check("every acting planet is also alive",
          bool(jnp.all(~active | alive)),
          f"{int(jnp.sum(active & ~alive))} active planets not owned")
    check("alive matches the planets the player owns",
          int(jnp.sum(alive)) == int(jnp.sum(
              (state.planets[:, 1] == 0.0) & state.planet_mask)),
          f"alive={int(jnp.sum(alive))}")


def test_per_planet_advantage_normalization():
    print("\n=== Advantage normalization uses active entries only ===")
    # (BATCH=2, P=4) advantages; only two active entries carry real values, the
    # rest is garbage that must be excluded from mean/std.
    adv = jnp.array([[10.0, -999.0, 500.0, -999.0],
                     [20.0, -999.0, -999.0, 300.0]])
    mask = jnp.array([[True, False, False, False],
                      [True, False, False, False]])
    out = normalize_advantages_masked(adv, mask)
    active_vals = jnp.array([10.0, 20.0])
    manual = (active_vals - jnp.mean(active_vals)) / (jnp.std(active_vals) + 1e-8)
    got = jnp.array([out[0, 0], out[1, 0]])
    check("active entries standardized by active-only mean/std",
          bool(jnp.allclose(got, manual, atol=1e-4)), f"got {got}, expected {manual}")


def test_ppo_update_finite(model, params):
    print("\n=== ppo_update_step stays finite with per-planet advantages ===")
    batch = make_real_batch(model, params, jax.random.PRNGKey(3))
    optimizer = optax.adam(3e-4)
    opt_state = optimizer.init(params)
    adv = jax.random.normal(jax.random.PRNGKey(9), (MAX_AGENTS, MAX_PLANETS))
    ret = jax.random.normal(jax.random.PRNGKey(10), (MAX_AGENTS, MAX_PLANETS)) * 5.0
    new_params, _, info = ppo_update_step(
        model, params, opt_state, optimizer, batch, adv, ret
    )
    check("updated params all finite",
          all(bool(jnp.all(jnp.isfinite(l))) for l in jax.tree_util.tree_leaves(new_params)))
    check("logged losses finite, and no stale q_loss key",
          all(bool(jnp.isfinite(v)) for v in info.values()) and "q_loss" not in info,
          f"info keys {sorted(info.keys())}")


if __name__ == "__main__":
    model, params = build_model_and_params(jax.random.PRNGKey(0))

    test_forward_shapes(model, params)
    test_ratio_consistency(model, params)
    test_value_is_recomputed_consistently(model, params)
    test_dead_slot_no_nan(model, params)
    test_alive_is_wider_than_active(model, params)
    test_per_planet_advantage_normalization()
    test_ppo_update_finite(model, params)

    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} check(s) FAILED."))
    sys.exit(1 if _n_fail else 0)
