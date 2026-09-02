"""
Regression tests for the MARL cooperation upgrade:

  PHASE 1 (attention over source planets):
    1 - shapes: __call__ returns enriched embeddings (P, T, 2H), target_score
        (P, T), scalar state_value.
    2 - RATIO CONSISTENCY (critical): recompute_log_probs_and_value under the
        same params reproduces act-time old_log_prob exactly on active agents
        (attention + masks are deterministic -> PPO ratio stays on-policy).
    3 - no-NaN dead slot: a player slot with zero active sources yields finite
        target_score / log_probs (forced-diagonal attention mask).

  PHASE 2 (COMA counterfactual credit) tests are appended once Phase 2 lands.

Follows the marl/tests conventions: builds the model locally (never imports
train.py, which imports wandb), uses check()-style asserts.
"""
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import jax
import jax.numpy as jnp

from training.rollout import act_for_all_players, act_for_player
from training.mappo import Transition, recompute_log_probs_and_value
from physics.forecast import run_discounted_forecast
from models.policy_network import ActorCritic, TRUNK_HIDDEN
from engine.orbit_wars_jax import init_game_state_jax
from training.config import (
    MAX_AGENTS, MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES, MAX_STEPS,
)

PASS = "\033[92mPASS\033[0m"
FAIL = "\033[91mFAIL\033[0m"
NUM_AGENTS_PER_GAME = 2
H = TRUNK_HIDDEN[-1]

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
        capture_legal_mask=td["capture_legal_mask"],
        pooled_summary=td["pooled_summary"],
        sampled_cand_slot=td["sampled_cand_slot"],
        ship_action=td["ship_action"],
        is_active_agent=td["is_active_agent"],
        old_log_prob=td["old_log_prob"],
        old_value=td["old_value"],
        sampled_tgt_is_mine=td["sampled_tgt_is_mine"],
        reward=jnp.zeros(MAX_AGENTS),
        done=jnp.zeros(MAX_AGENTS, dtype=bool),
    )


def test_phase1_shapes(model, params):
    print("\n=== Phase 1: attention-enriched forward-pass shapes ===")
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

    value_logits, target_score, embeddings, state_value = model.apply(
        params, cand_feats, cand_mask, cap_legal, pooled, src_active
    )
    check("embeddings enriched to (P, T, 2H)",
          embeddings.shape == (MAX_PLANETS, MAX_VISIBLE_TARGETS, 2 * H),
          f"got {embeddings.shape}")
    check("target_score is (P, T)",
          target_score.shape == (MAX_PLANETS, MAX_VISIBLE_TARGETS),
          f"got {target_score.shape}")
    check("state_value is scalar", state_value.shape == (), f"got {state_value.shape}")


def test_ratio_consistency(model, params):
    print("\n=== Phase 1: recompute reproduces act-time log-prob (PPO ratio == 1) ===")
    batch = make_real_batch(model, params, jax.random.PRNGKey(5))

    def recompute_one(t):
        new_lp, _, _ = recompute_log_probs_and_value(model, params, t)
        return new_lp

    new_log_probs = jax.vmap(recompute_one)(batch)  # (MAX_AGENTS, MAX_PLANETS)

    active = batch.is_active_agent
    diff = jnp.where(active, jnp.abs(new_log_probs - batch.old_log_prob), 0.0)
    max_diff = float(jnp.max(diff))
    check("recomputed log-prob == act-time old_log_prob on active agents",
          max_diff < 1e-4, f"max |new-old| = {max_diff}")


def test_dead_slot_no_nan(model, params):
    print("\n=== Phase 1: dead player slot (no active sources) stays finite ===")
    state, fi, fl = _make_state_and_forecast(0)
    # Player slot 3 owns no planet in a 2-player game -> is_active_agent all-False.
    action_block, td = act_for_player(
        model, params, state, jnp.int32(3), jnp.int32(NUM_AGENTS_PER_GAME),
        jax.random.PRNGKey(1), fi, fl,
    )
    check("dead-slot is_active_agent all-False",
          bool(jnp.all(~td["is_active_agent"])))
    check("dead-slot log_probs finite (no all-masked-softmax NaN)",
          bool(jnp.all(jnp.isfinite(td["old_log_prob"]))))
    check("dead-slot state_value finite",
          bool(jnp.isfinite(td["old_value"])))


if __name__ == "__main__":
    rng = jax.random.PRNGKey(0)
    model, params = build_model_and_params(rng)

    test_phase1_shapes(model, params)
    test_ratio_consistency(model, params)
    test_dead_slot_no_nan(model, params)

    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} check(s) FAILED."))
    sys.exit(1 if _n_fail else 0)
