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
import optax

from training.rollout import act_for_all_players, act_for_player
from training.mappo import (
    Transition, recompute_log_probs_and_value, ppo_loss, ppo_update_step,
    normalize_advantages_masked,
)
from physics.forecast import run_discounted_forecast
from models.policy_network import ActorCritic, TRUNK_HIDDEN, mask_target_score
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
        jnp.zeros((MAX_PLANETS,), dtype=jnp.int32),  # sampled_cand_slot
        jnp.zeros((MAX_PLANETS,), dtype=jnp.int32),  # ship_action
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

    target_score, embeddings, state_value = model.apply(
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
        new_lp, _, _, _ = recompute_log_probs_and_value(model, params, t)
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


def test_coma_counterfactual_math(model, params):
    print("\n=== Phase 2: COMA counterfactual math + rollout-stored advantage ===")
    state, fi, fl = _make_state_and_forecast(0)
    _, td = act_for_player(
        model, params, state, jnp.int32(0), jnp.int32(NUM_AGENTS_PER_GAME),
        jax.random.PRNGKey(5), fi, fl,
    )
    # Independently reproduce Q + target_score from the stored decisions.
    target_score, embeddings, _ = model.apply(
        params, td["candidate_features"], td["candidate_mask"],
        td["capture_legal_mask"], td["pooled_summary"], td["is_active_agent"],
    )
    coma_q = model.apply(
        params, embeddings, td["pooled_summary"], td["sampled_cand_slot"],
        td["ship_action"], td["is_active_agent"], method=model.coma_q,
    )
    # The baseline must marginalize over the SAME distribution that produced the
    # action, i.e. the ledger-masked one. __call__ now returns a RAW (unmasked)
    # target_score, so the mask has to be reapplied here exactly as the rollout
    # does -- softmaxing the raw score gives a different, wrong baseline.
    tgt_probs = jax.nn.softmax(
        mask_target_score(target_score, td["target_mask"]), axis=-1)
    baseline = jnp.sum(tgt_probs * coma_q, axis=-1)
    q_chosen = jnp.take_along_axis(coma_q, td["sampled_cand_slot"][:, None], axis=1).squeeze(-1)
    expected_adv = jnp.where(td["is_active_agent"], q_chosen - baseline, 0.0)

    check("stored old_coma_adv == Q_chosen - E_pi[Q] (counterfactual + determinism)",
          bool(jnp.allclose(expected_adv, td["old_coma_adv"], atol=1e-4)),
          f"max diff = {float(jnp.max(jnp.abs(expected_adv - td['old_coma_adv'])))}")
    inactive = ~td["is_active_agent"]
    check("coma_adv == 0 on inactive planets",
          bool(jnp.all(jnp.abs(jnp.where(inactive, td["old_coma_adv"], 0.0)) < 1e-6)))
    check("Q is finite everywhere (no softmax/mask inside -> NaN-free)",
          bool(jnp.all(jnp.isfinite(coma_q))))


def test_recompute_q_matches_rollout(model, params):
    print("\n=== Phase 2: recompute-time Q_chosen reconstructs the rollout advantage ===")
    batch = make_real_batch(model, params, jax.random.PRNGKey(6))

    def recompute_q(t):
        _, _, _, q_chosen = recompute_log_probs_and_value(model, params, t)
        return q_chosen

    q_chosen = jax.vmap(recompute_q)(batch)  # (MAX_AGENTS, MAX_PLANETS)

    # Rebuild the baseline the same way the loss path would, and confirm the
    # per-planet (Q_chosen - baseline) matches the stored old_coma_adv on active
    # agents -> others_context reconstructs identically to act-time.
    def baseline_for(t):
        target_score, embeddings, _ = model.apply(
            params, t.candidate_features, t.candidate_mask, t.capture_legal_mask,
            t.pooled_summary, t.is_active_agent,
        )
        coma_q = model.apply(
            params, embeddings, t.pooled_summary, t.sampled_cand_slot,
            t.ship_action, t.is_active_agent, method=model.coma_q,
        )
        return jnp.sum(
            jax.nn.softmax(mask_target_score(target_score, t.target_mask), axis=-1)
            * coma_q, axis=-1)

    baseline = jax.vmap(baseline_for)(batch)
    recomputed_adv = jnp.where(batch.is_active_agent, q_chosen - baseline, 0.0)
    diff = jnp.where(batch.is_active_agent, jnp.abs(recomputed_adv - batch.old_coma_adv), 0.0)
    check("recomputed per-planet advantage == rollout old_coma_adv on active agents",
          float(jnp.max(diff)) < 1e-4, f"max diff = {float(jnp.max(diff))}")


def test_q_loss_raw_scale(model, params):
    print("\n=== Phase 2: q_loss is raw-scale (larger raw return -> larger q_loss) ===")
    batch = make_real_batch(model, params, jax.random.PRNGKey(1))
    adv = jnp.zeros((MAX_AGENTS, MAX_PLANETS))  # isolate value/q loss
    small_ret = jnp.array([5.0, 5.0, 0.0, 0.0])
    large_ret = jnp.array([50.0, 50.0, 0.0, 0.0])
    _, info_s = ppo_loss(model, params, batch, adv, small_ret)
    _, info_l = ppo_loss(model, params, batch, adv, large_ret)
    ql_s, ql_l = float(info_s["q_loss"]), float(info_l["q_loss"])
    check("larger raw returns give substantially larger q_loss",
          ql_l > ql_s * 5.0, f"small={ql_s:.3f}, large={ql_l:.3f}")


def test_per_planet_advantage_normalization():
    print("\n=== Phase 2: per-planet advantage normalization uses active entries only ===")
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
    print("\n=== Phase 2: full ppo_update_step stays finite with per-planet advantages ===")
    batch = make_real_batch(model, params, jax.random.PRNGKey(3))
    optimizer = optax.adam(3e-4)
    opt_state = optimizer.init(params)
    # ppo_update_step now takes the TEAM GAE advantage (BATCH,) and the
    # per-planet COMA advantage (BATCH, MAX_PLANETS) separately; it blends
    # them internally (mappo.blend_advantages).
    coma_adv = jax.random.normal(jax.random.PRNGKey(9), (MAX_AGENTS, MAX_PLANETS))
    team_adv = jax.random.normal(jax.random.PRNGKey(10), (MAX_AGENTS,))
    ret = jnp.array([12.0, -8.0, 0.0, 0.0])
    new_params, _, info = ppo_update_step(model, params, opt_state, optimizer, batch, team_adv, coma_adv, ret)
    check("updated params all finite",
          all(bool(jnp.all(jnp.isfinite(l))) for l in jax.tree_util.tree_leaves(new_params)))
    check("logged losses finite (incl. q_loss)",
          all(jnp.isfinite(v) for v in info.values()) and "q_loss" in info)


if __name__ == "__main__":
    rng = jax.random.PRNGKey(0)
    model, params = build_model_and_params(rng)

    # Phase 1
    test_phase1_shapes(model, params)
    test_ratio_consistency(model, params)
    test_dead_slot_no_nan(model, params)
    # Phase 2
    test_coma_counterfactual_math(model, params)
    test_recompute_q_matches_rollout(model, params)
    test_q_loss_raw_scale(model, params)
    test_per_planet_advantage_normalization()
    test_ppo_update_finite(model, params)

    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} check(s) FAILED."))
    sys.exit(1 if _n_fail else 0)
