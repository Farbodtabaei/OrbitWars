"""
PPO update step: GAE advantage estimation + clipped surrogate loss.
"""
import jax
import jax.numpy as jnp
import optax
from typing import NamedTuple

CLIP_EPS = 0.2
VALUE_COEF = 0.5
Q_COEF = 0.5          # weight of the COMA Q-critic regression loss
ENTROPY_COEF = 0.01
GAE_LAMBDA = 0.95
GAMMA = 0.99


class Transition(NamedTuple):
    candidate_features: jnp.ndarray     # (MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES)
    candidate_mask: jnp.ndarray          # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    capture_legal_mask: jnp.ndarray       # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    pooled_summary: jnp.ndarray            # (2*NUM_FEATURES,)
    sampled_cand_slot: jnp.ndarray          # (MAX_PLANETS,) int32
    ship_action: jnp.ndarray                 # (MAX_PLANETS,) int32
    is_active_agent: jnp.ndarray              # (MAX_PLANETS,) bool
    old_log_prob: jnp.ndarray                  # (MAX_PLANETS,) float32
    old_value: jnp.ndarray                       # () float32 — scalar team V (temporal credit)
    old_coma_adv: jnp.ndarray                     # (MAX_PLANETS,) float32 — per-planet COMA advantage
    sampled_tgt_is_mine: jnp.ndarray               # (MAX_PLANETS,) bool
    reward: jnp.ndarray                              # () float32
    done: jnp.ndarray                                  # () bool


def _safe_entropy(logits: jnp.ndarray, axis=-1) -> jnp.ndarray:
    """Entropy computed via log_softmax, safe against the masked-logit NaN
    trap since callers now use finfo.min (finite) sentinels, never -inf."""
    log_p = jax.nn.log_softmax(logits, axis=axis)
    p = jnp.exp(log_p)
    return -jnp.sum(p * log_p, axis=axis)


def compute_gae(rewards, values, dones, last_value, gamma: float = GAMMA, lam: float = GAE_LAMBDA):
    def scan_body(carry, x):
        next_value, next_advantage = carry
        reward, value, done = x
        not_done = 1.0 - done.astype(jnp.float32)
        delta = reward + gamma * next_value * not_done - value
        advantage = delta + gamma * lam * not_done * next_advantage
        return (value, advantage), advantage

    _, advantages_rev = jax.lax.scan(
        scan_body, (last_value, jnp.float32(0.0)),
        (rewards[::-1], values[::-1], dones[::-1]),
    )
    advantages = advantages_rev[::-1]
    returns = advantages + values
    return advantages, returns


def compute_ship_action_mask(sampled_tgt_is_mine, sampled_capture_legal):
    """(MAX_PLANETS, 4) bool: HALF/ALL/CAPTURE/WAIT.
    HALF/ALL only legal on OWN targets (transfers). CAPTURE only legal on
    non-owned targets that pass the current-garrison legality gate. WAIT
    always legal. No hail-mary ALL-vs-enemy path yet — see note above."""
    half_ok = sampled_tgt_is_mine
    all_ok = sampled_tgt_is_mine
    capture_ok = (~sampled_tgt_is_mine) & sampled_capture_legal
    wait_ok = jnp.ones_like(sampled_tgt_is_mine, dtype=jnp.bool_)
    return jnp.stack([half_ok, all_ok, capture_ok, wait_ok], axis=-1)


def apply_ship_action_mask(ship_logits, ship_action_mask):
    return jnp.where(ship_action_mask, ship_logits, jnp.float32(-1e9))


def recompute_log_probs_and_value(model, params, t: Transition):
    _, target_score, embeddings, new_value = model.apply(
        params, t.candidate_features, t.candidate_mask, t.capture_legal_mask, t.pooled_summary,
        t.is_active_agent,
    )

    target_log_probs_all = jax.nn.log_softmax(target_score, axis=-1)
    target_log_prob = jnp.take_along_axis(
        target_log_probs_all, t.sampled_cand_slot[..., None], axis=-1
    ).squeeze(-1)
    target_entropy = -jnp.sum(jnp.exp(target_log_probs_all) * target_log_probs_all, axis=-1)

    sampled_capture_legal = jnp.take_along_axis(
        t.capture_legal_mask, t.sampled_cand_slot[..., None], axis=-1
    ).squeeze(-1)
    selected_embedding = jnp.take_along_axis(
        embeddings, t.sampled_cand_slot[..., None, None], axis=1
    ).squeeze(1)

    ship_logits = model.apply(
        params, selected_embedding, sampled_capture_legal, method=model.ship_action_logits
    )
    # SAME mask as act_for_player — required for ratio / entropy to be on-policy
    ship_mask = compute_ship_action_mask(t.sampled_tgt_is_mine, sampled_capture_legal)
    ship_logits = apply_ship_action_mask(ship_logits, ship_mask)

    ship_log_probs_all = jax.nn.log_softmax(ship_logits, axis=-1)
    ship_log_prob = jnp.take_along_axis(
        ship_log_probs_all, t.ship_action[..., None].astype(jnp.int32), axis=-1
    ).squeeze(-1)
    ship_entropy = -jnp.sum(jnp.exp(ship_log_probs_all) * ship_log_probs_all, axis=-1)

    new_log_prob = jnp.where(t.is_active_agent, target_log_prob + ship_log_prob, 0.0)
    entropy = jnp.where(t.is_active_agent, target_entropy + ship_entropy, 0.0)

    # COMA Q for the actually-taken target of each planet. Deterministic from
    # stored tensors, so others_context reconstructs exactly as at act-time.
    # This is regressed toward the team return (raw), giving the Q-critic a
    # per-planet target while the counterfactual advantage was fixed at rollout.
    coma_q = model.apply(
        params, embeddings, t.pooled_summary, t.sampled_cand_slot, t.ship_action,
        t.is_active_agent, method=model.coma_q,
    )  # (MAX_PLANETS, MAX_VISIBLE_TARGETS)
    q_chosen = jnp.take_along_axis(
        coma_q, t.sampled_cand_slot[..., None], axis=-1
    ).squeeze(-1)  # (MAX_PLANETS,)
    return new_log_prob, new_value, entropy, q_chosen


def ppo_loss(model, params, batch: Transition, advantages: jnp.ndarray, returns: jnp.ndarray):
    """
    batch: Transition with leading axis (BATCH,) over flattened (env, player, step).
    advantages: (BATCH, MAX_PLANETS) — PER-PLANET COMA advantage, pre-normalized
      (active-masked) by the caller.
    returns: (BATCH,) — team return G_t (raw, NOT normalized). Both the scalar
      team critic V and the per-planet COMA Q-head regress this same target.

    Objective = clipped per-planet policy loss + scalar V loss + COMA Q loss +
    entropy bonus. No tactic-specific bonus term (avoids biasing strategy).
    """
    def per_sample(t: Transition, adv, ret):
        new_log_prob, new_value, entropy, q_chosen = recompute_log_probs_and_value(model, params, t)

        active_f = t.is_active_agent.astype(jnp.float32)          # (MAX_PLANETS,)
        n_active = jnp.maximum(jnp.sum(active_f), 1.0)
        # A whole player slot is "real" iff it controls at least one actionable
        # planet this step. Dead slots (players 2/3 in a 2-player game) have
        # is_active_agent all-False -> player_active is 0, so they contribute
        # nothing to any loss term and are excluded from the batch averaging.
        player_active = jnp.any(t.is_active_agent).astype(jnp.float32)

        # Per-planet surrogate: each planet's ratio is weighted by ITS OWN COMA
        # advantage `adv[i]` (not one shared scalar) -> per-planet credit.
        ratio = jnp.exp(new_log_prob - t.old_log_prob)           # (MAX_PLANETS,)
        surr1 = ratio * adv                                       # adv: (MAX_PLANETS,)
        surr2 = jnp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv
        policy_loss = -jnp.sum(jnp.minimum(surr1, surr2) * active_f) / n_active

        # Scalar team-value regression (temporal credit). Raw `ret`, no clip,
        # masked by player_active so the critic never fits phantom players.
        value_loss = 0.5 * jnp.square(new_value - ret) * player_active

        # COMA Q-critic regression: each active planet's taken-action Q -> the
        # same raw team return. Masked/averaged over active planets only.
        q_loss = 0.5 * jnp.sum(jnp.square(q_chosen - ret) * active_f) / n_active

        entropy_bonus = jnp.sum(entropy * active_f) / n_active

        total = (policy_loss + VALUE_COEF * value_loss + Q_COEF * q_loss
                 - ENTROPY_COEF * entropy_bonus)
        return total, (policy_loss, value_loss, q_loss, entropy_bonus, player_active)

    losses, (p_losses, v_losses, q_losses, ents, actives) = jax.vmap(per_sample)(
        batch, advantages, returns
    )

    # Active-masked mean: average every term over real-player samples only.
    # Otherwise jnp.mean over the full batch scales policy+entropy down by the
    # ~50% dead-slot fraction (their terms are 0) while value keeps full
    # weight, silently distorting the loss-term ratio.
    n_active_samples = jnp.maximum(jnp.sum(actives), 1.0)
    total_loss = jnp.sum(losses * actives) / n_active_samples

    info = {
        "total_loss": total_loss,
        "policy_loss": jnp.sum(p_losses * actives) / n_active_samples,
        "value_loss": jnp.sum(v_losses * actives) / n_active_samples,
        "q_loss": jnp.sum(q_losses * actives) / n_active_samples,
        "entropy": jnp.sum(ents * actives) / n_active_samples,
    }
    return total_loss, info


def normalize_advantages_masked(advantages: jnp.ndarray, mask: jnp.ndarray,
                                 eps: float = 1e-8) -> jnp.ndarray:
    """Standardize the PER-PLANET COMA advantages using statistics over ACTIVE
    PLANET entries only (mask is (BATCH, MAX_PLANETS) = is_active_agent), so
    inactive planets and dead player slots don't bias the mean/std applied to
    real per-planet advantages. Inactive entries get normalized too but never
    contribute to any loss term (see ppo_loss's active_f mask).

    NOTE: returns are deliberately NOT normalized — V and the COMA Q-head both
    regress raw returns to stay scale-coherent with raw GAE / raw rewards."""
    mask_f = mask.astype(jnp.float32)
    n = jnp.maximum(jnp.sum(mask_f), 1.0)
    mean = jnp.sum(advantages * mask_f) / n
    var = jnp.sum(jnp.square(advantages - mean) * mask_f) / n
    return (advantages - mean) / (jnp.sqrt(var) + eps)


def ppo_update_step(model, params, opt_state, optimizer, batch: Transition,
                     advantages: jnp.ndarray, returns: jnp.ndarray):
    # Per-planet COMA advantage, normalized once over active-planet entries.
    # advantages: (BATCH, MAX_PLANETS); mask matches on is_active_agent.
    advantages = normalize_advantages_masked(advantages, batch.is_active_agent)
    grad_fn = jax.value_and_grad(ppo_loss, argnums=1, has_aux=True)
    (loss, info), grads = grad_fn(model, params, batch, advantages, returns)
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, info