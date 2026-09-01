"""
PPO update step: GAE advantage estimation + clipped surrogate loss.
"""
import jax
import jax.numpy as jnp
import optax
from typing import NamedTuple

CLIP_EPS = 0.2
VALUE_COEF = 0.5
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
    old_value: jnp.ndarray                       # () float32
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
        params, t.candidate_features, t.candidate_mask, t.capture_legal_mask, t.pooled_summary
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
    return new_log_prob, new_value, entropy


def ppo_loss(model, params, batch: Transition, advantages: jnp.ndarray, returns: jnp.ndarray):
    """
    batch: Transition with leading axis (BATCH,) over flattened (env, player, step).
    advantages, returns: (BATCH,) — pre-normalized by the caller.

    NOTE: no capture-attribution / tactic-specific bonus term here — the
    objective is deliberately just the clipped policy loss + value loss +
    entropy bonus, per the decision to avoid biasing which strategy PPO
    converges to.
    """
    def per_sample(t: Transition, adv, ret):
        new_log_prob, new_value, entropy = recompute_log_probs_and_value(model, params, t)

        active_f = t.is_active_agent.astype(jnp.float32)
        n_active = jnp.maximum(jnp.sum(active_f), 1.0)

        ratio = jnp.exp(new_log_prob - t.old_log_prob)
        surr1 = ratio * adv
        surr2 = jnp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv
        policy_loss = -jnp.sum(jnp.minimum(surr1, surr2) * active_f) / n_active

        value_pred_clipped = t.old_value + jnp.clip(new_value - t.old_value, -CLIP_EPS, CLIP_EPS)
        value_loss_unclipped = jnp.square(new_value - ret)
        value_loss_clipped = jnp.square(value_pred_clipped - ret)
        value_loss = 0.5 * jnp.maximum(value_loss_unclipped, value_loss_clipped)

        entropy_bonus = jnp.sum(entropy * active_f) / n_active

        total = policy_loss + VALUE_COEF * value_loss - ENTROPY_COEF * entropy_bonus
        return total, (policy_loss, value_loss, entropy_bonus)

    losses, (p_losses, v_losses, ents) = jax.vmap(per_sample)(batch, advantages, returns)

    info = {
        "total_loss": jnp.mean(losses),
        "policy_loss": jnp.mean(p_losses),
        "value_loss": jnp.mean(v_losses),
        "entropy": jnp.mean(ents),
    }
    return jnp.mean(losses), info


def normalize_advantages(advantages: jnp.ndarray, eps: float = 1e-8) -> jnp.ndarray:
    return (advantages - jnp.mean(advantages)) / (jnp.std(advantages) + eps)


def normalize_returns(returns: jnp.ndarray, eps: float = 1e-8) -> jnp.ndarray:
    return (returns - jnp.mean(returns)) / (jnp.std(returns) + eps)


def ppo_update_step(model, params, opt_state, optimizer, batch: Transition,
                     advantages: jnp.ndarray, returns: jnp.ndarray):
    advantages = normalize_advantages(advantages)
    returns = normalize_returns(returns)
    grad_fn = jax.value_and_grad(ppo_loss, argnums=1, has_aux=True)
    (loss, info), grads = grad_fn(model, params, batch, advantages, returns)
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, info