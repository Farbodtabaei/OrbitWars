"""
PPO update step: GAE advantage estimation + clipped surrogate loss.
"""
import jax
import jax.numpy as jnp
import optax
from typing import NamedTuple

from models.policy_network import mask_target_score
from training.config import MIN_SOURCE_SHIPS

CLIP_EPS = 0.2
# 0.25, not the usual 0.5: returns are raw and the terminal bonus is large against a
# per-step std well under 1, so the value gradient outweighs the policy gradient by
# roughly an order of magnitude. The ~0.25 explained_variance this was first sized
# against is stale -- it now runs ~0.78 -- so 0.5 is worth retrying once the reward
# changes below have settled. Actor and critic share the trunk, so this coefficient
# also sets how much of the shared representation value regression owns.
VALUE_COEF = 0.25
# 0.01 let the policy collapse onto WAIT: entropy fell 2.46 -> 1.78 while wait_frac
# rose 0.55 -> 0.94, monotonically, in every run. The league then showed the learner
# losing 9 games in 10 to its OWN earlier, higher-entropy checkpoints -- so this is
# degradation from exploration collapse, not convergence to a better equilibrium.
# It is also why four separate reward changes did nothing: they altered the value of
# attacking, and a policy that has stopped sampling attacks cannot learn from that.
ENTROPY_COEF = 0.03
GAE_LAMBDA = 0.95
# 0.997, not 0.99, against EPISODE_STEPS=500. At 0.99 the horizon is ~100 steps, so
# the terminal reward was discounted to 0.99**300 ~ 0.05 from mid-game and no
# magnitude could make it visible -- the policy could only see the dense shaping.
GAMMA = 0.997
# Team returns have std ~55 (68% of games end in a +-45..95 elimination); scaled to ~5.5,
# the range the per-planet critic was tuned for. The policy term is scale-free.
VALUE_TARGET_SCALE = 0.1
# Weight of the normalized TEAM advantage added to the normalized per-planet one.
# Per-planet credit alone was measured biased at the take/wait margin (-1.0 reward units
# at ckpt 149); team credit alone never trained the ship head (entropy stayed ~0.96x
# uniform for 400 iters) because one advantage shared by ~15 planets is too diluted.
# 1.0 keeps the per-planet signal at full strength and adds enough outcome signal to
# turn the measured take/wait bias around.
W_TEAM = 1.0


class Transition(NamedTuple):
    candidate_features: jnp.ndarray     # (MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES)
    candidate_mask: jnp.ndarray          # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    capture_sufficiency: jnp.ndarray       # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    target_mask: jnp.ndarray               # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    pooled_summary: jnp.ndarray             # (2*NUM_FEATURES,)
    sampled_cand_slot: jnp.ndarray           # (MAX_PLANETS,) int32
    ship_action: jnp.ndarray                  # (MAX_PLANETS,) int32
    is_active_agent: jnp.ndarray               # (MAX_PLANETS,) bool — chose an action
    is_agent_alive: jnp.ndarray                 # (MAX_PLANETS,) bool — owned at step start
    ship_action_mask: jnp.ndarray                # (MAX_PLANETS, NUM_SHIP_ACTIONS) bool
    old_log_prob: jnp.ndarray                    # (MAX_PLANETS,) float32
    old_value: jnp.ndarray                         # (MAX_PLANETS,) float32 — per-planet V
    old_team_heads: jnp.ndarray                    # (MAX_PLANETS,) float32 — see team_value
    sampled_tgt_is_mine: jnp.ndarray                # (MAX_PLANETS,) bool
    reward: jnp.ndarray                               # (MAX_PLANETS,) float32 — attributed
    team_reward: jnp.ndarray                          # () float32 — the player's reward
    done: jnp.ndarray                                   # () bool


def _safe_entropy(logits: jnp.ndarray, axis=-1) -> jnp.ndarray:
    """Entropy computed via log_softmax, safe against the masked-logit NaN
    trap since callers now use finfo.min (finite) sentinels, never -inf."""
    log_p = jax.nn.log_softmax(logits, axis=axis)
    p = jnp.exp(log_p)
    return -jnp.sum(p * log_p, axis=axis)


def team_value(planet_values, alive):
    """The player's V: the mean of its owned planets' heads, each of which predicts the
    team value from its own vantage. A mean, not a sum, so the value gradient does not
    grow with planet count and crowd the policy out of the global-norm clip."""
    alive_f = alive.astype(jnp.float32)
    return jnp.sum(planet_values * alive_f, axis=-1) / jnp.maximum(jnp.sum(alive_f, axis=-1), 1.0)


def compute_planet_gae(rewards, values, alive_next, dones, last_value,
                       gamma: float = GAMMA, lam: float = GAE_LAMBDA):
    """Per-planet GAE. Each source planet carries its OWN trace over its own
    attributed reward stream, which is what makes the temporal credit per-agent:
    a capture that lands 30 steps after the launch flows back to the planet that
    launched, not to whoever happened to own something when it resolved.

    rewards, values: (T, MAX_PLANETS)
    alive_next: (T, MAX_PLANETS) bool — planet still ours at t+1
    dones: (T,) bool — episode boundary
    last_value: (MAX_PLANETS,) bootstrap V at the state after the window

    A planet's trace terminates when the planet changes hands, exactly as an
    episode's does on `done`: the reward booked for losing it is that trace's
    final reward, with no bootstrap past it.
    """
    cont = (1.0 - dones[:, None].astype(jnp.float32)) * alive_next.astype(jnp.float32)
    return _gae_scan(rewards, values, cont, last_value, gamma, lam)


def compute_team_gae(rewards, values, dones, last_value,
                     gamma: float = GAMMA, lam: float = GAE_LAMBDA):
    """Team GAE for one player. rewards, values, dones: (T,); last_value: ().

    Supplies what per-planet traces measurably miss: a planet's loss lands on its own
    trace while its capture's value -- the new planet's future and, above all, the game
    outcome -- is split across the team or dropped. The trace ends only at `done`.
    """
    return _gae_scan(rewards, values, 1.0 - dones.astype(jnp.float32), last_value, gamma, lam)


def _gae_scan(rewards, values, cont, last_value, gamma, lam):
    """Backward GAE over a leading time axis; any trailing shape."""
    def scan_body(carry, x):
        next_value, next_advantage = carry
        reward, value, c = x
        delta = reward + gamma * next_value * c - value
        advantage = delta + gamma * lam * c * next_advantage
        return (value, advantage), advantage

    _, advantages_rev = jax.lax.scan(
        scan_body, (last_value, jnp.zeros_like(last_value)),
        (rewards[::-1], values[::-1], cont[::-1]),
    )
    advantages = advantages_rev[::-1]
    returns = advantages + values
    return advantages, returns


def compute_ship_action_mask(sampled_tgt_is_mine, has_free_target, send_sizes,
                              capture_suffices=True):
    """(..., 4) bool over HALF/ALL/CAPTURE/WAIT.

    send_sizes: (..., 3) float — ships HALF/ALL/CAPTURE would each actually send,
    from `compute_send_sizes`. Legality is decided from the realized size, which is
    why the caller passes it in rather than this deciding and the caller resizing.

    capture_suffices: (...) bool — does the CAPTURE size actually flip the target at
    its OWN arrival time (`rollout.resolve_capture_size`)? Defaults True for callers
    that have not solved it.

    The rules:
      * HALF and ALL are legal against any target, own or foreign. Massing has to be
        expressible, so attacking must not require out-shipping the target alone.
      * CAPTURE is foreign-only: "send the ships still missing" is meaningless on a
        planet you hold, where HALF/ALL reinforce instead.
      * A foreign send must clear MIN_SOURCE_SHIPS on its own size. This is a
        legality condition, never a round-up — a round-up collapses distinct actions
        onto one size and manufactures 10-ship fleets out of 3-ship intentions.
        Own-target transfers are exempt: consolidating is not attrition food.
      * A zero-ship send is illegal everywhere; it would compete with WAIT.
      * has_free_target=False means every reachable target already has enough
        co-arriving sibling ships, so only WAIT stays legal.
      * CAPTURE is illegal when it would not actually capture. Its contract is
        "send exactly the ships still missing", so a size that bounces off the
        target is a broken promise the head cannot learn around; HALF and ALL are
        still there for massing.
      * CAPTURE is illegal when its size equals an already-legal action's, which
        happens at gap >= src (CAPTURE == ALL) and gap == floor(src/2)
        (CAPTURE == HALF). Nothing is lost: the duplicate sends the same ships.
        Stated over sizes rather than over gap/src so it stays correct if
        `compute_send_sizes` changes. Enumerated in tests/capture_size_test.py.

    WAIT is unconditionally legal, so no row is ever fully masked.
    """
    ones = jnp.ones_like(sampled_tgt_is_mine, dtype=jnp.bool_)
    # Foreign sends must clear the floor on their own; own-target sends need only
    # be non-empty.
    size_ok = (send_sizes >= MIN_SOURCE_SHIPS) | sampled_tgt_is_mine[..., None]
    usable = size_ok & (send_sizes > 0.0)
    half_ok = has_free_target & usable[..., 0]
    all_ok = has_free_target & usable[..., 1]
    # Compared only against actions that are THEMSELVES legal: a size shared with an
    # illegal action is not a duplicate, since that action cannot be chosen.
    capture_size = send_sizes[..., 2]
    capture_distinct = (
        (~half_ok | (capture_size != send_sizes[..., 0]))
        & (~all_ok | (capture_size != send_sizes[..., 1]))
    )
    capture_ok = (
        (~sampled_tgt_is_mine) & has_free_target & usable[..., 2] & capture_distinct
        & jnp.asarray(capture_suffices, dtype=jnp.bool_)
    )
    wait_ok = ones
    return jnp.stack([half_ok, all_ok, capture_ok, wait_ok], axis=-1)


def apply_ship_action_mask(ship_logits, ship_action_mask):
    """finfo.min (not -1e9, not -inf) keeps log_softmax finite even if a row
    were ever fully masked; WAIT is always legal so that cannot actually occur."""
    return jnp.where(ship_action_mask, ship_logits, jnp.finfo(ship_logits.dtype).min)


def recompute_log_probs_and_value(model, params, t: Transition):
    raw_target_score, embeddings, new_value, new_team_heads = model.apply(
        params, t.candidate_features, t.candidate_mask, t.capture_sufficiency, t.pooled_summary,
        t.is_active_agent, with_team_value=True,
    )

    # Replay the EXACT effective candidate set the behaviour policy sampled
    # under. `target_mask` already folds in both the vision candidate mask and
    # the sibling-commitment exclusions from the rollout's claim scan. Under the
    # sequential factorization pi(a_1..a_n) = prod_i pi(a_i | claims_<i), this
    # conditioning is what makes the per-planet log-prob (and hence the PPO
    # ratio) correct rather than merely approximate.
    target_score = mask_target_score(raw_target_score, t.target_mask)

    target_log_probs_all = jax.nn.log_softmax(target_score, axis=-1)
    target_log_prob = jnp.take_along_axis(
        target_log_probs_all, t.sampled_cand_slot[..., None], axis=-1
    ).squeeze(-1)
    target_entropy = -jnp.sum(jnp.exp(target_log_probs_all) * target_log_probs_all, axis=-1)

    sampled_capture_sufficiency = jnp.take_along_axis(
        t.capture_sufficiency, t.sampled_cand_slot[..., None], axis=-1
    ).squeeze(-1)
    selected_embedding = jnp.take_along_axis(
        embeddings, t.sampled_cand_slot[..., None, None], axis=1
    ).squeeze(1)

    ship_logits = model.apply(
        params, selected_embedding, sampled_capture_sufficiency, method=model.ship_action_logits
    )
    # SAME mask as act_for_player — required for ratio / entropy to be on-policy.
    # Read straight off the Transition rather than recomputed: legality now depends
    # on the realized send SIZES, which depend on the source garrison and the
    # ledger gap at the sampled slot, and neither is stored (nor cheaply
    # reconstructible — the gap is a function of the claim scan's carry at that
    # planet's position in the garrison ordering). Storing the realized mask is
    # what keeps the replay exact instead of approximate.
    ship_logits = apply_ship_action_mask(ship_logits, t.ship_action_mask)

    ship_log_probs_all = jax.nn.log_softmax(ship_logits, axis=-1)
    ship_log_prob = jnp.take_along_axis(
        ship_log_probs_all, t.ship_action[..., None].astype(jnp.int32), axis=-1
    ).squeeze(-1)
    ship_entropy = -jnp.sum(jnp.exp(ship_log_probs_all) * ship_log_probs_all, axis=-1)

    new_log_prob = jnp.where(t.is_active_agent, target_log_prob + ship_log_prob, 0.0)
    entropy = jnp.where(t.is_active_agent, target_entropy + ship_entropy, 0.0)

    return new_log_prob, new_value, new_team_heads, entropy


def ppo_loss(model, params, batch: Transition, advantages: jnp.ndarray,
             returns: jnp.ndarray, team_returns: jnp.ndarray):
    """
    batch: Transition with leading axis (BATCH,) over flattened (env, player, step).
    advantages: (BATCH, MAX_PLANETS) — blended per-planet + team advantage, already
      normalized over active-planet entries by the caller.
    returns: (BATCH, MAX_PLANETS) — per-planet return G_t^i (raw), target of `critic`.
    team_returns: (BATCH,) — the player's scaled team return, target of team_value.

    Objective = clipped per-planet policy loss + both V losses + entropy bonus.
    No tactic-specific bonus term (avoids biasing strategy).
    """
    def per_sample(t: Transition, adv, ret, team_ret):
        new_log_prob, new_value, new_team_heads, entropy = recompute_log_probs_and_value(
            model, params, t)

        # Two different populations. The POLICY only applies to planets that chose
        # an action; the CRITIC applies to every planet we owned at the step start,
        # since an owned planet accrues reward (production, the clock, being lost)
        # whether or not it had anything in vision to act on.
        active_f = t.is_active_agent.astype(jnp.float32)          # (MAX_PLANETS,)
        alive_f = t.is_agent_alive.astype(jnp.float32)
        n_active = jnp.maximum(jnp.sum(active_f), 1.0)
        n_alive = jnp.maximum(jnp.sum(alive_f), 1.0)
        # A whole player slot is "real" iff it controls at least one actionable
        # planet this step. Dead slots (players 2/3 in a 2-player game) have
        # is_active_agent all-False -> player_active is 0, so they contribute
        # nothing to any loss term and are excluded from the batch averaging.
        player_active = jnp.any(t.is_active_agent).astype(jnp.float32)

        # Per-planet ratio, weighted by that planet's blended (own + team) advantage.
        ratio = jnp.exp(new_log_prob - t.old_log_prob)           # (MAX_PLANETS,)
        surr1 = ratio * adv                                       # adv: (MAX_PLANETS,)
        surr2 = jnp.clip(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv
        policy_loss = -jnp.sum(jnp.minimum(surr1, surr2) * active_f) / n_active

        # Schulman's low-variance KL estimator, and the share of planets whose ratio
        # left the trust region. These say whether an update was destructive; the
        # loss terms alone cannot, since a clipped step and a tiny step look alike.
        log_ratio = new_log_prob - t.old_log_prob
        approx_kl = jnp.sum(
            (jnp.exp(log_ratio) - 1.0 - log_ratio) * active_f
        ) / n_active
        clip_frac = jnp.sum(
            (jnp.abs(ratio - 1.0) > CLIP_EPS).astype(jnp.float32) * active_f
        ) / n_active

        # Per-planet value regression, masked so the critic never fits a planet we did
        # not own, plus the team value regression on the owned planets' mean team head.
        planet_value_loss = 0.5 * jnp.sum(jnp.square(new_value - ret) * alive_f) / n_alive
        team_value_loss = 0.5 * jnp.square(team_value(new_team_heads, t.is_agent_alive) - team_ret)
        value_loss = (planet_value_loss + team_value_loss) * player_active

        entropy_bonus = jnp.sum(entropy * active_f) / n_active

        total = (policy_loss + VALUE_COEF * value_loss
                 - ENTROPY_COEF * entropy_bonus)
        return total, (policy_loss, value_loss, entropy_bonus, player_active,
                       approx_kl, clip_frac)

    losses, (p_losses, v_losses, ents, actives, kls, clips) = jax.vmap(per_sample)(
        batch, advantages, returns, team_returns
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
        "entropy": jnp.sum(ents * actives) / n_active_samples,
        "approx_kl": jnp.sum(kls * actives) / n_active_samples,
        "clip_frac": jnp.sum(clips * actives) / n_active_samples,
    }
    return total_loss, info


def normalize_advantages_masked(advantages: jnp.ndarray, mask: jnp.ndarray,
                                 eps: float = 1e-8) -> jnp.ndarray:
    """Standardize a (BATCH, MAX_PLANETS) advantage array using statistics over
    ACTIVE PLANET entries only (mask = is_active_agent), so inactive planets and
    dead player slots don't bias the mean/std applied to real entries. Inactive
    entries get normalized too but never contribute to any loss term (see
    ppo_loss's active_f mask).

    Standardizing over the planet axis TOGETHER with the batch axis is deliberate:
    it preserves the relative ordering of a player's planets within a step, which
    is the credit signal, while removing only the global scale.

    NOTE: returns are not normalized; per-planet ones are raw, team ones are scaled
    by VALUE_TARGET_SCALE."""
    mask_f = mask.astype(jnp.float32)
    n = jnp.maximum(jnp.sum(mask_f), 1.0)
    mean = jnp.sum(advantages * mask_f) / n
    var = jnp.sum(jnp.square(advantages - mean) * mask_f) / n
    return (advantages - mean) / (jnp.sqrt(var) + eps)


def ppo_update_step(model, params, opt_state, optimizer, batch: Transition,
                     advantages: jnp.ndarray, returns: jnp.ndarray,
                     team_advantages: jnp.ndarray, team_returns: jnp.ndarray):
    # advantages, returns: (BATCH, MAX_PLANETS) per planet; team_*: (BATCH,) per player-step.
    # Each is normalized on its own, so W_TEAM is a ratio of unit-variance signals.
    planet_adv = normalize_advantages_masked(advantages, batch.is_active_agent)
    team_adv = normalize_advantages_masked(
        jnp.broadcast_to(team_advantages[:, None], batch.is_active_agent.shape),
        batch.is_active_agent)
    blended = planet_adv + W_TEAM * team_adv
    grad_fn = jax.value_and_grad(ppo_loss, argnums=1, has_aux=True)
    (loss, info), grads = grad_fn(model, params, batch, blended, returns, team_returns)
    info["grad_norm"] = optax.global_norm(grads)
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, info