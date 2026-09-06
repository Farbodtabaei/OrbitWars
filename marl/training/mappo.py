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
VALUE_COEF = 0.5
Q_COEF = 0.5          # weight of the COMA Q-critic regression loss
ENTROPY_COEF = 0.01
GAE_LAMBDA = 0.95
GAMMA = 0.99

# Weight of the per-planet COMA counterfactual advantage RELATIVE to the shared
# temporal (GAE) advantage. The two are each normalized to unit variance first,
# so this is a genuine mixing ratio.
#
# Using the COMA advantage ALONE (the previous behaviour) meant the actor's
# gradient contained no reward term at all: it was a difference between two
# outputs of the same Q head, and that head regresses a whole-team 500-step
# return whose variance dwarfs the per-slot differences it is being asked to
# resolve. Normalizing that near-zero residual to unit variance then handed PPO
# full-magnitude noise every minibatch. GAE carries the reward signal; COMA
# refines credit across planets on top of it.
COMA_LAMBDA = 0.3


class Transition(NamedTuple):
    candidate_features: jnp.ndarray     # (MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES)
    candidate_mask: jnp.ndarray          # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    capture_legal_mask: jnp.ndarray       # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    target_mask: jnp.ndarray               # (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    pooled_summary: jnp.ndarray             # (2*NUM_FEATURES,)
    sampled_cand_slot: jnp.ndarray           # (MAX_PLANETS,) int32
    ship_action: jnp.ndarray                  # (MAX_PLANETS,) int32
    is_active_agent: jnp.ndarray               # (MAX_PLANETS,) bool
    ship_action_mask: jnp.ndarray                # (MAX_PLANETS, NUM_SHIP_ACTIONS) bool
    old_log_prob: jnp.ndarray                    # (MAX_PLANETS,) float32
    old_value: jnp.ndarray                         # () float32 — scalar team V (temporal credit)
    old_coma_adv: jnp.ndarray                       # (MAX_PLANETS,) float32 — per-planet COMA advantage
    sampled_tgt_is_mine: jnp.ndarray                 # (MAX_PLANETS,) bool
    reward: jnp.ndarray                                # () float32
    done: jnp.ndarray                                    # () bool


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


def compute_ship_action_mask(sampled_tgt_is_mine, has_free_target, send_sizes):
    """(..., 4) bool over HALF/ALL/CAPTURE/WAIT.

    send_sizes: (..., 3) float — the ships HALF/ALL/CAPTURE would ACTUALLY send
    from this source at this target, in that order. Legality is decided from the
    realized size, which is why the caller has to hand it over.

    HALF and ALL are legal against ANY target, own or not. Restricting them to
    own planets (the previous rule) left CAPTURE as the only way to attack, and
    CAPTURE was gated on a single source out-shipping the target by itself — so
    "three planets each throw their whole garrison at the enemy homeworld" was
    not merely unlearned, it was outside the action space. Massing is the whole
    point of multi-agent play, so it has to be expressible.

    CAPTURE stays restricted to non-owned targets: it means "send exactly the
    ships still missing to take this planet", which is meaningless for a planet
    you already hold (use HALF/ALL to reinforce).

    THE FLEET-SIZE FLOOR IS A LEGALITY CONDITION, NOT A ROUND-UP. An action whose
    own size falls below MIN_SOURCE_SHIPS is illegal against a FOREIGN target, and
    nothing is ever resized after the fact. The previous scheme let every action be
    chosen and then rounded the result up to the floor, which collapsed distinct
    actions onto one size: at src == 10 all three sent 10, and HALF/CAPTURE aliased
    across the whole 10-20 band whenever the gap was under the floor — precisely the
    modal attacking band. That is worse than dead head capacity. CAPTURE is the ONLY
    requirement-aware ship action (HALF and ALL are garrison fractions that never
    read `required`), so the round-up erased the one action able to answer the
    ledger, making "send exactly what is needed" inexpressible at the modal
    garrison. Deciding legality from the size instead is also strictly stronger as a
    floor: rounding up MANUFACTURED 10-ship fleets out of 3-ship intentions, whereas
    an illegal action simply is not taken.

    Own-target transfers are exempt from the floor: consolidating ships onto a
    staging base is not attrition food, so an own-target HALF at src=6 sends 3
    rather than collapsing to 6.

    A zero-ship send is illegal everywhere — it is a no-op that would otherwise
    compete with WAIT for probability mass (own-target HALF at src <= 1, or CAPTURE
    at an already-covered gap).

    has_free_target=False means every reachable target already has enough sibling
    ships committed to it this step, so piling on is pointless and only WAIT stays
    legal. It no longer doubles as the trickle gate: a sub-floor source is now
    stopped by the size condition above, which subsumes it and is more precise (it
    also blocks a 7-ship HALF from a 15-ship source, which the gate allowed).

    CAPTURE IS ALSO ILLEGAL WHEN ITS SIZE DUPLICATES AN ALREADY-LEGAL ACTION'S.
    Stated as size-distinctness rather than as `gap >= src` on purpose, for the same
    reason the floor became a size condition: one definition, expressed in the units
    legality actually depends on, and it stays correct if `compute_send_sizes` ever
    changes. The two formulations coincide for the dominant case —
    min(gap, src) < src iff gap < src, exactly — but the distinctness form also kills
    the other coincidence, `gap == floor(src/2)`, with the same rule and at no extra
    cost. With three sized actions those are the only possible collisions: HALF and
    ALL can never coincide, since floor(src/2) == src only at src == 0, which is not
    usable.

    Nothing expressible is lost. Where CAPTURE duplicates ALL the gap exceeds the
    whole garrison, so ALL already IS the maximal contribution; where it duplicates
    HALF, HALF sends the same ships. CAPTURE is the side dropped rather than the
    garrison fraction because that keeps HALF/ALL semantics stable, and nothing
    downstream reads `ship_action` except the size lookup, so the labels are free.
    What IS removed is gradient mass spread over indistinguishable choices: the
    entropy bonus was pushing toward uniform over duplicates and COMA was splitting
    credit across actions with identical consequences.

    WAIT is unconditionally legal, so no row is ever fully masked.
    """
    ones = jnp.ones_like(sampled_tgt_is_mine, dtype=jnp.bool_)
    # Foreign sends must clear the floor on their own; own-target sends need only
    # be non-empty.
    size_ok = (send_sizes >= MIN_SOURCE_SHIPS) | sampled_tgt_is_mine[..., None]
    usable = size_ok & (send_sizes > 0.0)
    half_ok = has_free_target & usable[..., 0]
    all_ok = has_free_target & usable[..., 1]
    # Compared only against actions that are THEMSELVES legal — a size shared with an
    # illegal action is not a duplicate, because that action cannot be chosen. CAPTURE
    # is last in the stack, so dropping it never removes the FIRST occurrence of a
    # size: the distinct-size count is invariant under this rule by construction, and
    # a drop in mean_distinct_sizes would mean a real option was caught.
    capture_size = send_sizes[..., 2]
    capture_distinct = (
        (~half_ok | (capture_size != send_sizes[..., 0]))
        & (~all_ok | (capture_size != send_sizes[..., 1]))
    )
    capture_ok = (
        (~sampled_tgt_is_mine) & has_free_target & usable[..., 2] & capture_distinct
    )
    wait_ok = ones
    return jnp.stack([half_ok, all_ok, capture_ok, wait_ok], axis=-1)


def apply_ship_action_mask(ship_logits, ship_action_mask):
    """finfo.min (not -1e9, not -inf) keeps log_softmax finite even if a row
    were ever fully masked; WAIT is always legal so that cannot actually occur."""
    return jnp.where(ship_action_mask, ship_logits, jnp.finfo(ship_logits.dtype).min)


def recompute_log_probs_and_value(model, params, t: Transition):
    raw_target_score, embeddings, new_value = model.apply(
        params, t.candidate_features, t.candidate_mask, t.capture_legal_mask, t.pooled_summary,
        t.is_active_agent,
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

    sampled_capture_legal = jnp.take_along_axis(
        t.capture_legal_mask, t.sampled_cand_slot[..., None], axis=-1
    ).squeeze(-1)
    selected_embedding = jnp.take_along_axis(
        embeddings, t.sampled_cand_slot[..., None, None], axis=1
    ).squeeze(1)

    ship_logits = model.apply(
        params, selected_embedding, sampled_capture_legal, method=model.ship_action_logits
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
    advantages: (BATCH, MAX_PLANETS) — per-planet BLENDED advantage, already
      normalized and mixed by the caller (see blend_advantages): the shared
      temporal GAE term plus COMA_LAMBDA times the per-planet counterfactual
      term. NOT the COMA advantage alone.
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


def blend_advantages(team_advantages: jnp.ndarray, coma_advantages: jnp.ndarray,
                      mask: jnp.ndarray, lam: float = COMA_LAMBDA) -> jnp.ndarray:
    """Combine the shared temporal (GAE) advantage with the per-planet COMA
    counterfactual advantage into the per-planet advantage PPO actually uses.

    team_advantages: (BATCH,)              — scalar GAE advantage per sample
    coma_advantages: (BATCH, MAX_PLANETS)  — per-planet counterfactual advantage
    mask:            (BATCH, MAX_PLANETS)  — is_active_agent

    Each term is standardized over ACTIVE PLANET entries FIRST, then mixed. That
    ordering is what makes `lam` a meaningful ratio: blending raw values instead
    would let whichever term happens to have the larger scale silently dominate.

    The GAE term is broadcast across planets, so every planet of a player shares
    the same reward-derived temporal signal — this is the term that tells the
    actor that captures, eliminations and the early-win bonus exist at all. COMA
    then differentiates planets on top of it.
    """
    team_per_planet = jnp.broadcast_to(team_advantages[:, None], coma_advantages.shape)
    team_n = normalize_advantages_masked(team_per_planet, mask)
    coma_n = normalize_advantages_masked(coma_advantages, mask)
    return team_n + lam * coma_n


def normalize_advantages_masked(advantages: jnp.ndarray, mask: jnp.ndarray,
                                 eps: float = 1e-8) -> jnp.ndarray:
    """Standardize a (BATCH, MAX_PLANETS) advantage array using statistics over
    ACTIVE PLANET entries only (mask = is_active_agent), so inactive planets and
    dead player slots don't bias the mean/std applied to real entries. Inactive
    entries get normalized too but never contribute to any loss term (see
    ppo_loss's active_f mask).

    Called by blend_advantages on BOTH the broadcast team GAE term and the COMA
    term, separately, before mixing — that is what makes COMA_LAMBDA a genuine
    ratio rather than a hostage to whichever term has the larger raw scale.

    NOTE: returns are deliberately NOT normalized — V and the COMA Q-head both
    regress raw returns to stay scale-coherent with raw GAE / raw rewards."""
    mask_f = mask.astype(jnp.float32)
    n = jnp.maximum(jnp.sum(mask_f), 1.0)
    mean = jnp.sum(advantages * mask_f) / n
    var = jnp.sum(jnp.square(advantages - mean) * mask_f) / n
    return (advantages - mean) / (jnp.sqrt(var) + eps)


def ppo_update_step(model, params, opt_state, optimizer, batch: Transition,
                     team_advantages: jnp.ndarray, coma_advantages: jnp.ndarray,
                     returns: jnp.ndarray):
    # team_advantages: (BATCH,) scalar GAE; coma_advantages: (BATCH, MAX_PLANETS).
    # Blended and normalized once, active-planet-masked, into the per-planet
    # advantage the clipped surrogate consumes.
    advantages = blend_advantages(team_advantages, coma_advantages, batch.is_active_agent)
    grad_fn = jax.value_and_grad(ppo_loss, argnums=1, has_aux=True)
    (loss, info), grads = grad_fn(model, params, batch, advantages, returns)
    updates, new_opt_state = optimizer.update(grads, opt_state, params)
    new_params = optax.apply_updates(params, updates)
    return new_params, new_opt_state, info