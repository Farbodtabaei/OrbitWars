"""
Flax actor-critic for the per-source-planet MARL policy.

Architecture:
  - Shared trunk: encodes each (source, candidate-target) feature vector
  - Value/category head: (MAX_VISIBLE_TARGETS, 3) logits -> [not-good, good, excellent]
    per candidate; expected-value under this distribution becomes the
    target-selection score (Option A design).
  - Ship-action head: conditioned on the SELECTED target's embedding, outputs
    3-way logits (half/all/capture), masked for capture-legality.
  - Critic: centralized value function over a pooled summary of ALL of this
    player's active source rows (not vision-restricted) — standard choice
    for shared-reward MARL with parameter sharing; gives PPO a single
    per-player state-value estimate rather than per-agent value estimates.
"""
import jax
import jax.numpy as jnp
import flax.linen as nn

from training.config import (
    MAX_VISIBLE_TARGETS, NUM_FEATURES, NUM_VALUE_CATEGORIES, NUM_SHIP_ACTIONS,
)

TRUNK_HIDDEN = (128, 128, 128)
CRITIC_HIDDEN = (128, 128, 128)
COMA_HIDDEN = (128, 128, 128)
ATTN_HEADS = 4
ACTION_ENC_DIM = 64   # width of each planet's chosen-action encoding (COMA)


class SourceSelfAttention(nn.Module):
    """Multi-head self-attention across a player's SOURCE-planet tokens, so
    each source planet's decision is conditioned on its sibling planets'
    states (actor-side coordination).

    active_mask: (MAX_PLANETS,) bool — this player's active source planets.
    The (P, P) key mask is `active_mask[None, :] | eye`: the forced diagonal
    guarantees every query row has at least one attendable key, so a fully
    inactive row (e.g. a dead player slot 2/3, or a source with no valid
    targets) can never produce an all-masked softmax -> NaN that would poison
    the shared parameters' gradients. Inactive rows attend only to themselves
    (finite, harmless) and are masked out of the loss downstream anyway.
    """
    num_heads: int = ATTN_HEADS
    qkv_features: int = TRUNK_HIDDEN[-1]

    @nn.compact
    def __call__(self, tokens, active_mask):
        # tokens: (P, H); active_mask: (P,) bool
        p = tokens.shape[0]
        eye = jnp.eye(p, dtype=bool)
        pair_mask = active_mask[None, :] | eye        # (P, P): query i may attend key j
        attn_mask = pair_mask[None, None]             # (1, 1, P, P): broadcast over batch/heads
        attended = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, qkv_features=self.qkv_features,
        )(tokens[None], mask=attn_mask)               # (1, P, H)
        return attended[0]                             # (P, H)


class CandidateTrunk(nn.Module):
    """Encodes each (source, candidate) feature vector independently."""
    hidden_dims: tuple = TRUNK_HIDDEN

    @nn.compact
    def __call__(self, x):
        # x: (..., MAX_VISIBLE_TARGETS, NUM_FEATURES)
        for h in self.hidden_dims:
            x = nn.Dense(h)(x)
            x = nn.relu(x)
        return x  # (..., MAX_VISIBLE_TARGETS, hidden_dims[-1])


class ValueCategoryHead(nn.Module):
    """Per-candidate value-category logits: [not-good, good, excellent]."""

    @nn.compact
    def __call__(self, trunk_out):
        return nn.Dense(NUM_VALUE_CATEGORIES)(trunk_out)  # (..., MAX_VISIBLE_TARGETS, 3)


class ShipActionHead(nn.Module):
    @nn.compact
    def __call__(self, selected_embedding, capture_legal: jnp.ndarray):
        # Give the head EXPLICIT access to capture legality, rather than
        # relying entirely on it inferring this from the embedding.
        capture_legal_feature = capture_legal.astype(jnp.float32)[..., None]  # (..., 1)
        x = jnp.concatenate([selected_embedding, capture_legal_feature], axis=-1)
        x = nn.Dense(64)(x)
        x = nn.relu(x)
        return nn.Dense(NUM_SHIP_ACTIONS)(x)


class Critic(nn.Module):
    """Centralized value function over a pooled summary of this player's
    full board state (mean + max pool over active source rows)."""
    hidden_dims: tuple = CRITIC_HIDDEN

    @nn.compact
    def __call__(self, pooled_summary):
        x = pooled_summary
        for h in self.hidden_dims:
            x = nn.Dense(h)(x)
            x = nn.relu(x)
        return nn.Dense(1)(x).squeeze(-1)  # scalar value


class ComaCritic(nn.Module):
    """COMA counterfactual Q-critic. For each source planet i, outputs a
    Q-value over its MAX_VISIBLE_TARGETS candidate target slots, conditioned on
    the global board summary AND an encoding of every OTHER planet's chosen
    action (leave-one-out). Because it emits Q for ALL of planet i's candidate
    slots in one pass, the counterfactual baseline E_pi[Q_i] is a single cheap
    dot product per planet. No softmax/masking inside -> NaN-free even on
    invalid / dead slots (they simply never enter the loss)."""
    hidden_dims: tuple = COMA_HIDDEN

    @nn.compact
    def __call__(self, enriched, others_context, pooled_summary):
        # enriched: (P, T, 2H); others_context: (P, D); pooled_summary: (2*NUM_FEATURES,)
        p, t, _ = enriched.shape
        oc = jnp.broadcast_to(others_context[:, None, :], (p, t, others_context.shape[-1]))
        ps = jnp.broadcast_to(pooled_summary[None, None, :], (p, t, pooled_summary.shape[-1]))
        x = jnp.concatenate([enriched, oc, ps], axis=-1)  # (P, T, 2H+D+2F)
        for h in self.hidden_dims:
            x = nn.Dense(h)(x)
            x = nn.relu(x)
        return nn.Dense(1)(x).squeeze(-1)  # (P, T)


class ActorCritic(nn.Module):
    def setup(self):
        self.trunk = CandidateTrunk()
        self.attn = SourceSelfAttention()
        self.value_head = ValueCategoryHead()
        self.ship_head = ShipActionHead()
        self.critic = Critic()
        self.action_encoder = nn.Dense(ACTION_ENC_DIM)
        self.coma_critic = ComaCritic()

    def __call__(self, candidate_features, candidate_mask, capture_legal_mask,
                 pooled_summary_for_critic, source_active_mask):
        raw_embeddings = self.trunk(candidate_features)  # (P, T, H)

        # One token per source planet: masked mean-pool of its candidate
        # embeddings over the T axis (a source with no valid candidates -> zero
        # token; safe, it's inactive). Self-attention across these source
        # tokens gives each planet sibling context.
        cand_mask_f = candidate_mask[..., None].astype(jnp.float32)     # (P, T, 1)
        cand_count = jnp.maximum(jnp.sum(cand_mask_f, axis=1), 1.0)      # (P, 1)
        source_token = jnp.sum(raw_embeddings * cand_mask_f, axis=1) / cand_count  # (P, H)

        context = self.attn(source_token, source_active_mask)           # (P, H)
        # Broadcast-concat the attended context into every candidate embedding,
        # so BOTH the target head (value_head) and the ship head (via the later
        # take_along_axis gather of `embeddings`) see sibling context. The ship
        # head therefore needs no signature change (just a 2H-wide input).
        embeddings = jnp.concatenate(
            [raw_embeddings, jnp.broadcast_to(context[:, None, :], raw_embeddings.shape)],
            axis=-1,
        )  # (P, T, 2H)

        value_logits = self.value_head(embeddings)

        category_values = jnp.array([0.0, 1.0, 2.0])
        value_probs = jax.nn.softmax(value_logits, axis=-1)
        target_score = jnp.sum(value_probs * category_values, axis=-1)
        target_score = jnp.where(candidate_mask, target_score, jnp.finfo(target_score.dtype).min)

        state_value = self.critic(pooled_summary_for_critic)
        return value_logits, target_score, embeddings, state_value

    def ship_action_logits(self, selected_embedding, capture_legal: jnp.ndarray):
        logits = self.ship_head(selected_embedding, capture_legal)  # now passes capture_legal through
        legal_mask = jnp.stack([
            jnp.ones_like(capture_legal),
            jnp.ones_like(capture_legal),
            capture_legal,
            jnp.ones_like(capture_legal),
        ], axis=-1)
        return jnp.where(legal_mask, logits, jnp.finfo(logits.dtype).min)

    def coma_q(self, enriched, pooled_summary, sampled_cand_slot, ship_action, source_active_mask):
        """Per-planet Q over candidate target slots for COMA credit. Called
        AFTER sampling (needs every planet's chosen target+ship). Deterministic
        from stored tensors, so it reconstructs identically at recompute time.

        enriched: (P, T, 2H) from __call__; sampled_cand_slot/ship_action: (P,);
        source_active_mask: (P,) bool. Returns Q: (P, T)."""
        sel = jnp.take_along_axis(
            enriched, sampled_cand_slot[:, None, None], axis=1
        ).squeeze(1)  # (P, 2H): the chosen-target embedding per planet
        ship_oh = jax.nn.one_hot(ship_action, NUM_SHIP_ACTIONS)  # (P, 4)
        enc = self.action_encoder(jnp.concatenate([sel, ship_oh], axis=-1))  # (P, D)
        # Zero inactive planets so they don't pollute the leave-one-out sum.
        enc = enc * source_active_mask[:, None].astype(jnp.float32)
        others_context = jnp.sum(enc, axis=0)[None, :] - enc  # (P, D) leave-one-out
        return self.coma_critic(enriched, others_context, pooled_summary)  # (P, T)

    def init_all(self, candidate_features, candidate_mask, capture_legal_mask,
                 pooled_summary_for_critic, selected_embedding, capture_legal,
                 source_active_mask, sampled_cand_slot, ship_action):
        """
        INIT-ONLY helper: exercises both __call__ and ship_action_logits in a
        single traced call, so model.init(..., method=model.init_all) creates
        parameters for every submodule (trunk, value_head, ship_head, critic)
        at once. Without this, ship_head's params never get created, since
        plain model.init(...) only traces __call__, which never touches
        ship_head — that's what caused ScopeParamNotFoundError.

        Not used at apply-time — real rollout/PPO code still calls __call__
        and ship_action_logits separately, since target-selection and
        ship-action sampling happen at genuinely different points in time
        (autoregressive: ship action depends on which target got sampled).
        """
        call_out = self.__call__(candidate_features, candidate_mask, capture_legal_mask,
                                  pooled_summary_for_critic, source_active_mask)
        ship_out = self.ship_action_logits(selected_embedding, capture_legal)
        # Trace coma_q so action_encoder + coma_critic params are created too
        # (else model.apply(method=coma_q) raises ScopeParamNotFoundError).
        enriched = call_out[2]
        q_out = self.coma_q(enriched, pooled_summary_for_critic,
                            sampled_cand_slot, ship_action, source_active_mask)
        return call_out, ship_out, q_out


def build_pooled_summary(features_full: jnp.ndarray, valid_mask: jnp.ndarray) -> jnp.ndarray:
    """
    Global summary for the critic: mean + max pool of every valid
    (my-source, any-target) feature row, giving the critic full-board
    context beyond any single agent's vision-restricted candidates.

    features_full: (MAX_PLANETS, MAX_PLANETS, NUM_FEATURES) — full pairwise
      tensor from compute_pairwise_features (NOT vision-gathered)
    valid_mask: (MAX_PLANETS, MAX_PLANETS) bool
    """
    mask_f = valid_mask[..., None].astype(jnp.float32)
    count = jnp.maximum(jnp.sum(mask_f), 1.0)
    mean_pool = jnp.sum(features_full * mask_f, axis=(0, 1)) / count
    max_pool = jnp.max(jnp.where(valid_mask[..., None], features_full, -jnp.inf), axis=(0, 1))
    max_pool = jnp.where(jnp.isfinite(max_pool), max_pool, 0.0)
    return jnp.concatenate([mean_pool, max_pool], axis=-1)  # (2 * NUM_FEATURES,)