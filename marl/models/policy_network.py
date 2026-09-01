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


class ActorCritic(nn.Module):
    def setup(self):
        self.trunk = CandidateTrunk()
        self.value_head = ValueCategoryHead()
        self.ship_head = ShipActionHead()
        self.critic = Critic()

    def __call__(self, candidate_features, candidate_mask, capture_legal_mask, pooled_summary_for_critic):
        embeddings = self.trunk(candidate_features)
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

    def init_all(self, candidate_features, candidate_mask, capture_legal_mask,
                 pooled_summary_for_critic, selected_embedding, capture_legal):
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
        call_out = self.__call__(candidate_features, candidate_mask, capture_legal_mask, pooled_summary_for_critic)
        ship_out = self.ship_action_logits(selected_embedding, capture_legal)
        return call_out, ship_out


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