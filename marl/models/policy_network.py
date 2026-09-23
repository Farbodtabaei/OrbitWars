"""Flax actor-critic for the per-source-planet MARL policy."""
import jax.numpy as jnp
import flax.linen as nn

from training.config import NUM_SHIP_ACTIONS

TRUNK_HIDDEN = (128, 128, 128)
CRITIC_HIDDEN = (128, 128, 128)
ATTN_HEADS = 4


class SourceSelfAttention(nn.Module):
    """Multi-head self-attention across a player's source-planet tokens."""
    num_heads: int = ATTN_HEADS
    qkv_features: int = TRUNK_HIDDEN[-1]

    @nn.compact
    def __call__(self, tokens, active_mask):
        # tokens: (P, H); active_mask: (P,) bool
        p = tokens.shape[0]
        eye = jnp.eye(p, dtype=bool)
        # Forced diagonal: guarantees no all-masked softmax row -> no NaN.
        pair_mask = active_mask[None, :] | eye
        attn_mask = pair_mask[None, None]
        attended = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads, qkv_features=self.qkv_features,
        )(tokens[None], mask=attn_mask)
        return attended[0]  # (P, H)


class CandidateTrunk(nn.Module):
    """Encodes each (source, candidate) feature vector independently."""
    hidden_dims: tuple = TRUNK_HIDDEN

    @nn.compact
    def __call__(self, x):
        # x: (..., MAX_VISIBLE_TARGETS, NUM_FEATURES)
        for h in self.hidden_dims:
            x = nn.Dense(h)(x)
            x = nn.relu(x)
        return x


class TargetLogitHead(nn.Module):
    """Per-candidate unbounded target-selection logit."""

    @nn.compact
    def __call__(self, trunk_out):
        return nn.Dense(1)(trunk_out).squeeze(-1)  # (..., MAX_VISIBLE_TARGETS)


class ShipActionHead(nn.Module):
    @nn.compact
    def __call__(self, selected_embedding, capture_sufficiency: jnp.ndarray):
        # capture_sufficiency is a feature, not a legality gate.
        sufficiency_feature = capture_sufficiency.astype(jnp.float32)[..., None]
        x = jnp.concatenate([selected_embedding, sufficiency_feature], axis=-1)
        x = nn.Dense(64)(x)
        x = nn.relu(x)
        return nn.Dense(NUM_SHIP_ACTIONS)(x)


class PerPlanetCritic(nn.Module):
    """One value head per source planet. As `critic` it predicts that planet's own
    attributed reward stream; as `team_critic` each head predicts the TEAM return from
    its planet's vantage and the player's V is their mean (mappo.team_value).
    Centralized: it sees the whole board via the attended token and the pooled summary.

    This is where attention earns its keep on the critic side: planet i's value
    depends on what its siblings are doing, and the attended half of the token is
    the only path that information takes."""
    hidden_dims: tuple = CRITIC_HIDDEN

    @nn.compact
    def __call__(self, source_tokens, pooled_summary):
        # source_tokens: (P, 2H) = [own token, attended sibling context]
        ps = jnp.broadcast_to(
            pooled_summary[None, :], (source_tokens.shape[0], pooled_summary.shape[-1])
        )
        x = jnp.concatenate([source_tokens, ps], axis=-1)
        for h in self.hidden_dims:
            x = nn.Dense(h)(x)
            x = nn.relu(x)
        return nn.Dense(1)(x).squeeze(-1)  # (P,)


class ActorCritic(nn.Module):
    def setup(self):
        self.trunk = CandidateTrunk()
        self.attn = SourceSelfAttention()
        self.target_head = TargetLogitHead()
        self.ship_head = ShipActionHead()
        self.critic = PerPlanetCritic()
        # Same architecture, trained on the TEAM return (see mappo.team_value).
        self.team_critic = PerPlanetCritic()

    def __call__(self, candidate_features, candidate_mask, capture_sufficiency,
                 pooled_summary_for_critic, source_active_mask, with_team_value: bool = False):
        raw_embeddings = self.trunk(candidate_features)  # (P, T, H)

        # One token per source planet: masked mean-pool over its candidates.
        cand_mask_f = candidate_mask[..., None].astype(jnp.float32)
        cand_count = jnp.maximum(jnp.sum(cand_mask_f, axis=1), 1.0)
        source_token = jnp.sum(raw_embeddings * cand_mask_f, axis=1) / cand_count  # (P, H)

        # Attended sibling context, broadcast into every candidate embedding so
        # both heads see it (the ship head reads it via the gather below).
        context = self.attn(source_token, source_active_mask)
        embeddings = jnp.concatenate(
            [raw_embeddings, jnp.broadcast_to(context[:, None, :], raw_embeddings.shape)],
            axis=-1,
        )  # (P, T, 2H)

        # Deliberately unmasked: the caller masks, because the effective
        # candidate set also depends on siblings' claims this step.
        target_score = self.target_head(embeddings)

        # Critic and actor share the trunk and the attention, so the value loss
        # shapes the sibling representation both heads read.
        source_tokens = jnp.concatenate([source_token, context], axis=-1)  # (P, 2H)
        planet_value = self.critic(source_tokens, pooled_summary_for_critic)  # (P,)
        if not with_team_value:
            # Checkpoints from before the team critic have no params for it.
            return target_score, embeddings, planet_value
        team_heads = self.team_critic(source_tokens, pooled_summary_for_critic)  # (P,)
        return target_score, embeddings, planet_value, team_heads

    def ship_action_logits(self, selected_embedding, capture_sufficiency: jnp.ndarray):
        """Raw logits; all legality masking lives in mappo.compute_ship_action_mask."""
        return self.ship_head(selected_embedding, capture_sufficiency)

    def init_all(self, candidate_features, candidate_mask, capture_sufficiency,
                 pooled_summary_for_critic, selected_embedding,
                 selected_capture_sufficiency, source_active_mask):
        """Init-only: traces every submodule in one call, so model.init creates
        params for heads that __call__ alone never touches.

        capture_sufficiency is (P, T); selected_capture_sufficiency is the (P,)
        gather of it at the sampled slot, which is what the ship head reads.
        """
        call_out = self.__call__(candidate_features, candidate_mask, capture_sufficiency,
                                  pooled_summary_for_critic, source_active_mask,
                                  with_team_value=True)
        ship_out = self.ship_action_logits(selected_embedding, selected_capture_sufficiency)
        return call_out, ship_out


def mask_target_score(target_score: jnp.ndarray, target_mask: jnp.ndarray) -> jnp.ndarray:
    """Restrict a raw target score to an allowed candidate set. finfo.min rather
    than -inf, so an all-False row stays finite instead of going NaN."""
    return jnp.where(target_mask, target_score, jnp.finfo(target_score.dtype).min)


def build_pooled_summary(features_full: jnp.ndarray, valid_mask: jnp.ndarray) -> jnp.ndarray:
    """Critic's global summary: mean + max pool over every valid
    (my-source, any-target) row of the full pairwise tensor."""
    mask_f = valid_mask[..., None].astype(jnp.float32)
    count = jnp.maximum(jnp.sum(mask_f), 1.0)
    mean_pool = jnp.sum(features_full * mask_f, axis=(0, 1)) / count
    max_pool = jnp.max(jnp.where(valid_mask[..., None], features_full, -jnp.inf), axis=(0, 1))
    max_pool = jnp.where(jnp.isfinite(max_pool), max_pool, 0.0)
    return jnp.concatenate([mean_pool, max_pool], axis=-1)  # (2 * NUM_FEATURES,)
