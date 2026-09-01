"""
Vision-restricted action space: for each source planet, selects the nearest
MAX_VISIBLE_TARGETS planets within VISION_RADIUS as its candidate target set.
This restricts the ACTION space only — observation/features remain global
(board-wide features like my_planets_normalized, time_remaining, forecast
channels, etc. are computed from full state, per the action-space-only
decision).
"""
import jax
import jax.numpy as jnp

from training.config import VISION_RADIUS, MAX_VISIBLE_TARGETS, MAX_PLANETS


def select_visible_targets(state, src_idx: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Returns:
      candidate_indices: (MAX_VISIBLE_TARGETS,) int32 — planet indices of the
        nearest in-range candidates, sorted by distance ascending. Padded with
        arbitrary indices (masked out) if fewer than MAX_VISIBLE_TARGETS exist.
      candidate_mask: (MAX_VISIBLE_TARGETS,) bool — True where the slot holds
        a real, in-range, valid candidate.
    """
    src_x, src_y = state.planets[src_idx, 2], state.planets[src_idx, 3]
    all_x, all_y = state.planets[:, 2], state.planets[:, 3]
    dist = jnp.hypot(all_x - src_x, all_y - src_y)

    in_range = (dist <= VISION_RADIUS) & state.planet_mask
    in_range = in_range.at[src_idx].set(False)  # exclude self

    sort_key = jnp.where(in_range, dist, jnp.float32(1e9))
    candidate_indices = jnp.argsort(sort_key)[:MAX_VISIBLE_TARGETS].astype(jnp.int32)
    candidate_mask = in_range[candidate_indices]
    return candidate_indices, candidate_mask


def select_visible_targets_all_sources(state) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Vmapped over every planet slot as a potential source (masking for
    'is this actually my planet / an active agent' happens separately,
    upstream — this just computes geometry for all MAX_PLANETS slots).

    Returns:
      all_candidate_indices: (MAX_PLANETS, MAX_VISIBLE_TARGETS) int32
      all_candidate_mask: (MAX_PLANETS, MAX_VISIBLE_TARGETS) bool
    """
    return jax.vmap(select_visible_targets, in_axes=(None, 0))(state, jnp.arange(MAX_PLANETS))


def gather_visible_features(full_features: jnp.ndarray, candidate_indices: jnp.ndarray,
                             candidate_mask: jnp.ndarray) -> jnp.ndarray:
    """
    full_features: (MAX_PLANETS, MAX_PLANETS, NUM_FEATURES) — output of
      compute_pairwise_features (source, target, feature)
    candidate_indices: (MAX_PLANETS, MAX_VISIBLE_TARGETS) — from
      select_visible_targets_all_sources
    candidate_mask: (MAX_PLANETS, MAX_VISIBLE_TARGETS)

    Returns: (MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES) — for each
    source, its feature row gathered down to just the vision-restricted
    candidate set. Masked-out slots hold zeroed feature vectors (policy must
    also respect candidate_mask directly, this zeroing is a safety net, not
    the primary masking mechanism).
    """
    def gather_one_source(src_row_features, cand_idx, cand_mask):
        gathered = src_row_features[cand_idx]  # (MAX_VISIBLE_TARGETS, NUM_FEATURES)
        return jnp.where(cand_mask[:, None], gathered, 0.0)

    return jax.vmap(gather_one_source)(full_features, candidate_indices, candidate_mask)