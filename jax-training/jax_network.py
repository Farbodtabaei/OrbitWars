"""
JAX/Flax Dual-Head Strategic Agent Networks

This module defines the neural network architectures used for training.
For feature encoding and game logic, see jax_strategic_agent.py.
For action generation, see jax_policy.py.

Network Outputs:
1. Score - Which planet pair to attack (WHERE)
2. Ship Fraction - What % of ships to send (HOW MANY)

This allows the agent to:
- Hold reserves for defense
- Multi-pronged attacks with different strengths
- Adaptive strategy based on threat level

Available Networks:
- StrategicNetworkDualHead: Standard dual-head (4.6K params, fast training)
- StrategicNetworkDualHeadDeep: Deeper variant (22K params, longer training)
"""

import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Tuple


class StrategicNetworkDualHead(nn.Module):
    """Configurable dual-head network for tactical decision making

    Architecture:
    - N shared hidden layers (hidden_size units each)
    - 2 separate heads (hidden_size/2 units + output each)

    Examples:
    - depth=2, hidden=16: ~386 params (heuristic-driven, ultra-fast ES)
    - depth=2, hidden=64: ~4,674 params (balanced capacity)
    - depth=3, hidden=128: ~28,162 params (high capacity)

    Input: [batch, 20] feature vectors (see jax_strategic_agent.py for encoding)
    Output: (scores, ship_fractions)
        - scores: [batch] attack priority scores (unbounded)
        - ship_fractions: [batch] fraction of ships to send (0.1-0.95)
    """
    hidden_size: int = 64
    depth: int = 2  # Number of shared layers

    @nn.compact
    def __call__(self, pair_features) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = pair_features

        # Shared feature extraction (configurable depth)
        # Using Leaky ReLU to preserve negative temporal features (enemy predictions)
        for i in range(self.depth):
            x = nn.Dense(self.hidden_size)(x)
            x = nn.leaky_relu(x, negative_slope=0.01)

        # HEAD 1: Score (target prioritization)
        score_head = nn.Dense(self.hidden_size // 2)(x)
        score_head = nn.leaky_relu(score_head, negative_slope=0.01)
        scores = nn.Dense(1)(score_head).squeeze(-1)

        # HEAD 2: Ship fraction (resource allocation)
        fraction_head = nn.Dense(self.hidden_size // 2)(x)
        fraction_head = nn.leaky_relu(fraction_head, negative_slope=0.01)
        ship_fractions = nn.Dense(1)(fraction_head)
        ship_fractions = nn.sigmoid(ship_fractions).squeeze(-1)
        ship_fractions = jnp.clip(ship_fractions, 0.1, 0.95)

        return scores, ship_fractions


class StrategicNetworkActorCritic(nn.Module):
    """Actor-Critic network for PPO (gradient RL), 2026-06-21.

    Same trunk + same TWO policy heads as StrategicNetworkDualHead (so policy weights can
    be transferred by-name from a grafted/ES checkpoint), PLUS a third VALUE (critic) head
    that PPO needs for advantage estimation.

    CRITICAL ordering: the value head's Dense layers are defined LAST, so under flax's
    nn.compact auto-naming the trunk (Dense_0..Dense_{depth-1}) and the two policy heads
    (score: Dense_{depth},Dense_{depth+1}; fraction: Dense_{depth+2},Dense_{depth+3}) keep
    the EXACT same layer names/shapes as StrategicNetworkDualHead. That lets us copy those
    leaves straight from the grafted 24-feature policy and only fresh-init the value head.

    Input:  [batch, 24] feature vectors
    Output: (scores, ship_fraction_mean, values)
        - scores:              [batch] target-priority logits (categorical over targets)
        - ship_fraction_mean:  [batch] mean of the ship-fraction action in (0.1, 0.95)
        - values:              [batch] state-value estimate (critic; per (src,tgt) pair)
    The ship-fraction LOG-STD is a separate global parameter (state-independent), standard
    for continuous PPO, declared as a self.param so it is learned but not feature-dependent.
    """
    hidden_size: int = 64
    depth: int = 2

    @nn.compact
    def __call__(self, pair_features) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        x = pair_features

        # Shared trunk (same as dual-head)
        for i in range(self.depth):
            x = nn.Dense(self.hidden_size)(x)
            x = nn.leaky_relu(x, negative_slope=0.01)

        # HEAD 1: score / target-priority logit (identical to dual-head)
        score_head = nn.Dense(self.hidden_size // 2)(x)
        score_head = nn.leaky_relu(score_head, negative_slope=0.01)
        scores = nn.Dense(1)(score_head).squeeze(-1)

        # HEAD 2: ship-fraction MEAN (identical structure to dual-head's fraction head)
        fraction_head = nn.Dense(self.hidden_size // 2)(x)
        fraction_head = nn.leaky_relu(fraction_head, negative_slope=0.01)
        frac_mean = nn.Dense(1)(fraction_head)
        frac_mean = nn.sigmoid(frac_mean).squeeze(-1)
        frac_mean = jnp.clip(frac_mean, 0.1, 0.95)

        # HEAD 3: VALUE / critic (NEW - defined LAST to preserve earlier layer names)
        value_head = nn.Dense(self.hidden_size // 2)(x)
        value_head = nn.leaky_relu(value_head, negative_slope=0.01)
        values = nn.Dense(1)(value_head).squeeze(-1)

        return scores, frac_mean, values


class StrategicNetworkDualHeadDeep(nn.Module):
    """Deeper dual-head network with increased capacity

    Architecture:
    - 3 shared hidden layers (128→128→64 units)
    - 2 deeper heads (64→32→output each)
    - Total: ~12,000 parameters (19 input features)
    - Recommended for: Extended training, 100+ generations

    Input: [batch, 20] feature vectors
    Output: (scores, ship_fractions)
        - scores: [batch] attack priority scores (unbounded)
        - ship_fractions: [batch] fraction of ships to send (0.1-0.95)
    """
    hidden_size: int = 128

    @nn.compact
    def __call__(self, pair_features) -> Tuple[jnp.ndarray, jnp.ndarray]:
        x = pair_features

        # Deeper shared feature extraction
        # Using Leaky ReLU to preserve negative temporal features
        x = nn.Dense(self.hidden_size)(x)
        x = nn.leaky_relu(x, negative_slope=0.01)
        x = nn.Dense(self.hidden_size)(x)
        x = nn.leaky_relu(x, negative_slope=0.01)
        x = nn.Dense(self.hidden_size // 2)(x)
        x = nn.leaky_relu(x, negative_slope=0.01)

        # HEAD 1: Score (deeper prioritization)
        score_head = nn.Dense(self.hidden_size // 2)(x)
        score_head = nn.leaky_relu(score_head, negative_slope=0.01)
        score_head = nn.Dense(self.hidden_size // 4)(score_head)
        score_head = nn.leaky_relu(score_head, negative_slope=0.01)
        scores = nn.Dense(1)(score_head).squeeze(-1)

        # HEAD 2: Ship fraction (deeper allocation)
        fraction_head = nn.Dense(self.hidden_size // 2)(x)
        fraction_head = nn.leaky_relu(fraction_head, negative_slope=0.01)
        fraction_head = nn.Dense(self.hidden_size // 4)(fraction_head)
        fraction_head = nn.leaky_relu(fraction_head, negative_slope=0.01)
        ship_fractions = nn.Dense(1)(fraction_head)
        ship_fractions = nn.sigmoid(ship_fractions).squeeze(-1)
        ship_fractions = jnp.clip(ship_fractions, 0.1, 0.95)

        return scores, ship_fractions


if __name__ == "__main__":
    from jax import random

    print("="*80)
    print("JAX Dual-Head Strategic Network Test")
    print("="*80)
    print()

    # Test standard network
    print("[1/2] Standard Dual-Head Network")
    print("-" * 80)
    key = random.PRNGKey(0)
    network = StrategicNetworkDualHead(hidden_size=64)
    dummy_input = jnp.ones((10, 24))
    params = network.init(key, dummy_input)
    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))

    scores, ship_fractions = network.apply(params, dummy_input)

    print(f"Parameters: {param_count:,} (~{param_count*4//1024}KB saved)")
    print(f"Output shapes: scores={scores.shape}, fractions={ship_fractions.shape}")
    print(f"Fraction range: [{float(jnp.min(ship_fractions)):.3f}, {float(jnp.max(ship_fractions)):.3f}]")
    print(f"Use case: Quick training (<100 generations)")
    print()

    # Test deep network
    print("[2/2] Deep Dual-Head Network")
    print("-" * 80)
    key = random.PRNGKey(1)
    network_deep = StrategicNetworkDualHeadDeep(hidden_size=128)
    params_deep = network_deep.init(key, dummy_input)
    param_count_deep = sum(x.size for x in jax.tree_util.tree_leaves(params_deep))

    scores_deep, fractions_deep = network_deep.apply(params_deep, dummy_input)

    print(f"Parameters: {param_count_deep:,} (~{param_count_deep*4//1024}KB saved)")
    print(f"Output shapes: scores={scores_deep.shape}, fractions={fractions_deep.shape}")
    print(f"Fraction range: [{float(jnp.min(fractions_deep)):.3f}, {float(jnp.max(fractions_deep)):.3f}]")
    print(f"Use case: Extended training (100+ generations)")
    print()

    print("="*80)
    print("Summary")
    print("="*80)
    print(f"Standard vs Deep: {param_count:,} vs {param_count_deep:,} params ({param_count_deep//param_count:.1f}x larger)")
    print()
    print("Architecture Features:")
    print("  • Dual-head output: WHERE to attack + HOW MANY ships")
    print("  • Ship fractions: clipped to [0.1, 0.95] for reserves")
    print("  • Enables: multi-pronged attacks, defensive reserves")
    print("="*80)
