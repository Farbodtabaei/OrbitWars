"""Generate a replay file using jax_policy.py for action generation.

This script runs a full game using the dual-head neural network policy
and saves it in Kaggle replay format for visualization.
"""

from jax import random
from jax_network import StrategicNetworkDualHead
import jax.numpy as jnp
from replay_utils import generate_replay


if __name__ == "__main__":
    # Run game with neural network policy
    print("="*60)
    print("JAX Orbit Wars - Neural Network Policy Replay")
    print("="*60)
    print()

    seed = 42
    print(f"Initializing game with seed {seed}...")

    # Initialize neural network with random weights
    print("Initializing neural network...")
    key = random.PRNGKey(seed)
    network = StrategicNetworkDualHead(hidden_size=64)
    dummy_input = jnp.ones((1, 52))
    params = network.init(key, dummy_input)
    print("Network initialized with random weights")
    print()

    # Generate replay
    print("Running game...")
    replay, scores, step_count = generate_replay(
        params=params,
        network=network,
        seed=seed,
        num_agents=2,
        max_steps=500,
        output_file='F:/OrbitWars/replays/policy_replay.json',
        use_policy_for_player=0
    )

    print(f"\n{'='*60}")
    print(f"Game finished after {step_count} steps")
    print(f"Final scores: P0={scores[0]} (Policy) | P1={scores[1]} (Simple)")
    if scores[0] > scores[1]:
        print(f"WINNER: Player 0 (NEURAL NETWORK POLICY)")
    else:
        print(f"WINNER: Player 1 (SIMPLE AGENT)")
    print(f"Replay saved to: F:/OrbitWars/replays/policy_replay.json")
    print(f"{'='*60}")

    print("\nReplay generation complete!")
    print("You can view this replay using the Kaggle visualizer.")
    print("\nTo view:")
    print("  1. Open F:\\OrbitWars\\replays\\viewer_standalone\\index.html")
    print("  2. Load policy_replay.json")
