"""
Training script for Strategic NN Agent
"""
import torch
from strategic_nn_agent import (
    StrategyNetwork,
    hybrid_agent,
    generate_training_data_from_agent,
    train_network
)
from perfect_interception_v4 import agent as perfect_agent
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'kaggle-environments'))
from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent


def evaluate_agent(agent_func, num_games=10):
    """Evaluate agent against starter_agent"""
    wins = 0
    total_reward = 0

    for i in range(num_games):
        env = make('orbit_wars', configuration={'episodeSteps': 500}, debug=False)
        result = env.run([agent_func, starter_agent])

        reward = result[-1][0]['reward']
        total_reward += reward

        if reward > 0:
            wins += 1

    return wins, total_reward / num_games


print("="*80)
print("STRATEGIC NN AGENT - FULL TRAINING")
print("="*80)
print()

# Step 1: Generate training data from perfect agent
print("Step 1: Generating training data...")
dataset = generate_training_data_from_agent(perfect_agent, num_games=200, steps_per_game=300)
print(f"Dataset size: {len(dataset)} samples")
print()

# Step 2: Create network
print("Step 2: Creating network...")
network = StrategyNetwork(max_planets=25, hidden_size=256)
print(f"Network parameters: {sum(p.numel() for p in network.parameters()):,}")
print()

# Step 3: Train network
print("Step 3: Training network...")
train_network(network, dataset, epochs=50, batch_size=64, lr=0.0005)
print()

# Step 4: Evaluate
print("Step 4: Evaluating hybrid agent...")
hybrid = hybrid_agent(network)

print("Testing vs starter_agent (10 games)...")
wins, avg_reward = evaluate_agent(hybrid, num_games=10)
print(f"Results: {wins}/10 wins ({wins*10}%), avg reward: {avg_reward:.2f}")
print()

# Step 5: Save model
torch.save(network.state_dict(), 'strategic_nn_weights.pth')
print("Model saved to: strategic_nn_weights.pth")
print()

# Compare to perfect agent
print("Baseline: Perfect agent vs starter_agent (10 games)...")
perfect_wins, perfect_avg_reward = evaluate_agent(perfect_agent, num_games=10)
print(f"Results: {perfect_wins}/10 wins ({perfect_wins*10}%), avg reward: {perfect_avg_reward:.2f}")
print()

print("="*80)
print(f"TRAINING COMPLETE")
print(f"Hybrid agent: {wins}/10 wins")
print(f"Perfect agent: {perfect_wins}/10 wins")
print("="*80)
