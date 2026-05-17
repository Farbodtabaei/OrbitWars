"""
Load and use the trained Strategic NN Agent
"""
import torch
from strategic_nn_agent import StrategyNetwork, hybrid_agent
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'kaggle-environments'))
from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent


def load_strategic_agent(weights_path='strategic_nn_weights.pth'):
    """Load trained strategic agent"""
    network = StrategyNetwork(max_planets=25, hidden_size=256)
    network.load_state_dict(torch.load(weights_path))
    network.eval()
    return hybrid_agent(network)


if __name__ == "__main__":
    print("="*80)
    print("LOADING STRATEGIC NN AGENT")
    print("="*80)
    print()

    # Load agent
    print("Loading trained model...")
    agent = load_strategic_agent('strategic_nn_weights.pth')
    print("Model loaded!")
    print()

    # Test vs starter
    print("Testing vs starter_agent (10 games)...")
    wins = 0
    for i in range(10):
        env = make('orbit_wars', configuration={'episodeSteps': 500}, debug=False)
        result = env.run([agent, starter_agent])

        reward = result[-1][0]['reward']
        if reward > 0:
            wins += 1
            print(f"  Game {i+1}: WIN")
        else:
            print(f"  Game {i+1}: LOSS")

    print()
    print(f"Win rate: {wins}/10 ({wins*10}%)")
    print()

    # Generate replay
    print("Generating replay...")
    env = make('orbit_wars', configuration={'episodeSteps': 500, 'seed': 42}, debug=False)
    result = env.run([agent, starter_agent])

    html = env.render(mode='html', width=800, height=600)
    with open('strategic_nn_replay.html', 'w') as f:
        f.write(html)

    print("Saved replay to: strategic_nn_replay.html")
    print(f"Result: {'WIN' if result[-1][0]['reward'] > 0 else 'LOSS'}")
