"""
Evolution Strategies Training for Strategic Agent

Usage:
    python train_strategic.py --generations 40 --population 50 --games 7
"""
import torch
import numpy as np
import copy
import pickle
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent
from physics_engine import agent as perfect_agent
from agent_strategic import StrategicNetwork, create_agent


class ESTrainer:
    """Evolution Strategies trainer"""

    def __init__(self, network, population_size=50, sigma=0.1, learning_rate=0.02):
        self.network = network
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate

        # Get flattened parameters
        self.params = self._get_flat_params()
        self.num_params = len(self.params)

        print(f"ES Trainer initialized:")
        print(f"  Population size: {population_size}")
        print(f"  Parameters: {self.num_params:,}")
        print(f"  Sigma: {sigma}")
        print(f"  Learning rate: {learning_rate}")

    def _get_flat_params(self):
        """Get flattened network parameters"""
        params = []
        for param in self.network.parameters():
            params.append(param.data.cpu().numpy().flatten())
        return np.concatenate(params)

    def _set_flat_params(self, flat_params):
        """Set network parameters from flat array"""
        idx = 0
        for param in self.network.parameters():
            param_len = param.data.numel()
            param.data = torch.from_numpy(
                flat_params[idx:idx + param_len].reshape(param.data.shape)
            ).float()
            idx += param_len

    def ask(self):
        """Generate population of parameter vectors"""
        epsilon_samples = []
        params_samples = []

        for _ in range(self.population_size):
            epsilon = np.random.randn(self.num_params)
            epsilon_samples.append(epsilon)
            params_samples.append(self.params + self.sigma * epsilon)

        return epsilon_samples, params_samples

    def tell(self, epsilon_samples, rewards):
        """Update parameters based on rewards"""
        rewards = np.array(rewards)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        grad = np.zeros(self.num_params)
        for epsilon, reward in zip(epsilon_samples, rewards):
            grad += reward * epsilon

        grad /= (self.population_size * self.sigma)

        self.params += self.learning_rate * grad
        self._set_flat_params(self.params)

    def evaluate_network(self, params, opponents, games_per_opponent, env_name='orbit_wars'):
        """Evaluate network with given parameters"""
        self._set_flat_params(params)
        agent_func = create_agent(self.network)

        total_wins = 0
        total_games = 0

        for opponent in opponents:
            for _ in range(games_per_opponent):
                env = make(env_name, debug=False)
                result = env.run([agent_func, opponent])

                # Get final step
                final_step = result[-1]
                if final_step[0]['reward'] > final_step[1]['reward']:
                    total_wins += 1
                total_games += 1

        fitness = total_wins / total_games if total_games > 0 else 0.0
        return fitness


def train_strategic(
    num_generations=40,
    population_size=50,
    games_per_opponent=7,
    sigma=0.1,
    learning_rate=0.02,
    save_every=5,
    keep_checkpoints=5,
    resume_from=None,
    start_generation=0
):
    """Train strategic agent with ES"""
    print("="*80)
    print("TRAINING STRATEGIC AGENT")
    print("="*80)
    print()

    # Create network
    network = StrategicNetwork(hidden_size=64)

    # Resume from checkpoint if provided
    if resume_from and os.path.exists(resume_from):
        print(f"RESUMING from: {resume_from}")
        network.load_state_dict(torch.load(resume_from))
        print(f"Starting from generation {start_generation+1}")
        print()

    print()

    # Create trainer
    trainer = ESTrainer(
        network,
        population_size=population_size,
        sigma=sigma,
        learning_rate=learning_rate
    )
    print()

    # Validation seeds
    validation_seeds = [42, 123, 456, 789, 1000]
    best_fitness = 0.0
    best_network_state = None

    # Checkpoint history for self-play
    checkpoint_history = []

    # Training loop
    for generation in range(start_generation, num_generations):
        print(f"Generation {generation+1}/{num_generations}")
        print("-" * 80)

        # Progressive curriculum
        opponents = [starter_agent]
        if generation >= 15:
            opponents.append(perfect_agent)

        # Add self-play from generation 26
        if generation >= 26 and len(checkpoint_history) > 0:
            num_past = min(3, len(checkpoint_history))
            past_opponents = checkpoint_history[-num_past:]
            for past_net_state in past_opponents:
                past_net = StrategicNetwork(hidden_size=64)
                past_net.load_state_dict(past_net_state)
                past_agent = create_agent(past_net)
                opponents.append(past_agent)
            print(f"  Self-play: added {num_past} past checkpoints")

        # Progressive games
        if generation < 10:
            games = 3
        elif generation < 20:
            games = 5
        else:
            games = games_per_opponent

        # Generate and evaluate population
        epsilon_samples, params_samples = trainer.ask()

        rewards = []
        for i, params in enumerate(params_samples):
            fitness = trainer.evaluate_network(params, opponents, games)
            rewards.append(fitness)

            if (i + 1) % 10 == 0:
                print(f"  Evaluated {i+1}/{population_size} individuals...")

        # Update
        trainer.tell(epsilon_samples, rewards)

        # Stats
        mean_fitness = np.mean(rewards)
        max_fitness = np.max(rewards)

        print(f"  Mean fitness: {mean_fitness:.3f} ({mean_fitness*100:.1f}%)")
        print(f"  Max fitness:  {max_fitness:.3f} ({max_fitness*100:.1f}%)")

        # Validation every 5 generations
        if (generation + 1) % 5 == 0:
            val_wins = 0
            val_agent = create_agent(network)

            for seed in validation_seeds:
                env = make('orbit_wars', configuration={'seed': seed}, debug=False)
                result = env.run([val_agent, starter_agent])
                final_step = result[-1]
                if final_step[0]['reward'] > final_step[1]['reward']:
                    val_wins += 1

            val_rate = val_wins / len(validation_seeds)
            print(f"  Validation: {val_wins}/{len(validation_seeds)} ({val_rate*100:.1f}%)")

            # Save if best
            if val_rate > best_fitness:
                best_fitness = val_rate
                best_network_state = copy.deepcopy(network.state_dict())
                print(f"  NEW BEST! Saving...")
                torch.save(best_network_state, '../weights/strategic_best.pth')

        # Save checkpoint
        if (generation + 1) % save_every == 0:
            checkpoint_path = f'../weights/strategic_gen{generation+1}.pth'
            torch.save(network.state_dict(), checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

            # Add to checkpoint history for self-play
            checkpoint_history.append(copy.deepcopy(network.state_dict()))
            if len(checkpoint_history) > keep_checkpoints:
                checkpoint_history.pop(0)

        print()

    print("="*80)
    print("TRAINING COMPLETE")
    print(f"Best validation: {best_fitness*100:.1f}%")
    print("="*80)

    return network


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Strategic Agent with ES')
    parser.add_argument('--generations', type=int, default=40,
                       help='Number of generations (default: 40)')
    parser.add_argument('--population', type=int, default=50,
                       help='Population size (default: 50)')
    parser.add_argument('--games', type=int, default=7,
                       help='Games per opponent (default: 7)')
    parser.add_argument('--sigma', type=float, default=0.1,
                       help='Noise std (default: 0.1)')
    parser.add_argument('--lr', type=float, default=0.02,
                       help='Learning rate (default: 0.02)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint (e.g., ../weights/strategic_gen40.pth)')
    parser.add_argument('--start-gen', type=int, default=0,
                       help='Starting generation when resuming (default: 0)')

    args = parser.parse_args()

    # Create weights directory
    os.makedirs('../weights', exist_ok=True)

    # Train
    train_strategic(
        num_generations=args.generations,
        population_size=args.population,
        games_per_opponent=args.games,
        sigma=args.sigma,
        learning_rate=args.lr,
        resume_from=args.resume,
        start_generation=args.start_gen
    )
