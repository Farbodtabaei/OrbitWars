"""
Evolution Strategies Training for Strategic Network

Trains either:
- Tactical agent (28 features, no fleet awareness)
- Strategic agent (46 features, sees fleets)
"""
import torch
import numpy as np
import copy
import pickle
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent
from physics_engine import agent as perfect_agent

# Import agents
from agent_tactical import TacticalNetwork, create_agent as create_tactical_agent
from agent_strategic import StrategicNetwork, create_agent as create_strategic_agent


class ESTrainer:
    """Evolution Strategies trainer optimized for small networks"""

    def __init__(self, network, create_agent_fn, population_size=50, sigma=0.1, learning_rate=0.01):
        self.network = network
        self.create_agent_fn = create_agent_fn
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate

        # Get flattened parameters
        self.params = self._get_flat_params()
        self.num_params = len(self.params)

        print(f"ES Trainer initialized:")
        print(f"  Population size: {population_size}")
        print(f"  Parameters to optimize: {self.num_params:,}")
        print(f"  Sigma (noise): {sigma}")
        print(f"  Learning rate: {learning_rate}")

    def _get_flat_params(self):
        """Get flattened network parameters"""
        params = []
        for param in self.network.parameters():
            params.append(param.data.cpu().numpy().flatten())
        return np.concatenate(params)

    def _set_flat_params(self, flat_params):
        """Set network parameters from flattened array"""
        idx = 0
        for param in self.network.parameters():
            param_shape = param.data.shape
            param_size = param.data.numel()
            param.data = torch.FloatTensor(
                flat_params[idx:idx+param_size].reshape(param_shape)
            )
            idx += param_size

    def _evaluate_fitness(self, agent_func, opponents, games_per_opponent=3):
        """
        Evaluate agent fitness by playing against opponents

        Returns: win_rate (0.0 to 1.0)
        """
        total_games = 0
        total_wins = 0

        for opponent in opponents:
            for game in range(games_per_opponent):
                seed = np.random.randint(0, 100000)
                env = make('orbit_wars',
                          configuration={'episodeSteps': 500, 'seed': seed},
                          debug=False)
                result = env.run([agent_func, opponent])

                reward = result[-1][0]['reward']
                if reward > 0:
                    total_wins += 1
                total_games += 1

        win_rate = total_wins / total_games if total_games > 0 else 0.0
        return win_rate

    def _create_population(self):
        """Create population of parameter variations"""
        population = []
        noise_vectors = []

        for i in range(self.population_size):
            # Generate noise
            noise = np.random.randn(self.num_params) * self.sigma
            noise_vectors.append(noise)

            # Create perturbed parameters
            perturbed_params = self.params + noise
            population.append(perturbed_params)

        return population, noise_vectors

    def train_generation(self, opponents, games_per_opponent=3, elite_frac=0.2):
        """
        Train one generation

        Args:
            opponents: List of opponent agent functions
            games_per_opponent: Games to play against each opponent
            elite_frac: Fraction of population to use for update

        Returns:
            best_fitness, avg_fitness
        """
        # Create population
        population, noise_vectors = self._create_population()

        # Evaluate fitness for each individual
        fitness_scores = []

        print(f"  Evaluating {self.population_size} individuals...")
        for i, params in enumerate(population):
            # Set network to these parameters
            self._set_flat_params(params)
            agent_func = self.create_agent_fn(self.network)

            # Evaluate
            fitness = self._evaluate_fitness(agent_func, opponents, games_per_opponent)
            fitness_scores.append(fitness)

            if (i + 1) % 10 == 0:
                print(f"    Evaluated {i+1}/{self.population_size}, best so far: {max(fitness_scores):.3f}")

        fitness_scores = np.array(fitness_scores)

        # Sort by fitness
        sorted_indices = np.argsort(fitness_scores)[::-1]

        # Use top individuals for update
        elite_count = max(1, int(self.population_size * elite_frac))
        elite_indices = sorted_indices[:elite_count]

        # Compute weighted update
        elite_noise = np.array([noise_vectors[i] for i in elite_indices])
        elite_fitness = fitness_scores[elite_indices]

        # Normalize fitness scores
        if elite_fitness.std() > 0:
            elite_fitness = (elite_fitness - elite_fitness.mean()) / (elite_fitness.std() + 1e-8)

        # Update parameters
        update = np.zeros(self.num_params)
        for noise, fitness in zip(elite_noise, elite_fitness):
            update += fitness * noise
        update /= (elite_count * self.sigma)

        # Apply update
        self.params += self.learning_rate * update
        self._set_flat_params(self.params)

        best_fitness = fitness_scores.max()
        avg_fitness = fitness_scores.mean()

        return best_fitness, avg_fitness


def save_training_state(
    filepath,
    generation,
    network,
    best_fitness_ever,
    best_network_ever,
    checkpoint_history,
    trainer_params
):
    """Save complete training state for resume"""
    state = {
        'generation': generation,
        'network_state': network.state_dict(),
        'best_fitness_ever': best_fitness_ever,
        'best_network_state': best_network_ever.state_dict() if best_network_ever else None,
        'checkpoint_history': [net.state_dict() for net in checkpoint_history],
        'trainer_params': trainer_params
    }
    with open(filepath, 'wb') as f:
        pickle.dump(state, f)
    print(f"  Saved training state: {filepath}")


def load_training_state(filepath):
    """Load training state for resume"""
    with open(filepath, 'rb') as f:
        state = pickle.load(f)
    return state


def train_with_es_pairwise(
    initial_weights=None,
    resume_from=None,
    num_generations=50,
    population_size=50,
    games_per_opponent=5,  # Increased from 3 (we can afford more with faster network)
    sigma=0.1,
    learning_rate=0.02,
    save_every=5,
    keep_checkpoints=5
):
    """
    ES Training for Pairwise Network

    Args:
        resume_from: Path to training state file to resume from
    """
    print("="*80)
    print("EVOLUTION STRATEGIES - PAIRWISE NETWORK")
    print("="*80)
    print()

    # Create network
    network = PairwiseStrategyNetwork(hidden_size=64)

    # Initialize training state
    start_generation = 0
    best_fitness_ever = 0.0
    best_network_ever = None
    checkpoint_history = []

    # Resume from checkpoint if provided
    if resume_from and os.path.exists(resume_from):
        print(f"RESUMING from: {resume_from}")
        print()
        state = load_training_state(resume_from)

        start_generation = state['generation']
        network.load_state_dict(state['network_state'])
        best_fitness_ever = state['best_fitness_ever']

        if state['best_network_state']:
            best_network_ever = PairwiseStrategyNetwork(hidden_size=64)
            best_network_ever.load_state_dict(state['best_network_state'])

        checkpoint_history = []
        for net_state in state['checkpoint_history']:
            net = PairwiseStrategyNetwork(hidden_size=64)
            net.load_state_dict(net_state)
            checkpoint_history.append(net)

        print(f"Resumed from generation {start_generation}")
        print(f"Best fitness so far: {best_fitness_ever:.3f} ({best_fitness_ever*100:.1f}%)")
        print(f"Checkpoint history size: {len(checkpoint_history)}")
        print()

        # Use trainer params from saved state
        population_size = state['trainer_params']['population_size']
        sigma = state['trainer_params']['sigma']
        learning_rate = state['trainer_params']['learning_rate']

    elif initial_weights and os.path.exists(initial_weights):
        print(f"Loading initial weights: {initial_weights}")
        network.load_state_dict(torch.load(initial_weights))
        print("Loaded!")
    else:
        print("Starting from random weights")
    print()

    # Create trainer
    trainer = ESTrainerPairwise(
        network,
        population_size=population_size,
        sigma=sigma,
        learning_rate=learning_rate
    )
    print()

    # Store trainer params for saving
    trainer_params = {
        'population_size': population_size,
        'sigma': sigma,
        'learning_rate': learning_rate
    }

    # Validation set for tracking true progress
    validation_seeds = [42, 123, 456, 789, 1000]
    validation_history = []

    for generation in range(start_generation, num_generations):
        print(f"Generation {generation+1}/{num_generations}")
        print("-" * 80)

        # Build opponent list
        opponents = [starter_agent]

        # Add perfect agent after gen 15
        if generation >= 15:
            opponents.append(perfect_agent)

        # Add previous checkpoints for self-play
        if generation >= 25:
            # Use last 3 checkpoints as opponents
            num_past = min(3, len(checkpoint_history))
            if num_past > 0:
                past_opponents = checkpoint_history[-num_past:]
                for i, past_net in enumerate(past_opponents):
                    past_agent = create_agent_fn(past_net)
                    opponents.append(past_agent)

                print(f"  Opponents: starter + perfect + {num_past} previous generations")
            else:
                print(f"  Opponents: starter + perfect")
        elif generation >= 15:
            print(f"  Opponents: starter + perfect")
        else:
            print(f"  Opponents: starter only")

        # Progressive games per opponent (reduce noise as training progresses)
        # Early gens: fewer games (faster exploration)
        # Later gens: more games (better signal for fine-tuning)
        if generation < 10:
            current_games = max(3, games_per_opponent - 2)  # 3 games
        elif generation < 20:
            current_games = max(5, games_per_opponent - 1)  # 5 games
        else:
            current_games = games_per_opponent  # Full amount (7-10)

        print(f"  Games per opponent: {current_games}")

        # Train generation
        best_fitness, avg_fitness = trainer.train_generation(
            opponents,
            games_per_opponent=current_games,
            elite_frac=0.2
        )

        print(f"  Best fitness: {best_fitness:.3f} ({best_fitness*100:.1f}% win rate)")
        print(f"  Avg fitness:  {avg_fitness:.3f} ({avg_fitness*100:.1f}% win rate)")

        # Validate on fixed seeds (every 5 generations)
        if (generation + 1) % 5 == 0:
            val_wins = 0
            val_agent = create_agent_fn(network)
            for seed in validation_seeds:
                env = make('orbit_wars',
                          configuration={'episodeSteps': 500, 'seed': seed},
                          debug=False)
                result = env.run([val_agent, starter_agent])
                if result[-1][0]['reward'] > 0:
                    val_wins += 1
            val_rate = val_wins / len(validation_seeds)
            validation_history.append((generation + 1, val_rate))
            print(f"  Validation: {val_wins}/{len(validation_seeds)} ({val_rate*100:.1f}% win rate)")

        # Track best ever
        if best_fitness > best_fitness_ever:
            best_fitness_ever = best_fitness
            best_network_ever = copy.deepcopy(network)
            print(f"  *** NEW BEST! Win rate: {best_fitness*100:.1f}% ***")

        # Add to checkpoint history (keep last N)
        checkpoint_history.append(copy.deepcopy(network))
        if len(checkpoint_history) > keep_checkpoints:
            checkpoint_history.pop(0)

        print()

        # Save checkpoint and training state
        if (generation + 1) % save_every == 0:
            checkpoint_path = f'../weights/pairwise_es_gen{generation+1}.pth'
            torch.save(network.state_dict(), checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path}")

            # Save full training state for resume
            state_path = f'../weights/pairwise_training_state_gen{generation+1}.pkl'
            save_training_state(
                state_path,
                generation + 1,
                network,
                best_fitness_ever,
                best_network_ever,
                checkpoint_history,
                trainer_params
            )
            print()

    # Save final models
    final_path = '../weights/pairwise_es_final.pth'
    torch.save(network.state_dict(), final_path)
    print(f"Final model saved: {final_path}")

    if best_network_ever is not None:
        best_path = '../weights/pairwise_es_best.pth'
        torch.save(best_network_ever.state_dict(), best_path)
        print(f"Best model saved: {best_path} (win rate: {best_fitness_ever*100:.1f}%)")

    # Print validation history
    if validation_history:
        print()
        print("Validation History:")
        for gen, val_rate in validation_history:
            print(f"  Gen {gen:2d}: {val_rate*100:.1f}%")

    print()
    print("="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Best win rate achieved: {best_fitness_ever*100:.1f}%")

    return network, best_network_ever, best_fitness_ever


def evaluate_models():
    """Evaluate trained models"""
    print("="*80)
    print("MODEL EVALUATION")
    print("="*80)
    print()

    models = {
        'Perfect Physics': None,
        'Pairwise Imitation': '../weights/pairwise_nn_weights.pth',
        'Pairwise ES Best': '../weights/pairwise_es_best.pth',
        'Old Architecture ES': '../weights/strategic_es_best.pth',
    }

    results = {}

    for name, weights_path in models.items():
        print(f"Evaluating: {name}")

        if weights_path is None:
            # Perfect physics agent
            agent_func = perfect_agent
        elif 'Old Architecture' in name:
            # Skip old architecture comparison for now
            print(f"  Skipped (compare separately)")
            continue
        else:
            if not os.path.exists(weights_path):
                print(f"  Skipped (weights not found)")
                continue

            network = PairwiseStrategyNetwork(hidden_size=64)
            network.load_state_dict(torch.load(weights_path))
            network.eval()
            agent_func = create_agent_fn(network)

        # Test vs starter_agent (20 games)
        wins = 0
        for i in range(20):
            env = make('orbit_wars',
                      configuration={'episodeSteps': 500, 'seed': i*10},
                      debug=False)
            result = env.run([agent_func, starter_agent])

            if result[-1][0]['reward'] > 0:
                wins += 1

        win_rate = wins / 20
        results[name] = win_rate
        print(f"  Win rate vs starter: {wins}/20 ({win_rate*100:.0f}%)")
        print()

    # Print comparison
    print("="*80)
    print("COMPARISON")
    print("="*80)
    for name, win_rate in sorted(results.items(), key=lambda x: x[1], reverse=True):
        print(f"  {name:25s}: {win_rate*100:5.1f}%")
    print()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Train Pairwise NN with ES')
    parser.add_argument('--generations', type=int, default=30,
                       help='Number of generations (default: 30)')
    parser.add_argument('--population', type=int, default=50,
                       help='Population size (default: 50)')
    parser.add_argument('--games', type=int, default=5,
                       help='Games per opponent (default: 5)')
    parser.add_argument('--init-weights', type=str, default='../weights/pairwise_nn_weights.pth',
                       help='Initial weights (ignored if --resume is used)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from training state file')
    parser.add_argument('--sigma', type=float, default=0.1,
                       help='Noise std (default: 0.1)')
    parser.add_argument('--lr', type=float, default=0.02,
                       help='Learning rate (default: 0.02)')
    parser.add_argument('--eval-only', action='store_true',
                       help='Only evaluate existing models')

    args = parser.parse_args()

    if args.eval_only:
        evaluate_models()
    else:
        # Train
        network, best_network, best_fitness = train_with_es_pairwise(
            initial_weights=args.init_weights,
            resume_from=args.resume,
            num_generations=args.generations,
            population_size=args.population,
            games_per_opponent=args.games,
            sigma=args.sigma,
            learning_rate=args.lr,
            save_every=5,
            keep_checkpoints=5
        )

        print()
        print("Train complete! Use ../weights/pairwise_es_best.pth")
