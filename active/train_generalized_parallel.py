"""
Windows-Safe Parallel Training using torch.multiprocessing.Process
"""
import torch
import torch.multiprocessing as mp
import numpy as np
import copy
import argparse
import os
import sys
from queue import Queue

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from agent_strategic import StrategicNetwork, create_agent
from diverse_opponents import DIVERSE_OPPONENTS
from tactical_agent_v6_adaptive import tactical_agent_v6_adaptive


def worker_process(worker_id, task_queue, result_queue, opponent_configs, games_per_opponent):
    """Worker process that evaluates individuals"""
    print(f"Worker {worker_id} started", flush=True)

    # Create opponents once per worker
    opponents = []
    for config in opponent_configs:
        if config['type'] == 'tactical_v6_adaptive':
            opponents.append(tactical_agent_v6_adaptive)
        elif config['type'] == 'diverse':
            opponents.append(DIVERSE_OPPONENTS[config['name']])
        elif config['type'] == 'self_play':
            # Reconstruct network from numpy arrays
            network = StrategicNetwork(hidden_size=64, verbose=False)
            torch_state = {k: torch.from_numpy(v).float() for k, v in config['state_dict'].items()}
            network.load_state_dict(torch_state)
            opponents.append(create_agent(network))

    # Process tasks
    while True:
        task = task_queue.get()
        if task is None:  # Poison pill
            print(f"Worker {worker_id} finished", flush=True)
            break

        idx, params = task

        # Create network and load params
        network = StrategicNetwork(hidden_size=64, verbose=False)
        param_idx = 0
        for param in network.parameters():
            param_len = param.data.numel()
            param.data = torch.from_numpy(
                params[param_idx:param_idx + param_len].reshape(param.data.shape)
            ).float()
            param_idx += param_len

        agent_func = create_agent(network)

        # Evaluate
        total_wins = 0
        total_games = 0

        for opponent in opponents:
            for _ in range(games_per_opponent):
                env = make('orbit_wars', debug=False)
                result = env.run([agent_func, opponent])

                final_step = result[-1]
                if final_step[0]['reward'] > final_step[1]['reward']:
                    total_wins += 1
                total_games += 1

        fitness = total_wins / total_games if total_games > 0 else 0.0
        result_queue.put((idx, fitness))


class ESTrainer:
    """Evolution Strategies trainer with Windows-safe multiprocessing"""

    def __init__(self, network, population_size=50, sigma=0.1, learning_rate=0.02, num_workers=8):
        self.network = network
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.num_workers = num_workers

        self.params = self._get_flat_params()
        self.num_params = len(self.params)

        print(f"ES Trainer initialized:")
        print(f"  Population size: {population_size}")
        print(f"  Parameters: {self.num_params:,}")
        print(f"  Sigma: {sigma}")
        print(f"  Learning rate: {learning_rate}")
        print(f"  Workers: {num_workers}")

    def _get_flat_params(self):
        params = []
        for param in self.network.parameters():
            params.append(param.data.cpu().numpy().flatten())
        return np.concatenate(params)

    def _set_flat_params(self, flat_params):
        idx = 0
        for param in self.network.parameters():
            param_len = param.data.numel()
            param.data = torch.from_numpy(
                flat_params[idx:idx + param_len].reshape(param.data.shape)
            ).float()
            idx += param_len

    def ask(self):
        epsilon_samples = []
        params_samples = []

        for _ in range(self.population_size):
            epsilon = np.random.randn(self.num_params)
            epsilon_samples.append(epsilon)
            params_samples.append(self.params + self.sigma * epsilon)

        return epsilon_samples, params_samples

    def tell(self, epsilon_samples, rewards):
        rewards = np.array(rewards)
        rewards = (rewards - rewards.mean()) / (rewards.std() + 1e-8)

        grad = np.zeros(self.num_params)
        for epsilon, reward in zip(epsilon_samples, rewards):
            grad += reward * epsilon

        grad /= (self.population_size * self.sigma)
        self.params += self.learning_rate * grad
        self._set_flat_params(self.params)

    def evaluate_population_parallel(self, params_samples, opponent_configs, games_per_opponent):
        """Evaluate population using worker processes"""
        # Create queues
        task_queue = mp.Queue()
        result_queue = mp.Queue()

        # Start workers
        workers = []
        for i in range(self.num_workers):
            p = mp.Process(target=worker_process,
                          args=(i, task_queue, result_queue, opponent_configs, games_per_opponent))
            p.start()
            workers.append(p)

        # Submit tasks
        for idx, params in enumerate(params_samples):
            task_queue.put((idx, params))

        # Send poison pills
        for _ in range(self.num_workers):
            task_queue.put(None)

        # Collect results
        results = {}
        for _ in range(len(params_samples)):
            idx, fitness = result_queue.get()
            results[idx] = fitness
            if (len(results)) % 10 == 0:
                print(f"  Completed {len(results)}/{len(params_samples)} individuals...", flush=True)

        # Wait for workers to finish
        for p in workers:
            p.join()

        # Return in order
        return [results[i] for i in range(len(params_samples))]


def train_generalized(
    num_generations=50,
    population_size=50,
    games_per_opponent=5,
    sigma=0.1,
    learning_rate=0.02,
    save_every=5,
    keep_checkpoints=5,
    resume_from=None,
    start_generation=0,
    num_workers=8
):
    """Train with diverse opponents"""
    print("="*80)
    print("GENERALIZED TRAINING - DIVERSE OPPONENTS (Parallel)")
    print("="*80)
    print()

    # Create network
    network = StrategicNetwork(hidden_size=64)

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
        learning_rate=learning_rate,
        num_workers=num_workers
    )
    print()

    # Build focused opponent pool - 3 opponents for speed
    print("Opponent pool (3 opponents):")
    print("  1. tactical_agent_v6_adaptive (adaptive physics, threshold 10)")
    print("     - Send exact amounts (not forced 50%)")
    print("     - Minimum 10 ships (old physics required 40)")
    print("     - Proven strategy: 60% vs V1, 55% vs V7_smart")
    print("  2. economic_agent (production focus)")
    print("  3. self-play (best previous NN)")
    print()
    print("Total games per generation: 50 individuals * 3 opponents * 5 games = 750")
    print()

    base_opponents = [
        tactical_agent_v6_adaptive,
        DIVERSE_OPPONENTS['economic'],
    ]

    validation_seeds = [42, 123, 456, 789, 1000]
    best_fitness = 0.0
    best_network_state = None

    # Load best network if it exists (for self-play)
    best_network_path = '../weights/generalized_best.pth'
    best_network_for_selfplay = None
    if os.path.exists(best_network_path):
        best_network_for_selfplay = torch.load(best_network_path)
        # Convert to CPU tensors for pickling
        best_network_for_selfplay = {k: v.cpu().clone() for k, v in best_network_for_selfplay.items()}
        print(f"Loaded best network for self-play from {best_network_path}")

    # Track most recent checkpoint (separate from best)
    latest_checkpoint = None
    if resume_from and os.path.exists(resume_from):
        latest_checkpoint = network.state_dict()
        # Store as CPU tensors (easier to pickle)
        latest_checkpoint = {k: v.cpu().clone() for k, v in latest_checkpoint.items()}

    # Training loop
    for generation in range(start_generation, num_generations):
        print(f"Generation {generation+1}/{num_generations}")
        print("-" * 80)

        # Use base opponents
        opponents = base_opponents.copy()
        games = games_per_opponent

        # Add self-play: ONLY best (not latest checkpoint anymore)
        if best_network_for_selfplay is not None:
            past_net = StrategicNetwork(hidden_size=64, verbose=False)
            past_net.load_state_dict(best_network_for_selfplay)
            past_agent = create_agent(past_net)
            opponents.append(past_agent)

        # Create serializable opponent configs (3 total)
        opponent_configs = [
            {'type': 'tactical_v6_adaptive'},
            {'type': 'diverse', 'name': 'economic'},
        ]

        # Add self-play config: ONLY best
        if best_network_for_selfplay is not None:
            numpy_state = {k: v.cpu().numpy() for k, v in best_network_for_selfplay.items()}
            opponent_configs.append({
                'type': 'self_play',
                'state_dict': numpy_state
            })

        print(f"  Training vs {len(opponent_configs)} opponents, {games} games each")

        # Generate and evaluate
        epsilon_samples, params_samples = trainer.ask()

        print(f"  Evaluating {population_size} individuals in parallel...")
        rewards = trainer.evaluate_population_parallel(params_samples, opponent_configs, games)

        # Update
        trainer.tell(epsilon_samples, rewards)

        mean_fitness = np.mean(rewards)
        max_fitness = np.max(rewards)

        print(f"  Mean fitness: {mean_fitness:.3f} ({mean_fitness*100:.1f}%)")
        print(f"  Max fitness:  {max_fitness:.3f} ({max_fitness*100:.1f}%)")

        # Validation every 5 generations
        if (generation + 1) % 5 == 0:
            val_results = {}
            test_agent = create_agent(network)

            test_opponents = {
                'tactical_v6_adaptive': tactical_agent_v6_adaptive,
                'economic': DIVERSE_OPPONENTS['economic'],
            }

            for opp_name, opponent in test_opponents.items():
                wins = 0
                for seed in validation_seeds:
                    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
                    result = env.run([test_agent, opponent])
                    final_step = result[-1]
                    if final_step[0]['reward'] > final_step[1]['reward']:
                        wins += 1
                win_rate = wins / len(validation_seeds)
                val_results[opp_name] = win_rate

            overall_val = np.mean(list(val_results.values()))

            print(f"  Validation:")
            for opp_name, rate in val_results.items():
                print(f"    vs {opp_name:12s}: {rate*100:5.1f}%")
            print(f"    OVERALL:          {overall_val*100:5.1f}%")

            if overall_val > best_fitness:
                best_fitness = overall_val
                best_network_state = copy.deepcopy(network.state_dict())
                print(f"  NEW BEST! Saving...")
                torch.save(best_network_state, '../weights/generalized_best.pth')
                # Update best for self-play
                best_network_for_selfplay = {k: v.cpu().clone() for k, v in best_network_state.items()}

        # Save checkpoint and update latest
        if (generation + 1) % save_every == 0:
            checkpoint_path = f'../weights/generalized_gen{generation+1}.pth'
            torch.save(network.state_dict(), checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

            # Update latest checkpoint for self-play
            current_state = network.state_dict()
            latest_checkpoint = {k: v.cpu().clone() for k, v in current_state.items()}

        print()

    print("="*80)
    print("TRAINING COMPLETE")
    print(f"Best overall validation: {best_fitness*100:.1f}%")
    print("="*80)

    return network


if __name__ == "__main__":
    # Windows requires spawn
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description='Generalized Training with Diverse Opponents')
    parser.add_argument('--generations', type=int, default=50,
                       help='Number of generations (default: 50)')
    parser.add_argument('--population', type=int, default=50,
                       help='Population size (default: 50)')
    parser.add_argument('--games', type=int, default=5,
                       help='Games per opponent (default: 5)')
    parser.add_argument('--sigma', type=float, default=0.1,
                       help='Noise std (default: 0.1)')
    parser.add_argument('--lr', type=float, default=0.02,
                       help='Learning rate (default: 0.02)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    parser.add_argument('--start-gen', type=int, default=0,
                       help='Starting generation when resuming')
    parser.add_argument('--workers', type=int, default=8,
                       help='Number of worker processes (default: 8)')

    args = parser.parse_args()

    os.makedirs('../weights', exist_ok=True)

    train_generalized(
        num_generations=args.generations,
        population_size=args.population,
        games_per_opponent=args.games,
        sigma=args.sigma,
        learning_rate=args.lr,
        resume_from=args.resume,
        start_generation=args.start_gen,
        num_workers=args.workers
    )
