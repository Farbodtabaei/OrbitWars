"""
Self-Play Multi-Player Training (1v1, 1v2, 1v3)

Strategy:
- Train ONLY against self (previous versions)
- Mix 1v1, 1v2, 1v3 games for robustness
- Occasionally use older versions for generalization
"""
import torch
import torch.multiprocessing as mp
import numpy as np
import copy
import argparse
import os
import sys
from collections import deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from agent_strategic import StrategicNetwork, create_agent


def worker_process(worker_id, task_queue, result_queue, opponent_configs, num_players_list):
    """Worker process that evaluates individuals in 1v1, 1v2, and 1v3 games"""
    print(f"Worker {worker_id} started", flush=True)

    # Create opponent agents once per worker
    opponents = []
    for config in opponent_configs:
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

        # Evaluate across different player counts
        total_wins = 0
        total_games = 0

        for num_players in num_players_list:
            num_opponents = num_players - 1

            # Play against different combinations of opponents
            for game_idx in range(5):  # 5 games per player count
                # Select opponents (best + occasionally older)
                if len(opponents) == 1:
                    selected_opponents = opponents * num_opponents
                else:
                    # 70% chance: all best opponent
                    # 30% chance: mix of best and older
                    if np.random.random() < 0.7:
                        selected_opponents = [opponents[0]] * num_opponents
                    else:
                        # Mix: mostly best, one older
                        selected_opponents = [opponents[0]] * (num_opponents - 1)
                        if num_opponents > 0:
                            older_idx = np.random.randint(0, len(opponents))
                            selected_opponents.append(opponents[older_idx])

                # Run game
                env = make('orbit_wars', debug=False)
                agents = [agent_func] + selected_opponents
                result = env.run(agents)

                # Check if we won (player 0)
                final_step = result[-1]
                rewards = [final_step[i]['reward'] for i in range(num_players)]

                if rewards[0] == max(rewards):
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

    def evaluate_population_parallel(self, params_samples, opponent_configs, num_players_list):
        """Evaluate population using worker processes"""
        # Create queues
        task_queue = mp.Queue()
        result_queue = mp.Queue()

        # Start workers
        workers = []
        for i in range(self.num_workers):
            p = mp.Process(target=worker_process,
                          args=(i, task_queue, result_queue, opponent_configs, num_players_list))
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


def validate_multiplayer(network, opponent_agents, validation_seeds=[42, 123, 456, 789, 1000]):
    """Validate on 1v1 and 1v3 games"""
    test_agent = create_agent(network)

    results = {}

    # Test each format (game only supports 2 or 4 players)
    for num_players in [2, 4]:
        num_opponents = num_players - 1
        wins = 0

        for seed in validation_seeds:
            env = make('orbit_wars', configuration={'seed': seed}, debug=False)

            # Use best opponent for all slots
            agents = [test_agent] + [opponent_agents[0]] * num_opponents
            result = env.run(agents)

            # Check if we won
            final_step = result[-1]
            rewards = [final_step[i]['reward'] for i in range(num_players)]

            if rewards[0] == max(rewards):
                wins += 1

        win_rate = wins / len(validation_seeds)
        results[f'1v{num_opponents}'] = win_rate

    overall = np.mean(list(results.values()))
    results['overall'] = overall

    return results


def train_selfplay_multiplayer(
    num_generations=50,
    population_size=50,
    sigma=0.1,
    learning_rate=0.02,
    save_every=5,
    resume_from=None,
    start_generation=0,
    num_workers=31,
    keep_old_versions=3
):
    """Train with self-play across 1v1, 1v2, 1v3"""
    print("="*80)
    print("SELF-PLAY MULTI-PLAYER TRAINING (1v1, 1v3)")
    print("="*80)
    print()

    # Create network
    network = StrategicNetwork(hidden_size=64)

    if resume_from and os.path.exists(resume_from):
        print(f"RESUMING from: {resume_from}")
        network.load_state_dict(torch.load(resume_from))
        print(f"Starting from generation {start_generation+1}")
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

    print("Training strategy:")
    print("  - 1v1 games (2 players): Train vs 1 opponent")
    print("  - 1v3 games (4 players): Train vs 3 opponents")
    print("  - Opponents: SELF-PLAY only")
    print("    * 70% games: vs best previous version")
    print("    * 30% games: vs mix of best + older versions")
    print()
    print(f"Total games per individual: 2 formats × 5 games = 10 games")
    print(f"Total games per generation: 50 individuals × 10 = 500 games")
    print()

    # Track multiple previous versions (for generalization)
    previous_versions = deque(maxlen=keep_old_versions)

    # Initialize with current network (from gen 15)
    current_state = {k: v.cpu().clone() for k, v in network.state_dict().items()}
    previous_versions.append(current_state)

    best_fitness = 0.0
    best_network_state = None

    # Load best network if exists
    best_network_path = '../weights/selfplay_mp_best.pth'
    if os.path.exists(best_network_path):
        best_network_state = torch.load(best_network_path)
        print(f"Loaded existing best from {best_network_path}")
        print()

    # Training loop
    for generation in range(start_generation, start_generation + num_generations):
        print(f"Generation {generation+1}/{num_generations}")
        print("-" * 80)

        # Create opponent configs from previous versions
        opponent_configs = []
        for version_state in previous_versions:
            numpy_state = {k: v.cpu().numpy() for k, v in version_state.items()}
            opponent_configs.append({
                'state_dict': numpy_state
            })

        print(f"  Self-play opponents: {len(opponent_configs)} versions")
        print(f"    - Best (most recent): Always used")
        if len(opponent_configs) > 1:
            print(f"    - Older versions: {len(opponent_configs)-1} available for diversity")

        # Generate and evaluate
        epsilon_samples, params_samples = trainer.ask()

        print(f"  Evaluating {population_size} individuals across 1v1, 1v3...")
        num_players_list = [2, 4]  # 1v1, 1v3 (game only supports 2 or 4 players)
        rewards = trainer.evaluate_population_parallel(params_samples, opponent_configs, num_players_list)

        # Update
        trainer.tell(epsilon_samples, rewards)

        mean_fitness = np.mean(rewards)
        max_fitness = np.max(rewards)

        print(f"  Mean fitness: {mean_fitness:.3f} ({mean_fitness*100:.1f}%)")
        print(f"  Max fitness:  {max_fitness:.3f} ({max_fitness*100:.1f}%)")

        # Validation every 5 generations
        if (generation + 1) % 5 == 0:
            print(f"  Validation:")

            # Create opponent agents from previous versions
            opponent_agents = []
            for version_state in previous_versions:
                opp_net = StrategicNetwork(hidden_size=64, verbose=False)
                opp_net.load_state_dict(version_state)
                opponent_agents.append(create_agent(opp_net))

            val_results = validate_multiplayer(network, opponent_agents)

            print(f"    vs self (1v1):     {val_results['1v1']*100:5.1f}%")
            print(f"    vs self (1v3):     {val_results['1v3']*100:5.1f}%")
            print(f"    OVERALL:           {val_results['overall']*100:5.1f}%")

            if val_results['overall'] > best_fitness:
                best_fitness = val_results['overall']
                best_network_state = copy.deepcopy(network.state_dict())
                print(f"  NEW BEST! Saving...")
                torch.save(best_network_state, best_network_path)

        # Save checkpoint
        if (generation + 1) % save_every == 0:
            checkpoint_path = f'../weights/selfplay_mp_gen{generation+1}.pth'
            torch.save(network.state_dict(), checkpoint_path)
            print(f"  Checkpoint saved: {checkpoint_path}")

            # Add to previous versions (for opponent pool)
            current_state = {k: v.cpu().clone() for k, v in network.state_dict().items()}
            previous_versions.append(current_state)
            print(f"  Added to opponent pool (now {len(previous_versions)} versions)")

        print()

    print("="*80)
    print("TRAINING COMPLETE")
    print(f"Best overall validation: {best_fitness*100:.1f}%")
    print("="*80)

    return network


if __name__ == "__main__":
    # Windows requires spawn
    mp.set_start_method("spawn", force=True)

    parser = argparse.ArgumentParser(description='Self-Play Multi-Player Training')
    parser.add_argument('--generations', type=int, default=50,
                       help='Number of generations (default: 50)')
    parser.add_argument('--population', type=int, default=50,
                       help='Population size (default: 50)')
    parser.add_argument('--sigma', type=float, default=0.1,
                       help='Noise std (default: 0.1)')
    parser.add_argument('--lr', type=float, default=0.02,
                       help='Learning rate (default: 0.02)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint')
    parser.add_argument('--start-gen', type=int, default=0,
                       help='Starting generation when resuming')
    parser.add_argument('--workers', type=int, default=31,
                       help='Number of worker processes (default: 31)')
    parser.add_argument('--keep-old', type=int, default=3,
                       help='Number of old versions to keep for diversity (default: 3)')

    args = parser.parse_args()

    os.makedirs('../weights', exist_ok=True)

    train_selfplay_multiplayer(
        num_generations=args.generations,
        population_size=args.population,
        sigma=args.sigma,
        learning_rate=args.lr,
        resume_from=args.resume,
        start_generation=args.start_gen,
        num_workers=args.workers,
        keep_old_versions=args.keep_old
    )
