"""
Mixed Opponent Training - Self-play + Fixed Opponents

Opponent Mix:
- v6_adaptive (fixed, strong baseline)
- Best previous self-play version
- One random older self-play version

This prevents self-play divergence while still enabling innovation.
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
from tactical_agent_v6_adaptive import tactical_agent_v6_adaptive


def worker_process(worker_id, task_queue, result_queue, selfplay_configs, num_players_list):
    """Worker process that evaluates individuals"""
    print(f"Worker {worker_id} started", flush=True)

    # Create v6_adaptive (fixed opponent)
    v6_opponent = tactical_agent_v6_adaptive

    # Create self-play opponents
    selfplay_opponents = []
    for config in selfplay_configs:
        network = StrategicNetwork(hidden_size=64, verbose=False)
        torch_state = {k: torch.from_numpy(v).float() for k, v in config['state_dict'].items()}
        network.load_state_dict(torch_state)
        selfplay_opponents.append(create_agent(network))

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

        # Evaluate across different opponent types
        total_wins = 0
        total_games = 0

        for num_players in num_players_list:
            num_opponents = num_players - 1

            # 5 games per format
            for game_idx in range(5):
                # Select opponents:
                # - 40% v6_adaptive only
                # - 40% best self-play only
                # - 20% mix of best + one older
                rand = np.random.random()

                if rand < 0.4:
                    # v6_adaptive only
                    selected_opponents = [v6_opponent] * num_opponents
                elif rand < 0.8:
                    # Best self-play only
                    if selfplay_opponents:
                        selected_opponents = [selfplay_opponents[0]] * num_opponents
                    else:
                        selected_opponents = [v6_opponent] * num_opponents
                else:
                    # Mix: best + one older (or v6 if not enough self-play versions)
                    if len(selfplay_opponents) >= 2:
                        selected_opponents = [selfplay_opponents[0]] * (num_opponents - 1)
                        older_idx = np.random.randint(1, len(selfplay_opponents))
                        selected_opponents.append(selfplay_opponents[older_idx])
                    elif selfplay_opponents:
                        selected_opponents = [selfplay_opponents[0]] * num_opponents
                    else:
                        selected_opponents = [v6_opponent] * num_opponents

                # Run game
                env = make('orbit_wars', debug=False)
                agents = [agent_func] + selected_opponents
                result = env.run(agents)

                # Dense reward shaping (top competitor strategy)
                # Track planet control, production, and ship advantage throughout game
                game_reward = 0.0
                num_steps = len(result) - 1

                for step_idx, step in enumerate(result[1:], 1):  # Skip initial state
                    obs = step[0]['observation']
                    planets = obs.get('planets', [])

                    # Count our metrics
                    our_planets = [p for p in planets if p[1] == 0]
                    enemy_planets = [p for p in planets if p[1] != 0 and p[1] != -1]

                    our_planet_count = len(our_planets)
                    our_production = sum(p[6] for p in our_planets)  # growth rate
                    our_ships = sum(p[5] for p in our_planets)

                    enemy_planet_count = len(enemy_planets)
                    enemy_production = sum(p[6] for p in enemy_planets)
                    enemy_ships = sum(p[5] for p in enemy_planets)

                    # Turn-by-turn reward components (normalized)
                    planet_advantage = (our_planet_count - enemy_planet_count) / 25.0
                    production_advantage = (our_production - enemy_production) / 50.0
                    ship_advantage = (our_ships - enemy_ships) / 500.0

                    # Weighted sum (planets > production > ships)
                    step_reward = 0.5 * planet_advantage + 0.3 * production_advantage + 0.2 * ship_advantage

                    # Discount by step (later rewards matter more)
                    discount = step_idx / num_steps
                    game_reward += discount * step_reward

                # Final win/loss bonus (1.0 for win, 0.0 for loss)
                final_step = result[-1]
                final_rewards = [final_step[i]['reward'] for i in range(num_players)]
                win_bonus = 1.0 if final_rewards[0] == max(final_rewards) else 0.0

                # Combined fitness: 50% shaped reward + 50% win/loss
                fitness_value = 0.5 * (game_reward + 1.0) + 0.5 * win_bonus  # game_reward ∈ [-1,1]

                # Track wins for statistics
                if win_bonus > 0:
                    total_wins += 1
                total_games += 1

                # Use fitness_value instead of just win/loss
                # Accumulate for final fitness calculation
                if not hasattr(worker_process, '_game_fitnesses'):
                    worker_process._game_fitnesses = []
                worker_process._game_fitnesses.append(fitness_value)

        # Use shaped fitness instead of just win rate
        if hasattr(worker_process, '_game_fitnesses') and worker_process._game_fitnesses:
            fitness = np.mean(worker_process._game_fitnesses)
            worker_process._game_fitnesses = []  # Reset for next individual
        else:
            fitness = total_wins / total_games if total_games > 0 else 0.0

        result_queue.put((idx, fitness))


class ESTrainer:
    """Evolution Strategies trainer"""

    def __init__(self, network, population_size=50, sigma=0.1, learning_rate=0.02, num_workers=8):
        self.network = network
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.num_workers = num_workers

        # Get flat parameter vector
        self.params = []
        for param in network.parameters():
            self.params.append(param.data.cpu().numpy().flatten())
        self.params = np.concatenate(self.params)
        self.num_params = len(self.params)

    def train_generation(self, selfplay_configs, num_players_list):
        """Train one generation with mixed opponents"""
        # Generate population
        noise = np.random.randn(self.population_size, self.num_params)
        population = self.params + self.sigma * noise

        # Multiprocessing setup
        task_queue = mp.Queue()
        result_queue = mp.Queue()

        # Start workers
        workers = []
        for i in range(self.num_workers):
            p = mp.Process(
                target=worker_process,
                args=(i, task_queue, result_queue, selfplay_configs, num_players_list)
            )
            p.start()
            workers.append(p)

        # Submit tasks
        for idx in range(self.population_size):
            task_queue.put((idx, population[idx]))

        # Send poison pills
        for _ in range(self.num_workers):
            task_queue.put(None)

        # Collect results
        fitnesses = np.zeros(self.population_size)
        completed = 0
        while completed < self.population_size:
            idx, fitness = result_queue.get()
            fitnesses[idx] = fitness
            completed += 1
            if completed % 10 == 0:
                print(f"  Completed {completed}/{self.population_size} individuals...", flush=True)

        # Wait for workers
        for p in workers:
            p.join()

        # Update parameters
        normalized_fitness = (fitnesses - fitnesses.mean()) / (fitnesses.std() + 1e-8)
        self.params += self.learning_rate / (self.population_size * self.sigma) * np.dot(noise.T, normalized_fitness)

        # Update network
        param_idx = 0
        for param in self.network.parameters():
            param_len = param.data.numel()
            param.data = torch.from_numpy(
                self.params[param_idx:param_idx + param_len].reshape(param.data.shape)
            ).float()
            param_idx += param_len

        return fitnesses.mean(), fitnesses.max()


def validate_agent(network, selfplay_configs, num_games=5):
    """Validate against v6_adaptive and best self-play"""
    agent_func = create_agent(network)
    v6_opponent = tactical_agent_v6_adaptive

    # vs v6_adaptive (1v1)
    v6_wins = 0
    for _ in range(num_games):
        env = make('orbit_wars', debug=False)
        result = env.run([agent_func, v6_opponent])
        final_step = result[-1]
        rewards = [final_step[i]['reward'] for i in range(2)]
        if rewards[0] == max(rewards):
            v6_wins += 1

    # vs best self-play (1v1)
    if selfplay_configs:
        sp_network = StrategicNetwork(hidden_size=64, verbose=False)
        torch_state = {k: torch.from_numpy(v).float() for k, v in selfplay_configs[0]['state_dict'].items()}
        sp_network.load_state_dict(torch_state)
        sp_opponent = create_agent(sp_network)

        sp_wins = 0
        for _ in range(num_games):
            env = make('orbit_wars', debug=False)
            result = env.run([agent_func, sp_opponent])
            final_step = result[-1]
            rewards = [final_step[i]['reward'] for i in range(2)]
            if rewards[0] == max(rewards):
                sp_wins += 1
    else:
        sp_wins = num_games  # No self-play opponent yet

    return (v6_wins / num_games) * 100, (sp_wins / num_games) * 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generations', type=int, default=50)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--start-gen', type=int, default=0)
    parser.add_argument('--keep-old', type=int, default=3, help='Keep last N self-play versions')
    args = parser.parse_args()

    mp.set_start_method('spawn', force=True)

    print("="*80)
    print("MIXED OPPONENT TRAINING")
    print("="*80)
    print(f"Opponents: v6_adaptive (40%) + best self-play (40%) + older (20%)")
    print(f"Formats: 1v1, 1v3")
    print(f"Population: 50")
    print(f"Workers: {args.workers}")
    print(f"Keep last {args.keep_old} self-play versions")
    print("="*80)
    print()

    # Initialize network
    network = StrategicNetwork(hidden_size=64, verbose=True)
    if args.resume:
        print(f"Loading checkpoint: {args.resume}")
        network.load_state_dict(torch.load(args.resume, map_location='cpu', weights_only=False))
        print(f"Resuming from generation {args.start_gen}")
    print()

    trainer = ESTrainer(network, num_workers=args.workers)

    # Track self-play opponents (keep last N)
    selfplay_pool = deque(maxlen=args.keep_old)
    num_players_list = [2, 4]  # 1v1, 1v3

    for gen in range(args.start_gen, args.start_gen + args.generations):
        print(f"Generation {gen + 1}/{args.start_gen + args.generations}")
        print("-" * 80)
        print(f"  Self-play opponents: {len(selfplay_pool)} versions")
        if selfplay_pool:
            print(f"    - Best (most recent): Always used")
            if len(selfplay_pool) > 1:
                print(f"    - Older versions: {len(selfplay_pool) - 1} available for diversity")
        else:
            print(f"    - No self-play opponents yet (using v6_adaptive only)")
        print(f"  Evaluating 50 individuals across 1v1, 1v3...")

        # Convert pool to configs
        selfplay_configs = list(selfplay_pool)

        # Train
        mean_fitness, max_fitness = trainer.train_generation(selfplay_configs, num_players_list)

        print(f"  Mean fitness: {mean_fitness:.3f} ({mean_fitness*100:.1f}%)")
        print(f"  Max fitness:  {max_fitness:.3f} ({max_fitness*100:.1f}%)")

        # Validate
        print(f"  Validation:")
        v6_wr, sp_wr = validate_agent(network, selfplay_configs)
        print(f"    vs v6_adaptive (1v1): {v6_wr:5.1f}%")
        print(f"    vs best self (1v1):   {sp_wr:5.1f}%")
        overall_wr = (v6_wr + sp_wr) / 2
        print(f"    OVERALL:              {overall_wr:5.1f}%")

        # Save checkpoint
        save_path = f'../weights/mixed_gen{gen + 1}.pth'
        torch.save(network.state_dict(), save_path)
        print(f"  Checkpoint saved: {save_path}")

        # Add to self-play pool
        config = {
            'state_dict': {k: v.cpu().numpy() for k, v in network.state_dict().items()},
            'generation': gen + 1
        }
        selfplay_pool.append(config)
        print(f"  Added to opponent pool (now {len(selfplay_pool)} versions)")

        print()

    print("="*80)
    print("TRAINING COMPLETE")
    print("="*80)


if __name__ == '__main__':
    main()
