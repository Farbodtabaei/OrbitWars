#!/usr/bin/env python3
"""
AlphaGo-Style Self-Play Training Runner (CLI Interface)

This is the main CLI interface for self-play training. It wraps jax_selfplay_trainer.py
with additional features like smart monitoring, early stopping, and progress tracking.

Relationship:
    - jax_selfplay_trainer.py: Core training engine (library)
    - train_selfplay.py: User-friendly CLI wrapper (this file)

Features:
- Self-play training with opponent pool
- Multi-criteria champion selection
- Optional smart monitoring (--monitor flag)
- Auto-detects superhuman performance
- Early stopping on plateau (with --monitor)
- Comprehensive logging and checkpointing

Usage:
    # Quick test (2 generations, ~30 seconds)
    python train_selfplay.py --test

    # Basic training (50 generations)
    python train_selfplay.py --generations 50

    # Smart training with monitoring and early stopping
    python train_selfplay.py --generations 200 --monitor

    # Resume from checkpoint
    python train_selfplay.py --resume weights/selfplay_gen50.npy
"""

import argparse
from jax import random
import numpy as np
import time
import os
import sys
from datetime import datetime
import json

sys.path.insert(0, os.path.dirname(__file__))

from jax_selfplay_trainer import SelfPlayESTrainer, OpponentPool
from jax_network import StrategicNetworkDualHead
from replay_utils import generate_replay
from precise_expansion_agent import generate_actions_precise_expansion


class TrainingMonitor:
    """Monitors training progress and detects early stopping conditions"""

    def __init__(self,
                 superhuman_threshold=0.95,  # Win rate vs precise expansion to be "superhuman"
                 plateau_window=10,          # Generations to check for plateau
                 plateau_threshold=0.01):    # Max improvement to consider plateau
        self.superhuman_threshold = superhuman_threshold
        self.plateau_window = plateau_window
        self.plateau_threshold = plateau_threshold

        self.history = []
        self.best_fitness = 0.0
        self.best_gen = 0
        self.plateau_detected = False
        self.superhuman_reached = False

    def update(self, gen, stats):
        """Update with new generation stats"""
        self.history.append({
            'gen': gen,
            'mean_fitness': stats['mean_fitness'],   # dense margin (ES objective)
            'max_fitness': stats['max_fitness'],
            'mean_win_rate': stats.get('mean_win_rate', 0.0),  # binary win fraction
            'win_vs_precise': stats.get('win_rate_vs_precise', None)
        })

        # Track best
        if stats['max_fitness'] > self.best_fitness:
            self.best_fitness = stats['max_fitness']
            self.best_gen = gen

        # Check superhuman
        if stats.get('win_rate_vs_precise') is not None:
            if stats['win_rate_vs_precise'] >= self.superhuman_threshold:
                self.superhuman_reached = True

    def check_plateau(self):
        """Check if training has plateaued"""
        if len(self.history) < self.plateau_window:
            return False

        # Get recent window
        recent = self.history[-self.plateau_window:]
        mean_fitnesses = [h['mean_fitness'] for h in recent]

        # Check variance
        improvement = max(mean_fitnesses) - min(mean_fitnesses)

        if improvement < self.plateau_threshold:
            self.plateau_detected = True
            return True

        return False

    def should_stop(self):
        """Determine if training should stop early"""
        # Stop if superhuman
        if self.superhuman_reached:
            return True, "Superhuman performance reached!"

        # Stop if plateaued
        if self.check_plateau():
            return True, "Training has plateaued (no improvement in last 10 generations)"

        return False, None

    def get_recommendation(self):
        """Get training recommendation"""
        if len(self.history) < 5:
            return "Keep training - too early to evaluate"

        recent_5 = self.history[-5:]
        recent_trend = recent_5[-1]['mean_fitness'] - recent_5[0]['mean_fitness']

        win_vs_precise = self.history[-1].get('win_vs_precise')

        if self.superhuman_reached:
            return "[OK] SUPERHUMAN! Agent is ready for competition!"

        if self.plateau_detected:
            if win_vs_precise and win_vs_precise >= 0.90:
                return "[OK] EXCELLENT! Strong agent, consider using for competition"
            else:
                return "[WARN] PLATEAU: Try increasing --population or --pool-size"

        if recent_trend > 0.05:
            return "[UP] IMPROVING FAST! Keep training"
        elif recent_trend > 0.01:
            return "[UP] Improving steadily, continue training"
        else:
            return "[WARN] Slow progress, may need more generations"

    def get_report(self):
        """Generate training report"""
        if not self.history:
            return "No training data yet"

        latest = self.history[-1]

        report = []
        report.append("="*60)
        report.append("TRAINING REPORT")
        report.append("="*60)
        report.append(f"Generations trained: {len(self.history)}")
        report.append(f"Latest win rate: {latest.get('mean_win_rate', 0.0)*100:.1f}%")
        report.append(f"Latest mean margin (fitness): {latest['mean_fitness']:+.3f}")

        if latest['win_vs_precise'] is not None:
            report.append(f"Win rate vs precise expansion: {latest['win_vs_precise']*100:.1f}%")

        report.append(f"Best fitness achieved: {self.best_fitness:.3f} (Gen {self.best_gen})")
        report.append("")

        # Status
        if self.superhuman_reached:
            report.append("Status: [OK] SUPERHUMAN")
        elif self.plateau_detected:
            report.append("Status: [WARN] PLATEAUED")
        else:
            report.append("Status: [UP] TRAINING")

        report.append("")
        report.append(f"Recommendation: {self.get_recommendation()}")
        report.append("="*60)

        return "\n".join(report)


def main():
    parser = argparse.ArgumentParser(description='AlphaGo-Style Self-Play Training')
    parser.add_argument('--generations', type=int, default=50,
                       help='Number of generations (or max if using --monitor)')
    parser.add_argument('--population', type=int, default=50,
                       help='Population size')
    parser.add_argument('--games', type=int, default=10,
                       help='Games per individual')
    parser.add_argument('--chunk-size', type=int, default=50,
                       help='Batch size for GPU')
    parser.add_argument('--pool-size', type=int, default=10,
                       help='Opponent pool size')
    parser.add_argument('--hidden', type=int, default=64,
                       help='Network hidden size')
    parser.add_argument('--depth', type=int, default=2,
                       help='Network depth (number of shared layers)')
    parser.add_argument('--lr', type=float, default=0.02,
                       help='Learning rate')
    parser.add_argument('--sigma', type=float, default=0.1,
                       help='ES noise stddev')
    parser.add_argument('--escape-sigma-mult', type=float, default=2.5,
                       help='Auto-escape sigma multiplier when stuck (set 1.0 to disable; '
                            'use 1.0 when warm-starting a strong agent at low sigma)')
    parser.add_argument('--adaptive-sigma', action='store_true',
                       help='Enable adaptive sigma (auto-adjust exploration based on progress)')
    parser.add_argument('--adaptive-lr', action='store_true',
                       help='Enable adaptive learning rate (auto-adjust based on progress)')
    parser.add_argument('--mix-players', action='store_true',
                       help='Train on both 2-player and 4-player games (50/50 mix)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Resume from checkpoint (path to .npy file)')
    parser.add_argument('--restart-curriculum', action='store_true',
                       help='When resuming, restart curriculum from gen 1 (warm start with pre-trained weights)')
    parser.add_argument('--monitor', action='store_true',
                       help='Enable smart monitoring with early stopping and recommendations')
    parser.add_argument('--superhuman-threshold', type=float, default=0.95,
                       help='Win rate vs precise expansion for superhuman (with --monitor)')
    parser.add_argument('--test', action='store_true',
                       help='Quick test mode (2 generations)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--save-replay-every', type=int, default=0,
                       help='Save replay every N generations (0 = disabled)')
    parser.add_argument('--replay-dir', type=str, default='../replays/training',
                       help='Directory to save training replays')

    args = parser.parse_args()

    if args.test:
        print('='*60)
        print('TEST MODE: Running 2 generations')
        print('='*60)
        args.generations = 2
        args.population = 20
        args.games = 4

    print('\n' + '='*60)
    if args.monitor:
        print('Smart Self-Play Training with Auto-Monitoring')
    else:
        print('AlphaGo-Style Self-Play Training')
    print('='*60)
    print(f'Generations: {args.generations}{"+ (max)" if args.monitor else ""}')
    print(f'Population: {args.population}')
    print(f'Games/individual: {args.games}')
    print(f'Chunk size: {args.chunk_size}')
    print(f'Opponent pool: {args.pool_size}')
    print(f'Hidden size: {args.hidden}')
    print(f'Network depth: {args.depth} layers')
    print(f'Learning rate: {args.lr}')
    print(f'Sigma: {args.sigma}')
    print(f'Multi-player mix: {"Yes (50% 2p, 50% 4p)" if args.mix_players else "No (2p only)"}')

    if args.monitor:
        print(f'Smart monitoring: ENABLED')
        print(f'Superhuman threshold: {args.superhuman_threshold*100:.0f}% win vs precise expansion')
        print(f'Early stopping: ENABLED')
    else:
        print(f'Smart monitoring: DISABLED (use --monitor to enable)')

    if args.save_replay_every > 0:
        print(f'Replay saving: Every {args.save_replay_every} generation(s)')
        print(f'Replay directory: {args.replay_dir}')
    else:
        print(f'Replay saving: DISABLED (use --save-replay-every to enable)')

    print('='*60)
    print()

    # Initialize trainer
    trainer = SelfPlayESTrainer(
        network_class=StrategicNetworkDualHead,
        hidden_size=args.hidden,
        network_depth=args.depth,
        population_size=args.population,
        sigma=args.sigma,
        learning_rate=args.lr,
        games_per_individual=args.games,
        chunk_size=args.chunk_size,
        pool_size=args.pool_size,
        best_opponent_ratio=0.1,      # 10% against best champion
        random_opponent_ratio=0.1,    # 10% against random from pool
        precise_opponent_ratio=0.8,   # 80% against precise expansion (direct training)
        mix_2p_4p=args.mix_players,   # Train on both 2p and 4p games
        escape_sigma_mult=args.escape_sigma_mult
    )

    # Initialize monitor if enabled
    monitor = None
    if args.monitor:
        monitor = TrainingMonitor(
            superhuman_threshold=args.superhuman_threshold,
            plateau_window=10,
            plateau_threshold=0.01
        )

    # Create output directories
    os.makedirs('../weights/jax', exist_ok=True)
    os.makedirs('../logs/jax', exist_ok=True)

    # Resume from checkpoint if specified
    start_gen = 1
    if args.resume:
        print(f'\nResuming from checkpoint: {args.resume}')

        # Try new checkpoint format first, fall back to old format
        try:
            loaded_gen = trainer.load_checkpoint(args.resume)

            if args.restart_curriculum:
                # Warm start: Use gen 670 weights but restart curriculum from gen 1
                start_gen = 1
                print(f'  [WARM START] Loaded gen {loaded_gen} weights, restarting curriculum from gen 1')
                print(f'  - Curriculum will start at 40% precise, 40% random, 20% champion')
                print(f'  - Agent has pre-trained knowledge but will re-learn with easier opponents')
            else:
                # Normal resume: Continue from next generation
                start_gen = loaded_gen + 1
                print(f'Resuming from generation {start_gen}')
        except (ValueError, KeyError, AttributeError) as e:
            # Old format (just weights, no opponent pool)
            print(f'  [WARN] Loading old checkpoint format (no opponent pool)')
            trainer.load_params(args.resume)

            # CRITICAL FIX (2026-06-20): the trainer's __init__ seeds the opponent pool
            # with add_agent(self.flat_params, gen=0) BEFORE load_params runs - so the
            # pool's Gen-0 "global champion" captured the RANDOM init weights, not these
            # loaded ones. That made "Best"/"Random" opponents an untrained network: the
            # agent scored ~100% vs them (meaningless) while only "vs Precise" was a real
            # test. Re-seed the pool with the loaded weights so self-play opponents are
            # the actual trained agent, not noise. (The new-checkpoint path above already
            # restores a real pool via load_checkpoint, so this only fixes raw-.npy resume.)
            trainer.opponent_pool = OpponentPool(max_size=trainer.pool_size)
            trainer.opponent_pool.add_agent(trainer.flat_params, generation=0, elo=1200.0)
            print(f'  [FIX] Re-seeded opponent pool Gen-0 champion with LOADED weights '
                  f'(was random init)')

            # Try to extract generation number from filename
            import re
            match = re.search(r'gen(\d+)', args.resume)
            if match:
                loaded_gen = int(match.group(1))
                if args.restart_curriculum:
                    start_gen = 1
                    print(f'  [WARM START] Loaded gen {loaded_gen} weights, restarting curriculum from gen 1')
                else:
                    start_gen = loaded_gen + 1
                    print(f'Resuming from generation {start_gen}')
            else:
                print('Could not detect generation number, starting from 1')
        print()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    mode_prefix = 'smart' if args.monitor else 'selfplay'
    log_path = f'../logs/jax/{mode_prefix}_training_{timestamp}.json'

    training_log = {
        'args': vars(args),
        'timestamp': timestamp,
        'resumed_from': args.resume,
        'start_generation': start_gen,
        'monitoring_enabled': args.monitor,
        'generations': [],
        'stopped_early': False,
        'stop_reason': None
    }

    # Training loop
    print('\nStarting training...\n')
    total_start = time.time()

    key = random.PRNGKey(args.seed)
    best_fitness_ever = 0.0
    best_gen_ever = 0
    stopped_early = False
    stop_reason = None

    # Track best performance vs each opponent type (for milestone saving)
    best_vs_precise = 0.0
    best_vs_champion = 0.0
    best_mean_fitness = 0.0

    # Adaptive hyperparameters
    current_sigma = args.sigma
    current_lr = args.lr
    stagnation_counter = 0  # Generations without improvement
    last_best_fitness = 0.0

    for gen in range(start_gen, start_gen + args.generations):
        gen_start = time.time()
        total_gen = start_gen + args.generations - 1
        print(f'Generation {gen}/{total_gen}')

        # Apply adaptive hyperparameters if enabled
        if args.adaptive_sigma or args.adaptive_lr:
            trainer.sigma = current_sigma
            trainer.learning_rate = current_lr

        key, gen_key = random.split(key)
        stats = trainer.train_generation(gen_key, gen)

        gen_time = time.time() - gen_start
        total_time = time.time() - total_start

        # Update monitor if enabled
        if monitor:
            monitor.update(gen, stats)

        # Log generation
        gen_log = {
            'generation': gen,
            'time': gen_time,
            'total_time': total_time,
            'stats': stats
        }
        training_log['generations'].append(gen_log)

        # Print summary. NOTE: fitness is now the DENSE margin score in [-1,1] (the ES
        # objective), so it is NOT a percentage - report it as a raw score. Win rate is
        # the separate binary win fraction (mean_win_rate), reported as a percentage.
        print(f'  Time: {gen_time:.1f}s')
        print(f'  Best margin (fitness): {stats["max_fitness"]:+.3f}')
        print(f'  Mean margin (fitness): {stats["mean_fitness"]:+.3f}')
        print(f'  Win rate: {stats.get("mean_win_rate", 0.0)*100:.1f}%')

        if 'opponent_pool_stats' in stats:
            opp_stats = stats['opponent_pool_stats']
            print(f'  Opponent pool size: {opp_stats["size"]}')
            if opp_stats['size'] > 0:
                print(f'  Best ELO: {opp_stats["best_elo"]:.0f}')
                if not args.monitor:  # Only show mean ELO in non-monitor mode for brevity
                    print(f'  Mean ELO: {opp_stats["mean_elo"]:.0f}')

        # Show opponent-specific win rates
        if stats.get('win_rate_vs_best') is not None:
            print(f'  vs Best:    {stats["win_rate_vs_best"]*100:.1f}%')
        if stats.get('win_rate_vs_random') is not None:
            print(f'  vs Random:  {stats["win_rate_vs_random"]*100:.1f}%')
        if stats.get('win_rate_vs_precise') is not None:
            print(f'  vs Precise: {stats["win_rate_vs_precise"]*100:.1f}%')

        # Check if global champion changed (only save best when passing multi-criteria)
        pool_stats = stats.get('opponent_pool_stats', {})
        current_champion_gen = pool_stats.get('global_best_generation')

        if current_champion_gen is not None and current_champion_gen != best_gen_ever:
            # New global champion crowned (passed multi-criteria)
            best_gen_ever = current_champion_gen
            best_fitness_ever = pool_stats.get('global_best_fitness', 0.0)

            # Load the champion's weights (from opponent pool)
            champion_params = trainer.opponent_pool.global_best['params']

            # Save as best
            best_path = f'../weights/jax/{mode_prefix}_best.npy'
            best_gen_path = f'../weights/jax/{mode_prefix}_best_gen{best_gen_ever}.npy'
            np.save(best_path, np.array(champion_params))
            np.save(best_gen_path, np.array(champion_params))
            print(f'  [SAVE] NEW GLOBAL BEST! Saved champion to {best_gen_path}')

        # Milestone-based saving: Track best performance vs each opponent type
        # This helps when agent doesn't pass multi-criteria but still improves
        current_vs_precise = stats.get('win_rate_vs_precise', 0.0)
        current_vs_champion = stats.get('win_rate_vs_best', 0.0)
        # Milestone tracks WIN RATE (human-readable %), not the dense margin fitness.
        current_mean_fitness = stats.get('mean_win_rate', 0.0)
        # Dense margin (the actual ES objective) drives the adaptive-sigma stagnation check.
        current_mean_margin = stats.get('mean_fitness', 0.0)

        saved_milestone = False

        # Save if new best vs precise expansion (every 5% improvement)
        if current_vs_precise > best_vs_precise:
            improvement = current_vs_precise - best_vs_precise
            # Only save if improvement >= 5% OR first time reaching 80%+, 85%+, 90%+, 95%+
            milestones = [0.80, 0.85, 0.90, 0.95, 0.98]
            crossed_milestone = any(best_vs_precise < m <= current_vs_precise for m in milestones)

            if improvement >= 0.05 or crossed_milestone:
                best_vs_precise = current_vs_precise
                milestone_path = f'../weights/jax/{mode_prefix}_best_vs_precise_{int(current_vs_precise*100)}.npy'
                np.save(milestone_path, np.array(trainer.flat_params))
                print(f'  [MILESTONE] Best vs precise: {current_vs_precise*100:.1f}% -> {milestone_path}')
                saved_milestone = True

        # Save if new best vs champion (every 3% improvement or crossing 60%, 65%, 70%)
        if current_vs_champion > best_vs_champion:
            improvement = current_vs_champion - best_vs_champion
            milestones = [0.55, 0.60, 0.65, 0.70, 0.75]
            crossed_milestone = any(best_vs_champion < m <= current_vs_champion for m in milestones)

            if improvement >= 0.03 or crossed_milestone:
                best_vs_champion = current_vs_champion
                milestone_path = f'../weights/jax/{mode_prefix}_best_vs_champion_{int(current_vs_champion*100)}.npy'
                np.save(milestone_path, np.array(trainer.flat_params))
                print(f'  [MILESTONE] Best vs champion: {current_vs_champion*100:.1f}% -> {milestone_path}')
                saved_milestone = True

        # Save if new best mean fitness (every 5% improvement)
        if current_mean_fitness > best_mean_fitness:
            improvement = current_mean_fitness - best_mean_fitness
            if improvement >= 0.05:
                best_mean_fitness = current_mean_fitness
                milestone_path = f'../weights/jax/{mode_prefix}_best_mean_fitness_{int(current_mean_fitness*100)}.npy'
                np.save(milestone_path, np.array(trainer.flat_params))
                print(f'  [MILESTONE] Best mean fitness: {current_mean_fitness*100:.1f}% -> {milestone_path}')
                saved_milestone = True

        # Adaptive hyperparameter adjustment
        if args.adaptive_sigma or args.adaptive_lr:
            # Track stagnation on the dense MARGIN (the ES objective), not win rate.
            if current_mean_margin > last_best_fitness + 0.01:  # Improved by >0.01 margin
                stagnation_counter = 0
                last_best_fitness = current_mean_margin
            else:
                stagnation_counter += 1

            # Adaptive Sigma (exploration vs exploitation)
            if args.adaptive_sigma:
                if stagnation_counter >= 5:
                    # Stuck for 5+ gens → increase exploration
                    old_sigma = current_sigma
                    current_sigma = min(0.5, current_sigma * 1.2)
                    if current_sigma != old_sigma:
                        print(f'  [ADAPTIVE] Sigma increased: {old_sigma:.4f} -> {current_sigma:.4f} (stuck for {stagnation_counter} gens)')
                elif stagnation_counter == 0 and current_sigma > args.sigma * 0.5:
                    # Just improved → decrease exploration (exploit)
                    old_sigma = current_sigma
                    current_sigma = max(args.sigma * 0.5, current_sigma * 0.9)
                    if current_sigma != old_sigma:
                        print(f'  [ADAPTIVE] Sigma decreased: {old_sigma:.4f} -> {current_sigma:.4f} (exploiting improvement)')

            # Adaptive Learning Rate
            if args.adaptive_lr:
                if stagnation_counter >= 5:
                    # Stuck → try smaller steps
                    old_lr = current_lr
                    current_lr = max(0.001, current_lr * 0.8)
                    if current_lr != old_lr:
                        print(f'  [ADAPTIVE] LR decreased: {old_lr:.4f} -> {current_lr:.4f} (stuck for {stagnation_counter} gens)')
                elif stagnation_counter == 0 and current_lr < args.lr:
                    # Improving → restore original LR
                    old_lr = current_lr
                    current_lr = min(args.lr, current_lr * 1.1)
                    if current_lr != old_lr:
                        print(f'  [ADAPTIVE] LR increased: {old_lr:.4f} -> {current_lr:.4f} (progress detected)')

        # Show monitoring recommendation every 5 generations
        if monitor and gen % 5 == 0:
            print(f'  [STATUS] {monitor.get_recommendation()}')

        # Visual separator if milestone was saved
        if saved_milestone:
            print('  ' + '-'*60)

        print()

        # Save checkpoint every 5 generations (with opponent pool)
        if gen % 5 == 0 or gen == total_gen:
            checkpoint_path = f'../weights/jax/{mode_prefix}_gen{gen}.npy'
            trainer.save_checkpoint(checkpoint_path, gen)
            print()

        # Save replay if requested
        if args.save_replay_every > 0 and (gen % args.save_replay_every == 0 or gen == total_gen):
            replay_file = f'{args.replay_dir}/{mode_prefix}_gen{gen}.json'
            print(f'  Generating replay for generation {gen}...')
            try:
                _, scores, steps = generate_replay(
                    params=trainer.params,  # Use PyTree params, not flat_params
                    network=trainer.network,
                    seed=gen,  # Use generation as seed for reproducibility
                    num_agents=2,
                    max_steps=500,
                    output_file=replay_file,
                    use_policy_for_player=0,
                    metadata={'generation': gen, 'training': True},
                    opponent_policy=generate_actions_precise_expansion  # precise (simple removed)
                )
                winner = "Policy" if scores[0] > scores[1] else "Precise"
                print(f'  Replay saved: {replay_file}')
                print(f'  Game result: Policy={scores[0]} | Precise={scores[1]} | Winner={winner} ({steps} steps)\n')
            except Exception as e:
                print(f'  [WARN] Replay generation failed: {e}\n')

        # Save log
        with open(log_path, 'w') as f:
            json.dump(training_log, f, indent=2)

        # Check early stopping (only if monitor enabled)
        if monitor:
            should_stop, reason = monitor.should_stop()
            if should_stop:
                print('='*60)
                print(f'[STOP] EARLY STOPPING: {reason}')
                print('='*60)
                print()
                stopped_early = True
                stop_reason = reason
                break

    # Final save (with opponent pool)
    final_gen = start_gen + len(training_log['generations']) - 1
    final_path = f'../weights/jax/{mode_prefix}_final_{timestamp}.npy'
    trainer.save_checkpoint(final_path, final_gen)

    total_time = time.time() - total_start

    # Update final log
    training_log['stopped_early'] = stopped_early
    training_log['stop_reason'] = stop_reason
    training_log['total_time'] = total_time

    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)

    # Print monitoring report if enabled
    if monitor:
        print()
        print(monitor.get_report())
        print()

    print('='*60)
    print('Training Complete!')
    print('='*60)
    print(f'Total time: {total_time:.1f}s ({total_time/60:.1f} minutes)')
    print(f'Generations trained: {len(training_log["generations"])}')

    if stopped_early:
        print(f'Stopped early: {stop_reason}')
    else:
        print(f'Completed all {args.generations} generations')

    print(f'Final weights: {final_path}')
    print(f'Training log: {log_path}')
    print()

    # Print final opponent pool stats
    pool_stats = trainer.opponent_pool.get_stats()
    if pool_stats['size'] > 0:
        print('Final Opponent Pool:')
        print(f'  Size: {pool_stats["size"]}')
        print(f'  Best ELO: {pool_stats["best_elo"]:.0f}')
        print(f'  Mean ELO: {pool_stats["mean_elo"]:.0f}')
        print(f'  ELO range: {pool_stats["elo_range"]:.0f}')

        if pool_stats.get('global_best_generation') is not None:
            print(f'\n[BEST] BEST weights: ../weights/jax/{mode_prefix}_best.npy (Gen {pool_stats["global_best_generation"]})')
            print(f'   Fitness: {pool_stats["global_best_fitness"]:.3f}')
            print(f'   (This agent passed multi-criteria evaluation)')

            # Show evaluation scores if available
            if pool_stats.get('global_best_eval'):
                eval_res = pool_stats['global_best_eval']
                print(f'\n   Evaluation scores:')
                if eval_res.get('h2h') is not None:
                    print(f'     Head-to-head: {eval_res["h2h"]*100:.1f}%')
                if eval_res.get('precise') is not None:
                    print(f'     vs Precise expansion: {eval_res["precise"]*100:.1f}%')
                if eval_res.get('random') is not None:
                    print(f'     vs Random pool: {eval_res["random"]*100:.1f}%')
        else:
            print(f'\n[WARN]  No global champion yet (no agent passed multi-criteria evaluation)')
            print(f'   Latest weights: {final_path}')

        print('\n  Top agents:')
        for i, agent in enumerate(pool_stats['agents'][:5], 1):
            champion_mark = ' [BEST]' if agent.get('is_global_best', False) else ''
            print(f'    {i}. Gen {agent["generation"]}: ELO {agent["elo"]:.0f} ({agent["games"]} games){champion_mark}')

    # Final recommendation if monitoring was enabled
    if monitor:
        print()
        print('FINAL RECOMMENDATION:')
        print(monitor.get_recommendation())

    print('='*60)


if __name__ == '__main__':
    main()
