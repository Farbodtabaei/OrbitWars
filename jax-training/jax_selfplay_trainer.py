"""
AlphaGo-Style Self-Play ES Trainer (Core Engine)

This is the core training library. For CLI usage, use train_selfplay.py instead.

Key Features:
1. Opponent Pool: Maintains top-K agents from training history
2. ELO Rating System: Tracks relative strength of all agents
3. Curriculum Learning: Mix of best opponent (70%), random historical (20%), starter agent baseline (10%)
4. Co-evolution: As you improve, opponents automatically get harder
5. Fully JAX-compatible: Same speed as standard ES trainer

Usage:
    # Import and use programmatically
    from jax_selfplay_trainer import SelfPlayESTrainer

    trainer = SelfPlayESTrainer(
        network_class=StrategicNetworkDualHead,
        hidden_size=64,
        ...
    )

    # For CLI training with monitoring, use train_selfplay.py instead
"""

import jax
import jax.numpy as jnp
from jax import random, vmap, jit
import numpy as np
from functools import partial
import time
import sys
import os
import json
from pathlib import Path

sys.path.insert(0, os.path.dirname(__file__))

import orbit_wars_jax as game_jax
from jax_policy import generate_actions_from_dual_network


@jax.jit
def starter_agent_policy(state, player_id):
    """Starter agent baseline (for opponent pool)

    Strategy: Attack nearest static (non-rotating) planet with 50% of ships.
    This is the Kaggle starter agent, much stronger than simple greedy.
    Used as baseline opponent (10% of games).
    """
    planets = state.planets
    planet_mask = state.planet_mask
    CENTER = 50.0  # BOARD_SIZE / 2
    ROTATION_RADIUS_LIMIT = 50.0

    MAX_ACTIONS = 20

    # Identify comets by checking if planet ID is in comet_planet_ids
    comet_ids = state.comet_planet_ids.flatten()

    def is_not_comet(planet_id):
        return ~jnp.any(comet_ids == planet_id)

    not_comet_mask = vmap(lambda idx: jnp.where(
        planet_mask[idx],
        is_not_comet(planets[idx, 0]),
        True
    ))(jnp.arange(len(planets)))

    # Find my planets with ships - exclude comets
    my_planet_mask = (planets[:, 1] == player_id) & planet_mask & (planets[:, 5] >= 20) & not_comet_mask
    my_indices = jnp.where(my_planet_mask, size=10, fill_value=-1)[0]

    # Find target planets (not mine) - exclude comets
    target_mask = (planets[:, 1] != player_id) & planet_mask & not_comet_mask
    target_indices = jnp.where(target_mask, size=10, fill_value=-1)[0]

    # Filter for static targets (orbital_radius + radius >= ROTATION_RADIUS_LIMIT)
    def is_static(idx):
        planet = planets[idx]
        # Planet format: [id, owner, y, x, radius, ...]
        y, x, r = planet[2], planet[3], planet[4]
        orbital_r = jnp.sqrt((x - CENTER)**2 + (y - CENTER)**2)
        return orbital_r + r >= ROTATION_RADIUS_LIMIT

    # Check each target if it's static
    target_is_static = vmap(lambda idx: jnp.where(idx >= 0, is_static(idx), False))(target_indices)

    def make_action_for_source(src_i):
        """Create one action for this source planet"""
        src_idx = my_indices[src_i]
        src_valid = src_idx >= 0

        # Use jnp.where instead of if statement for JAX compatibility
        def valid_action():
            source = planets[src_idx]
            # NOTE: Kaggle format is [id, owner, y, x, ...], so variable names are swapped!
            my_x, my_y = source[2], source[3]  # my_x=Y, my_y=X
            my_ships = source[5]

            # Find closest static target
            def compute_distance(tgt_i):
                tgt_idx = target_indices[tgt_i]
                tgt_valid = (tgt_idx >= 0) & target_is_static[tgt_i]

                target = planets[tgt_idx]
                tgt_x, tgt_y = target[2], target[3]
                dist = jnp.sqrt((tgt_x - my_x)**2 + (tgt_y - my_y)**2)

                return jnp.where(tgt_valid, dist, jnp.inf)

            distances = vmap(compute_distance)(jnp.arange(10))
            closest_idx = jnp.argmin(distances)
            has_target = distances[closest_idx] < jnp.inf

            target_idx = target_indices[closest_idx]
            target = planets[target_idx]

            # Compute angle to target
            angle = jnp.arctan2(target[3] - my_y, target[2] - my_x)

            # Send 50% of ships (minimum 20)
            ships_to_send = jnp.maximum(20.0, jnp.floor(my_ships / 2))
            ships_to_send = jnp.minimum(ships_to_send, my_ships)

            action = jnp.array([
                source[0],  # Use planet ID, not index
                angle,
                ships_to_send
            ], dtype=jnp.float32)

            # Return no-op if no valid target
            return jnp.where(has_target, action, jnp.array([-1.0, -1.0, -1.0], dtype=jnp.float32))

        def invalid_action():
            return jnp.array([-1.0, -1.0, -1.0], dtype=jnp.float32)

        return jax.lax.cond(src_valid, valid_action, invalid_action)

    # Generate actions for all source planets
    actions = vmap(make_action_for_source)(jnp.arange(10))

    # Pad to MAX_ACTIONS
    padding = jnp.full((MAX_ACTIONS - 10, 3), -1.0)
    return jnp.concatenate([actions, padding])


class OpponentPool:
    """Manages pool of historical best agents with ELO ratings

    AlphaGo-style opponent pool:
    - Reserves slot 0 for global champion (best agent ever)
    - Remaining slots for recent strong agents
    - Global champion is never rotated out
    """

    def __init__(self, max_size=10, initial_elo=1500.0):
        self.max_size = max_size
        self.initial_elo = initial_elo
        self.agents = []  # List of agent dicts

        # Track global best agent separately (AlphaGo-style)
        self.global_best = None  # Best agent ever encountered
        self.global_best_fitness = -float('inf')
        self.global_best_generation = 0

    def add_agent(self, params, generation, elo=None, fitness=None, multi_criteria_fn=None):
        """Add a new agent to the pool

        Args:
            params: Agent parameters
            generation: Generation number
            elo: ELO rating (if None, uses initial_elo)
            fitness: Raw fitness score (for reporting only)
            multi_criteria_fn: Optional function(params) -> (passed, results_dict)
                              Used for AlphaGo-style multi-criteria evaluation
        """
        if elo is None:
            elo = self.initial_elo

        agent = {
            'params': params.copy(),
            'elo': elo,
            'generation': generation,
            'games_played': 0,
            'fitness': fitness if fitness is not None else 0.0
        }

        # AlphaGo-style multi-criteria evaluation
        if multi_criteria_fn is not None:
            print(f'\n  [EVAL] Multi-Criteria Evaluation for Global Champion (Gen {generation}):')

            passed, results = multi_criteria_fn(params)

            if passed:
                old_champion = self.global_best_generation if self.global_best else None
                self.global_best = agent.copy()
                self.global_best_fitness = fitness if fitness is not None else 0.0
                self.global_best_generation = generation

                if old_champion is not None:
                    print(f'  [CHAMPION] NEW GLOBAL CHAMPION! Gen {generation} dethrones Gen {old_champion}')
                else:
                    print(f'  [CHAMPION] FIRST CHAMPION! Gen {generation}')

                # Store evaluation results
                agent['eval_results'] = results
            else:
                if self.global_best:
                    print(f'  [HOLD] Champion holds! Gen {self.global_best_generation} remains (reason: {results["reason"]})')
                else:
                    # No champion yet, this becomes first champion despite not passing all checks
                    print(f'  [CHAMPION] FIRST CHAMPION! Gen {generation} (baseline)')
                    self.global_best = agent.copy()
                    self.global_best_fitness = fitness if fitness is not None else 0.0
                    self.global_best_generation = generation

                agent['eval_results'] = results
        elif self.global_best is None:
            # First agent becomes champion by default
            self.global_best = agent.copy()
            self.global_best_fitness = fitness if fitness is not None else 0.0
            self.global_best_generation = generation
            print(f'  [CHAMPION] FIRST CHAMPION! Gen {generation}')

        self.agents.append(agent)

        # Keep global best in slot 0, rotate others
        # This ensures we always train against the strongest agent ever
        if len(self.agents) > self.max_size:
            # Separate global best from others
            if self.global_best is not None:
                others = [a for a in self.agents if a['generation'] != self.global_best_generation]
                # Keep only recent strong agents
                others.sort(key=lambda x: x['elo'], reverse=True)
                others = others[:self.max_size - 1]
                # Reconstruct pool: global best + top recent
                self.agents = [self.global_best] + others
            else:
                # No global best yet, just keep top-K
                self.agents.sort(key=lambda x: x['elo'], reverse=True)
                self.agents = self.agents[:self.max_size]

    def get_best_agent(self):
        """Return global best agent (AlphaGo-style)"""
        # Always return global champion if available
        if self.global_best is not None:
            return self.global_best
        # Fallback to highest ELO if no global best tracked yet
        if not self.agents:
            return None
        return max(self.agents, key=lambda x: x['elo'])

    def get_random_agent(self, key):
        """Return random agent from pool"""
        if not self.agents:
            return None
        idx = random.randint(key, (), 0, len(self.agents))
        return self.agents[int(idx)]

    def update_elo(self, agent_idx, opponent_idx, score, k=32.0):
        """Update ELO ratings based on game result

        Args:
            agent_idx: Index of agent in pool
            opponent_idx: Index of opponent in pool
            score: 1.0 for win, 0.5 for draw, 0.0 for loss
            k: ELO K-factor (higher = faster rating changes)
        """
        if agent_idx >= len(self.agents) or opponent_idx >= len(self.agents):
            return

        agent_elo = self.agents[agent_idx]['elo']
        opp_elo = self.agents[opponent_idx]['elo']

        # Expected scores
        expected_agent = 1.0 / (1.0 + 10.0 ** ((opp_elo - agent_elo) / 400.0))
        expected_opp = 1.0 / (1.0 + 10.0 ** ((agent_elo - opp_elo) / 400.0))

        # Update ratings
        self.agents[agent_idx]['elo'] += k * (score - expected_agent)
        self.agents[opponent_idx]['elo'] += k * ((1.0 - score) - expected_opp)

        self.agents[agent_idx]['games_played'] += 1
        self.agents[opponent_idx]['games_played'] += 1

    def get_stats(self):
        """Get pool statistics"""
        if not self.agents:
            return {
                'size': 0,
                'global_best_generation': None,
                'global_best_fitness': None,
                'evaluation_method': 'multi_criteria'
            }

        elos = [a['elo'] for a in self.agents]

        # Get evaluation results for global best if available
        eval_results = None
        if self.global_best and 'eval_results' in self.global_best:
            eval_results = self.global_best['eval_results']

        return {
            'size': len(self.agents),
            'best_elo': max(elos),
            'mean_elo': np.mean(elos),
            'elo_range': max(elos) - min(elos),
            'global_best_generation': self.global_best_generation if self.global_best else None,
            'global_best_fitness': self.global_best_fitness if self.global_best else None,
            'global_best_eval': eval_results,
            'evaluation_method': 'multi_criteria',
            'agents': [{
                'generation': a['generation'],
                'elo': a['elo'],
                'games': a['games_played'],
                'is_global_best': (a['generation'] == self.global_best_generation) if self.global_best else False
            } for a in sorted(self.agents, key=lambda x: x['elo'], reverse=True)]
        }


class SelfPlayESTrainer:
    """ES Trainer with AlphaGo-style self-play"""

    def __init__(self,
                 network_class,
                 hidden_size: int = 64,
                 population_size: int = 50,
                 sigma: float = 0.1,
                 learning_rate: float = 0.02,
                 games_per_individual: int = 10,
                 chunk_size: int = 50,
                 pool_size: int = 10,
                 best_opponent_ratio: float = 0.7,
                 random_opponent_ratio: float = 0.2,
                 starter_opponent_ratio: float = 0.1,
                 mix_2p_4p: bool = False,
                 replay_dir: str = None):

        self.network_class = network_class
        self.hidden_size = hidden_size
        self.population_size = population_size
        self.sigma = sigma
        self.learning_rate = learning_rate
        self.games_per_individual = games_per_individual
        self.chunk_size = chunk_size

        # Self-play parameters
        self.pool_size = pool_size
        self.best_ratio = best_opponent_ratio
        self.random_ratio = random_opponent_ratio
        self.starter_ratio = starter_opponent_ratio
        self.mix_2p_4p = mix_2p_4p

        # Replay generation
        self.replay_dir = Path(replay_dir) if replay_dir else Path("../replays/training")
        self.replay_dir.mkdir(parents=True, exist_ok=True)

        # Initialize network
        key = random.PRNGKey(0)
        dummy_input = jnp.ones((1, 52))
        self.network = network_class(hidden_size=hidden_size)
        self.params = self.network.init(key, dummy_input)

        # Flatten parameters
        self.flat_params, self.unravel_fn = jax.flatten_util.ravel_pytree(self.params)
        self.num_params = len(self.flat_params)

        # Initialize opponent pool
        self.opponent_pool = OpponentPool(max_size=pool_size)

        # Add initial starter agent baseline to pool
        self.opponent_pool.add_agent(self.flat_params, generation=0, elo=1200.0)

        total_games = population_size * games_per_individual
        num_chunks = (total_games + chunk_size - 1) // chunk_size

        print(f'Self-Play ES Trainer initialized (AlphaGo-style):')
        print(f'  Parameters: {self.num_params:,}')
        print(f'  Population: {population_size}')
        print(f'  Games/individual: {games_per_individual}')
        print(f'  Total games/gen: {total_games}')
        print(f'  Chunk size: {chunk_size}')
        print(f'  Chunks per generation: {num_chunks}')
        print(f'  Opponent pool size: {pool_size}')
        print(f'  Curriculum: {best_opponent_ratio*100:.0f}% best, {random_opponent_ratio*100:.0f}% random, {starter_opponent_ratio*100:.0f}% starter')
        print(f'  Game modes: {"2-player AND 4-player (50/50 mix)" if mix_2p_4p else "2-player only"}')
        print(f'  Replay generation: Every 5 generations -> {self.replay_dir}')

    def generate_population(self, key):
        """Generate population with noise perturbations"""
        perturbations = random.normal(key, (self.population_size, self.num_params))
        population = self.flat_params[None, :] + self.sigma * perturbations
        return perturbations, population

    def evaluate_head_to_head(self, agent1_params, agent2_params, key, num_games=50, opponent_type=0):
        """Direct evaluation: agent1 vs agent2

        Args:
            agent1_params: Flat parameters for agent 1
            agent2_params: Flat parameters for agent 2 (or None for starter agent)
            key: PRNG key
            num_games: Number of evaluation games (default 50)
            opponent_type: 0=network, 2=starter

        Returns:
            win_rate: Proportion of games agent1 won (0.0 to 1.0)
        """
        # Pre-generate game states
        game_key, key = random.split(key)
        initial_states = self.pre_generate_game_states(game_key, num_games)

        # Prepare parameters for batch rollout
        # Agent 1 plays all games as player 0
        agent1_params_array = jnp.tile(agent1_params, (num_games, 1))
        agent1_params_dicts = vmap(self.unravel_fn)(agent1_params_array)

        # Agent 2 (opponent)
        if opponent_type == 2:  # Starter agent
            agent2_params_array = jnp.zeros((num_games, len(agent1_params)))
            opponent_types = jnp.full(num_games, 2, dtype=jnp.int32)
        else:  # Network
            agent2_params_array = jnp.tile(agent2_params, (num_games, 1))
            opponent_types = jnp.zeros(num_games, dtype=jnp.int32)

        agent2_params_dicts = vmap(self.unravel_fn)(agent2_params_array)

        # Run games in batches (use chunk_size for memory efficiency)
        all_wins = []
        num_chunks = (num_games + self.chunk_size - 1) // self.chunk_size

        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * self.chunk_size
            end_idx = min(start_idx + self.chunk_size, num_games)

            chunk_states = jax.tree.map(lambda x: x[start_idx:end_idx], initial_states)
            chunk_agent1 = jax.tree.map(lambda x: x[start_idx:end_idx], agent1_params_dicts)
            chunk_agent2 = jax.tree.map(lambda x: x[start_idx:end_idx], agent2_params_dicts)
            chunk_types = opponent_types[start_idx:end_idx]

            chunk_wins = self.rollout_games_batch(chunk_states, chunk_agent1, chunk_agent2, chunk_types, 500)
            chunk_wins = jax.block_until_ready(chunk_wins)
            all_wins.append(chunk_wins)

        # Combine results
        wins = jnp.concatenate(all_wins)
        win_rate = float(jnp.mean(wins))

        return win_rate

    def evaluate_multi_criteria(self, agent_params, key,
                                h2h_threshold=0.55,
                                starter_threshold=0.70,
                                random_threshold=0.45):
        """Multi-criteria evaluation for global champion (AlphaGo-style)

        Agent must pass ALL criteria:
        1. Win ≥55% head-to-head vs current champion
        2. Win ≥70% vs starter agent (generalization check)
        3. Win ≥45% vs random pool (diversity check)

        Args:
            agent_params: Parameters to evaluate
            key: PRNG key
            h2h_threshold: Threshold for head-to-head (default 0.55)
            starter_threshold: Threshold for starter agent (default 0.70)
            random_threshold: Threshold for random pool (default 0.45)

        Returns:
            (passed, results_dict)
        """
        import time

        results = {
            'h2h': None,
            'starter': None,
            'random': None,
            'passed': False,
            'reason': ''
        }

        eval_start = time.time()

        # Check 1: Head-to-head vs current champion
        if self.opponent_pool.global_best is not None:
            print(f'  [VS]  Head-to-head vs Champion (Gen {self.opponent_pool.global_best_generation})...', flush=True)
            key, h2h_key = random.split(key)
            h2h_rate = self.evaluate_head_to_head(agent_params, self.opponent_pool.global_best['params'], h2h_key, num_games=50, opponent_type=0)
            results['h2h'] = h2h_rate

            h2h_pass = h2h_rate >= h2h_threshold
            status = '[PASS]' if h2h_pass else '[FAIL]'
            print(f'      Result: {h2h_rate*100:.1f}% {status} (need ≥{h2h_threshold*100:.0f}%)')

            if not h2h_pass:
                results['reason'] = f'Head-to-head too low ({h2h_rate*100:.1f}%)'
                eval_time = time.time() - eval_start
                print(f'  [WARN]  EVALUATION FAILED: Not strong enough to beat champion ({eval_time:.1f}s)')
                return False, results
        else:
            # First agent - no champion to beat yet
            results['h2h'] = 1.0
            print(f'  [VS]  Head-to-head: N/A (first champion)')

        # Check 2: Starter agent baseline (generalization)
        print(f'  [TEST] Generalization vs Starter Agent...', flush=True)
        key, starter_key = random.split(key)
        starter_rate = self.evaluate_head_to_head(agent_params, None, starter_key, num_games=50, opponent_type=2)
        results['starter'] = starter_rate

        starter_pass = starter_rate >= starter_threshold
        status = '[PASS]' if starter_pass else '[FAIL]'
        print(f'      Result: {starter_rate*100:.1f}% {status} (need ≥{starter_threshold*100:.0f}%)')

        if not starter_pass:
            results['reason'] = f'Starter benchmark failed ({starter_rate*100:.1f}%)'
            eval_time = time.time() - eval_start
            print(f'  [WARN]  EVALUATION FAILED: Regressed on starter benchmark ({eval_time:.1f}s)')
            return False, results

        # Check 3: Random pool (diversity)
        if len(self.opponent_pool.agents) > 1:
            print(f'  [RANDOM] Diversity vs Random Pool...', flush=True)
            key, random_key = random.split(key)

            # Pick 3 random agents from pool and average win rate
            random_rates = []
            for i in range(min(3, len(self.opponent_pool.agents))):
                opponent = self.opponent_pool.get_random_agent(random.fold_in(random_key, i))
                if opponent is not None and opponent['generation'] != self.opponent_pool.global_best_generation:
                    rate = self.evaluate_head_to_head(agent_params, opponent['params'],
                                                     random.fold_in(random_key, i+100),
                                                     num_games=20, opponent_type=0)
                    random_rates.append(rate)

            if random_rates:
                random_rate = np.mean(random_rates)
                results['random'] = random_rate

                random_pass = random_rate >= random_threshold
                status = '[PASS]' if random_pass else '[FAIL]'
                print(f'      Result: {random_rate*100:.1f}% {status} (need ≥{random_threshold*100:.0f}%)')

                if not random_pass:
                    results['reason'] = f'Random pool failed ({random_rate*100:.1f}%)'
                    eval_time = time.time() - eval_start
                    print(f'  [WARN]  EVALUATION FAILED: Weak against diverse strategies ({eval_time:.1f}s)')
                    return False, results
            else:
                results['random'] = None
                print(f'      Result: N/A (pool too small)')
        else:
            results['random'] = None
            print(f'  [RANDOM] Diversity: N/A (pool too small)')

        # All checks passed!
        results['passed'] = True
        results['reason'] = 'Passed all criteria'
        eval_time = time.time() - eval_start
        print(f'  [PASS] PASSED ALL CRITERIA! ({eval_time:.1f}s)')

        return True, results

    def select_opponents(self, key, num_games):
        """Select opponents according to curriculum

        Returns:
            opponent_params: [num_games, num_params] array of opponent parameters
            opponent_types: [num_games] array indicating opponent type (0=best, 1=random, 2=greedy)
        """
        keys = random.split(key, num_games)

        num_best = int(num_games * self.best_ratio)
        num_random = int(num_games * self.random_ratio)
        num_starter = num_games - num_best - num_random

        opponent_params = []
        opponent_types = []

        # Best opponent games
        best_agent = self.opponent_pool.get_best_agent()
        if best_agent is not None:
            for _ in range(num_best):
                opponent_params.append(best_agent['params'])
                opponent_types.append(0)
        else:
            # Fallback to starter if no agents in pool
            num_starter += num_best
            num_best = 0

        # Random historical opponent games
        for i in range(num_random):
            agent = self.opponent_pool.get_random_agent(keys[num_best + i])
            if agent is not None:
                opponent_params.append(agent['params'])
                opponent_types.append(1)
            else:
                # Fallback to starter
                opponent_types.append(2)
                num_starter += 1

        # Starter agent baseline games
        for _ in range(num_starter):
            opponent_types.append(2)

        # Pad opponent_params with zeros for starter agent games (will use starter_agent_policy instead)
        while len(opponent_params) < num_games:
            opponent_params.append(jnp.zeros_like(self.flat_params))

        return jnp.array(opponent_params), jnp.array(opponent_types, dtype=jnp.int32)

    def pre_generate_game_states(self, key, num_games):
        """Pre-generate all initial game states

        Args:
            key: PRNG key
            num_games: Number of games to generate

        Returns:
            Batched game states
        """
        # Determine number of agents per game based on mix_2p_4p setting
        if self.mix_2p_4p:
            # 50% 2-player, 50% 4-player
            num_2p = num_games // 2
            num_4p = num_games - num_2p
            num_agents_per_game = jnp.concatenate([
                jnp.full(num_2p, 2, dtype=jnp.int32),
                jnp.full(num_4p, 4, dtype=jnp.int32)
            ])
            # Shuffle to mix them
            shuffle_key, key = random.split(key)
            num_agents_per_game = random.permutation(shuffle_key, num_agents_per_game)
        else:
            # All 2-player
            num_agents_per_game = jnp.full(num_games, 2, dtype=jnp.int32)

        config = game_jax.Configuration(episodeSteps=500, num_agents=2)
        states = []
        for i in range(num_games):
            seed = int(random.randint(random.fold_in(key, i), (), 0, 1000000))
            n_agents = int(num_agents_per_game[i])

            # Update config for this game
            config = game_jax.Configuration(episodeSteps=500, num_agents=n_agents)
            state = game_jax.init_game_state(seed, config)
            states.append(state)

        # Batch all states
        batched_state = jax.tree.map(lambda *xs: jnp.stack(xs), *states)
        return batched_state

    @partial(jit, static_argnums=(0, 5))
    def rollout_games_batch(self, initial_states, agent_params_dicts, opponent_params_dicts, opponent_types, max_steps):
        """
        Rollout a batch of games with self-play opponents

        Args:
            initial_states: [batch_size, ...] game states
            agent_params_dicts: PyTree of [batch_size, ...] agent parameters
            opponent_params_dicts: PyTree of [batch_size, ...] opponent parameters
            opponent_types: [batch_size] int array (0=best, 1=random, 2=greedy)
            max_steps: int (static)

        Returns:
            wins: [batch_size] win/loss for each game
        """

        def step_fn(carry, _):
            states, done_flags, rng = carry
            k1, k2, k_next = random.split(rng, 3)

            batch_size = jax.tree.leaves(states)[0].shape[0]

            # Generate actions for each game
            def get_actions_for_game(state, agent_params, opp_params, opp_type):
                # Player 0: our agent (dual-head network policy)
                action_p0 = generate_actions_from_dual_network(agent_params, self.network, state, 0)

                # Player 1: opponent (either network or starter agent based on type)
                # Type 0 or 1: use opponent dual-head network
                # Type 2: use starter agent baseline
                action_p1_network = generate_actions_from_dual_network(opp_params, self.network, state, 1)
                action_p1_starter = starter_agent_policy(state, 1)

                # Select action based on opponent type
                action_p1 = jnp.where(opp_type == 2, action_p1_starter, action_p1_network)

                return jnp.stack([action_p0, action_p1])

            # Batch all actions
            actions = vmap(get_actions_for_game)(states, agent_params_dicts, opponent_params_dicts, opponent_types)

            # Batch step all games
            new_states, terminated, rewards = game_jax.batch_step(states, actions)
            new_done = done_flags | terminated

            # Keep old state if already done
            def mask_array(old, new):
                ndim = old.ndim
                mask_shape = [batch_size] + [1] * (ndim - 1)
                mask = new_done.reshape(mask_shape)
                return jnp.where(mask, old, new)

            states = jax.tree.map(mask_array, states, new_states)

            return (states, new_done, k_next), (rewards[:, 0], terminated)

        rng = random.PRNGKey(0)
        batch_size = jax.tree.leaves(initial_states)[0].shape[0]
        initial_done = jnp.zeros(batch_size, dtype=bool)

        (final_states, final_done, _), (rewards_history, term_history) = jax.lax.scan(
            step_fn,
            (initial_states, initial_done, rng),
            None,
            length=max_steps
        )

        # Get final reward for each game
        def get_final_reward(rewards, terminated):
            term_step = jnp.argmax(terminated)
            has_term = jnp.any(terminated)
            final_reward = jnp.where(has_term, rewards[term_step], rewards[-1])
            return jnp.where(final_reward > 0, 1.0, 0.0)

        wins = vmap(get_final_reward)(rewards_history.T, term_history.T)
        return wins

    def train_generation(self, key, generation):
        """Train one generation with self-play curriculum"""
        pop_key, game_key, opp_key = random.split(key, 3)
        perturbations, population = self.generate_population(pop_key)

        # Pre-generate all game states
        total_games = self.population_size * self.games_per_individual
        all_initial_states = self.pre_generate_game_states(game_key, total_games)

        # Select opponents for all games
        opponent_params_flat, opponent_types = self.select_opponents(opp_key, total_games)

        # Pre-unravel ALL parameters (agent and opponent)
        print('  Pre-unraveling agent parameters...', flush=True)
        agent_params_array = jnp.repeat(population, self.games_per_individual, axis=0)
        all_agent_params_dicts = vmap(self.unravel_fn)(agent_params_array)

        print('  Pre-unraveling opponent parameters...', flush=True)
        all_opponent_params_dicts = vmap(self.unravel_fn)(opponent_params_flat)

        # Process in chunks
        eval_start = time.time()
        all_wins = []

        num_chunks = (total_games + self.chunk_size - 1) // self.chunk_size

        # FIRST CHUNK: Compile
        if generation == 1:
            print('  Compiling first chunk (this is slow, but only once)...', flush=True)
            compile_start = time.time()

        chunk_states = jax.tree.map(lambda x: x[0:self.chunk_size], all_initial_states)
        chunk_agent_params = jax.tree.map(lambda x: x[0:self.chunk_size], all_agent_params_dicts)
        chunk_opp_params = jax.tree.map(lambda x: x[0:self.chunk_size], all_opponent_params_dicts)
        chunk_opp_types = opponent_types[0:self.chunk_size]

        chunk_wins = self.rollout_games_batch(chunk_states, chunk_agent_params, chunk_opp_params, chunk_opp_types, 500)
        chunk_wins = jax.block_until_ready(chunk_wins)
        all_wins.append(chunk_wins)

        if generation == 1:
            compile_time = time.time() - compile_start
            print(f'  First chunk compiled in {compile_time:.1f}s')

        # REST OF CHUNKS
        for chunk_idx in range(1, num_chunks):
            start_idx = chunk_idx * self.chunk_size
            end_idx = min(start_idx + self.chunk_size, total_games)

            chunk_states = jax.tree.map(lambda x: x[start_idx:end_idx], all_initial_states)
            chunk_agent_params = jax.tree.map(lambda x: x[start_idx:end_idx], all_agent_params_dicts)
            chunk_opp_params = jax.tree.map(lambda x: x[start_idx:end_idx], all_opponent_params_dicts)
            chunk_opp_types = opponent_types[start_idx:end_idx]

            # Pad if last chunk is smaller
            actual_size = end_idx - start_idx
            if actual_size < self.chunk_size:
                def pad_array(arr):
                    pad_size = self.chunk_size - actual_size
                    pad_shape = (pad_size,) + arr.shape[1:]
                    padding = jnp.zeros(pad_shape, dtype=arr.dtype)
                    return jnp.concatenate([arr, padding], axis=0)

                def pad_types(arr):
                    pad_size = self.chunk_size - actual_size
                    padding = jnp.full(pad_size, 2, dtype=jnp.int32)  # Pad with greedy type
                    return jnp.concatenate([arr, padding], axis=0)

                chunk_states = jax.tree.map(pad_array, chunk_states)
                chunk_agent_params = jax.tree.map(pad_array, chunk_agent_params)
                chunk_opp_params = jax.tree.map(pad_array, chunk_opp_params)
                chunk_opp_types = pad_types(chunk_opp_types)

                chunk_wins = self.rollout_games_batch(chunk_states, chunk_agent_params, chunk_opp_params, chunk_opp_types, 500)
                chunk_wins = chunk_wins[:actual_size]
            else:
                chunk_wins = self.rollout_games_batch(chunk_states, chunk_agent_params, chunk_opp_params, chunk_opp_types, 500)

            all_wins.append(chunk_wins)

            if (chunk_idx + 1) % 2 == 0 or chunk_idx == num_chunks - 1:
                elapsed = time.time() - eval_start
                games_done = end_idx
                rate = games_done / elapsed if elapsed > 0 else 0
                remaining_games = total_games - games_done
                eta = remaining_games / rate if rate > 0 else 0
                print(f'    Chunk {chunk_idx + 1}/{num_chunks}: {games_done}/{total_games} games ({rate:.0f} g/s, ETA {eta:.0f}s)', flush=True)

        # Combine all chunks
        all_wins = jnp.concatenate(all_wins)

        # Reshape to [population_size, games_per_individual]
        wins_per_ind = all_wins.reshape(self.population_size, self.games_per_individual)

        # Average over games for each individual
        fitnesses = jnp.mean(wins_per_ind, axis=1)
        fitnesses = np.array(fitnesses)

        eval_time = time.time() - eval_start
        print(f'  Evaluation complete: {eval_time:.1f}s ({total_games / eval_time:.0f} games/s)')

        # Get opponent breakdown statistics
        opp_type_wins = {}
        for t in [0, 1, 2]:
            mask = opponent_types == t
            if jnp.sum(mask) > 0:
                opp_type_wins[t] = float(jnp.mean(all_wins[mask]))

        # ES update
        if fitnesses.std() > 1e-8:
            normalized_fitness = (fitnesses - fitnesses.mean()) / fitnesses.std()
        else:
            normalized_fitness = fitnesses - fitnesses.mean()

        grad_estimate = np.dot(perturbations.T, normalized_fitness) / self.population_size
        self.flat_params = self.flat_params + self.learning_rate / self.sigma * grad_estimate
        self.params = self.unravel_fn(self.flat_params)

        # Add current champion to opponent pool every N generations
        if generation % 5 == 0:
            # Find best individual in current population
            best_idx = np.argmax(fitnesses)
            best_params = population[best_idx]
            best_fitness = fitnesses[best_idx]

            print(f'  Adding generation {generation} champion to opponent pool (fitness: {best_fitness:.3f})')

            # Create multi-criteria evaluation function
            def multi_criteria_fn(agent_params):
                eval_key = random.PRNGKey(generation * 1000)  # Deterministic but unique per generation
                return self.evaluate_multi_criteria(
                    agent_params,
                    eval_key,
                    h2h_threshold=0.55,      # Must beat champion by 55%
                    starter_threshold=0.70,   # Must beat starter by 70%
                    random_threshold=0.45    # Must beat random pool by 45%
                )

            self.opponent_pool.add_agent(
                best_params,
                generation,
                elo=1500.0 + generation * 2,  # Still set this for pool ranking
                fitness=float(best_fitness),
                multi_criteria_fn=multi_criteria_fn  # Pass multi-criteria evaluation
            )

            # Generate replay for visual inspection
            print(f'\n  [VALIDATION] Generating replay to check for strange behavior...')

            # Play against current champion (or starter if no champion yet)
            best_opponent = self.opponent_pool.get_best_agent()
            if best_opponent is not None and best_opponent['generation'] != generation:
                # Play against champion
                replay_path = self.generate_replay(
                    best_params,
                    best_opponent['params'],
                    opponent_type=0,
                    generation=generation
                )
            else:
                # Play against starter agent (for first few generations)
                replay_path = self.generate_replay(
                    best_params,
                    None,
                    opponent_type=2,
                    generation=generation
                )

            print(f'  [VALIDATION] Open replay to verify behavior: {replay_path}')
            print(f'  [VALIDATION] View with: F:\\OrbitWars\\replays\\viewer_official.html')
            print(f'                      or: F:\\OrbitWars\\replays\\viewer.html')

        return {
            'mean_fitness': float(fitnesses.mean()),
            'max_fitness': float(fitnesses.max()),
            'min_fitness': float(fitnesses.min()),
            'std_fitness': float(fitnesses.std()),
            'median_fitness': float(np.median(fitnesses)),
            'top_10_percent': float(np.percentile(fitnesses, 90)),
            'bottom_10_percent': float(np.percentile(fitnesses, 10)),
            'all_fitnesses': fitnesses.tolist(),
            'opponent_pool_stats': self.opponent_pool.get_stats(),
            'win_rate_vs_best': opp_type_wins.get(0, None),
            'win_rate_vs_random': opp_type_wins.get(1, None),
            'win_rate_vs_starter': opp_type_wins.get(2, None),
        }

    def save_params(self, path):
        np.save(path, np.array(self.flat_params))
        print(f'  Saved to {path}')

    def load_params(self, path):
        self.flat_params = jnp.array(np.load(path))
        self.params = self.unravel_fn(self.flat_params)
        print(f'  Loaded from {path}')

    def generate_replay(self, agent_params, opponent_params, opponent_type, generation, seed=None):
        """Generate a single replay for visual inspection

        Args:
            agent_params: Flat parameters for trained agent
            opponent_params: Flat parameters for opponent (or None for starter)
            opponent_type: 0=network opponent, 2=starter agent
            generation: Generation number (for filename)
            seed: Random seed (if None, uses generation number)

        Returns:
            Path to saved replay file
        """
        if seed is None:
            seed = 42 + generation  # Deterministic but unique per generation

        print(f'  [REPLAY] Generating replay for Gen {generation}...', flush=True)

        # Initialize game
        config = game_jax.Configuration(episodeSteps=500, num_agents=2)
        state = game_jax.init_game_state(seed, config)

        # Unravel parameters
        agent_params_dict = self.unravel_fn(agent_params)
        opponent_params_dict = self.unravel_fn(opponent_params) if opponent_params is not None else None

        # Collect states
        states = [state]

        # Run game
        for step in range(500):
            # Generate actions
            action_p0 = generate_actions_from_dual_network(agent_params_dict, self.network, state, 0)

            if opponent_type == 2:  # Starter agent
                action_p1 = starter_agent_policy(state, 1)
            else:  # Network opponent
                action_p1 = generate_actions_from_dual_network(opponent_params_dict, self.network, state, 1)

            actions = jnp.stack([action_p0, action_p1])

            # Step game
            state, terminated, rewards = game_jax.step_game(state, actions, episode_seed=seed)
            states.append(state)

            if terminated:
                break

        # Convert to Kaggle-compatible JSON
        replay_json = self._states_to_kaggle_json(states, config, seed, generation, opponent_type)

        # Determine opponent name
        if opponent_type == 2:
            opp_name = "starter"
        elif self.opponent_pool.global_best and opponent_params is not None:
            # Check if this is the global champion
            if np.allclose(opponent_params, self.opponent_pool.global_best['params'], atol=1e-6):
                opp_name = f"champion_gen{self.opponent_pool.global_best_generation}"
            else:
                opp_name = "pool_agent"
        else:
            opp_name = "opponent"

        # Save replay
        replay_filename = self.replay_dir / f"gen_{generation:04d}_vs_{opp_name}.json"
        with open(replay_filename, 'w') as f:
            json.dump(replay_json, f, indent=2)

        print(f'  [REPLAY] Saved to {replay_filename}')

        return replay_filename

    def _states_to_kaggle_json(self, states, config, seed, generation, opponent_type):
        """Convert JAX game states to Kaggle-compatible JSON format"""
        steps = []

        for state in states:
            step_agents = []
            for player_id in range(int(state.num_agents)):
                # Extract planets
                planets = []
                for i in range(game_jax.MAX_PLANETS):
                    if state.planet_mask[i]:
                        p = state.planets[i]
                        planets.append([
                            int(p[0]), int(p[1]), float(p[2]), float(p[3]),
                            float(p[4]), int(p[5]), int(p[6])
                        ])

                # Extract fleets
                fleets = []
                for i in range(game_jax.MAX_FLEETS):
                    if state.fleet_mask[i]:
                        f = state.fleets[i]
                        fleets.append([
                            int(f[0]), int(f[1]), float(f[2]), float(f[3]),
                            float(f[4]), int(f[5]), int(f[6])
                        ])

                agent_data = {
                    "action": [],
                    "reward": 0,
                    "info": {},
                    "observation": {
                        "player": player_id,
                        "step": int(state.step),
                        "planets": planets,
                        "fleets": fleets,
                        "angular_velocity": float(state.angular_velocity),
                        "initial_planets": planets,  # Simplified
                        "next_fleet_id": int(state.next_fleet_id),
                        "comets": [],
                        "comet_planet_ids": []
                    },
                    "status": "ACTIVE"
                }
                step_agents.append(agent_data)

            steps.append(step_agents)

        # Opponent description
        opp_desc = "Starter Agent" if opponent_type == 2 else "Neural Network"
        if opponent_type == 0 and self.opponent_pool.global_best:
            opp_desc = f"Champion (Gen {self.opponent_pool.global_best_generation})"

        # Build full replay structure
        replay = {
            "name": "orbit_wars",
            "description": f"Training replay: Gen {generation} vs {opp_desc}",
            "statuses": ["ACTIVE", "ACTIVE"],
            "rewards": [0, 0],
            "configuration": {
                "episodeSteps": config.episodeSteps,
                "actTimeout": 2000,
                "runTimeout": 1200,
                "agentTimeout": 60,
                "shipSpeed": config.shipSpeed,
                "cometSpeed": config.cometSpeed,
                "seed": seed
            },
            "specification": {
                "action": {"type": "any"},
                "agents": 2,
                "configuration": {},
                "info": {},
                "observation": {"type": "any"},
                "reward": {"type": "number"}
            },
            "steps": steps,
            "info": {
                "seed": seed,
                "generation": generation,
                "opponent_type": opponent_type
            }
        }

        return replay


# Note: For CLI training with smart monitoring and early stopping,
# use train_selfplay.py instead of running this file directly.
