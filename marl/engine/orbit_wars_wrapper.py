"""
orbit_wars_wrapper.py

JAX-compatible environment wrapper and observation extractors for Orbit Wars.
Handles auto-resetting terminal states purely on the GPU to maintain JIT compilation.
"""

import jax
import jax.numpy as jnp
from typing import Dict, Tuple, Any
from functools import partial

# 1. ADDED: extract_observation to the imports
from engine.orbit_wars_jax import (
    GameState, 
    init_game_state_jax,
    step_game_jit_only,
    step_game,
    extract_observation, 
)

# ==========================================
# JAX RL ENVIRONMENT WRAPPER
# ==========================================

class JAXAutoResetWrapper:
    """
    Wraps the Orbit Wars environment to provide standard RL API (reset, step)
    while maintaining pure JAX compatibility via GPU-side auto-resets.
    """
    def __init__(self, config: Any):
        self.config = config

    @partial(jax.jit, static_argnums=(0,))
    def reset(self, rng_key: jax.random.PRNGKey) -> Tuple[Dict[str, jnp.ndarray], GameState]:
        """Initializes a fresh game state and extracts its observation."""
        
        # Pass the raw JAX key directly! No more seed hacking.
        state = init_game_state_jax(
            key=rng_key,
            num_agents=self.config.num_agents,
            episode_steps=self.config.episodeSteps,
            comet_speed=self.config.cometSpeed,
        )
        
        obs = extract_observation(state) 
        return obs, state

    @partial(jax.jit, static_argnums=(0,))
    def step(self, state, actions, rng_key):
        """Single-env step, used for debug/replay/visualization scripts
        like run_local_match.py. Handles comet spawn + reset internally."""
        raw_next_state, rewards, done, info = step_game(state, actions, rng_key)
        rewards = jnp.ravel(rewards)
        done = jnp.any(jnp.atleast_1d(done))
        real_next_obs = extract_observation(raw_next_state)
        info["terminal_observation"] = real_next_obs

        reset_rng, _ = jax.random.split(rng_key)
        _, reset_state = self.reset(reset_rng)
        next_state = jax.tree_util.tree_map(
            lambda r, raw: jnp.where(done, r, raw), reset_state, raw_next_state
        )
        next_obs = extract_observation(next_state)
        return next_obs, next_state, rewards, done, info

    @partial(jax.jit, static_argnums=(0,))
    def step_raw_mechanics(self, state: GameState, actions: jax.Array) -> Tuple[Dict, GameState, jnp.ndarray, jnp.ndarray, Dict]:
        """Mechanics-only step. No comet spawn, no reset blending — caller handles both."""
        raw_next_state, rewards, done, info = step_game_jit_only(state, actions)
        rewards = jnp.ravel(rewards)
        done = jnp.any(jnp.atleast_1d(done))
        real_next_obs = extract_observation(raw_next_state)
        info["terminal_observation"] = real_next_obs
        return real_next_obs, raw_next_state, rewards, done, info