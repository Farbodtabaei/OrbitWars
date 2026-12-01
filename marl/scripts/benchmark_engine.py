"""Engine throughput benchmark: N games in parallel, both players driven by the
scripted heuristic agent.

    python scripts/benchmark_engine.py --num-envs 2048
"""
import argparse
import os
import sys
import time

import jax
import jax.numpy as jnp

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.orbit_wars_wrapper import JAXAutoResetWrapper
from engine.orbit_wars_jax import Configuration, spawn_comet, extract_observation
from models.heuristic_agent import agent

TARGET_SPAWN_STEPS = jnp.array([51, 151, 251, 351, 451], dtype=jnp.int32)


def make_vectorized_runner(env: JAXAutoResetWrapper, episode_steps: int):

    # --- Per-env: agent actions + raw mechanics step. No reset, no comet spawn. ---
    def single_step_mechanics(carry, _):
        state, base_obs, rng_key = carry
        rng_key, step_rng = jax.random.split(rng_key)

        obs_p0 = {**base_obs, "player": jnp.int32(0)}
        obs_p1 = {**base_obs, "player": jnp.int32(1)}
        moves_arr_0, _ = agent(obs_p0)   # NOT vmapped here — this fn runs per-env,
        moves_arr_1, _ = agent(obs_p1)   # vmap is applied to the whole function below
        actions = jnp.stack([moves_arr_0, moves_arr_1], axis=0)

        next_obs, next_state, rewards, done, info = env.step_raw_mechanics(state, actions)
        return (next_state, next_obs, rng_key), (rewards, done)

    vmap_mechanics_fn = jax.vmap(single_step_mechanics)
    vmap_reset_fn = jax.vmap(env.reset)
    vmap_spawn_fn = jax.vmap(spawn_comet)

    def scan_step(carry, _):
        batch_state, batch_base_obs, batch_rng_keys = carry

        # --- comet spawn: scalar cond at batch level (unchanged) ---
        current_step = batch_state.step[0]
        is_comet_turn = jnp.any(TARGET_SPAWN_STEPS == current_step + 1)
        split = jax.vmap(jax.random.split)(batch_rng_keys)
        batch_rng_keys, spawn_keys = split[:, 0], split[:, 1]
        batch_state = jax.lax.cond(
            is_comet_turn,
            lambda s: vmap_spawn_fn(s, spawn_keys),
            lambda s: s,
            batch_state,
        )

        # --- per-env mechanics, called as ONE vmapped unit (agent lives inside it) ---
        (batch_raw_state, batch_raw_obs, batch_rng_keys), (batch_rewards, batch_done) = vmap_mechanics_fn(
            (batch_state, batch_base_obs, batch_rng_keys), None
        )

        # --- reset gating: only pay for reset() if any env actually finished ---
        any_done = jnp.any(batch_done)

        def do_reset(_):
            split2 = jax.vmap(jax.random.split)(batch_rng_keys)
            reset_keys = split2[:, 1]
            reset_obs, reset_state = vmap_reset_fn(reset_keys)
            return reset_obs, reset_state

        def skip_reset(_):
            return batch_raw_obs, batch_raw_state

        batch_reset_obs, batch_reset_state = jax.lax.cond(any_done, do_reset, skip_reset, None)

        def blend(reset_leaf, raw_leaf):
            done_shape = batch_done.reshape((-1,) + (1,) * (raw_leaf.ndim - 1))
            return jnp.where(done_shape, reset_leaf, raw_leaf)

        next_state = jax.tree_util.tree_map(blend, batch_reset_state, batch_raw_state)
        next_obs = jax.vmap(extract_observation)(next_state)
        planet_mask_bool = next_obs["planets"][:, :, 7] > 0.5
        next_base_obs = {**next_obs, "planet_mask": planet_mask_bool}

        return (next_state, next_base_obs, batch_rng_keys), batch_rewards

    def run_batch_episodes(batch_rng_keys):
        split_keys = jax.vmap(jax.random.split)(batch_rng_keys)
        batch_rng_keys = split_keys[:, 0]
        batch_reset_keys = split_keys[:, 1]

        batch_obs, batch_state = vmap_reset_fn(batch_reset_keys)
        planet_mask_bool = batch_obs["planets"][:, :, 7] > 0.5
        batch_base_obs = {**batch_obs, "planet_mask": planet_mask_bool}

        init_carry = (batch_state, batch_base_obs, batch_rng_keys)
        final_carry, batch_rewards = jax.lax.scan(scan_step, init_carry, xs=None, length=episode_steps)
        return jnp.swapaxes(batch_rewards, 0, 1)

    return jax.jit(run_batch_episodes)

def benchmark_vectorized_simulation(num_envs: int = 2048, episode_steps: int = 500):
    print("JAX backend:", jax.default_backend(), jax.devices())
    config = Configuration(
        episodeSteps=episode_steps,
        cometSpeed=4.0,
        num_agents=2
    )
    
    env = JAXAutoResetWrapper(config)
    
    print(f"Preparing vectorized runner for {num_envs} concurrent games...")
    run_batch_fn = make_vectorized_runner(env, episode_steps)
    
    # Create a unique PRNG Key for every parallel environment
    base_rng = jax.random.PRNGKey(42)
    batch_keys = jax.random.split(base_rng, num_envs)
    
    # WARMUP RUN (Includes JIT compilation time)
    print("\n--- Warmup Run (Compiling JAX graph to GPU) ---")
    start_compile = time.time()
    batch_rewards = run_batch_fn(batch_keys)
    # block_until_ready() forces Python to wait for asynchronous GPU execution to finish
    batch_rewards.block_until_ready() 
    print(f"Compilation + First Run took: {time.time() - start_compile:.4f} seconds")
    
    # BENCHMARK RUN (Pure GPU speed)
    print(f"\n--- Production Run (Executing {num_envs} games simultaneously) ---")
    start_bench = time.time()
    batch_rewards = run_batch_fn(batch_keys)
    batch_rewards.block_until_ready()
    bench_time = time.time() - start_bench
    
    # Calculate performance metrics
    total_steps_executed = num_envs * episode_steps
    steps_per_second = total_steps_executed / bench_time
    
    print(f"Executed {total_steps_executed:,} total environment steps in {bench_time:.4f} seconds!")
    print(f"Performance: {steps_per_second:,.0f} steps/second")
    print(f"Output Matrix Shape (Envs, Steps, Agents): {batch_rewards.shape}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--episode-steps", type=int, default=500)
    args = parser.parse_args()
    benchmark_vectorized_simulation(num_envs=args.num_envs, episode_steps=args.episode_steps)
