import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""
Corrected: model marked static for jax.jit on collect_rollout and
bootstrap_values (both take model as a non-array Flax module argument).
"""
import os
os.environ["JAX_TRACEBACK_FILTERING"] = "off"

import time
import traceback
import jax
import jax.numpy as jnp
import optax

from training.train import (
    reset_one_env, build_model_and_params, collect_rollout, bootstrap_values,
    compute_all_gae, flatten_batch,
)
from training.mappo import ppo_update_step, normalize_advantages
from training.config import FORECAST_STEPS

CHECK_NUM_ENVS = 64
CHECK_PPO_EPOCHS = 4
CHECK_NUM_MINIBATCHES = 64
LEARNING_RATE = 3e-4


def try_stage(name, fn):
    print(f"\n--- {name} ---")
    t0 = time.time()
    try:
        result = fn()
        jax.block_until_ready(result)
        print(f"  OK ({time.time()-t0:.2f}s)")
        return result
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {e}")
        traceback.print_exc()
        raise


def run():
    print("Backend:", jax.default_backend())
    print(f"Config: FORECAST_STEPS={FORECAST_STEPS}, NUM_ENVS={CHECK_NUM_ENVS}")

    rng = jax.random.PRNGKey(0)
    rng, model_rng, env_rng = jax.random.split(rng, 3)

    model, params = build_model_and_params(model_rng)
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)

    env_rngs = jax.random.split(env_rng, CHECK_NUM_ENVS)
    states = try_stage("reset", lambda: jax.vmap(reset_one_env)(env_rngs))

    step_rngs = jax.random.split(rng, CHECK_NUM_ENVS)

    jitted_collect = jax.jit(collect_rollout, static_argnums=(0,))
    states, rollout, step_rngs = try_stage(
        "collect_rollout (jitted alone)",
        lambda: jitted_collect(model, params, states, step_rngs)
    )

    total_bytes = sum(
        leaf.size * leaf.dtype.itemsize for leaf in jax.tree_util.tree_leaves(rollout)
    )
    print(f"  rollout buffer total size: {total_bytes / (1024**3):.3f} GiB")
    for name, leaf in rollout._asdict().items():
        size_gb = leaf.size * leaf.dtype.itemsize / (1024**3)
        print(f"    {name}: shape={leaf.shape} dtype={leaf.dtype} size={size_gb:.3f} GiB")

    final_values = try_stage(
        "bootstrap_values",
        lambda: jax.jit(bootstrap_values, static_argnums=(0,))(model, params, states)
    )

    advantages, returns = try_stage(
        "compute_all_gae",
        lambda: jax.jit(compute_all_gae)(rollout, final_values)
    )

    flat_rollout, flat_advantages, flat_returns = try_stage(
        "flatten_batch",
        lambda: jax.jit(flatten_batch)(rollout, advantages, returns)
    )
    flat_advantages = normalize_advantages(flat_advantages)

    batch_size = flat_advantages.shape[0]
    minibatch_size = batch_size // CHECK_NUM_MINIBATCHES
    print(f"\n  flat batch_size={batch_size}, minibatch_size={minibatch_size}")

    idx = jnp.arange(minibatch_size)
    mb_transitions = jax.tree_util.tree_map(lambda x: x[idx], flat_rollout)
    mb_adv = flat_advantages[idx]
    mb_ret = flat_returns[idx]

    try_stage(
        "single ppo_update_step (one minibatch, un-jitted call)",
        lambda: ppo_update_step(model, params, opt_state, optimizer, mb_transitions, mb_adv, mb_ret)
    )

    print("\nAll stages passed individually.")


if __name__ == "__main__":
    run()