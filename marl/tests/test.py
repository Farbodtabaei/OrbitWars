import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""
Full confirmation run: NUM_ENVS=64, FORECAST_STEPS=10, NUM_MINIBATCHES=64
(all fixes applied). Runs several iterations to get steady-state timing,
not just a single pass/fail check.
"""

import time
import jax
import jax.numpy as jnp
import optax

from training.train import reset_one_env, build_model_and_params, make_train_step
from training.config import FORECAST_STEPS

CHECK_NUM_ENVS = 64
CHECK_PPO_EPOCHS = 4
CHECK_NUM_MINIBATCHES = 64
CHECK_NUM_ITERATIONS = 5
LEARNING_RATE = 3e-4


def run():
    print("Backend:", jax.default_backend())
    print(f"Config check: FORECAST_STEPS={FORECAST_STEPS}, NUM_ENVS={CHECK_NUM_ENVS}, "
          f"NUM_MINIBATCHES={CHECK_NUM_MINIBATCHES}")

    rng = jax.random.PRNGKey(0)
    rng, model_rng, env_rng = jax.random.split(rng, 3)

    model, params = build_model_and_params(model_rng)
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)

    env_rngs = jax.random.split(env_rng, CHECK_NUM_ENVS)
    t0 = time.time()
    states = jax.vmap(reset_one_env)(env_rngs)
    jax.block_until_ready(states)
    print(f"env reset ({CHECK_NUM_ENVS} envs, incl. compile): {time.time()-t0:.2f}s")

    step_rngs = jax.random.split(rng, CHECK_NUM_ENVS)
    train_step_fn = make_train_step(model, optimizer, CHECK_NUM_MINIBATCHES, CHECK_PPO_EPOCHS)

    shuffle_rng_master = jax.random.PRNGKey(999)
    steady_times = []

    for i in range(CHECK_NUM_ITERATIONS):
        t0 = time.time()
        shuffle_rng_master, shuffle_rng = jax.random.split(shuffle_rng_master)
        params, opt_state, states, step_rngs, rollout, last_info, mean_info = train_step_fn(
            params, opt_state, states, step_rngs, shuffle_rng
        )
        jax.block_until_ready(params)
        elapsed = time.time() - t0
        tag = "(compile)" if i == 0 else "(steady-state)"
        print(f"  iter {i}: {elapsed:.3f}s {tag}  mean_reward={float(jnp.mean(rollout.reward)):.4f}")
        if i > 0:
            steady_times.append(elapsed)

    print(f"\nmean steady-state: {sum(steady_times)/len(steady_times):.3f}s/iteration "
          f"at NUM_ENVS={CHECK_NUM_ENVS}, FORECAST_STEPS={FORECAST_STEPS}, "
          f"NUM_MINIBATCHES={CHECK_NUM_MINIBATCHES}")


if __name__ == "__main__":
    run()