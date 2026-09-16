"""Per-planet credit assignment: the GAE trace, the critic head, and one full
training iteration end to end.

The claim being tested is temporal AND per-agent: a reward that lands at step t
must flow back to the planet whose reward stream it was booked to, and to no
other planet, decaying at gamma*lambda, and it must stop at the step that planet
changed hands.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from training.mappo import (
    compute_gae, ppo_loss, ppo_update_step, normalize_advantages_masked,
    Transition, GAMMA, GAE_LAMBDA,
)
from training.config import MAX_PLANETS, MAX_AGENTS

PASS, FAIL = "PASS", "FAIL"
_n_fail = 0


def check(name, cond, detail=""):
    global _n_fail
    ok = bool(cond)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


def test_gae_isolates_planets():
    print("\n=== Per-planet GAE: credit flows back to the earning planet only ===")
    T, P = 8, MAX_PLANETS
    rewards = jnp.zeros((T, P)).at[5, 3].set(1.0)   # planet 3 earns 1.0 at step 5
    values = jnp.zeros((T, P))
    alive_next = jnp.ones((T, P), bool)
    dones = jnp.zeros((T,), bool)
    last_value = jnp.zeros((P,))

    adv, ret = compute_gae(rewards, values, alive_next, dones, last_value)

    check("no other planet receives any credit",
          float(jnp.max(jnp.abs(adv.at[:, 3].set(0.0)))) == 0.0,
          f"leak {float(jnp.max(jnp.abs(adv.at[:, 3].set(0.0)))):.3e}")
    # With V == 0 the advantage at t is (gamma*lam)^(5-t) * 1.0 for t <= 5.
    decay = GAMMA * GAE_LAMBDA
    expected = jnp.array([decay ** (5 - t) if t <= 5 else 0.0 for t in range(T)])
    check("credit decays back through time at gamma*lambda",
          float(jnp.max(jnp.abs(adv[:, 3] - expected))) < 1e-5,
          f"got {[round(float(x), 4) for x in adv[:, 3]]}")
    check("returns equal advantages when values are zero",
          float(jnp.max(jnp.abs(ret - adv))) == 0.0)


def test_trace_stops_when_the_planet_is_lost():
    print("\n=== A planet's trace terminates when it changes hands ===")
    T, P = 8, MAX_PLANETS
    rewards = jnp.zeros((T, P)).at[5, 3].set(1.0)
    values = jnp.zeros((T, P))
    dones = jnp.zeros((T,), bool)
    last_value = jnp.zeros((P,))

    # Planet 3 is ours through step 5 and gone at step 4->5... i.e. alive_next[3]
    # is False at t=3, so no credit may cross from t>=4 back to t<=3.
    alive_next = jnp.ones((T, P), bool).at[3, 3].set(False)
    adv, _ = compute_gae(rewards, values, alive_next, dones, last_value)
    check("no credit crosses the ownership change",
          float(jnp.max(jnp.abs(adv[:4, 3]))) == 0.0,
          f"pre-change advantages {[round(float(x), 4) for x in adv[:4, 3]]}")
    check("credit still reaches the steps after the change",
          abs(float(adv[5, 3]) - 1.0) < 1e-6 and float(adv[4, 3]) > 0.0,
          f"adv[4]={float(adv[4,3]):.4f} adv[5]={float(adv[5,3]):.4f}")

    # A `done` cuts every planet, which is the pre-existing episode boundary rule.
    adv_d, _ = compute_gae(rewards, values, jnp.ones((T, P), bool),
                           jnp.zeros((T,), bool).at[3].set(True), last_value)
    check("an episode boundary cuts the trace for every planet",
          float(jnp.max(jnp.abs(adv_d[:4, 3]))) == 0.0)


def test_bootstrap_respects_the_alive_mask():
    print("\n=== Bootstrap past the window only for planets still owned ===")
    T, P = 4, MAX_PLANETS
    rewards = jnp.zeros((T, P))
    values = jnp.zeros((T, P))
    dones = jnp.zeros((T,), bool)
    last_value = jnp.zeros((P,)).at[3].set(10.0).at[7].set(10.0)
    # Planet 7 is no longer ours after the window; planet 3 still is.
    alive_next = jnp.ones((T, P), bool).at[T - 1, 7].set(False)

    adv, _ = compute_gae(rewards, values, alive_next, dones, last_value)
    check("a still-owned planet bootstraps its final value",
          abs(float(adv[T - 1, 3]) - GAMMA * 10.0) < 1e-5, f"got {float(adv[T-1,3]):.4f}")
    check("a lost planet does not bootstrap a future it does not have",
          float(adv[T - 1, 7]) == 0.0, f"got {float(adv[T-1,7]):.4f}")


def _dummy_batch(model, params, key, batch=6):
    """A batch with the shapes the real pipeline produces, values arbitrary."""
    from training.config import MAX_VISIBLE_TARGETS, NUM_FEATURES, NUM_SHIP_ACTIONS
    k = jax.random.split(key, 6)
    cand_mask = jnp.ones((batch, MAX_PLANETS, MAX_VISIBLE_TARGETS), bool)
    alive = jnp.zeros((batch, MAX_PLANETS), bool).at[:, :6].set(True)
    active = jnp.zeros((batch, MAX_PLANETS), bool).at[:, :4].set(True)
    return Transition(
        candidate_features=jax.random.normal(
            k[0], (batch, MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES)
        ),
        candidate_mask=cand_mask,
        capture_sufficiency=cand_mask,
        target_mask=cand_mask,
        pooled_summary=jax.random.normal(k[1], (batch, 2 * NUM_FEATURES)),
        sampled_cand_slot=jnp.zeros((batch, MAX_PLANETS), jnp.int32),
        ship_action=jnp.zeros((batch, MAX_PLANETS), jnp.int32),
        is_active_agent=active,
        is_agent_alive=alive,
        ship_action_mask=jnp.ones((batch, MAX_PLANETS, NUM_SHIP_ACTIONS), bool),
        old_log_prob=jnp.zeros((batch, MAX_PLANETS)),
        old_value=jnp.zeros((batch, MAX_PLANETS)),
        sampled_tgt_is_mine=jnp.zeros((batch, MAX_PLANETS), bool),
        reward=jnp.zeros((batch, MAX_PLANETS)),
        done=jnp.zeros((batch,), bool),
    )


def test_critic_is_per_planet_and_masked():
    print("\n=== Per-planet critic: shape, and it only fits owned planets ===")
    import optax
    from training.train import build_model_and_params

    model, params = build_model_and_params(jax.random.PRNGKey(0))
    check("no COMA critic params remain",
          not any("Coma" in k or "action_encoder" in k for k in params["params"].keys()),
          f"found {sorted(params['params'].keys())}")

    batch = _dummy_batch(model, params, jax.random.PRNGKey(1))
    from training.mappo import recompute_log_probs_and_value
    _, value, _ = jax.vmap(
        lambda t: recompute_log_probs_and_value(model, params, t)
    )(batch)
    check("value head returns one value per planet",
          value.shape == (batch.reward.shape[0], MAX_PLANETS), f"got {value.shape}")

    # A return placed only on a NON-owned planet must not move the value loss.
    adv = jnp.zeros_like(batch.reward)
    ret_off = jnp.zeros_like(batch.reward).at[:, 30].set(100.0)
    ret_on = jnp.zeros_like(batch.reward).at[:, 0].set(100.0)
    _, info_off = ppo_loss(model, params, batch, adv, ret_off)
    _, info_on = ppo_loss(model, params, batch, adv, ret_on)
    _, info_zero = ppo_loss(model, params, batch, adv, jnp.zeros_like(batch.reward))
    check("a return on an unowned planet does not enter the value loss",
          abs(float(info_off["value_loss"]) - float(info_zero["value_loss"])) < 1e-4,
          f"{float(info_off['value_loss']):.6f} vs {float(info_zero['value_loss']):.6f}")
    check("a return on an owned planet does",
          float(info_on["value_loss"]) - float(info_zero["value_loss"]) > 1.0,
          f"{float(info_on['value_loss']):.6f} vs {float(info_zero['value_loss']):.6f}")

    optimizer = optax.adam(1e-4)
    opt_state = optimizer.init(params)
    new_params, _, info = ppo_update_step(
        model, params, opt_state, optimizer, batch,
        jax.random.normal(jax.random.PRNGKey(2), batch.reward.shape), ret_on
    )
    check("one PPO update runs and every logged loss is finite",
          all(bool(jnp.isfinite(v)) for v in info.values())
          and "q_loss" not in info, f"info keys {sorted(info.keys())}")
    check("params actually moved",
          float(jnp.max(jnp.abs(
              new_params["params"]["critic"]["Dense_0"]["kernel"]
              - params["params"]["critic"]["Dense_0"]["kernel"]
          ))) > 0.0)


def test_full_train_step():
    """The whole pipeline: rollout -> per-planet reward -> per-planet GAE -> PPO."""
    print("\n=== One full training iteration, end to end ===")
    import optax
    import training.train as T

    # Small enough to run on CPU in a test, large enough to exercise every shape.
    T.NUM_ENVS, T.ROLLOUT_STEPS, T.PPO_EPOCHS, T.NUM_MINIBATCHES = 2, 4, 1, 2

    model, params = T.build_model_and_params(jax.random.PRNGKey(0))
    optimizer = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(3e-4))
    opt_state = optimizer.init(params)
    states = jax.vmap(T.reset_one_env)(jax.random.split(jax.random.PRNGKey(1), T.NUM_ENVS))
    rngs = jax.random.split(jax.random.PRNGKey(2), T.NUM_ENVS)

    # Copied off-device first: train_step may donate the params buffer.
    import numpy as np
    before = np.array(params["params"]["critic"]["Dense_0"]["kernel"])

    train_step = T.make_train_step(model, optimizer, T.NUM_MINIBATCHES, T.PPO_EPOCHS)
    out = train_step(params, opt_state, states, rngs, jax.random.PRNGKey(3))
    new_params = out[0]

    leaves = jax.tree_util.tree_leaves(new_params)
    check("train_step traces and returns finite params",
          all(bool(jnp.all(jnp.isfinite(x))) for x in leaves))
    check("params changed after one iteration",
          float(np.max(np.abs(
              np.array(new_params["params"]["critic"]["Dense_0"]["kernel"]) - before
          ))) > 0.0)


if __name__ == "__main__":
    test_gae_isolates_planets()
    test_trace_stops_when_the_planet_is_lost()
    test_bootstrap_respects_the_alive_mask()
    test_critic_is_per_planet_and_masked()
    test_full_train_step()
    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} CHECK(S) FAILED."))
    sys.exit(1 if _n_fail else 0)
