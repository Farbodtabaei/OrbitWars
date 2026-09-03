"""
Top-level MAPPO training loop: batches many envs via jax.vmap, collects a
fixed-length rollout window per iteration (auto-resetting any env whose
episode ends mid-window), computes per-(env,player) GAE, flattens into
minibatches, and runs several PPO epochs per iteration.

Includes periodic checkpointing (params + opt_state + iteration number) so
a multi-hour run can be resumed after a crash/interruption instead of
losing all progress.
"""
import os
import time
import pickle
import jax
import jax.numpy as jnp
import optax
import sys
import uuid
import wandb

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config import MAX_AGENTS, MAX_PLANETS, NUM_FEATURES, MAX_VISIBLE_TARGETS, FORECAST_STEPS, LARGE_TARGET_SHIP_THRESHOLD, SHIP_ACTION_CAPTURE
from engine.orbit_wars_jax import init_game_state_jax, Configuration, step_game
from models.policy_network import ActorCritic, TRUNK_HIDDEN
from training.rollout import act_for_all_players
from training.reward import compute_all_player_rewards, is_elimination_terminal
from physics.forecast import run_discounted_forecast
from training.mappo import Transition, compute_gae, ppo_update_step
from training.metrics import compute_double_targeting, compute_termination_stats

# ============================================================
# Hyperparameters
# ============================================================
NUM_ENVS = 64
ROLLOUT_STEPS = 128
PPO_EPOCHS = 4
NUM_MINIBATCHES = 128  # 8 -> 64 (OOM fix) -> 128: halves PPO backward peak so the
                       # COMA-critic graph fits without XLA rematerialization
                       # (which had ballooned iter time ~3x). Numerically identical
                       # math, just finer gradient batching.
LEARNING_RATE = 3e-4
NUM_ITERATIONS = 200
EPISODE_STEPS = 500
COMET_SPEED = 4.0
NUM_AGENTS_PER_GAME = 2

# ============================================================
# Checkpointing
# ============================================================
CHECKPOINT_DIR = "checkpoints"
CHECKPOINT_EVERY = 25          # save every 25 iterations
KEEP_LAST_N_CHECKPOINTS = 5    # rolling window, avoid unbounded disk usage
RESUME_FROM_CHECKPOINT = True  # if a checkpoint exists, resume from it automatically

# ============================================================
# W&B config
# ============================================================
WANDB_PROJECT = "orbit-wars-marl"
WANDB_RUN_NAME = None  # None = auto-generated; set a string to name it explicitly
WANDB_MODE = "online"  # "online" (needs internet), "offline" (syncs later via `wandb sync`), or "disabled"


def make_configuration():
    return Configuration(episodeSteps=EPISODE_STEPS, cometSpeed=COMET_SPEED, num_agents=NUM_AGENTS_PER_GAME)


def reset_one_env(rng):
    config = make_configuration()
    return init_game_state_jax(rng, config.num_agents, config.episodeSteps, config.cometSpeed)


def build_model_and_params(rng):
    model = ActorCritic()
    hidden_dim = TRUNK_HIDDEN[-1]
    dummy_candidate_features = jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES))
    dummy_candidate_mask = jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool)
    dummy_capture_legal_mask = jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool)
    dummy_pooled_summary = jnp.zeros((2 * NUM_FEATURES,))
    # selected_embedding is now 2*hidden_dim wide: trunk embedding concatenated
    # with the attended source-context (see ActorCritic.__call__).
    dummy_selected_embedding = jnp.zeros((MAX_PLANETS, 2 * hidden_dim))
    dummy_capture_legal = jnp.zeros((MAX_PLANETS,), dtype=bool)
    dummy_source_active_mask = jnp.zeros((MAX_PLANETS,), dtype=bool)
    dummy_sampled_cand_slot = jnp.zeros((MAX_PLANETS,), dtype=jnp.int32)
    dummy_ship_action = jnp.zeros((MAX_PLANETS,), dtype=jnp.int32)

    params = model.init(
        rng,
        dummy_candidate_features, dummy_candidate_mask, dummy_capture_legal_mask, dummy_pooled_summary,
        dummy_selected_embedding, dummy_capture_legal, dummy_source_active_mask,
        dummy_sampled_cand_slot, dummy_ship_action,
        method=model.init_all,
    )
    return model, params


def save_checkpoint(params, opt_state, iteration: int, checkpoint_dir: str = CHECKPOINT_DIR):
    """Saves params + opt_state + iteration number to disk via pickle.
    JAX arrays pickle fine (they support __reduce__ via numpy conversion
    under the hood) — no special serialization library needed for this."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"checkpoint_{iteration:06d}.pkl")
    tmp_path = path + ".tmp"

    # Write to a temp file then rename — atomic on POSIX filesystems, so a
    # crash mid-write can't leave a corrupted checkpoint file at the real path.
    with open(tmp_path, "wb") as f:
        pickle.dump({
            "params": jax.device_get(params),      # move off-GPU before pickling
            "opt_state": jax.device_get(opt_state),
            "iteration": iteration,
        }, f)
    os.replace(tmp_path, path)

    _prune_old_checkpoints(checkpoint_dir)
    print(f"  [checkpoint saved: {path}]")


def _prune_old_checkpoints(checkpoint_dir: str, keep_last_n: int = KEEP_LAST_N_CHECKPOINTS):
    files = sorted(
        f for f in os.listdir(checkpoint_dir)
        if f.startswith("checkpoint_") and f.endswith(".pkl")
    )
    if len(files) > keep_last_n:
        for f in files[:-keep_last_n]:
            os.remove(os.path.join(checkpoint_dir, f))


def find_latest_checkpoint(checkpoint_dir: str = CHECKPOINT_DIR):
    if not os.path.isdir(checkpoint_dir):
        return None
    files = sorted(
        f for f in os.listdir(checkpoint_dir)
        if f.startswith("checkpoint_") and f.endswith(".pkl")
    )
    if not files:
        return None
    return os.path.join(checkpoint_dir, files[-1])


def load_checkpoint(path: str):
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["params"], data["opt_state"], data["iteration"]


def _compute_capture_stats(state, raw_next_state, action_blocks, transition_data, num_agents):
    """
    attempted / succeeded only — capture_attribution removed (was a biased,
    team-level proxy feeding a since-removed loss term).
    """
    target_ships_abs = jnp.take_along_axis(
        transition_data["candidate_features"][..., 6],
        transition_data["sampled_cand_slot"][..., None],
        axis=-1,
    ).squeeze(-1)
    target_ships_est = target_ships_abs * 500.0

    is_capture = transition_data["ship_action"] == SHIP_ACTION_CAPTURE
    is_large = target_ships_est > LARGE_TARGET_SHIP_THRESHOLD
    attempted = jnp.sum(transition_data["is_active_agent"] & is_capture & is_large)

    prev_owner = state.planets[:, 1]
    new_owner = raw_next_state.planets[:, 1]
    was_not_active_player = prev_owner >= num_agents.astype(jnp.float32)
    was_large = state.planets[:, 5] > LARGE_TARGET_SHIP_THRESHOLD
    ownership_changed = (new_owner != prev_owner) & raw_next_state.planet_mask
    succeeded = jnp.sum((was_not_active_player | (prev_owner == -1)) & was_large & ownership_changed)

    return attempted, succeeded


def step_one_env(model, params, state, rng):
    num_agents = jnp.int32(NUM_AGENTS_PER_GAME)

    forecast_instability, forecast_fleet_loss_risk, _ = run_discounted_forecast(state)

    rng, act_rng, step_rng, reset_rng = jax.random.split(rng, 4)
    action_blocks, transition_data = act_for_all_players(
        model, params, state, num_agents, act_rng, forecast_instability, forecast_fleet_loss_risk
    )

    raw_next_state, engine_rewards, engine_terminated, info = step_game(state, action_blocks, step_rng)

    large_attempted, large_succeeded = _compute_capture_stats(
        state, raw_next_state, action_blocks, transition_data, num_agents
    )

    elimination = is_elimination_terminal(raw_next_state, num_agents)
    max_steps_reached = raw_next_state.step >= raw_next_state.episode_steps
    terminated = engine_terminated | elimination | max_steps_reached

    rewards = compute_all_player_rewards(
        state, raw_next_state, num_agents, terminated, elimination
    )

    def make_transition(player_idx):
        return Transition(
            candidate_features=transition_data["candidate_features"][player_idx],
            candidate_mask=transition_data["candidate_mask"][player_idx],
            capture_legal_mask=transition_data["capture_legal_mask"][player_idx],
            pooled_summary=transition_data["pooled_summary"][player_idx],
            sampled_cand_slot=transition_data["sampled_cand_slot"][player_idx],
            ship_action=transition_data["ship_action"][player_idx],
            is_active_agent=transition_data["is_active_agent"][player_idx],
            old_log_prob=transition_data["old_log_prob"][player_idx],
            old_value=transition_data["old_value"][player_idx],
            old_coma_adv=transition_data["old_coma_adv"][player_idx],
            sampled_tgt_is_mine=transition_data["sampled_tgt_is_mine"][player_idx],
            reward=rewards[player_idx],
            done=terminated,
        )

    transitions = jax.vmap(make_transition)(jnp.arange(MAX_AGENTS))

    # --- diagnostic metrics (do not feed PPO) ---
    redundant_launches, total_launches = compute_double_targeting(
        transition_data["sampled_target_idx"], transition_data["can_launch"]
    )
    terminated_f, elim_f, elim_frac_left = compute_termination_stats(
        terminated, elimination, raw_next_state.step, raw_next_state.episode_steps
    )
    step_metrics = {
        "large_attempted": large_attempted,
        "large_succeeded": large_succeeded,
        "redundant_launches": redundant_launches,
        "total_launches": total_launches,
        "terminated": terminated_f,
        "elim_terminated": elim_f,
        "elim_frac_left": elim_frac_left,
    }

    reset_state = reset_one_env(reset_rng)
    next_state = jax.tree_util.tree_map(
        lambda r, raw: jnp.where(terminated, r, raw), reset_state, raw_next_state,
    )

    return next_state, transitions, rng, step_metrics


def collect_rollout(model, params, states, rngs):
    vmapped_step = jax.vmap(step_one_env, in_axes=(None, None, 0, 0))

    def scan_body(carry, _):
        states, rngs = carry
        next_states, transitions, next_rngs, step_metrics = vmapped_step(model, params, states, rngs)
        return (next_states, next_rngs), (transitions, step_metrics)

    (final_states, final_rngs), (rollout, rollout_metrics) = jax.lax.scan(
        scan_body, (states, rngs), xs=None, length=ROLLOUT_STEPS
    )
    # rollout_metrics: dict of arrays each shaped (ROLLOUT_STEPS, NUM_ENVS).
    return final_states, rollout, final_rngs, rollout_metrics


def bootstrap_values(model, params, states):
    num_agents = jnp.int32(NUM_AGENTS_PER_GAME)

    def value_for_env(state):
        forecast_instability, forecast_fleet_loss_risk, _ = run_discounted_forecast(state)
        rng = jax.random.PRNGKey(0)
        _, transition_data = act_for_all_players(
            model, params, state, num_agents, rng, forecast_instability, forecast_fleet_loss_risk
        )
        return transition_data["old_value"]

    return jax.vmap(value_for_env)(states)


def compute_all_gae(rollout: Transition, final_values):
    rewards = rollout.reward
    values = rollout.old_value
    dones = rollout.done

    r_t = jnp.moveaxis(rewards, 0, -1)
    v_t = jnp.moveaxis(values, 0, -1)
    d_t = jnp.moveaxis(dones, 0, -1)

    gae_fn = jax.vmap(jax.vmap(compute_gae, in_axes=(0, 0, 0, 0)), in_axes=(0, 0, 0, 0))
    adv_t, ret_t = gae_fn(r_t, v_t, d_t, final_values)

    advantages = jnp.moveaxis(adv_t, -1, 0)
    returns = jnp.moveaxis(ret_t, -1, 0)
    return advantages, returns


def flatten_batch(rollout: Transition, advantages, returns):
    def flatten_leaf(x):
        return x.reshape((-1,) + x.shape[3:])

    flat_rollout = jax.tree_util.tree_map(flatten_leaf, rollout)
    flat_advantages = advantages.reshape(-1)
    flat_returns = returns.reshape(-1)
    return flat_rollout, flat_advantages, flat_returns


def make_train_step(model, optimizer, num_minibatches: int, ppo_epochs: int):
    """
    Returns a single jax.jit-compiled function performing one FULL training
    iteration: rollout collection -> bootstrap -> GAE -> flatten -> shuffled
    minibatch PPO epochs. model/optimizer are closed over (not passed as
    jitted args, since they aren't JAX array pytrees in the relevant sense
    for optimizer, and re-tracing per model identity is fine since model is
    fixed for the whole training run).
    """
    def train_step(params, opt_state, states, rngs, shuffle_rng):
        states, rollout, rngs, rollout_metrics = collect_rollout(model, params, states, rngs)
        final_values = bootstrap_values(model, params, states)
        advantages, returns = compute_all_gae(rollout, final_values)

        flat_rollout, _flat_team_adv, flat_returns = flatten_batch(rollout, advantages, returns)
        # The POLICY advantage is the PER-PLANET COMA advantage carried on the
        # transition (flat_rollout.old_coma_adv, shape (BATCH, MAX_PLANETS)),
        # NOT the scalar team GAE advantage — the latter is now used only for
        # the team value target `flat_returns`. COMA advantages are normalized
        # once, active-planet-masked, inside ppo_update_step.
        flat_advantages = flat_rollout.old_coma_adv

        batch_size = flat_returns.shape[0]
        minibatch_size = batch_size // num_minibatches

        def epoch_body(carry, epoch_rng):
            params, opt_state = carry
            perm = jax.random.permutation(epoch_rng, batch_size)

            def mb_body(carry, mb_i):
                params, opt_state = carry
                idx = jax.lax.dynamic_slice_in_dim(perm, mb_i * minibatch_size, minibatch_size)
                mb_transitions = jax.tree_util.tree_map(lambda x: x[idx], flat_rollout)
                mb_adv = flat_advantages[idx]
                mb_ret = flat_returns[idx]
                params, opt_state, info = ppo_update_step(
                    model, params, opt_state, optimizer, mb_transitions, mb_adv, mb_ret
                )
                return (params, opt_state), info

            (params, opt_state), mb_infos = jax.lax.scan(
                mb_body, (params, opt_state), jnp.arange(num_minibatches)
            )
            return (params, opt_state), mb_infos

        epoch_rngs = jax.random.split(shuffle_rng, ppo_epochs)
        (params, opt_state), all_infos = jax.lax.scan(
            epoch_body, (params, opt_state), epoch_rngs
        )

        # all_infos leaves have shape (ppo_epochs, num_minibatches) — take the
        # very last update's metrics for logging, and also the mean across
        # the whole iteration for a smoother signal.
        last_info = jax.tree_util.tree_map(lambda x: x[-1, -1], all_infos)
        mean_info = jax.tree_util.tree_map(lambda x: jnp.mean(x), all_infos)

        return params, opt_state, states, rngs, rollout, last_info, mean_info, rollout_metrics

    # donate params + opt_state: train_step returns fresh copies and the caller
    # immediately rebinds them, so their input buffers can be reused in-place.
    # This drops the optimizer-update peak (no full extra param/adam-state copy),
    # giving XLA more headroom -> less rematerialization -> faster. Numerically
    # identical to non-donated execution.
    return jax.jit(train_step, donate_argnums=(0, 1))


def train():
    rng = jax.random.PRNGKey(0)
    rng, model_rng, env_rng = jax.random.split(rng, 3)

    model, params = build_model_and_params(model_rng)
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)

    start_iteration = 0
    if RESUME_FROM_CHECKPOINT:
        latest = find_latest_checkpoint()
        if latest is not None:
            print(f"Resuming from checkpoint: {latest}")
            loaded_params, loaded_opt_state, loaded_iteration = load_checkpoint(latest)
            params = jax.device_put(loaded_params)
            opt_state = jax.device_put(loaded_opt_state)
            start_iteration = loaded_iteration + 1

    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        mode=WANDB_MODE,
        resume="allow",
        id=str(uuid.uuid4()) if start_iteration == 0 else None,
        config={
            "num_envs": NUM_ENVS,
            "rollout_steps": ROLLOUT_STEPS,
            "ppo_epochs": PPO_EPOCHS,
            "num_minibatches": NUM_MINIBATCHES,
            "learning_rate": LEARNING_RATE,
            "num_iterations": NUM_ITERATIONS,
            "forecast_steps": FORECAST_STEPS,
            "num_agents_per_game": NUM_AGENTS_PER_GAME,
        },
    )

    env_rngs = jax.random.split(env_rng, NUM_ENVS)
    states = jax.vmap(reset_one_env)(env_rngs)
    step_rngs = jax.random.split(rng, NUM_ENVS)

    train_step_fn = make_train_step(model, optimizer, NUM_MINIBATCHES, PPO_EPOCHS)
    shuffle_rng_master = jax.random.PRNGKey(999 + start_iteration)

    for iteration in range(start_iteration, NUM_ITERATIONS):
        t0 = time.time()
        shuffle_rng_master, shuffle_rng = jax.random.split(shuffle_rng_master)

        params, opt_state, states, step_rngs, rollout, last_info, mean_info, rollout_metrics = train_step_fn(
            params, opt_state, states, step_rngs, shuffle_rng
        )
        jax.block_until_ready(params)

        elapsed = time.time() - t0
        mean_reward = float(jnp.mean(rollout.reward))

        ship_action_counts = jnp.bincount(
            rollout.ship_action[rollout.is_active_agent], length=4  # HALF, ALL, CAPTURE, WAIT
        )
        total_active = jnp.maximum(jnp.sum(ship_action_counts), 1)

        # --- cooperation + early-win diagnostics (aggregated over the rollout) ---
        total_terminations = jnp.maximum(jnp.sum(rollout_metrics["terminated"]), 1.0)
        total_eliminations = jnp.sum(rollout_metrics["elim_terminated"])
        total_launches = jnp.maximum(jnp.sum(rollout_metrics["total_launches"]), 1.0)
        # early_win_rate: of games that FINISHED this rollout, the fraction won
        # by elimination (a wipe) rather than dragging to timeout.
        early_win_rate = float(total_eliminations / total_terminations)
        # elim_earliness: mean fraction of the clock still left at the wipe.
        elim_earliness = float(
            jnp.sum(rollout_metrics["elim_frac_left"]) / jnp.maximum(total_eliminations, 1.0)
        )
        # double_target_frac: fraction of launched fleets that redundantly piled
        # onto a target a sibling planet already launched at (COMA should shrink this).
        double_target_frac = float(jnp.sum(rollout_metrics["redundant_launches"]) / total_launches)

        wandb.log({
            "total_loss": float(mean_info["total_loss"]),
            "policy_loss": float(mean_info["policy_loss"]),
            "value_loss": float(mean_info["value_loss"]),
            "q_loss": float(mean_info["q_loss"]),
            "entropy": float(mean_info["entropy"]),
            "mean_reward": mean_reward,
            "iteration_time_s": elapsed,
            "ship_action_half_frac": float(ship_action_counts[0] / total_active),
            "ship_action_all_frac": float(ship_action_counts[1] / total_active),
            "ship_action_capture_frac": float(ship_action_counts[2] / total_active),
            "ship_action_wait_frac": float(ship_action_counts[3] / total_active),
            "large_capture_attempted": float(jnp.sum(rollout_metrics["large_attempted"])),  # summed over the whole rollout
            "large_capture_succeeded": float(jnp.sum(rollout_metrics["large_succeeded"])),
            "large_capture_success_rate": float(
                jnp.sum(rollout_metrics["large_succeeded"]) / jnp.maximum(jnp.sum(rollout_metrics["large_attempted"]), 1.0)
            ),
            "early_win_rate": early_win_rate,
            "elim_earliness": elim_earliness,
            "double_target_frac": double_target_frac,
        }, step=iteration)

        print(f"iter {iteration:4d}  loss={float(mean_info['total_loss']):.4f}  "
              f"mean_reward={mean_reward:.4f}  time={elapsed:.2f}s")

        if (iteration + 1) % CHECKPOINT_EVERY == 0 or iteration == NUM_ITERATIONS - 1:
            save_checkpoint(params, opt_state, iteration)

    wandb.finish()
    print("Training complete.")


if __name__ == "__main__":
    train()