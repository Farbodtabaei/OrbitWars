"""MAPPO training loop: vmapped env batch, fixed-length rollout, PPO epochs, checkpoints."""
import os
import time
import pickle
import jax
import jax.numpy as jnp
import numpy as np
import optax
import sys
import uuid
import wandb

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.config import MAX_AGENTS, MAX_PLANETS, NUM_FEATURES, MAX_VISIBLE_TARGETS, FORECAST_STEPS, LARGE_TARGET_SHIP_THRESHOLD, SHIP_ACTION_CAPTURE, NUM_SHIP_ACTIONS
from engine.orbit_wars_jax import init_game_state_jax, Configuration
from models.policy_network import ActorCritic, TRUNK_HIDDEN
from training.rollout import act_for_all_players, act_for_all_players_pooled
from training.attribution import step_with_arrivals
from training.reward import (
    compute_all_player_rewards, compute_all_players_per_planet_rewards,
    is_elimination_terminal, REWARD_TERM_KEYS,
)
from physics.forecast import run_discounted_forecast
from training.mappo import (
    Transition, compute_planet_gae, compute_team_gae, ppo_update_step, team_value,
    VALUE_TARGET_SCALE, W_TEAM,
)
from training.metrics import compute_double_targeting, compute_termination_stats

# Hyperparameters
NUM_ENVS = 64
ROLLOUT_STEPS = 128
PPO_EPOCHS = 4
NUM_MINIBATCHES = 64  # Sized to keep the PPO backward peak in memory (~3.2GB at 64).
LEARNING_RATE = 3e-4
MAX_GRAD_NORM = 0.5

# --- League self-play -------------------------------------------------------
# Player 0 learns; the other slots are played by a FROZEN past checkpoint drawn
# from a pool. Training against a live mirror makes the game exactly symmetric,
# so E[terminal] = 0 for every policy and no reward shaping can break the tie --
# three separate reward interventions all collapsed to the same ~12-planet,
# 95%-WAIT standoff. A frozen opponent does not adapt, so out-expanding it
# actually pays and the gradient stops cancelling.
LEARNER_PLAYER_ID = 0
POOL_SIZE = 10           # frozen checkpoints retained
POOL_ADD_EVERY = 10      # iterations between snapshots into the pool
NUM_ITERATIONS = 400
EPISODE_STEPS = 500
COMET_SPEED = 4.0
NUM_AGENTS_PER_GAME = 2

# Checkpointing
CHECKPOINT_DIR = os.environ.get("ORBITWARS_CHECKPOINT_DIR", "checkpoints")
CHECKPOINT_EVERY = 25          # save every 25 iterations
KEEP_LAST_N_CHECKPOINTS = 5    # rolling window, avoid unbounded disk usage
RESUME_FROM_CHECKPOINT = True  # if a checkpoint exists, resume from it automatically

# W&B config
WANDB_PROJECT = "orbit-wars-marl"
WANDB_RUN_NAME = None  # None = auto-generated; set a string to name it explicitly
# "online", "offline" (syncs later via `wandb sync`), or "disabled".
WANDB_MODE = os.environ.get("WANDB_MODE", "online")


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
    dummy_capture_sufficiency = jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool)
    dummy_pooled_summary = jnp.zeros((2 * NUM_FEATURES,))
    # selected_embedding is 2*hidden_dim: trunk embedding + attended source context.
    dummy_selected_embedding = jnp.zeros((MAX_PLANETS, 2 * hidden_dim))
    dummy_capture_sufficiency = jnp.zeros((MAX_PLANETS,), dtype=bool)
    dummy_source_active_mask = jnp.zeros((MAX_PLANETS,), dtype=bool)

    params = model.init(
        rng,
        dummy_candidate_features, dummy_candidate_mask, dummy_capture_sufficiency, dummy_pooled_summary,
        dummy_selected_embedding, dummy_capture_sufficiency, dummy_source_active_mask,
        method=model.init_all,
    )
    return model, params


def save_checkpoint(params, opt_state, iteration: int, checkpoint_dir: str = CHECKPOINT_DIR):
    """Saves params + opt_state + iteration number to disk via pickle."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"checkpoint_{iteration:06d}.pkl")
    tmp_path = path + ".tmp"

    # Temp file then rename, so a crash mid-write cannot corrupt the real path.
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


def _rescue_save(params, opt_state, last_completed: int, last_saved: int):
    """Best-effort checkpoint when the loop exits abnormally."""
    if last_completed < 0:
        print("  [nothing to save -- no iteration completed yet]")
        return
    if last_completed == last_saved:
        print(f"  [iteration {last_completed} is already checkpointed]")
        return
    try:
        save_checkpoint(params, opt_state, last_completed)
    except Exception as exc:
        print(f"  [rescue checkpoint FAILED: {type(exc).__name__}: {exc}]")
        print("  [expected if the jitted step raised -- its input buffers are donated;")
        print(f"   the last durable checkpoint is iteration {last_saved}]")


def get_or_create_wandb_run_id(checkpoint_dir: str = CHECKPOINT_DIR):
    """Returns a W&B run id that is STABLE across resumes."""
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, "wandb_run_id")
    if os.path.exists(path):
        with open(path) as f:
            run_id = f.read().strip()
        if run_id:
            return run_id
    run_id = str(uuid.uuid4())
    with open(path, "w") as f:
        f.write(run_id)
    return run_id


def _compute_capture_stats(state, raw_next_state, action_blocks, transition_data, num_agents):
    """Three independent large-planet counters: attempts, and flips from neutral/opponent."""
    target_ships_abs = jnp.take_along_axis(
        transition_data["candidate_features"][..., 6],
        transition_data["sampled_cand_slot"][..., None],
        axis=-1,
    ).squeeze(-1)
    target_ships_est = target_ships_abs * 500.0

    is_capture = transition_data["ship_action"] == SHIP_ACTION_CAPTURE
    is_large = target_ships_est > LARGE_TARGET_SHIP_THRESHOLD
    attempted = jnp.sum(transition_data["is_active_agent"] & is_capture & is_large)

    n = num_agents.astype(jnp.float32)
    prev_owner = state.planets[:, 1]
    new_owner = raw_next_state.planets[:, 1]
    was_large = state.planets[:, 5] > LARGE_TARGET_SHIP_THRESHOLD
    ownership_changed = (new_owner != prev_owner) & raw_next_state.planet_mask
    # GAINED by one of the players we are training (not merely "changed hands").
    gained_by_active = (new_owner >= 0.0) & (new_owner < n)
    conquered = ownership_changed & was_large & gained_by_active
    # -0.5 rather than == -1: owner is a float column.
    flips_from_neutral = jnp.sum(conquered & (prev_owner < -0.5))
    flips_from_opponent = jnp.sum(conquered & (prev_owner >= 0.0) & (prev_owner < n))

    return attempted, flips_from_neutral, flips_from_opponent


def step_one_env(model, params, opp_params, state, rng):
    num_agents = jnp.int32(NUM_AGENTS_PER_GAME)

    forecast_instability, forecast_fleet_loss_risk, _ = run_discounted_forecast(state)

    rng, act_rng, step_rng, reset_rng = jax.random.split(rng, 4)
    # Slot LEARNER_PLAYER_ID plays the live params; every other slot plays the
    # frozen opponent drawn from the pool.
    is_learner_slot = jnp.arange(MAX_AGENTS) == LEARNER_PLAYER_ID
    per_player_params = jax.tree_util.tree_map(
        lambda lp, op: jnp.where(
            is_learner_slot.reshape((MAX_AGENTS,) + (1,) * lp.ndim),
            jnp.broadcast_to(lp, (MAX_AGENTS,) + lp.shape),
            jnp.broadcast_to(op, (MAX_AGENTS,) + op.shape),
        ),
        params, opp_params,
    )
    action_blocks, transition_data = act_for_all_players_pooled(
        model, per_player_params, state, num_agents, act_rng,
        forecast_instability, forecast_fleet_loss_risk
    )

    # step_with_arrivals: same physics as step_game, but returns the arrival matrix.
    raw_next_state, engine_rewards, engine_terminated, arrivals = step_with_arrivals(
        state, action_blocks, step_rng
    )

    large_attempted, large_flips_neutral, large_flips_opponent = _compute_capture_stats(
        state, raw_next_state, action_blocks, transition_data, num_agents
    )

    elimination = is_elimination_terminal(raw_next_state, num_agents)
    max_steps_reached = raw_next_state.step >= raw_next_state.episode_steps
    terminated = engine_terminated | elimination | max_steps_reached

    # Both train PPO: the per-planet decomposition for local credit, the team scalar for
    # the outcome it dilutes (mappo.W_TEAM).
    rewards, reward_terms = compute_all_player_rewards(
        state, raw_next_state, num_agents, terminated, elimination
    )
    per_planet_rewards, unattributed = compute_all_players_per_planet_rewards(
        state, raw_next_state, num_agents, terminated, elimination, arrivals
    )

    def make_transition(player_idx):
        # Non-learner slots still ACT (they drive the environment) but must not
        # LEARN. Zeroing both masks routes them out of every loss term, the GAE
        # trace and the action metrics via machinery that already exists.
        is_learner = player_idx == LEARNER_PLAYER_ID
        return Transition(
            candidate_features=transition_data["candidate_features"][player_idx],
            candidate_mask=transition_data["candidate_mask"][player_idx],
            capture_sufficiency=transition_data["capture_sufficiency"][player_idx],
            target_mask=transition_data["target_mask"][player_idx],
            pooled_summary=transition_data["pooled_summary"][player_idx],
            sampled_cand_slot=transition_data["sampled_cand_slot"][player_idx],
            ship_action=transition_data["ship_action"][player_idx],
            is_active_agent=transition_data["is_active_agent"][player_idx] & is_learner,
            is_agent_alive=transition_data["is_agent_alive"][player_idx] & is_learner,
            ship_action_mask=transition_data["ship_action_mask"][player_idx],
            old_log_prob=transition_data["old_log_prob"][player_idx],
            old_value=transition_data["old_value"][player_idx],
            old_team_heads=transition_data["old_team_heads"][player_idx],
            sampled_tgt_is_mine=transition_data["sampled_tgt_is_mine"][player_idx],
            reward=per_planet_rewards[player_idx],
            team_reward=rewards[player_idx],
            done=terminated,
        )

    transitions = jax.vmap(make_transition)(jnp.arange(MAX_AGENTS))

    # --- diagnostic metrics (do not feed PPO) ---
    (_same_target_redundant, same_window_bucketed, same_window_exact,
     cross_step_redundant, total_launches,
     co_arriving_launches, co_overkill, co_massing,
     co_insufficient) = compute_double_targeting(
        transition_data["sampled_target_idx"], transition_data["sampled_bucket"],
        transition_data["sampled_eta"], transition_data["can_launch"],
        transition_data["redundant_inbound"], transition_data["ships_launched"],
        transition_data["chosen_required_gross"],
    )
    terminated_f, elim_f, elim_frac_left = compute_termination_stats(
        terminated, elimination, raw_next_state.step, raw_next_state.episode_steps
    )
    # What the agents actually control. Nothing else logged here says whether the
    # policy is gaining ground, only how it is behaving while it does.
    owner = raw_next_state.planets[:, 1]
    live = raw_next_state.planet_mask
    active = jnp.arange(MAX_AGENTS) < num_agents
    held = (owner[None, :] == jnp.arange(MAX_AGENTS)[:, None].astype(jnp.float32)) & live[None, :]
    held = held & active[:, None]
    n_active = jnp.maximum(num_agents.astype(jnp.float32), 1.0)

    # Against a frozen opponent this is a REAL skill signal: unlike planets_held
    # or early_win_rate (both symmetric by construction under a mirror), the
    # learner can genuinely lead it.
    owner_f = raw_next_state.planets[:, 1]
    learner_planets = jnp.sum(((owner_f == float(LEARNER_PLAYER_ID)) & live).astype(jnp.float32))
    opp_planets = jnp.sum(
        ((owner_f != float(LEARNER_PLAYER_ID)) & (owner_f >= 0)
         & (owner_f < num_agents.astype(jnp.float32)) & live).astype(jnp.float32)
    )
    learner_ahead = terminated & (learner_planets > opp_planets)

    step_metrics = {
        "learner_ahead": learner_ahead.astype(jnp.float32),
        "learner_planets": learner_planets,
        "opp_planets": opp_planets,
        "planets_held": jnp.sum(held.astype(jnp.float32)) / n_active,
        "production_held": jnp.sum(jnp.where(held, raw_next_state.planets[None, :, 6], 0.0)) / n_active,
        "ships_held": jnp.sum(jnp.where(held, raw_next_state.planets[None, :, 5], 0.0)) / n_active,
        "neutral_planets": jnp.sum((owner < -0.5) & live).astype(jnp.float32),
        # Reward no source planet could be held responsible for; a rise means the
        # attribution is degrading into a shared reward.
        "unattributed_reward": jnp.sum(jnp.abs(unattributed)),
        # Its denominator, logged beside it.
        "abs_team_reward": jnp.sum(jnp.abs(rewards)),
        "large_attempted": large_attempted,
        "large_flips_neutral": large_flips_neutral,
        "large_flips_opponent": large_flips_opponent,
        "same_window_bucketed": same_window_bucketed,
        "same_window_exact": same_window_exact,
        "cross_step_redundant": cross_step_redundant,
        "total_launches": total_launches,
        # Joint-sufficiency split of co-arriving launches; these three partition it.
        "co_arriving_launches": co_arriving_launches,
        "co_overkill": co_overkill,
        "co_massing": co_massing,
        "co_insufficient": co_insufficient,
        # Total ships committed, so mean fleet size can be logged.
        "ships_launched": jnp.sum(transition_data["ships_launched"]),
        "foreign_probe_count": jnp.sum(transition_data["foreign_probe_count"]),
        "aliased_foreign_count": jnp.sum(transition_data["aliased_foreign_count"]),
        "foreign_launches": jnp.sum(transition_data["foreign_launches"]),
        "foreign_sufficient": jnp.sum(transition_data["foreign_sufficient"]),
        "foreign_legal_sum": jnp.sum(transition_data["foreign_legal_sum"]),
        "foreign_distinct_sum": jnp.sum(transition_data["foreign_distinct_sum"]),
        "foreign_req_ge_floor": jnp.sum(transition_data["foreign_req_ge_floor"]),
        "foreign_suff_meas": jnp.sum(transition_data["foreign_suff_meas"]),
        "foreign_suff_meas_ships_sum": jnp.sum(
            transition_data["foreign_suff_meas_ships_sum"]
        ),
        "foreign_suff_meas_req_sum": jnp.sum(
            transition_data["foreign_suff_meas_req_sum"]
        ),
        "foreign_dec_gap_ge_src": jnp.sum(transition_data["foreign_dec_gap_ge_src"]),
        "foreign_capture_legal_pop": jnp.sum(
            transition_data["foreign_capture_legal_pop"]
        ),
        "capture_foreign_capture_legal": jnp.sum(
            transition_data["capture_foreign_capture_legal"]
        ),
        # Learner slot only, like wait_frac: summing over slots would average the
        # learner with the frozen opponent and blur the regression this measures.
        "foreign_winnable": transition_data["foreign_winnable"][LEARNER_PLAYER_ID],
        "foreign_winnable_declined": transition_data["foreign_winnable_declined"][LEARNER_PLAYER_ID],
        "terminated": terminated_f,
        "elim_terminated": elim_f,
        "elim_frac_left": elim_frac_left,
    }
    # Each shaping term summed over player slots, in reward units.
    step_metrics.update({k: jnp.sum(v) for k, v in reward_terms.items()})
    # r_denial and r_terminal are zero-sum across players, so their MEAN is 0 by
    # construction and says nothing. Log the magnitude beside them or the panels
    # are flat lines whatever the policy does.
    step_metrics["abs_r_denial"] = jnp.sum(jnp.abs(reward_terms["r_denial"]))
    step_metrics["abs_r_terminal"] = jnp.sum(jnp.abs(reward_terms["r_terminal"]))

    reset_state = reset_one_env(reset_rng)
    next_state = jax.tree_util.tree_map(
        lambda r, raw: jnp.where(terminated, r, raw), reset_state, raw_next_state,
    )

    return next_state, transitions, rng, step_metrics


def collect_rollout(model, params, opp_params, states, rngs):
    vmapped_step = jax.vmap(step_one_env, in_axes=(None, None, None, 0, 0))

    def scan_body(carry, _):
        states, rngs = carry
        next_states, transitions, next_rngs, step_metrics = vmapped_step(
            model, params, opp_params, states, rngs)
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
        # The alive mask comes back too, so the last step's GAE does not bootstrap
        # a planet that has already changed hands, and the team value averages owned heads.
        return (transition_data["old_value"], transition_data["is_agent_alive"],
                transition_data["old_team_heads"])

    return jax.vmap(value_for_env)(states)


def compute_all_gae(rollout: Transition, final_values, final_alive, final_team_heads):
    """Per-planet GAE over (ROLLOUT_STEPS, NUM_ENVS, MAX_AGENTS, MAX_PLANETS) leaves, and
    team GAE over (ROLLOUT_STEPS, NUM_ENVS, MAX_AGENTS) player-steps."""
    alive = rollout.is_agent_alive
    # Planet i's trace continues into t+1 only if it is still ours there.
    alive_next = jnp.concatenate([alive[1:], final_alive[None]], axis=0)

    to_ep = lambda x: jnp.moveaxis(x, 0, 2)    # (T,E,A,...) -> (E,A,T,...)
    back = lambda x: jnp.moveaxis(x, 2, 0)
    planet_fn = jax.vmap(jax.vmap(compute_planet_gae))
    adv_p, ret_p = planet_fn(to_ep(rollout.reward), to_ep(rollout.old_value), to_ep(alive_next),
                             to_ep(rollout.done), final_values)

    team_fn = jax.vmap(jax.vmap(compute_team_gae))
    adv_t, ret_t = team_fn(to_ep(rollout.team_reward * VALUE_TARGET_SCALE),
                           to_ep(team_value(rollout.old_team_heads, alive)),
                           to_ep(rollout.done), team_value(final_team_heads, final_alive))
    return back(adv_p), back(ret_p), back(adv_t), back(ret_t)


def flatten_batch(rollout: Transition, *arrays):
    def flatten_leaf(x):
        return x.reshape((-1,) + x.shape[3:])

    flat_rollout = jax.tree_util.tree_map(flatten_leaf, rollout)
    return (flat_rollout,) + tuple(flatten_leaf(a) for a in arrays)


def make_train_step(model, optimizer, num_minibatches: int, ppo_epochs: int):
    """One jitted iteration: rollout, bootstrap, GAE, flatten, shuffled minibatch PPO."""
    def train_step(params, opt_state, opp_params, states, rngs, shuffle_rng):
        states, rollout, rngs, rollout_metrics = collect_rollout(
            model, params, opp_params, states, rngs)
        final_values, final_alive, final_team_heads = bootstrap_values(model, params, states)
        advantages, returns, team_advantages, team_returns = compute_all_gae(
            rollout, final_values, final_alive, final_team_heads)

        # (BATCH, MAX_PLANETS) per planet; (BATCH,) per player-step for the team terms.
        (flat_rollout, flat_advantages, flat_returns, flat_team_adv,
         flat_team_ret) = flatten_batch(rollout, advantages, returns, team_advantages, team_returns)

        batch_size = flat_returns.shape[0]
        minibatch_size = batch_size // num_minibatches

        def epoch_body(carry, epoch_rng):
            params, opt_state = carry
            perm = jax.random.permutation(epoch_rng, batch_size)

            def mb_body(carry, mb_i):
                params, opt_state = carry
                idx = jax.lax.dynamic_slice_in_dim(perm, mb_i * minibatch_size, minibatch_size)
                mb_transitions = jax.tree_util.tree_map(lambda x: x[idx], flat_rollout)
                params, opt_state, info = ppo_update_step(
                    model, params, opt_state, optimizer, mb_transitions,
                    flat_advantages[idx], flat_returns[idx], flat_team_adv[idx], flat_team_ret[idx],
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

        # all_infos leaves are (ppo_epochs, num_minibatches): log the last and the mean.
        last_info = jax.tree_util.tree_map(lambda x: x[-1, -1], all_infos)
        mean_info = jax.tree_util.tree_map(lambda x: jnp.mean(x), all_infos)

        # Critic quality on the pre-update values. The value head regresses RAW
        # returns, so value_loss is unreadable on its own: it moves with the return
        # scale as much as with the fit. 1.0 is perfect, 0.0 is no better than
        # predicting the mean, negative is worse than that.
        def explained(ret, pred, mask):
            n = jnp.maximum(jnp.sum(mask), 1.0)
            ret_var = jnp.sum(jnp.square(ret - jnp.sum(ret * mask) / n) * mask) / n
            resid = ret - pred
            resid_var = jnp.sum(jnp.square(resid - jnp.sum(resid * mask) / n) * mask) / n
            return 1.0 - resid_var / jnp.maximum(ret_var, 1e-8)

        alive_f = flat_rollout.is_agent_alive.astype(jnp.float32)
        explained_variance = explained(flat_returns, flat_rollout.old_value, alive_f)
        # Team critic, over learner player-steps that own a planet.
        explained_variance_team = explained(
            flat_team_ret, team_value(flat_rollout.old_team_heads, flat_rollout.is_agent_alive),
            jnp.any(flat_rollout.is_agent_alive, axis=-1).astype(jnp.float32))

        # Reduced here rather than by returning `rollout`, which is ~1.9GB of
        # candidate_features the caller does not need.
        n_slots = rollout.team_reward.size
        mean_reward = jnp.sum(rollout.team_reward) / n_slots
        ship_action_counts = jnp.sum(
            jax.nn.one_hot(rollout.ship_action, NUM_SHIP_ACTIONS, dtype=jnp.float32)
            * rollout.is_active_agent[..., None],
            axis=(0, 1, 2, 3),
        )

        return (params, opt_state, states, rngs, mean_reward, ship_action_counts,
                explained_variance, explained_variance_team, last_info, mean_info, rollout_metrics)

    # donate params + opt_state: their input buffers can be reused in-place.
    return jax.jit(train_step, donate_argnums=(0, 1))


def train():
    rng = jax.random.PRNGKey(0)
    rng, model_rng, env_rng = jax.random.split(rng, 3)

    model, params = build_model_and_params(model_rng)
    # grad_norm spikes to ~3x baseline; unclipped they survive only as corrupted
    # Adam moments, which is a slow leak rather than a visible failure.
    optimizer = optax.chain(
        optax.clip_by_global_norm(MAX_GRAD_NORM),
        optax.adam(LEARNING_RATE),
    )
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

    # A stable id, read back from the checkpoint dir, so a resume rejoins the same run.
    run_id = get_or_create_wandb_run_id()
    print(f"W&B: mode={WANDB_MODE}, run id={run_id}"
          + (f", resuming at iteration {start_iteration}" if start_iteration else ""))
    wandb.init(
        project=WANDB_PROJECT,
        name=WANDB_RUN_NAME,
        mode=WANDB_MODE,
        resume="allow",
        id=run_id,
        config={
            "num_envs": NUM_ENVS,
            "rollout_steps": ROLLOUT_STEPS,
            "ppo_epochs": PPO_EPOCHS,
            "num_minibatches": NUM_MINIBATCHES,
            "learning_rate": LEARNING_RATE,
            "num_iterations": NUM_ITERATIONS,
            "forecast_steps": FORECAST_STEPS,
            "num_agents_per_game": NUM_AGENTS_PER_GAME,
            "credit_assignment": "hybrid",
            "w_team": W_TEAM,
            "value_target_scale": VALUE_TARGET_SCALE,
        },
    )

    env_rngs = jax.random.split(env_rng, NUM_ENVS)
    states = jax.vmap(reset_one_env)(env_rngs)
    step_rngs = jax.random.split(rng, NUM_ENVS)

    train_step_fn = make_train_step(model, optimizer, NUM_MINIBATCHES, PPO_EPOCHS)
    shuffle_rng_master = jax.random.PRNGKey(999 + start_iteration)

    # Frozen opponents live on the HOST, not the GPU: 10 snapshots would be ~23MB
    # of device memory we do not have to spare, and one transfer per iteration is
    # nothing against a ~30s step. Empty pool -> mirror play, which is only the
    # first POOL_ADD_EVERY iterations.
    # Seeded BEFORE the loop so opp_params always comes from a host copy. Passing
    # the live `params` as the opponent would alias a buffer that train_step
    # donates (donate_argnums=(0, 1)), which JAX rejects outright.
    opponent_pool = [jax.device_get(params)]
    pool_rng = np.random.default_rng(0)

    # Crash/interrupt bookkeeping, so Ctrl-C or an OOM still checkpoints and closes W&B.
    last_completed = start_iteration - 1
    last_saved = start_iteration - 1
    exit_code = 0
    try:
        for iteration in range(start_iteration, NUM_ITERATIONS):
            t0 = time.time()
            shuffle_rng_master, shuffle_rng = jax.random.split(shuffle_rng_master)

            # device_put of a host copy, never the live params: see the pool seed above.
            opp_idx = int(pool_rng.integers(len(opponent_pool)))
            opp_params = jax.device_put(opponent_pool[opp_idx])

            (params, opt_state, states, step_rngs, mean_reward, ship_action_counts,
             explained_variance, explained_variance_team, last_info, mean_info,
             rollout_metrics) = train_step_fn(
                params, opt_state, opp_params, states, step_rngs, shuffle_rng
            )
            jax.block_until_ready(params)

            elapsed = time.time() - t0
            mean_reward = float(mean_reward)

            def _sum(k):
                return float(jnp.sum(rollout_metrics[k]))

            def _ratio(num, den):
                return float(num / den) if den > 0 else 0.0

            n_steps = float(rollout_metrics["r_terminal"].size)   # ROLLOUT_STEPS * NUM_ENVS
            n_slots = n_steps * MAX_AGENTS

            # Per player-slot-step, same denominator as mean_reward, so the shaping
            # terms sum to it.
            reward_terms = {k: float(jnp.sum(rollout_metrics[k]) / n_slots) for k in REWARD_TERM_KEYS}
            # Closure check: the team reward is the sum of its terms, so ~0 up to float32.
            reward_residual = mean_reward - sum(reward_terms.values())

            games_finished = _sum("terminated")
            eliminations = _sum("elim_terminated")
            launches = _sum("total_launches")
            co_arriving = _sum("co_arriving_launches")
            foreign_probe = _sum("foreign_probe_count")
            foreign_launches = _sum("foreign_launches")
            foreign_capture_legal = _sum("foreign_capture_legal_pop")
            abs_team_reward = _sum("abs_team_reward")

            metrics = {}

            # --- 00_headline: is the policy gaining ground, and is it learning at all ---
            metrics["00_headline/mean_reward"] = mean_reward
            metrics["00_headline/planets_held"] = _sum("planets_held") / n_steps
            metrics["00_headline/production_held"] = _sum("production_held") / n_steps
            metrics["00_headline/ships_held"] = _sum("ships_held") / n_steps
            metrics["00_headline/early_win_rate"] = _ratio(eliminations, games_finished)
            metrics["00_headline/elim_earliness"] = _ratio(_sum("elim_frac_left"), eliminations)
            metrics["00_headline/mean_fleet_size"] = _ratio(_sum("ships_launched"), launches)
            metrics["00_headline/explained_variance"] = float(explained_variance)
            metrics["00_headline/explained_variance_team"] = float(explained_variance_team)
            # The only outcome metric that is not symmetric by construction.
            metrics["00_headline/learner_win_rate"] = _ratio(_sum("learner_ahead"), games_finished)
            metrics["09_league/pool_size"] = float(len(opponent_pool))
            metrics["09_league/opponent_idx"] = float(opp_idx)
            metrics["09_league/learner_planets"] = _sum("learner_planets") / n_steps
            metrics["09_league/opp_planets"] = _sum("opp_planets") / n_steps

            # --- 01_loss: PPO health. approx_kl and clip_frac say whether an update
            # was destructive; the loss terms alone cannot tell a clipped step from a
            # tiny one. explained_variance is in the headline because value_loss is
            # unreadable on its own against raw returns.
            for k in ("total_loss", "policy_loss", "value_loss", "entropy",
                      "approx_kl", "clip_frac", "grad_norm"):
                metrics[f"01_loss/{k}"] = float(mean_info[k])

            # --- 02_reward: the shaping decomposition, in reward units, summing to
            # mean_reward. Read each term's magnitude against the others, not its sign.
            for k, v in reward_terms.items():
                metrics[f"02_reward/{k}"] = v
            metrics["02_reward/decomp_residual"] = reward_residual
            # Magnitudes for the two zero-sum terms, whose means are always 0.
            metrics["02_reward/r_denial_abs"] = _sum("abs_r_denial") / n_slots
            metrics["02_reward/r_terminal_abs"] = _sum("abs_r_terminal") / n_slots
            metrics["02_reward/unattributed_share"] = _ratio(_sum("unattributed_reward"), abs_team_reward)
            metrics["02_reward/abs_team_reward"] = abs_team_reward

            # --- 03_action: what the ship-action head is choosing, and whether its
            # options are distinguishable. The _foreign series is the headline: an
            # own-target HALF and ALL both collapse to `src` below the floor, and
            # own-target transfers are frequent enough to swamp the pooled figure.
            total_actions = float(jnp.maximum(jnp.sum(ship_action_counts), 1))
            for i, name in enumerate(("half", "all", "capture", "wait")):
                metrics[f"03_action/{name}_frac"] = float(ship_action_counts[i]) / total_actions
            metrics["03_action/capture_share_foreign"] = _ratio(
                _sum("capture_foreign_capture_legal"), foreign_capture_legal)
            metrics["03_action/mean_legal_actions_foreign"] = _ratio(_sum("foreign_legal_sum"), foreign_probe)
            metrics["03_action/mean_distinct_sizes_foreign"] = _ratio(_sum("foreign_distinct_sum"), foreign_probe)
            metrics["03_action/alias_frac_foreign"] = _ratio(_sum("aliased_foreign_count"), foreign_probe)
            # The hoarding metric: of the attacks that WOULD have worked, how many
            # were passed up. wait_frac cannot distinguish this from correctly
            # waiting on a target nothing could take.
            foreign_winnable = _sum("foreign_winnable")
            metrics["03_action/declined_winnable_frac"] = _ratio(
                _sum("foreign_winnable_declined"), foreign_winnable)
            metrics["07_n/foreign_winnable"] = foreign_winnable

            # --- 04_coord: co-arrival, split by whether the group's ships were needed.
            # massing/overkill/insufficient partition the co-arriving launches exactly.
            metrics["04_coord/same_window_frac"] = _ratio(_sum("same_window_exact"), launches)
            metrics["04_coord/cross_step_frac"] = _ratio(_sum("cross_step_redundant"), launches)
            metrics["04_coord/massing_share"] = _ratio(_sum("co_massing"), co_arriving)
            metrics["04_coord/overkill_share"] = _ratio(_sum("co_overkill"), co_arriving)
            metrics["04_coord/insufficient_share"] = _ratio(_sum("co_insufficient"), co_arriving)
            # Co-arriving overkill the ledger cannot see, per co-arrival. ~0.44 is the
            # chance baseline from fixed-width bucketing, not a null.
            metrics["04_coord/bucket_leakage_share"] = _ratio(
                _sum("same_window_exact") - _sum("same_window_bucketed"), _sum("same_window_exact"))

            # --- 05_sizing: are foreign launches big enough, and how much over.
            # overshoot uses the measurable population only; below MIN_SOURCE_SHIPS the
            # smallest legal send already exceeds the requirement and the ratio is floor
            # arithmetic. req_ge_floor_share says how much of the population survives that.
            metrics["05_sizing/sufficient_share_foreign"] = _ratio(_sum("foreign_sufficient"), foreign_launches)
            metrics["05_sizing/overshoot_foreign"] = _ratio(
                _sum("foreign_suff_meas_ships_sum"), _sum("foreign_suff_meas_req_sum"))
            metrics["05_sizing/req_ge_floor_share"] = _ratio(_sum("foreign_req_ge_floor"), foreign_launches)
            metrics["05_sizing/gap_ge_src_share"] = _ratio(_sum("foreign_dec_gap_ge_src"), foreign_probe)

            # --- 06_capture: three INDEPENDENT counts. Do NOT form a ratio from them:
            # the first is an action count over this step's decisions, the others are
            # outcome counts over planets resolving fleets launched many steps earlier.
            metrics["06_capture/large_attempted"] = _sum("large_attempted")
            metrics["06_capture/large_flips_from_neutral"] = _sum("large_flips_neutral")
            metrics["06_capture/large_flips_from_opponent"] = _sum("large_flips_opponent")
            metrics["06_capture/neutral_planets_left"] = _sum("neutral_planets") / n_steps

            # --- 07_n: the denominators. Every ratio above returns 0.0 on an empty
            # population, so a collapse would otherwise read as a confident zero.
            metrics["07_n/games_finished"] = games_finished
            metrics["07_n/launches"] = launches
            metrics["07_n/foreign_launches"] = foreign_launches
            metrics["07_n/foreign_probe"] = foreign_probe
            metrics["07_n/foreign_capture_legal"] = foreign_capture_legal
            metrics["07_n/co_arriving"] = co_arriving
            metrics["07_n/foreign_suff_measurable"] = _sum("foreign_suff_meas")

            # --- 08_perf ---
            metrics["08_perf/iteration_time_s"] = elapsed
            metrics["08_perf/env_steps_per_s"] = (ROLLOUT_STEPS * NUM_ENVS) / max(elapsed, 1e-6)

            wandb.log(metrics, step=iteration)

            print(f"iter {iteration:4d}  loss={float(mean_info['total_loss']):.4f}  "
                  f"mean_reward={mean_reward:.4f}  time={elapsed:.2f}s")
            # Second line so a terminal run is diagnosable without opening W&B: the
            # policy-movement, outcome and shaping-balance series, in that order.
            print(f"          kl={float(mean_info['approx_kl']):.5f} "
                  f"clip={float(mean_info['clip_frac']):.3f} "
                  f"ent={float(mean_info['entropy']):.3f} "
                  f"ev={float(explained_variance):+.3f}/{float(explained_variance_team):+.3f} | "
                  f"win={metrics['00_headline/early_win_rate']:.3f} "
                  f"lwin={metrics['00_headline/learner_win_rate']:.3f} "
                  f"lp/op={metrics['09_league/learner_planets']:.1f}/{metrics['09_league/opp_planets']:.1f} "
                  f"plan={metrics['00_headline/planets_held']:.2f} "
                  f"wait={metrics['03_action/wait_frac']:.3f} "
                  f"declined={metrics['03_action/declined_winnable_frac']:.3f} | "
                  f"|term|={metrics['02_reward/r_terminal_abs']:.4f} "
                  f"|den|={metrics['02_reward/r_denial_abs']:.4f} "
                  f"cval={reward_terms['r_capture_value']:+.4f} "
                  f"ship={reward_terms['r_ship_events']:+.4f} "
                  f"unattr={metrics['02_reward/unattributed_share']:.3f}")

            if iteration % POOL_ADD_EVERY == 0:
                opponent_pool.append(jax.device_get(params))
                if len(opponent_pool) > POOL_SIZE:
                    opponent_pool.pop(0)

            if (iteration + 1) % CHECKPOINT_EVERY == 0 or iteration == NUM_ITERATIONS - 1:
                save_checkpoint(params, opt_state, iteration)
                last_saved = iteration

            # Recorded at the end of the body: complete means params rebound and metrics logged.
            last_completed = iteration

    except KeyboardInterrupt:
        print(f"\n[interrupted at iteration {last_completed + 1}]")
        _rescue_save(params, opt_state, last_completed, last_saved)
        raise
    except BaseException:
        print(f"\n[crashed during iteration {last_completed + 1}]")
        _rescue_save(params, opt_state, last_completed, last_saved)
        exit_code = 1
        raise
    finally:
        # Runs on every path, so the run is always closed out and finalized.
        wandb.finish(exit_code=exit_code)

    print("Training complete.")


if __name__ == "__main__":
    train()
