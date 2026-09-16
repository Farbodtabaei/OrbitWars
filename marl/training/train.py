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
from engine.orbit_wars_jax import init_game_state_jax, Configuration
from models.policy_network import ActorCritic, TRUNK_HIDDEN
from training.rollout import act_for_all_players
from training.attribution import step_with_arrivals
from training.reward import (
    compute_all_player_rewards, compute_all_players_per_planet_rewards,
    is_elimination_terminal, REWARD_TERM_KEYS,
)
from physics.forecast import run_discounted_forecast
from training.mappo import Transition, compute_gae, ppo_update_step
from training.metrics import compute_double_targeting, compute_termination_stats

# ============================================================
# Hyperparameters
# ============================================================
NUM_ENVS = 64
ROLLOUT_STEPS = 128
PPO_EPOCHS = 4
NUM_MINIBATCHES = 128  # 8 -> 64 (OOM fix) -> 128 to keep the PPO backward peak
                       # in memory. The per-planet critic that replaced the
                       # counterfactual Q-head is ~10x smaller, so this could
                       # likely come back down; left alone until measured.
LEARNING_RATE = 3e-4
NUM_ITERATIONS = 400
EPISODE_STEPS = 500
COMET_SPEED = 4.0
NUM_AGENTS_PER_GAME = 2

# ============================================================
# Checkpointing
# ============================================================
# Overridable by env var because the two call sites take it as a DEFAULT ARGUMENT,
# and Python binds defaults at def time -- so reassigning train.CHECKPOINT_DIR from a
# notebook after import silently does nothing and the run writes to the ephemeral
# local dir anyway. On Colab point this at Drive:
#   os.environ["ORBITWARS_CHECKPOINT_DIR"] = "/content/drive/MyDrive/orbitwars/checkpoints"
CHECKPOINT_DIR = os.environ.get("ORBITWARS_CHECKPOINT_DIR", "checkpoints")
CHECKPOINT_EVERY = 25          # save every 25 iterations
KEEP_LAST_N_CHECKPOINTS = 5    # rolling window, avoid unbounded disk usage
RESUME_FROM_CHECKPOINT = True  # if a checkpoint exists, resume from it automatically

# ============================================================
# W&B config
# ============================================================
WANDB_PROJECT = "orbit-wars-marl"
WANDB_RUN_NAME = None  # None = auto-generated; set a string to name it explicitly
# "online" (needs internet), "offline" (syncs later via `wandb sync`), or "disabled".
# Read from the env because wandb.init(mode=...) takes precedence over wandb's own
# WANDB_MODE env var -- without this, setting WANDB_MODE in a Colab cell is ignored.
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
    # selected_embedding is now 2*hidden_dim wide: trunk embedding concatenated
    # with the attended source-context (see ActorCritic.__call__).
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


def _rescue_save(params, opt_state, last_completed: int, last_saved: int):
    """Best-effort checkpoint when the loop exits abnormally.

    Guarded, and deliberately never allowed to raise: make_train_step donates the
    params/opt_state buffers, so if the jitted step itself was what failed (an
    OOM, typically) those buffers are already invalidated and pickling them would
    throw a second, misleading error on top of the real one.
    """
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
    """Returns a W&B run id that is STABLE across resumes.

    wandb.init(resume="allow") can only rejoin a run if it is given that run's
    id, and the id has to survive the process that created it. This persists it
    as a file next to the checkpoints, so "resume training" and "resume the W&B
    run" recover from the same directory.

    Without this, resuming silently started a brand-new W&B run: the id was a
    fresh uuid4 on a cold start (never written down, so unrecoverable) and None
    on a resume -- and id=None makes wandb mint another random id, which
    resume="allow" then has nothing to attach to.
    """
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
    """
    Three INDEPENDENT counters over large planets. Deliberately NOT a success rate.

    large_attempted is an ACTION count, over decisions this step. The flip counters are
    an OUTCOME count, over planets, resolving fleets launched many steps earlier. They
    are different populations measured at different times, so their ratio is not a
    conversion rate of any kind: with `attempted` drifting 450 -> 200 while the flips
    hold at 20-40, a flat ratio is two unrelated counts happening to move together.
    Read the counts; the old large_capture_success_rate was deleted for exactly this.

    ATTRIBUTING A FLIP TO THE ACTION THAT CAUSED IT IS NOT POSSIBLE HERE. It would need
    arrival provenance — which fleet landed, from which source, chosen under which ship
    action — and step_game's `info` carries none: a flip is observable only as an owner
    change on the planet array. Manufacturing an attribution by correlating this step's
    CAPTURE decisions with this step's flips would be wrong by an ETA's worth of delay
    (and the fleets that flip a planet were typically chosen under a DIFFERENT ship
    action, since ALL now carries most of the mass). So the honest thing is separate
    counters, named for what they count.

    The previous `succeeded` also had two defects beyond the population mismatch:
      * `was_not_active_player = prev_owner >= num_agents` combined with
        `| (prev_owner == -1)` admitted only NEUTRAL and dead-slot planets at
        num_agents == 2, so taking a large planet from the live opponent — the thing
        the metric was named after — never incremented it.
      * it counted ANY owner change, including LOSSES of our own large planets to the
        opponent, which inflated a "success" counter with failures.
    Both are fixed by requiring the NEW owner to be an active player and splitting the
    PREVIOUS owner into neutral vs opponent.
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

    n = num_agents.astype(jnp.float32)
    prev_owner = state.planets[:, 1]
    new_owner = raw_next_state.planets[:, 1]
    was_large = state.planets[:, 5] > LARGE_TARGET_SHIP_THRESHOLD
    ownership_changed = (new_owner != prev_owner) & raw_next_state.planet_mask
    # GAINED by one of the players we are training (not merely "changed hands").
    gained_by_active = (new_owner >= 0.0) & (new_owner < n)
    conquered = ownership_changed & was_large & gained_by_active
    # -0.5 rather than == -1: owner is a float column, so use the same threshold the
    # rest of the pipeline uses for neutral.
    flips_from_neutral = jnp.sum(conquered & (prev_owner < -0.5))
    flips_from_opponent = jnp.sum(conquered & (prev_owner >= 0.0) & (prev_owner < n))

    return attempted, flips_from_neutral, flips_from_opponent


def step_one_env(model, params, state, rng):
    num_agents = jnp.int32(NUM_AGENTS_PER_GAME)

    forecast_instability, forecast_fleet_loss_risk, _ = run_discounted_forecast(state)

    rng, act_rng, step_rng, reset_rng = jax.random.split(rng, 4)
    action_blocks, transition_data = act_for_all_players(
        model, params, state, num_agents, act_rng, forecast_instability, forecast_fleet_loss_risk
    )

    # step_with_arrivals, not step_game: identical physics (asserted bit-for-bit in
    # tests/attribution_test.py), but it hands back the arrival matrix the engine
    # discards, which is what makes per-source-planet reward attribution possible.
    raw_next_state, engine_rewards, engine_terminated, arrivals = step_with_arrivals(
        state, action_blocks, step_rng
    )

    large_attempted, large_flips_neutral, large_flips_opponent = _compute_capture_stats(
        state, raw_next_state, action_blocks, transition_data, num_agents
    )

    elimination = is_elimination_terminal(raw_next_state, num_agents)
    max_steps_reached = raw_next_state.step >= raw_next_state.episode_steps
    terminated = engine_terminated | elimination | max_steps_reached

    # Team scalar (logging + the per-term W&B panels) and the per-planet
    # decomposition PPO actually trains on. tests/per_planet_reward_test.py
    # asserts the second sums back to the first.
    rewards, reward_terms = compute_all_player_rewards(
        state, raw_next_state, num_agents, terminated, elimination
    )
    per_planet_rewards, unattributed = compute_all_players_per_planet_rewards(
        state, raw_next_state, num_agents, terminated, elimination, arrivals
    )

    def make_transition(player_idx):
        return Transition(
            candidate_features=transition_data["candidate_features"][player_idx],
            candidate_mask=transition_data["candidate_mask"][player_idx],
            capture_sufficiency=transition_data["capture_sufficiency"][player_idx],
            target_mask=transition_data["target_mask"][player_idx],
            pooled_summary=transition_data["pooled_summary"][player_idx],
            sampled_cand_slot=transition_data["sampled_cand_slot"][player_idx],
            ship_action=transition_data["ship_action"][player_idx],
            is_active_agent=transition_data["is_active_agent"][player_idx],
            is_agent_alive=transition_data["is_agent_alive"][player_idx],
            ship_action_mask=transition_data["ship_action_mask"][player_idx],
            old_log_prob=transition_data["old_log_prob"][player_idx],
            old_value=transition_data["old_value"][player_idx],
            sampled_tgt_is_mine=transition_data["sampled_tgt_is_mine"][player_idx],
            reward=per_planet_rewards[player_idx],
            done=terminated,
        )

    transitions = jax.vmap(make_transition)(jnp.arange(MAX_AGENTS))

    # --- diagnostic metrics (do not feed PPO) ---
    (same_target_redundant, same_window_bucketed, same_window_exact,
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
    step_metrics = {
        # Reward that no source planet could be held responsible for, already
        # split equally over the player's planets. If this climbs, the structural
        # attribution is degrading into a shared reward and the whole per-planet
        # credit story is quietly weakening — so it is logged, not assumed small.
        "unattributed_reward": jnp.sum(jnp.abs(unattributed)),
        # Its denominator, logged beside it: a share is unreadable without the
        # population it is a share OF.
        "abs_team_reward": jnp.sum(jnp.abs(rewards)),
        "large_attempted": large_attempted,
        "large_flips_neutral": large_flips_neutral,
        "large_flips_opponent": large_flips_opponent,
        "same_target_redundant": same_target_redundant,
        "same_window_bucketed": same_window_bucketed,
        "same_window_exact": same_window_exact,
        "cross_step_redundant": cross_step_redundant,
        "total_launches": total_launches,
        # Joint-sufficiency split of the co-arriving launches: massing vs overkill vs
        # jointly-hopeless. These three PARTITION co_arriving_launches exactly, and are
        # what disambiguates a rise in same_window_exact.
        "co_arriving_launches": co_arriving_launches,
        "co_overkill": co_overkill,
        "co_massing": co_massing,
        "co_insufficient": co_insufficient,
        # Total ships committed to launches, so mean fleet size can be logged —
        # the direct readout on whether the size-1 trickle is gone.
        "ships_launched": jnp.sum(transition_data["ships_launched"]),
        # Ship-action size degeneracy. Already reduced to per-player scalars in the
        # rollout, so these just sum over player slots.
        "size_probe_count": jnp.sum(transition_data["size_probe_count"]),
        "distinct_sizes_sum": jnp.sum(transition_data["distinct_sizes_sum"]),
        "legal_actions_sum": jnp.sum(transition_data["legal_actions_sum"]),
        "aliased_count": jnp.sum(transition_data["aliased_count"]),
        "foreign_probe_count": jnp.sum(transition_data["foreign_probe_count"]),
        "aliased_foreign_count": jnp.sum(transition_data["aliased_foreign_count"]),
        "foreign_launches": jnp.sum(transition_data["foreign_launches"]),
        "capture_foreign": jnp.sum(transition_data["capture_foreign"]),
        "foreign_gap_ge_floor": jnp.sum(transition_data["foreign_gap_ge_floor"]),
        "capture_foreign_gap_ge_floor": jnp.sum(
            transition_data["capture_foreign_gap_ge_floor"]
        ),
        "foreign_ships_sum": jnp.sum(transition_data["foreign_ships_sum"]),
        "foreign_required_gross_sum": jnp.sum(
            transition_data["foreign_required_gross_sum"]
        ),
        "foreign_sufficient": jnp.sum(transition_data["foreign_sufficient"]),
        "foreign_suff_ships_sum": jnp.sum(transition_data["foreign_suff_ships_sum"]),
        "foreign_suff_req_sum": jnp.sum(transition_data["foreign_suff_req_sum"]),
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
        "foreign_gap_ge_src": jnp.sum(transition_data["foreign_gap_ge_src"]),
        "foreign_capture_legal_pop": jnp.sum(
            transition_data["foreign_capture_legal_pop"]
        ),
        "capture_foreign_capture_legal": jnp.sum(
            transition_data["capture_foreign_capture_legal"]
        ),
        "terminated": terminated_f,
        "elim_terminated": elim_f,
        "elim_frac_left": elim_frac_left,
    }
    # REWARD DECOMPOSITION: each shaping term summed over player slots, in reward
    # units (see training.reward.compute_reward_terms). Inactive slots are already
    # zeroed there, so this is a plain sum. Seven extra float32 scalars per
    # (step, env) -- the same shape the other step_metrics already carry.
    step_metrics.update({k: jnp.sum(v) for k, v in reward_terms.items()})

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
        # The alive mask comes back too: the last step's GAE needs to know which
        # planets are still ours after the window, or it would bootstrap a
        # planet that has already changed hands.
        return transition_data["old_value"], transition_data["is_agent_alive"]

    return jax.vmap(value_for_env)(states)


def compute_all_gae(rollout: Transition, final_values, final_alive):
    """Per-planet GAE. Leaves are (ROLLOUT_STEPS, NUM_ENVS, MAX_AGENTS, MAX_PLANETS);
    compute_gae wants time first, so vmap over (env, player) and move the axes."""
    alive = rollout.is_agent_alive
    # Planet i's trace continues into t+1 only if it is still ours there. The
    # final entry comes from the bootstrap state, past the end of the window.
    alive_next = jnp.concatenate([alive[1:], final_alive[None]], axis=0)

    to_ep = lambda x: jnp.moveaxis(x, 0, 2)   # (T,E,A,P) -> (E,A,T,P)
    r_t, v_t, an_t = to_ep(rollout.reward), to_ep(rollout.old_value), to_ep(alive_next)
    d_t = jnp.moveaxis(rollout.done, 0, -1)   # (T,E,A) -> (E,A,T)

    gae_fn = jax.vmap(jax.vmap(compute_gae, in_axes=(0, 0, 0, 0, 0)), in_axes=(0, 0, 0, 0, 0))
    adv_t, ret_t = gae_fn(r_t, v_t, an_t, d_t, final_values)

    advantages = jnp.moveaxis(adv_t, 2, 0)
    returns = jnp.moveaxis(ret_t, 2, 0)
    return advantages, returns


def flatten_batch(rollout: Transition, advantages, returns):
    def flatten_leaf(x):
        return x.reshape((-1,) + x.shape[3:])

    flat_rollout = jax.tree_util.tree_map(flatten_leaf, rollout)
    flat_advantages = flatten_leaf(advantages)
    flat_returns = flatten_leaf(returns)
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
        final_values, final_alive = bootstrap_values(model, params, states)
        advantages, returns = compute_all_gae(rollout, final_values, final_alive)

        # (BATCH, MAX_PLANETS): every planet carries its own advantage from its own
        # attributed reward trace, so the clipped surrogate weights each source
        # planet's ratio by what that planet actually accomplished.
        flat_rollout, flat_advantages, flat_returns = flatten_batch(rollout, advantages, returns)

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

    # A STABLE id, read back from the checkpoint dir on a resume, so resuming
    # training rejoins the same W&B run instead of starting a fresh one.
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
        },
    )

    env_rngs = jax.random.split(env_rng, NUM_ENVS)
    states = jax.vmap(reset_one_env)(env_rngs)
    step_rngs = jax.random.split(rng, NUM_ENVS)

    train_step_fn = make_train_step(model, optimizer, NUM_MINIBATCHES, PPO_EPOCHS)
    shuffle_rng_master = jax.random.PRNGKey(999 + start_iteration)

    # Crash/interrupt bookkeeping. Without this, Ctrl-C or an OOM lost every
    # iteration since the last scheduled save (up to CHECKPOINT_EVERY - 1 of
    # them) and never called wandb.finish(), leaving the run marked running
    # forever online and its offline directory unfinalized.
    last_completed = start_iteration - 1
    last_saved = start_iteration - 1
    exit_code = 0
    try:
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

            # REWARD DECOMPOSITION, per player-slot-step so the six shaping terms plus
            # r_terminal sum to EXACTLY mean_reward. That closure is the point: it makes
            # the panels auditable, and it is why the denominator is every slot rather
            # than every ACTIVE slot -- mean_reward averages over rollout.reward's full
            # (steps, envs, MAX_AGENTS) extent, dead slots included. Both are therefore
            # diluted by the same MAX_AGENTS / NUM_AGENTS_PER_GAME factor (2x at present),
            # which cancels in every share and every cross-term comparison. Multiply by
            # that factor for the per-active-agent magnitude.
            #
            # HOW TO USE THESE: read each term's magnitude against the others, not its
            # sign. A term two orders of magnitude below the rest is not shaping
            # anything, and its coefficient is free to raise; a term dominating
            # r_terminal is shaping harder than the outcome it is a proxy for, which is
            # how a proxy becomes the objective. r_step_penalty is constant by
            # construction (-STEP_PENALTY) and is the natural yardstick.
            _n_slots = float(rollout_metrics["r_terminal"].size * MAX_AGENTS)
            reward_term_means = {
                k: float(jnp.sum(rollout_metrics[k]) / _n_slots)
                for k in REWARD_TERM_KEYS
            }
            # Closure check, logged rather than asserted: this is float32 summation over
            # ~1e6 terms in two different orders, so it will not be exactly 0, but it
            # should stay at rounding scale. A real drift means a reward term was added
            # outside compute_reward_terms and the decomposition is lying.
            reward_decomp_residual = mean_reward - sum(reward_term_means.values())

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
            # double_target_frac: fraction of launched fleets that redundantly pile
            # onto a target a sibling already covers — WITHIN a step and actually
            # CO-ARRIVING (exact ETA test) plus ACROSS steps against fleets already in
            # flight. The claim ledger targets the first; arrival-window sizing targets
            # the second. This is the headline number.
            same_target_redundant = jnp.sum(rollout_metrics["same_target_redundant"])
            same_window_bucketed = jnp.sum(rollout_metrics["same_window_bucketed"])
            same_window_exact = jnp.sum(rollout_metrics["same_window_exact"])
            cross_step_redundant = jnp.sum(rollout_metrics["cross_step_redundant"])
            double_target_frac = float((same_window_exact + cross_step_redundant) / total_launches)
            same_window_double_frac = float(same_window_exact / total_launches)
            cross_step_double_frac = float(cross_step_redundant / total_launches)
            # NOTE ON THE DENOMINATOR: cross_step_redundant is now FOREIGN-only (see
            # rollout.py's redundant_inbound), while total_launches includes own-target
            # reinforcement — which is ~74% of launches. So this fraction understates the
            # rate among the launches it can describe by ~4x. It is kept on total_launches
            # for continuity with the recorded baselines; read a CHANGE in it as a change
            # in genuine foreign redundancy, not as a per-attack rate.
            # same_target_double_frac counts same-step shared targets IGNORING arrival
            # time, i.e. the old definition. Kept because the difference against
            # same_window_double_frac is the sequenced-assault volume: launches at one
            # target from different ranges, which the bucketed ledger deliberately
            # allows. A rise here with same_window flat is coordination, not waste.
            same_target_double_frac = float(same_target_redundant / total_launches)
            # bucket_leakage_*: co-arriving overkill the LEDGER cannot see, because the
            # pair straddles a claim-bucket edge. Guaranteed >= 0 (same-bucket is a
            # subset of co-arriving, as long as CLAIM_BUCKET_WIDTH-1 <=
            # ARRIVAL_WINDOW_HALF). If this grows while same_window_double_frac is flat,
            # the ledger's fixed-width bucketing is the thing to revisit — not the
            # credit assignment.
            #
            # _frac is per launch, comparable with the other *_frac series. _share is
            # per co-arrival, and is the one to read against a chance baseline: with
            # ETAs roughly uniform on [0, 40) and width 8, ~0.44 of genuine co-arrivals
            # straddle an edge with no policy behaviour involved. Near 0.44 => fixed
            # bucketing artifact, and widening the support would buy an artifact
            # correction, not a behavioural one. Well clear of 0.44 => the policy is
            # actually learning to straddle edges, which is what would earn the
            # false-saturation risk of a wider read. Treat 0.44 as a reference point,
            # not a null: siblings aiming at one target have ETAs correlated through
            # their distances to it, so independence does not hold.
            bucket_leakage_frac = float(
                (same_window_exact - same_window_bucketed) / total_launches
            )
            bucket_leakage_share = float(
                (same_window_exact - same_window_bucketed) / same_window_exact
            ) if float(same_window_exact) > 0.0 else 0.0
            # JOINT SUFFICIENCY — the verdict on same_window_double_frac. Co-arrival by
            # itself is ambiguous: it is the failure mode the ledger exists to suppress
            # AND the cooperation the whole upgrade is for, and the two are
            # indistinguishable until you ask whether the group's ships were NECESSARY.
            # These three partition the co-arriving launches exactly, so they always sum
            # to 1.0 and there is no clamp hiding in the split.
            #
            # HOW TO READ A RISE IN same_window_double_frac: massing_share up and
            # overkill_share down is the ledger and per-planet credit working — more
            # fleets landing together because neither could take the target alone.
            # overkill_share up is the failure. joint_insufficient_share up is a third
            # thing entirely, neither cooperation nor overkill but wasted aggression: a
            # whole co-arriving group still short of the requirement, i.e. the trickle
            # problem reappearing at group scale.
            #
            # overkill_share is the WITHIN-step counterpart of cross_step_double_frac and
            # uses the same leave-one-out predicate as redundant_inbound, so the two are
            # directly comparable; together they cover both halves of piling.
            co_arriving_launches = jnp.sum(rollout_metrics["co_arriving_launches"])
            _cal = jnp.maximum(co_arriving_launches, 1.0)
            massing_share = float(jnp.sum(rollout_metrics["co_massing"]) / _cal)
            overkill_share = float(jnp.sum(rollout_metrics["co_overkill"]) / _cal)
            joint_insufficient_share = float(jnp.sum(rollout_metrics["co_insufficient"]) / _cal)
            # mean_fleet_size: the direct readout on the size-1/2 trickle problem.
            mean_fleet_size = float(jnp.sum(rollout_metrics["ships_launched"]) / total_launches)
            # Ship-action SIZE DEGENERACY — now a REGRESSION GUARD. Distinct ship actions
            # used to produce identical send sizes because the fleet-size floor rounded up
            # AFTER the action was chosen; mean_distinct_sizes near 1.0 (against
            # mean_legal_ship_actions of 2-3) meant the head was choosing among outcomes
            # it could not distinguish, so the entropy bonus pushed toward uniform over
            # duplicates while identical consequences earned identical credit. The floor is
            # now a LEGALITY condition on each action's own size (no round-up anywhere),
            # so these should sit close together. Pre-repair: 1.606 distinct of 2.243
            # legal, ship_action_alias_frac_foreign 0.765.
            #
            # A small residual is EXPECTED and is a different kind: ALL and CAPTURE
            # genuinely coincide when the gap exceeds the whole garrison, and HALF meets
            # CAPTURE when the gap is exactly half of it. Those are coincidences of the
            # requirement, not manufactured sizes. If the foreign series stays high,
            # de-aliasing those surviving pairs is the follow-up.
            #
            # Read the _foreign series as the headline. An own-target HALF and ALL both
            # collapse to `src` below the floor, which is a genuine degeneracy but a
            # separate one, and own-target transfers are frequent enough to swamp the
            # pooled figure.
            size_probe_count = jnp.sum(rollout_metrics["size_probe_count"])
            foreign_probe_count = jnp.sum(rollout_metrics["foreign_probe_count"])
            _sp = jnp.maximum(size_probe_count, 1.0)
            mean_distinct_sizes = float(jnp.sum(rollout_metrics["distinct_sizes_sum"]) / _sp)
            mean_legal_ship_actions = float(jnp.sum(rollout_metrics["legal_actions_sum"]) / _sp)
            ship_action_alias_frac = float(jnp.sum(rollout_metrics["aliased_count"]) / _sp)
            ship_action_alias_frac_foreign = float(
                jnp.sum(rollout_metrics["aliased_foreign_count"])
                / jnp.maximum(foreign_probe_count, 1.0)
            )
            # PRE-REPAIR BASELINE for the two predictions the size repair has to satisfy.
            # Logged now, before the repair, because a before/after comparison needs the
            # before — and this run is the only chance to record it.
            #
            # capture_share_foreign_gap_ge_floor is the sharp one. CAPTURE is the ONLY
            # requirement-aware ship action, and the round-up erases it exactly where
            # gap < FLOOR. So restricted to gap >= FLOOR — where the round-up is NOT
            # erasing it — this share is what the policy does when it genuinely has the
            # choice. If the repair works, the unrestricted share rises toward it.
            #
            # The ships/required ratio is SPLIT BY SUFFICIENCY, because the pooled form
            # conflates two opposite errors: it sits near 0.5, dominated by hopeless
            # attacks on targets far beyond reach, which masks overkill at soft ones. So
            # "should fall toward 1" is not even the right direction for the pooled ratio.
            #   sufficient_share_foreign  — fraction of foreign launches that could
            #       actually take the target. Under-sending shows up here.
            #   overshoot_foreign         — ships/required among those that could.
            #       Overkill shows up here, and 1.0 is the ideal.
            # Denominator is required_GROSS, not `required`: `required` subtracts inbound
            # friendlies and clamps at 1.0, so at a covered target it is identically 1.0
            # and the ratio would just restate the ship count.
            foreign_launches = jnp.sum(rollout_metrics["foreign_launches"])
            foreign_gap_ge_floor = jnp.sum(rollout_metrics["foreign_gap_ge_floor"])
            capture_share_foreign = float(
                jnp.sum(rollout_metrics["capture_foreign"]) / jnp.maximum(foreign_launches, 1.0)
            )
            capture_share_foreign_gap_ge_floor = float(
                jnp.sum(rollout_metrics["capture_foreign_gap_ge_floor"])
                / jnp.maximum(foreign_gap_ge_floor, 1.0)
            )
            # BOTH SHARES ABOVE ARE NOW INVALID ACROSS THE gap >= src DE-ALIASING. CAPTURE
            # is legal on a foreign target only when the gap clears the floor AND falls
            # short of the garrison, so both denominators contain launches where CAPTURE
            # could not have been chosen, and both shares fall MECHANICALLY. The recorded
            # 0.372 / 0.469 readings do not compare to anything measured after that change;
            # capture_share_foreign_capture_legal is the population that does, being
            # exactly where the action is available.
            foreign_capture_legal_pop = jnp.sum(rollout_metrics["foreign_capture_legal_pop"])
            capture_share_foreign_capture_legal = float(
                jnp.sum(rollout_metrics["capture_foreign_capture_legal"])
                / jnp.maximum(foreign_capture_legal_pop, 1.0)
            )
            # The band the de-aliasing touches, MEASURED. Sufficiency is only an upper
            # bound on it: gap is net of friendly inbound and sibling commitments, so
            # gap >= src implies insufficiency but not conversely, with slack exactly
            # friendly_win + already -- the two quantities the bucketed ledger and the
            # covered gate made bite harder. Decision level is the one that predicts
            # mean_legal_ship_actions_foreign, since that is the population it averages
            # over.
            gap_ge_src_share_foreign_dec = float(
                jnp.sum(rollout_metrics["foreign_dec_gap_ge_src"])
                / jnp.maximum(jnp.sum(rollout_metrics["foreign_probe_count"]), 1.0)
            )
            gap_ge_src_share_foreign = float(
                jnp.sum(rollout_metrics["foreign_gap_ge_src"])
                / jnp.maximum(foreign_launches, 1.0)
            )
            ships_over_required_foreign = float(
                jnp.sum(rollout_metrics["foreign_ships_sum"])
                / jnp.maximum(jnp.sum(rollout_metrics["foreign_required_gross_sum"]), 1.0)
            )
            sufficient_share_foreign = float(
                jnp.sum(rollout_metrics["foreign_sufficient"]) / jnp.maximum(foreign_launches, 1.0)
            )
            overshoot_foreign = float(
                jnp.sum(rollout_metrics["foreign_suff_ships_sum"])
                / jnp.maximum(jnp.sum(rollout_metrics["foreign_suff_req_sum"]), 1.0)
            )

            # overshoot_foreign HAS A FLOOR-INDUCED LOWER BOUND and cannot reach 1.0.
            # Wherever required_gross < MIN_SOURCE_SHIPS the smallest LEGAL foreign send
            # already exceeds the requirement (3-ship neutral: required_gross 4, minimum
            # legal send 10, so the ratio is >= 2.5 whatever the policy learns). There the
            # metric measures the floor. Read req_ge_floor_share FIRST: it says how much of
            # the foreign population survives the condition, and if it is small then
            # overshoot_foreign is mostly floor arithmetic and only the _measurable variant
            # is about behaviour.
            req_ge_floor_share = float(
                jnp.sum(rollout_metrics["foreign_req_ge_floor"])
                / jnp.maximum(foreign_launches, 1.0)
            )
            overshoot_foreign_measurable = float(
                jnp.sum(rollout_metrics["foreign_suff_meas_ships_sum"])
                / jnp.maximum(jnp.sum(rollout_metrics["foreign_suff_meas_req_sum"]), 1.0)
            )

            # THE HONEST COMPANION to ship_action_alias_frac. That fraction is a ratio over
            # the legal set, so deleting actions improves it mechanically. These are the
            # COUNTS on the foreign population, where the analytic pre-repair baseline is
            # exactly 3.0 legal by construction (the old mask had half_ok = all_ok =
            # has_free and capture_ok = ~mine & has_free, so every foreign decision in the
            # probe had all three legal). If the legal count fell toward 1 the head got
            # less aliased AND less expressive; mean_distinct_sizes_foreign against
            # ..._old is the paired test of which.
            foreign_probe_count = jnp.sum(rollout_metrics["foreign_probe_count"])
            mean_legal_ship_actions_foreign = float(
                jnp.sum(rollout_metrics["foreign_legal_sum"])
                / jnp.maximum(foreign_probe_count, 1.0)
            )
            mean_distinct_sizes_foreign = float(
                jnp.sum(rollout_metrics["foreign_distinct_sum"])
                / jnp.maximum(foreign_probe_count, 1.0)
            )

            wandb.log({
                "total_loss": float(mean_info["total_loss"]),
                "policy_loss": float(mean_info["policy_loss"]),
                "value_loss": float(mean_info["value_loss"]),
                "entropy": float(mean_info["entropy"]),
                "mean_reward": mean_reward,
                **reward_term_means,
                "reward_decomp_residual": reward_decomp_residual,
                # Reward the per-planet attribution could not pin on a source
                # planet, and the |reward| it is a share of. Both raw, so a move
                # in the share can be read as numerator or denominator.
                "unattributed_reward_abs": float(jnp.sum(rollout_metrics["unattributed_reward"])),
                "abs_team_reward": float(jnp.sum(rollout_metrics["abs_team_reward"])),
                "unattributed_reward_share": float(
                    jnp.sum(rollout_metrics["unattributed_reward"])
                    / jnp.maximum(jnp.sum(rollout_metrics["abs_team_reward"]), 1e-6)
                ),
                "iteration_time_s": elapsed,
                "ship_action_half_frac": float(ship_action_counts[0] / total_active),
                "ship_action_all_frac": float(ship_action_counts[1] / total_active),
                "ship_action_capture_frac": float(ship_action_counts[2] / total_active),
                "ship_action_wait_frac": float(ship_action_counts[3] / total_active),
                # Three INDEPENDENT counts, summed over the whole rollout. Do NOT form a
                # ratio from them: the first is an action count over this step's decisions,
                # the others are outcome counts over planets, resolving fleets launched many
                # steps earlier. large_capture_success_rate was deleted for that reason (see
                # _compute_capture_stats) -- it held ~0.10 while its denominator halved.
                "large_capture_attempted": float(jnp.sum(rollout_metrics["large_attempted"])),
                "large_flips_from_neutral": float(jnp.sum(rollout_metrics["large_flips_neutral"])),
                "large_flips_from_opponent": float(jnp.sum(rollout_metrics["large_flips_opponent"])),
                "early_win_rate": early_win_rate,
                "elim_earliness": elim_earliness,
                "double_target_frac": double_target_frac,
                "same_window_double_frac": same_window_double_frac,
                "same_target_double_frac": same_target_double_frac,
                "bucket_leakage_frac": bucket_leakage_frac,
                "bucket_leakage_share": bucket_leakage_share,
                "cross_step_double_frac": cross_step_double_frac,
                "massing_share": massing_share,
                "overkill_share": overkill_share,
                "joint_insufficient_share": joint_insufficient_share,
                "mean_fleet_size": mean_fleet_size,
                "mean_distinct_sizes": mean_distinct_sizes,
                "mean_legal_ship_actions": mean_legal_ship_actions,
                "ship_action_alias_frac": ship_action_alias_frac,
                "ship_action_alias_frac_foreign": ship_action_alias_frac_foreign,
                "capture_share_foreign": capture_share_foreign,
                "capture_share_foreign_gap_ge_floor": capture_share_foreign_gap_ge_floor,
                "capture_share_foreign_capture_legal": capture_share_foreign_capture_legal,
                "gap_ge_src_share_foreign_dec": gap_ge_src_share_foreign_dec,
                "gap_ge_src_share_foreign": gap_ge_src_share_foreign,
                "ships_over_required_foreign": ships_over_required_foreign,
                "sufficient_share_foreign": sufficient_share_foreign,
                "overshoot_foreign": overshoot_foreign,
                "req_ge_floor_share": req_ge_floor_share,
                "overshoot_foreign_measurable": overshoot_foreign_measurable,
                "mean_legal_ship_actions_foreign": mean_legal_ship_actions_foreign,
                "mean_distinct_sizes_foreign": mean_distinct_sizes_foreign,
                # THE DENOMINATORS, logged because every ratio above is clamp-guarded with
                # jnp.maximum(..., 1.0). The clamp keeps NaN out of W&B, but it also turns
                # an empty population into a confident-looking 0.000 instead of an error --
                # a zero-launch collapse would read as a perfect alias fraction. These make
                # that visible: a ratio is only meaningful when its population is non-zero
                # and large enough to matter.
                "n_size_probe": float(jnp.sum(rollout_metrics["size_probe_count"])),
                "n_foreign_probe": float(foreign_probe_count),
                "n_foreign_launches": float(foreign_launches),
                "n_foreign_suff_measurable": float(jnp.sum(rollout_metrics["foreign_suff_meas"])),
                "n_foreign_capture_legal": float(foreign_capture_legal_pop),
                "n_co_arriving_launches": float(co_arriving_launches),
            }, step=iteration)

            print(f"iter {iteration:4d}  loss={float(mean_info['total_loss']):.4f}  "
                  f"mean_reward={mean_reward:.4f}  time={elapsed:.2f}s")

            if (iteration + 1) % CHECKPOINT_EVERY == 0 or iteration == NUM_ITERATIONS - 1:
                save_checkpoint(params, opt_state, iteration)
                last_saved = iteration

            # Recorded at the END of the body: an iteration only counts as complete
            # once its params have been rebound and its metrics logged.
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
        # Runs on every path, so an online run is always closed out and an
        # offline run is always finalized and syncable.
        wandb.finish(exit_code=exit_code)

    print("Training complete.")


if __name__ == "__main__":
    train()