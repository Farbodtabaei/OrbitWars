"""
Multi-player extension of act_for_player: runs the policy for all MAX_AGENTS
player slots in one vmapped call (parameter-shared across players), merges
into a single actions array for process_fleet_launches, and ties the whole
thing to one real engine step + reward computation.

Design note: player slots beyond the real num_agents (e.g. slots 2,3 in a
2-player game) are NOT masked out explicitly. They don't need to be — no
planet is ever owned by player id 2 or 3 in a 2-player game (owners are only
0, 1, or -1/neutral), so is_mine is False everywhere for those slots,
is_active_agent is False everywhere, and act_for_player naturally emits an
all-no-op (from_id=-1) action block for them. This keeps every shape fixed
at MAX_AGENTS for jit/vmap without any conditional logic.
"""
import jax
import jax.numpy as jnp

from engine.orbit_wars_jax import step_game
from physics.forecast import run_discounted_forecast
from training.reward import compute_all_player_rewards, is_elimination_terminal
from training.mappo import Transition, compute_ship_action_mask, apply_ship_action_mask

from training.config import (
    MAX_PLANETS, MAX_VISIBLE_TARGETS, MAX_ACTIONS_PER_PLAYER, MAX_AGENTS,
    SHIP_ACTION_HALF, SHIP_ACTION_ALL, SHIP_ACTION_WAIT, SHIP_ACTION_CAPTURE,
)
from physics.lead_angle import compute_lead_angle
from physics.physics_masking_jax import predict_all_fleet_arrivals
from features.pairwise_features import compute_pairwise_features
from features.vision import select_visible_targets_all_sources, gather_visible_features
from models.policy_network import build_pooled_summary

from models.main import agent as heuristic_agent

def act_for_all_players_vs_heuristic(model, params, state, num_agents, rng,
                                       forecast_instability, forecast_fleet_loss_risk,
                                       trained_player_id: int = 0):
    """Player `trained_player_id` uses the trained policy; all other active
    player slots use the heuristic agent instead. Only the trained player's
    transitions should be used for PPO updates — caller must mask others out."""
    player_ids = jnp.arange(MAX_AGENTS)

    def act_one(pid):
        is_trained = pid == trained_player_id
        trained_block, trained_data = act_for_player(
            model, params, state, pid, num_agents, rng, forecast_instability, forecast_fleet_loss_risk
        )
        # heuristic path — build the obs dict it expects from state
        obs_for_heuristic = {
            "planets": jnp.stack([
                state.planets[:, 0], state.planets[:, 1], state.planets[:, 2], state.planets[:, 3],
                state.planets[:, 4], state.planets[:, 5], state.planets[:, 6],
                state.planet_mask.astype(jnp.float32),
            ], axis=-1),
            "planet_mask": state.planet_mask,
            "player": pid,
        }
        heuristic_moves, _ = heuristic_agent(obs_for_heuristic)
        # pad heuristic_moves [planet_id, angle, ships] to MAX_ACTIONS_PER_PLAYER, from_id sentinel -1 for unused
        heuristic_block = jnp.zeros((MAX_ACTIONS_PER_PLAYER, 3)).at[:heuristic_moves.shape[0]].set(heuristic_moves)

        action_block = jnp.where(is_trained, trained_block, heuristic_block)
        return action_block, trained_data, is_trained

    action_blocks, transition_data, is_trained_mask = jax.vmap(act_one)(player_ids)
    return action_blocks, transition_data, is_trained_mask

def estimate_travel_steps_conservative(state, src_idx, tgt_idx) -> jnp.ndarray:
    """
    Cheap, deliberately CONSERVATIVE (worst-case-slow) travel-time estimate,
    used ONLY for sizing CAPTURE — not the real geometry. Assumes the
    slowest possible fleet speed (1.0), which overestimates travel time and
    therefore overestimates target growth — the safe failure direction
    (slightly oversized capture) rather than the current bug's undersized
    failure direction. Ignores target rotation entirely (pure straight-line
    current-position distance) — fine for a sizing estimate, not used for
    actual aiming.
    """
    src_x, src_y = state.planets[src_idx, 2], state.planets[src_idx, 3]
    tgt_x, tgt_y = state.planets[tgt_idx, 2], state.planets[tgt_idx, 3]
    dist = jnp.hypot(tgt_x - src_x, tgt_y - src_y)
    CONSERVATIVE_MIN_SPEED = 1.0  # slowest possible fleet speed (ships=1 case)
    return dist / CONSERVATIVE_MIN_SPEED


def projected_capture_ships(state, src_idx, tgt_idx, friendly_incoming, enemy_incoming) -> jnp.ndarray:
    """
    CAPTURE send size: garrison + production during flight + net inbound
    (enemy − friendly), then +1 to take. Clamped to ships on the source so
    an unaffordable projection becomes 'send everyone', not an illegal action.
    friendly_incoming / enemy_incoming: (MAX_PLANETS,) from
    predict_all_fleet_arrivals, indexed at tgt_idx (works for scalar or vector tgt).
    """
    src_ships = state.planets[src_idx, 5]
    tgt_ships = state.planets[tgt_idx, 5]
    tgt_production = state.planets[tgt_idx, 6]
    est_travel_steps = estimate_travel_steps_conservative(state, src_idx, tgt_idx)

    # Only OWNED planets grow during flight — the engine applies production
    # to owned planets only (owned_mask = owner != -1). Neutral targets never
    # produce, so projecting production-growth for them phantom-inflates the
    # send and dumps the whole garrison to take a planet that stays empty.
    tgt_is_neutral = state.planets[tgt_idx, 1] < -0.5
    growth = jnp.where(tgt_is_neutral, 0.0, tgt_production * est_travel_steps)

    inbound_net = enemy_incoming[tgt_idx] - friendly_incoming[tgt_idx]
    projected_defenders = tgt_ships + growth + inbound_net
    needed = jnp.floor(jnp.maximum(projected_defenders, 0.0) + 1.0)
    return jnp.minimum(needed, jnp.floor(src_ships))


def resolve_ship_count(state, src_idx, tgt_idx, ship_action, friendly_incoming, enemy_incoming):
    src_ships = state.planets[src_idx, 5]
    half = jnp.floor(src_ships * 0.5)
    all_ships = jnp.floor(src_ships)
    capture = projected_capture_ships(
        state, src_idx, tgt_idx, friendly_incoming, enemy_incoming
    )
    return jnp.select(
        [ship_action == SHIP_ACTION_HALF, ship_action == SHIP_ACTION_ALL,
         ship_action == SHIP_ACTION_CAPTURE, ship_action == SHIP_ACTION_WAIT],
        [half, all_ships, capture, 0.0],
        default=half,
    )


def compute_capture_legal_mask(state, self_player, candidate_indices, candidate_mask):
    """
    Legal iff the source can beat the target's CURRENT garrison.
    Growth + inbound are priced into send size, not into this gate — otherwise
    conservative projection marks real attempts illegal and the policy only ALLs.
    """
    planets = state.planets
    owner = planets[:, 1]
    ships = planets[:, 5]
    is_mine = (owner == self_player.astype(jnp.float32)) & state.planet_mask

    def per_source(src_idx, cand_idx, cand_mask):
        src_ships = ships[src_idx]
        tgt_ships = ships[cand_idx]
        tgt_is_mine = is_mine[cand_idx]
        needed_now = jnp.floor(tgt_ships + 1.0)
        legal = (~tgt_is_mine) & (src_ships >= needed_now) & cand_mask
        return legal

    return jax.vmap(per_source)(jnp.arange(MAX_PLANETS), candidate_indices, candidate_mask)


def act_for_player(model, params, state, self_player, num_agents, rng,
                    forecast_instability, forecast_fleet_loss_risk, greedy: bool = False):
    """
    greedy: if True, selects the argmax action at both stages (target, then
    ship action) instead of sampling from the categorical distribution.
    Use greedy=True for evaluation (deterministic, "best" behavior);
    greedy=False (default) matches training-time stochastic rollout behavior.
    """
    features_full, valid_mask = compute_pairwise_features(
        state, self_player, num_agents, forecast_instability, forecast_fleet_loss_risk
    )
    candidate_indices, candidate_mask = select_visible_targets_all_sources(state)
    candidate_features = gather_visible_features(features_full, candidate_indices, candidate_mask)
    capture_legal_mask = compute_capture_legal_mask(state, self_player, candidate_indices, candidate_mask)
    friendly_incoming, enemy_incoming = predict_all_fleet_arrivals(
        state, self_player.astype(jnp.float32)
    )

    planets = state.planets
    is_mine = (planets[:, 1] == self_player.astype(jnp.float32)) & state.planet_mask
    is_active_agent = is_mine & jnp.any(candidate_mask, axis=1)

    pooled_summary = build_pooled_summary(features_full, valid_mask)

    value_logits, target_score, embeddings, state_value = model.apply(
        params, candidate_features, candidate_mask, capture_legal_mask, pooled_summary,
        is_active_agent,
    )

    # --- target selection: greedy argmax or stochastic sample ---
    if greedy:
        sampled_cand_slot = jnp.argmax(target_score, axis=-1)  # (MAX_PLANETS,)
        target_log_prob = jax.vmap(
            lambda score, slot: jax.nn.log_softmax(score)[slot]
        )(target_score, sampled_cand_slot)
    else:
        rng, target_rng = jax.random.split(rng)
        target_keys = jax.random.split(target_rng, MAX_PLANETS)
        sampled_cand_slot = jax.vmap(
            lambda k, score: jax.random.categorical(k, score)
        )(target_keys, target_score)
        target_log_prob = jax.vmap(
            lambda score, slot: jax.nn.log_softmax(score)[slot]
        )(target_score, sampled_cand_slot)

    sampled_target_idx = jnp.take_along_axis(
        candidate_indices, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    sampled_capture_legal = jnp.take_along_axis(
        capture_legal_mask, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    selected_embedding = jnp.take_along_axis(
        embeddings, sampled_cand_slot[:, None, None], axis=1
    ).squeeze(1)

    ship_logits = model.apply(
        params, selected_embedding, sampled_capture_legal, method=model.ship_action_logits
    )

    sampled_tgt_is_mine = is_mine[sampled_target_idx]  # (MAX_PLANETS,)
    ship_action_mask = compute_ship_action_mask(sampled_tgt_is_mine, sampled_capture_legal)
    ship_logits = apply_ship_action_mask(ship_logits, ship_action_mask)

    # --- ship action: greedy argmax or stochastic sample ---
    if greedy:
        ship_action = jnp.argmax(ship_logits, axis=-1)  # (MAX_PLANETS,)
        ship_log_prob = jax.vmap(lambda l, a: jax.nn.log_softmax(l)[a])(ship_logits, ship_action)
    else:
        rng, ship_rng = jax.random.split(rng)
        ship_keys = jax.random.split(ship_rng, MAX_PLANETS)
        ship_action = jax.vmap(lambda k, l: jax.random.categorical(k, l))(ship_keys, ship_logits)
        ship_log_prob = jax.vmap(lambda l, a: jax.nn.log_softmax(l)[a])(ship_logits, ship_action)

    log_probs = jnp.where(is_active_agent, target_log_prob + ship_log_prob, 0.0)

    # --- COMA counterfactual per-planet advantage (target-choice dimension) ---
    # Q over each planet's candidate target slots, conditioned on the global
    # summary + a leave-one-out encoding of every OTHER planet's chosen action.
    # baseline = E_pi[Q] marginalizes THIS planet's target choice; the advantage
    # Q_chosen - baseline is high only when this planet's specific target beat
    # what it would have done on average given its siblings' actions -> teaches
    # division of labor. Precomputed from behavior-policy params and stored as a
    # fixed advantage (like the V-based advantage), so no gradient flows through it.
    coma_q = model.apply(
        params, embeddings, pooled_summary, sampled_cand_slot, ship_action,
        is_active_agent, method=model.coma_q,
    )  # (MAX_PLANETS, MAX_VISIBLE_TARGETS)
    target_probs = jax.nn.softmax(target_score, axis=-1)  # invalid slots ~0 (finfo.min sentinel)
    coma_baseline = jnp.sum(target_probs * coma_q, axis=-1)  # (MAX_PLANETS,)
    coma_q_chosen = jnp.take_along_axis(
        coma_q, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)  # (MAX_PLANETS,)
    coma_adv = jnp.where(is_active_agent, coma_q_chosen - coma_baseline, 0.0)

    ships_to_send = jax.vmap(resolve_ship_count, in_axes=(None, 0, 0, 0, None, None))(
        state, jnp.arange(MAX_PLANETS), sampled_target_idx, ship_action,
        friendly_incoming, enemy_incoming,
    )
    angles, shot_found = jax.vmap(
        lambda s_idx, t_idx, ships: compute_lead_angle(
            state, state.planets[s_idx], state.planets[t_idx], ships, state.angular_velocity
        )
    )(jnp.arange(MAX_PLANETS), sampled_target_idx, ships_to_send)

    can_launch = (
        is_active_agent
        & shot_found
        & (ship_action != SHIP_ACTION_WAIT)
        & (ships_to_send > 0)
    )

    from_ids = jnp.where(can_launch, planets[:, 0], -1.0)
    ships_to_send = jnp.where(can_launch, ships_to_send, 0.0)
    angles = jnp.where(can_launch, angles, 0.0)  # value irrelevant when not launching (from_id=-1)

    action_block = jnp.stack([from_ids, angles, ships_to_send], axis=-1)[:MAX_ACTIONS_PER_PLAYER]
    if MAX_PLANETS < MAX_ACTIONS_PER_PLAYER:
        pad = jnp.full((MAX_ACTIONS_PER_PLAYER - MAX_PLANETS, 3), -1.0)
        pad = pad.at[:, 1:].set(0.0)
        action_block = jnp.concatenate([action_block, pad], axis=0)

    transition_data = dict(
        candidate_features=candidate_features,
        candidate_mask=candidate_mask,
        capture_legal_mask=capture_legal_mask,
        pooled_summary=pooled_summary,
        sampled_cand_slot=sampled_cand_slot,
        ship_action=ship_action,
        is_active_agent=is_active_agent,
        old_log_prob=log_probs,
        old_value=state_value,
        old_coma_adv=coma_adv,
        sampled_tgt_is_mine=sampled_tgt_is_mine,
        # Diagnostic-only (not consumed by PPO): the concrete target planet each
        # source chose + whether it actually launched, for the double-targeting
        # metric. Extra dict keys are ignored by every make_transition builder.
        sampled_target_idx=sampled_target_idx,
        can_launch=can_launch,
    )

    return action_block, transition_data


def act_for_all_players(model, params, state, num_agents, rng,
                         forecast_instability, forecast_fleet_loss_risk):
    """
    Runs act_for_player across all MAX_AGENTS slots via vmap (shared params,
    per-player self_player and rng). num_agents/forecast channels are computed
    once and broadcast (in_axes=None), not vmapped — they don't vary per
    player.

    Returns:
      action_blocks: (MAX_AGENTS, MAX_ACTIONS_PER_PLAYER, 3) — directly usable
        as the `actions` argument to process_fleet_launches / step_game.
      transition_data: dict of arrays, each with a leading MAX_AGENTS axis —
        per-player cached rollout data (candidate_features, masks, etc.)
    """
    player_ids = jnp.arange(MAX_AGENTS)
    rngs = jax.random.split(rng, MAX_AGENTS)

    action_blocks, transition_data = jax.vmap(
        act_for_player,
        in_axes=(None, None, None, 0, None, 0, None, None),
    )(model, params, state, player_ids, num_agents, rngs,
      forecast_instability, forecast_fleet_loss_risk)

    return action_blocks, transition_data


def step_env_and_collect_transitions(model, params, state, num_agents, rng):
    forecast_instability, forecast_fleet_loss_risk, _ = run_discounted_forecast(state)

    rng, act_rng, step_rng = jax.random.split(rng, 3)
    action_blocks, transition_data = act_for_all_players(
        model, params, state, num_agents, act_rng,
        forecast_instability, forecast_fleet_loss_risk,
    )

    raw_next_state, engine_rewards, engine_terminated, info = step_game(state, action_blocks, step_rng)

    elimination = is_elimination_terminal(raw_next_state, num_agents)
    terminated = engine_terminated | elimination

    rewards = compute_all_player_rewards(state, raw_next_state, num_agents, terminated)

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

    return raw_next_state, transitions, terminated