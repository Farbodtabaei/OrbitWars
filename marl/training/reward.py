"""
Per-player reward function. Reward reflects NET MATERIAL CHANGE, not
tactical repositioning: launching a fleet does not itself change reward,
since ship value counts BOTH planet-stationed ships and owned in-flight
fleets. Only real events move the reward: fleets destroyed by obstacles,
combat losses/gains, planet captures, and the terminal win/loss outcome.
"""
import jax
import jax.numpy as jnp

from training.config import (
    MAX_AGENTS, SHIP_VALUE_COEF, SHIP_VALUE_NORM, PLANET_COUNT_COEF,
    PRODUCTION_COEF, STEP_PENALTY, TERMINAL_LOSS_REWARD, TERMINAL_TIMEOUT_WIN_REWARD,
    TERMINAL_TIE_REWARD, TERMINAL_ELIMINATION_WIN_REWARD, EARLY_WIN_COEF, DENIAL_COEF, CAPTURE_VALUE_COEF
)


def compute_active_player_count(state, num_agents: jnp.ndarray) -> jnp.ndarray:
    """Number of players who still own at least one planet."""
    all_player_ids = jnp.arange(MAX_AGENTS)
    is_active_game_player = all_player_ids < num_agents

    def owns_any_planet(pid):
        owner_p = state.planets[:, 1]
        is_mine = (owner_p == pid.astype(jnp.float32)) & state.planet_mask
        return jnp.any(is_mine)

    still_has_planets = jax.vmap(owns_any_planet)(all_player_ids)
    return jnp.sum(still_has_planets & is_active_game_player)


def is_elimination_terminal(state, num_agents: jnp.ndarray) -> jnp.ndarray:
    """True if only one (or zero) players still own any planets — the
    mid-episode elimination win condition, distinct from hitting episode_steps."""
    return compute_active_player_count(state, num_agents) <= 1


def compute_opponent_aggregate(state, player_id: jnp.ndarray, num_agents: jnp.ndarray,
                                 metric_fn) -> jnp.ndarray:
    """Sums metric_fn(state, pid) over every OTHER active player."""
    all_player_ids = jnp.arange(MAX_AGENTS)
    is_other_active = (all_player_ids != player_id) & (all_player_ids < num_agents)
    values = jax.vmap(lambda pid: metric_fn(state, pid))(all_player_ids)
    return jnp.sum(jnp.where(is_other_active, values, 0.0))


def compute_ship_value(state, player_id: jnp.ndarray) -> jnp.ndarray:
    """Total ships owned by player_id: on planets PLUS in owned in-flight
    fleets. Using this combined total (not just planet-stationed ships) is
    what makes launching a fleet reward-neutral by construction."""
    owner_p = state.planets[:, 1]
    is_mine_p = (owner_p == player_id.astype(jnp.float32)) & state.planet_mask
    planet_ships = jnp.sum(jnp.where(is_mine_p, state.planets[:, 5], 0.0))

    owner_f = state.fleets[:, 1]
    is_mine_f = (owner_f == player_id.astype(jnp.float32)) & state.fleet_mask
    fleet_ships = jnp.sum(jnp.where(is_mine_f, state.fleets[:, 6], 0.0))

    return planet_ships + fleet_ships

def compute_capture_value_bonus(prev_state, new_state, player_id) -> jnp.ndarray:
    """
    Extra credit proportional to the SIZE (ship garrison + production) of
    planets newly captured this step — makes big captures meaningfully more
    rewarding than small ones, instead of every capture being worth the
    same flat PLANET_COUNT_COEF regardless of target size.
    """
    prev_owner = prev_state.planets[:, 1]
    new_owner = new_state.planets[:, 1]
    was_not_mine = (prev_owner != player_id.astype(jnp.float32)) & new_state.planet_mask
    is_now_mine = (new_owner == player_id.astype(jnp.float32))
    newly_captured = was_not_mine & is_now_mine

    # Use the planet's PRE-capture stats — its garrison size at the moment
    # it was worth capturing, not its post-capture (now-yours) ship count.
    captured_value = prev_state.planets[:, 5] + 10.0 * prev_state.planets[:, 6]  # ships + weighted production
    return jnp.sum(jnp.where(newly_captured, captured_value, 0.0))

def compute_planets_captured_from_enemy(prev_state, new_state, player_id: jnp.ndarray,
                                          num_agents: jnp.ndarray) -> jnp.ndarray:
    """
    Counts planets that transitioned from "owned by some OTHER active player"
    at prev_state to "owned by player_id" at new_state. This is unambiguous
    attribution — a planet can only end up owned by ME if MY fleet(s) won
    the combat resolution there, regardless of how many players are in the
    game or what else was happening elsewhere on the board.

    Planets captured from NEUTRAL are intentionally excluded here — those
    are already counted at PLANET_COUNT_COEF via compute_player_reward's
    planet_delta term. This function isolates the EXTRA-value component:
    taking territory specifically from a rival, not just expanding.
    """
    prev_owner = prev_state.planets[:, 1]
    new_owner = new_state.planets[:, 1]
    planet_mask = new_state.planet_mask  # planet must still exist post-transition

    was_other_active_player = (prev_owner != player_id.astype(jnp.float32)) & \
                                (prev_owner >= 0) & (prev_owner < num_agents.astype(jnp.float32))
    is_now_mine = (new_owner == player_id.astype(jnp.float32))

    captured_from_enemy = was_other_active_player & is_now_mine & planet_mask
    return jnp.sum(captured_from_enemy.astype(jnp.float32))


def compute_planet_count(state, player_id: jnp.ndarray) -> jnp.ndarray:
    owner_p = state.planets[:, 1]
    is_mine_p = (owner_p == player_id.astype(jnp.float32)) & state.planet_mask
    return jnp.sum(is_mine_p.astype(jnp.float32))


def compute_production_total(state, player_id: jnp.ndarray) -> jnp.ndarray:
    owner_p = state.planets[:, 1]
    is_mine_p = (owner_p == player_id.astype(jnp.float32)) & state.planet_mask
    return jnp.sum(jnp.where(is_mine_p, state.planets[:, 6], 0.0))


def _rank_score(state, player_id: jnp.ndarray) -> jnp.ndarray:
    """Sortable score combining planet count (primary) and ship value
    (tiebreak), used only for terminal win/loss determination."""
    planet_count = compute_planet_count(state, player_id)
    ship_value = compute_ship_value(state, player_id)
    # planet_count dominates; ship_value only breaks ties between equal
    # planet counts. 1e6 gives huge headroom since ship_value is bounded
    # by total ships on a MAX_PLANETS=40 board, nowhere near 1e6.
    return planet_count * 1e6 + ship_value

def compute_idle_production(prev_state, new_state, player_id) -> jnp.ndarray:
    """Ships that appeared only because we sat on planets we already owned.
    Subtract from ship_delta so stalling while ahead is not +reward every step."""
    pid = player_id.astype(jnp.float32)
    held = (
        (prev_state.planets[:, 1] == pid)
        & (new_state.planets[:, 1] == pid)
        & prev_state.planet_mask
        & new_state.planet_mask
    )
    return jnp.sum(jnp.where(held, prev_state.planets[:, 6], 0.0))

def compute_terminal_bonus(state, player_id, num_agents, eliminated) -> jnp.ndarray:
    """
    eliminated=True  → wipe: last player with planets wins (plus early-finish bonus).
    eliminated=False → timeout: rank by planets/ships, but a much smaller pot.
    """
    all_player_ids = jnp.arange(MAX_AGENTS)
    is_active_player = all_player_ids < num_agents

    i_have_planets = compute_planet_count(state, player_id) > 0.0

    remaining = jnp.maximum(
        state.episode_steps.astype(jnp.float32) - state.step.astype(jnp.float32),
        0.0,
    )
    frac_left = remaining / jnp.maximum(state.episode_steps.astype(jnp.float32), 1.0)
    early = EARLY_WIN_COEF * frac_left

    elim_bonus = jnp.where(
        i_have_planets,
        TERMINAL_ELIMINATION_WIN_REWARD + early,
        TERMINAL_LOSS_REWARD,
    )

    scores = jax.vmap(lambda pid: _rank_score(state, pid))(all_player_ids)
    scores = jnp.where(is_active_player, scores, -jnp.inf)
    top_score = jnp.max(scores)
    is_tie = jnp.sum((scores == top_score) & is_active_player) > 1
    is_timeout_winner = (_rank_score(state, player_id) == top_score) & (~is_tie)

    timeout_bonus = jnp.where(
        is_tie,
        TERMINAL_TIE_REWARD,
        jnp.where(is_timeout_winner, TERMINAL_TIMEOUT_WIN_REWARD, TERMINAL_LOSS_REWARD),
    )
    return jnp.where(eliminated, elim_bonus, timeout_bonus)


def compute_player_reward(prev_state, new_state, player_id, num_agents, terminated, eliminated):
    ship_delta = compute_ship_value(new_state, player_id) - compute_ship_value(prev_state, player_id)
    idle_prod = compute_idle_production(prev_state, new_state, player_id)
    ship_events = ship_delta - idle_prod  # combat / captures / obstacles only

    planet_delta = compute_planet_count(new_state, player_id) - compute_planet_count(prev_state, player_id)
    prod_delta = compute_production_total(new_state, player_id) - compute_production_total(prev_state, player_id)
    captured_from_enemy = compute_planets_captured_from_enemy(prev_state, new_state, player_id, num_agents)
    capture_value_bonus = compute_capture_value_bonus(prev_state, new_state, player_id)

    shaping = (
        SHIP_VALUE_COEF * (ship_events / SHIP_VALUE_NORM)
        + PLANET_COUNT_COEF * planet_delta
        + PRODUCTION_COEF * prod_delta
        + DENIAL_COEF * captured_from_enemy
        + CAPTURE_VALUE_COEF * capture_value_bonus
        - STEP_PENALTY
    )

    terminal_bonus = jnp.where(
        terminated,
        compute_terminal_bonus(new_state, player_id, num_agents, eliminated),
        0.0,
    )
    return shaping + terminal_bonus


def compute_all_player_rewards(prev_state, new_state, num_agents, terminated, eliminated):
    all_player_ids = jnp.arange(MAX_AGENTS)
    rewards = jax.vmap(
        lambda pid: compute_player_reward(
            prev_state, new_state, pid, num_agents, terminated, eliminated
        )
    )(all_player_ids)
    is_active_player = all_player_ids < num_agents
    return jnp.where(is_active_player, rewards, 0.0)