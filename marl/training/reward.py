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


def compute_reward_terms(prev_state, new_state, player_id, num_agents, terminated, eliminated):
    """
    The reward BROKEN DOWN into its additive contributions, each already multiplied by
    its coefficient and therefore in REWARD UNITS -- directly comparable with each
    other and summing EXACTLY to the total reward.

    This exists so the shaping terms can be logged individually. Coefficient tuning is
    otherwise blind: mean_reward alone cannot say whether PRODUCTION_COEF is doing
    anything, whether STEP_PENALTY is drowning the shaping, or whether one term
    contributes 90% of the signal while the other five are rounding error. Logging the
    raw DELTAS would not answer that either -- a delta of 3.0 at coef 0.01 and a delta
    of 0.05 at coef 2.0 look nothing alike as numbers and identical as reward. The
    contribution is the only form in which the six are commensurable.

    Returned as a dict rather than a tuple so adding a term cannot silently shift an
    unpacking, and so the keys double as the W&B series names.

    THIS IS NOW THE SINGLE DEFINITION OF THE REWARD: compute_player_reward is the sum
    of these values. A logged decomposition therefore cannot drift from the reward
    actually used, which is the failure mode that makes per-term panels worse than no
    panels at all.
    """
    ship_delta = compute_ship_value(new_state, player_id) - compute_ship_value(prev_state, player_id)
    idle_prod = compute_idle_production(prev_state, new_state, player_id)
    ship_events = ship_delta - idle_prod  # combat / captures / obstacles only

    planet_delta = compute_planet_count(new_state, player_id) - compute_planet_count(prev_state, player_id)
    prod_delta = compute_production_total(new_state, player_id) - compute_production_total(prev_state, player_id)
    captured_from_enemy = compute_planets_captured_from_enemy(prev_state, new_state, player_id, num_agents)
    capture_value_bonus = compute_capture_value_bonus(prev_state, new_state, player_id)

    terminal_bonus = jnp.where(
        terminated,
        compute_terminal_bonus(new_state, player_id, num_agents, eliminated),
        0.0,
    )

    return {
        "r_ship_events": SHIP_VALUE_COEF * (ship_events / SHIP_VALUE_NORM),
        "r_planet_count": PLANET_COUNT_COEF * planet_delta,
        "r_production": PRODUCTION_COEF * prod_delta,
        "r_denial": DENIAL_COEF * captured_from_enemy,
        "r_capture_value": CAPTURE_VALUE_COEF * capture_value_bonus,
        # Constant, but kept IN the dict (broadcast to the others' shape) rather than
        # subtracted outside it, so the terms sum to the reward with nothing left over.
        # A decomposition that does not close cannot be audited.
        "r_step_penalty": -STEP_PENALTY * jnp.ones_like(planet_delta),
        # Not one of the six shaping terms, but logged beside them because it is the
        # REST of the reward: a shaping magnitude is only interpretable against the
        # size of the outcome signal it is supposed to be shaping toward.
        "r_terminal": terminal_bonus,
    }


# Deterministic summation order. Float addition is not associative, so fixing the order
# here (instead of iterating dict insertion order) keeps the reward bit-reproducible if
# the dict is ever reordered, and keeps compute_player_reward and
# compute_all_player_rewards summing identically.
REWARD_TERM_KEYS = (
    "r_ship_events", "r_planet_count", "r_production", "r_denial",
    "r_capture_value", "r_step_penalty", "r_terminal",
)


def compute_player_reward(prev_state, new_state, player_id, num_agents, terminated, eliminated):
    terms = compute_reward_terms(
        prev_state, new_state, player_id, num_agents, terminated, eliminated
    )
    total = terms[REWARD_TERM_KEYS[0]]
    for k in REWARD_TERM_KEYS[1:]:
        total = total + terms[k]
    return total


def compute_all_player_rewards(prev_state, new_state, num_agents, terminated, eliminated):
    """Returns (rewards, terms):
      rewards — (MAX_AGENTS,) float, zero on inactive slots (unchanged behaviour).
      terms   — dict of (MAX_AGENTS,) float, EACH zeroed on inactive slots too, so a
                caller can sum over the player axis without re-masking. Diagnostic
                only; PPO consumes `rewards`.

    Masking the terms before summing is equivalent to the previous mask-the-total form:
    every term of an inactive slot is zeroed, so its sum is exactly 0.0.
    """
    all_player_ids = jnp.arange(MAX_AGENTS)
    terms = jax.vmap(
        lambda pid: compute_reward_terms(
            prev_state, new_state, pid, num_agents, terminated, eliminated
        )
    )(all_player_ids)

    is_active_player = all_player_ids < num_agents
    terms = {k: jnp.where(is_active_player, v, 0.0) for k, v in terms.items()}
    rewards = terms[REWARD_TERM_KEYS[0]]
    for k in REWARD_TERM_KEYS[1:]:
        rewards = rewards + terms[k]
    return rewards, terms