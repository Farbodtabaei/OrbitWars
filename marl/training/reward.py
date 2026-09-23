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
    PRODUCTION_COEF, PRODUCTION_RATE_COEF, STEP_PENALTY, TERMINAL_TIMEOUT_MARGIN_POT,
    TIMEOUT_PRODUCTION_WEIGHT,
    TERMINAL_ELIMINATION_WIN_REWARD, EARLY_WIN_COEF, DENIAL_COEF, CAPTURE_VALUE_COEF
)
from training.attribution import (
    delivered_ships_matrix, capture_credit_fractions, scatter_to_sources, source_slot_onehot,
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


def compute_planets_lost_to_enemy(prev_state, new_state, player_id: jnp.ndarray,
                                   num_agents: jnp.ndarray) -> jnp.ndarray:
    """Exact mirror of compute_planets_captured_from_enemy, from the loser's side.

    Without this, r_denial pays on capture and charges nothing on loss, so trading
    the same planet back and forth nets both players DENIAL_COEF per round trip
    forever. That is a farm, not a strategy, and it is what the flat planets_held
    curve against a rising reward was measuring.
    """
    prev_owner = prev_state.planets[:, 1]
    new_owner = new_state.planets[:, 1]
    pid = player_id.astype(jnp.float32)

    was_mine = (prev_owner == pid) & prev_state.planet_mask
    is_now_other_active_player = (
        (new_owner != pid) & (new_owner >= 0) & (new_owner < num_agents.astype(jnp.float32))
    )

    lost_to_enemy = was_mine & is_now_other_active_player & new_state.planet_mask
    return jnp.sum(lost_to_enemy.astype(jnp.float32))


def compute_planet_count(state, player_id: jnp.ndarray) -> jnp.ndarray:
    owner_p = state.planets[:, 1]
    is_mine_p = (owner_p == player_id.astype(jnp.float32)) & state.planet_mask
    return jnp.sum(is_mine_p.astype(jnp.float32))


def compute_production_total(state, player_id: jnp.ndarray) -> jnp.ndarray:
    owner_p = state.planets[:, 1]
    is_mine_p = (owner_p == player_id.astype(jnp.float32)) & state.planet_mask
    return jnp.sum(jnp.where(is_mine_p, state.planets[:, 6], 0.0))


def _zero_sum_share(values, player_id, is_active_player, n_active):
    """Map a per-player quantity to a zero-sum share in [-1, 1]: +1 owning it all,
    0 at an even split, -1 holding none."""
    values = jnp.where(is_active_player, values, 0.0)
    total = jnp.sum(values)
    even = 1.0 / n_active
    share = jnp.where(total > 0.0, values[player_id] / jnp.maximum(total, 1e-6), even)
    return (share - even) / jnp.maximum(1.0 - even, 1e-6)


def _dominance_margin(state, player_id: jnp.ndarray, num_agents: jnp.ndarray) -> jnp.ndarray:
    """Zero-sum timeout margin in [-1, 1], weighted toward PRODUCTION.

    Ships alone (the game's literal scoring rule) is hoardable: production mints
    ships every step for free and combat destroys them on both sides, so the
    cheapest way to hold ship share is to never fight. Training purely on it
    produced exactly that -- ships 15x while territory and production sat flat.

    Production cannot be hoarded. It only grows by taking planets, which is the
    behaviour that actually wins, and it is what predicts the final ship count
    anyway. Ships keep a minority weight so the real rule is still represented.
    """
    all_player_ids = jnp.arange(MAX_AGENTS)
    is_active_player = all_player_ids < num_agents
    n_active = jnp.maximum(jnp.sum(is_active_player.astype(jnp.float32)), 1.0)

    prod = jax.vmap(lambda pid: compute_production_total(state, pid))(all_player_ids)
    ships = jax.vmap(lambda pid: compute_ship_value(state, pid))(all_player_ids)

    prod_margin = _zero_sum_share(prod, player_id, is_active_player, n_active)
    ship_margin = _zero_sum_share(ships, player_id, is_active_player, n_active)
    return TIMEOUT_PRODUCTION_WEIGHT * prod_margin + (1.0 - TIMEOUT_PRODUCTION_WEIGHT) * ship_margin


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
    eliminated=False → timeout: the game's own scoring rule, scaled by the margin.
    """
    i_have_planets = compute_planet_count(state, player_id) > 0.0

    remaining = jnp.maximum(
        state.episode_steps.astype(jnp.float32) - state.step.astype(jnp.float32),
        0.0,
    )
    frac_left = remaining / jnp.maximum(state.episode_steps.astype(jnp.float32), 1.0)
    early = EARLY_WIN_COEF * frac_left

    # Zero-sum in 2p: the loser pays exactly what the winner is paid. The old flat
    # -10 against a +45..95 win made the elimination branch net POSITIVE, so in
    # self-play both copies gained from a wipe happening at all, whoever won. It also
    # made a blowout timeout (-30) hurt more than being eliminated (-10), which pays
    # a losing agent to throw the game. With >2 players each loser pays the full
    # amount, so the branch is only exactly zero-sum at NUM_AGENTS_PER_GAME=2.
    elim_value = TERMINAL_ELIMINATION_WIN_REWARD + early
    elim_bonus = jnp.where(i_have_planets, elim_value, -elim_value)

    # Continuous in the margin, so ending one planet further ahead is always worth
    # something. An exact tie scores 0 with no special case.
    timeout_bonus = TERMINAL_TIMEOUT_MARGIN_POT * _dominance_margin(
        state, player_id, num_agents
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
    lost_to_enemy = compute_planets_lost_to_enemy(prev_state, new_state, player_id, num_agents)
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
        # Rent on production held, every step. See config.PRODUCTION_RATE_COEF.
        "r_production_rate": PRODUCTION_RATE_COEF * compute_production_total(new_state, player_id),
        "r_denial": DENIAL_COEF * (captured_from_enemy - lost_to_enemy),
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
    "r_ship_events", "r_planet_count", "r_production", "r_production_rate", "r_denial",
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


# ============================================================
# PER-PLANET ATTRIBUTION
# ============================================================
# One rule decides where every quantity lands:
#   - a NEWLY GAINED planet's quantities go to the source planets whose fleets
#     took it, split by ships delivered (so massing shares the credit)
#   - a HELD or LOST planet's quantities go to that planet itself
#   - a FLEET's quantities go to its from_planet_id
# Every destination is therefore a planet the player owned at prev_state, which
# is exactly the agent set that acted this step. Anything with no valid
# destination goes to `shared_remainder` rather than being dropped, which is what
# makes the decomposition closed and auditable.


def _equal_split(value, mask):
    """Split a scalar equally over mask. Returns (per_planet, leftover) with
    sum(per_planet) + leftover == value even when mask is empty."""
    n = jnp.sum(mask.astype(jnp.float32))
    has = n > 0
    per = jnp.where(mask, jnp.where(has, value / jnp.maximum(n, 1.0), 0.0), 0.0)
    return per, jnp.where(has, 0.0, value)


def _fleet_ships_by_source(state, player_id, planet_state):
    """(MAX_PLANETS,) ships the player has in flight, grouped by launching planet.
    planet_state supplies the ID->slot table, so both ends of a delta use the same one."""
    pid = player_id.astype(jnp.float32)
    mine_f = (state.fleets[:, 1] == pid) & state.fleet_mask
    ships = jnp.where(mine_f, state.fleets[:, 6], 0.0)
    return ships @ source_slot_onehot(state.fleets[:, 5], planet_state.planets, planet_state.planet_mask)


def compute_per_planet_reward_terms(prev_state, new_state, player_id, num_agents,
                                     terminated, eliminated, arrivals):
    """Per-planet decomposition of compute_reward_terms.

    Returns (terms, shared_remainder):
      terms — dict of (MAX_PLANETS,) arrays, same keys as compute_reward_terms
      shared_remainder — scalar holding reward that had no attributable planet

    Closure invariant (checked in tests/per_planet_reward_test.py): for every key,
    summing over planets and adding shared_remainder reproduces compute_reward_terms
    exactly.
    """
    pid = player_id.astype(jnp.float32)
    prev_owner, new_owner = prev_state.planets[:, 1], new_state.planets[:, 1]
    mine_prev = (prev_owner == pid) & prev_state.planet_mask
    mine_new = (new_owner == pid) & new_state.planet_mask

    gained = (~mine_prev) & mine_new
    lost = mine_prev & (~mine_new)
    held = mine_prev & mine_new

    # Sources may only hold credit if the player still owns them, so the reward
    # lands on a planet that still has a live value trace to pay into.
    delivered = delivered_ships_matrix(arrivals, player_id, prev_state.planets, prev_state.planet_mask)
    frac, unattr = capture_credit_fractions(delivered, held)

    def to_sources(per_target):
        return scatter_to_sources(per_target, frac, unattr)

    remainder = jnp.float32(0.0)

    # --- r_planet_count: +1 per capture to its sources, -1 to each planet lost
    gain_src, rem = to_sources(gained.astype(jnp.float32))
    remainder += PLANET_COUNT_COEF * rem
    r_planet_count = PLANET_COUNT_COEF * (gain_src - lost.astype(jnp.float32))

    # --- r_production: production arrives and departs with the planet
    prod_prev, prod_new = prev_state.planets[:, 6], new_state.planets[:, 6]
    prod_src, rem = to_sources(jnp.where(gained, prod_new, 0.0))
    remainder += PRODUCTION_COEF * rem
    r_production = PRODUCTION_COEF * (
        prod_src
        - jnp.where(lost, prod_prev, 0.0)
        + jnp.where(held, prod_new - prod_prev, 0.0)
    )

    # --- r_production_rate: each planet we hold at step end is paid its own
    # production. Exactly attributable, so no scatter and no remainder.
    r_production_rate = PRODUCTION_RATE_COEF * jnp.where(mine_new, prod_new, 0.0)

    # --- r_denial: territory taken from a live rival, MINUS territory handed to one.
    # The loss books straight to the planet that fell, exactly as r_planet_count's
    # `- lost` does, so it needs no scatter and leaves no remainder.
    n_agents_f = num_agents.astype(jnp.float32)
    was_enemy = (prev_owner != pid) & (prev_owner >= 0) & (prev_owner < n_agents_f)
    captured_from_enemy = was_enemy & mine_new & new_state.planet_mask
    now_enemy = (new_owner != pid) & (new_owner >= 0) & (new_owner < n_agents_f)
    lost_to_enemy = mine_prev & now_enemy & new_state.planet_mask
    denial_src, rem = to_sources(captured_from_enemy.astype(jnp.float32))
    remainder += DENIAL_COEF * rem
    r_denial = DENIAL_COEF * (denial_src - lost_to_enemy.astype(jnp.float32))

    # --- r_capture_value: size-weighted, on the target's PRE-capture stats
    captured_value = prev_state.planets[:, 5] + 10.0 * prod_prev
    cv_src, rem = to_sources(jnp.where(gained, captured_value, 0.0))
    remainder += CAPTURE_VALUE_COEF * rem
    r_capture_value = CAPTURE_VALUE_COEF * cv_src

    # --- r_ship_events: planet garrisons regroup per planet, fleets per source.
    # Booking a fleet's ships to its launching planet is what keeps a launch
    # reward-neutral per planet, exactly as it is reward-neutral for the team.
    ships_prev, ships_new = prev_state.planets[:, 5], new_state.planets[:, 5]
    gained_ships_src, rem = to_sources(jnp.where(gained, ships_new, 0.0))
    planet_ship_delta = (
        gained_ships_src
        - jnp.where(lost, ships_prev, 0.0)
        + jnp.where(held, ships_new - ships_prev, 0.0)
    )
    fleet_ship_delta = (
        _fleet_ships_by_source(new_state, player_id, prev_state)
        - _fleet_ships_by_source(prev_state, player_id, prev_state)
    )
    idle_prod = jnp.where(held, prod_prev, 0.0)
    ship_events = planet_ship_delta + fleet_ship_delta - idle_prod
    remainder += SHIP_VALUE_COEF * rem / SHIP_VALUE_NORM
    r_ship_events = SHIP_VALUE_COEF * (ship_events / SHIP_VALUE_NORM)

    # --- r_step_penalty: SHARED across owned planets, so it closes like every other
    # term. Charging each planet in full made the clock scale with territory: holding
    # one more planet cost 0.003/step (0.3 discounted at gamma=0.99) against the 0.65
    # for taking it, and losing a planet refunded that stream.
    r_step_penalty, sp_rem = _equal_split(-STEP_PENALTY, mine_prev)
    remainder += sp_rem

    # --- r_terminal: the value comes from the shared definition, only the
    # attribution differs by branch.
    bonus = jnp.where(
        terminated,
        compute_terminal_bonus(new_state, player_id, num_agents, eliminated),
        0.0,
    )
    i_have_planets = jnp.sum(mine_new.astype(jnp.float32)) > 0.0

    # elimination win -> the source planets whose fleets took the final enemy
    # planet(s). Splits across simultaneous finishing captures, then across the
    # sources of each, so massing on the last planet shares the pot.
    n_final = jnp.sum(captured_from_enemy.astype(jnp.float32))
    win_per_target = jnp.where(
        captured_from_enemy, bonus / jnp.maximum(n_final, 1.0), 0.0
    )
    win_src, win_rem = to_sources(win_per_target)
    # No finishing capture of ours this step (e.g. a third player landed the
    # blow): fall back to an equal split over the planets we still hold.
    win_fallback, win_fb_rem = _equal_split(bonus, held)
    has_final = n_final > 0.0
    elim_win_per = jnp.where(has_final, win_src, win_fallback)
    elim_win_rem = jnp.where(has_final, win_rem, win_fb_rem)

    # elimination loss -> the planets that fell on this very step, booked at the
    # last timestep they were still ours.
    elim_loss_per, elim_loss_rem = _equal_split(bonus, lost)
    # timeout -> equal split over held planets. Deliberately NOT proportional to each
    # planet's ships: the pot is signed, so a proportional split would hand a losing
    # player's biggest garrison the biggest penalty, which is backwards.
    timeout_per, timeout_rem = _equal_split(bonus, held)

    elim_per = jnp.where(i_have_planets, elim_win_per, elim_loss_per)
    elim_rem = jnp.where(i_have_planets, elim_win_rem, elim_loss_rem)
    r_terminal = jnp.where(eliminated, elim_per, timeout_per)
    remainder += jnp.where(eliminated, elim_rem, timeout_rem)

    terms = {
        "r_ship_events": r_ship_events,
        "r_planet_count": r_planet_count,
        "r_production": r_production,
        "r_production_rate": r_production_rate,
        "r_denial": r_denial,
        "r_capture_value": r_capture_value,
        "r_step_penalty": r_step_penalty,
        "r_terminal": r_terminal,
    }
    return terms, remainder


def compute_per_planet_reward(prev_state, new_state, player_id, num_agents,
                               terminated, eliminated, arrivals):
    """(MAX_PLANETS,) per-planet reward, plus the unattributable scalar."""
    terms, remainder = compute_per_planet_reward_terms(
        prev_state, new_state, player_id, num_agents, terminated, eliminated, arrivals
    )
    total = terms[REWARD_TERM_KEYS[0]]
    for k in REWARD_TERM_KEYS[1:]:
        total = total + terms[k]
    return total, remainder


def compute_all_players_per_planet_rewards(prev_state, new_state, num_agents,
                                            terminated, eliminated, arrivals):
    """(MAX_AGENTS, MAX_PLANETS) per-planet rewards and (MAX_AGENTS,) remainders,
    zeroed on inactive player slots.

    The remainder is already FOLDED INTO per_planet, split equally over the
    planets the player owned at prev_state, so the per-planet rewards sum to the
    team reward. It is
    returned as well purely so the unattributable fraction can be logged — if it
    grows, the attribution is losing its grip and that should be visible.
    """
    all_player_ids = jnp.arange(MAX_AGENTS)

    def one_player(pid):
        total, rem = compute_per_planet_reward(
            prev_state, new_state, pid, num_agents, terminated, eliminated, arrivals
        )
        mine_prev = (
            prev_state.planets[:, 1] == pid.astype(jnp.float32)
        ) & prev_state.planet_mask
        share, _ = _equal_split(rem, mine_prev)
        return total + share, rem

    per_planet, remainder = jax.vmap(one_player)(all_player_ids)
    is_active_player = all_player_ids < num_agents
    per_planet = jnp.where(is_active_player[:, None], per_planet, 0.0)
    remainder = jnp.where(is_active_player, remainder, 0.0)
    return per_planet, remainder