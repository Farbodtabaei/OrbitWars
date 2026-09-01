"""
Discounted 25-step forward forecast, run ONCE per env per real step (not
per agent). No new fleet launches are simulated during the rollout — only
currently-in-flight fleets continue on their existing trajectories, and
planets/comets evolve under normal engine rules. This tells us:

  - forecast_instability: discounted signal for "this planet's ownership is
    likely to change soon" (captures/losses among CURRENT fleets + production)
  - forecast_fleet_loss_risk: discounted ship-value of fleets launched from
    a given planet that are predicted to be destroyed by an obstacle
    (planet/comet collision — fleets never collide with each other in this
    engine, so this is purely planet/comet obstruction attrition, not combat)
  - forecast_future_ownership: who owns each planet at the FORECAST_STEPS
    horizon (for a relative-ownership-style feature downstream)

The discount reflects uncertainty about what OTHER agents will do during
this window (their actions aren't simulated) — NOT uncertainty in the
physics itself, which is fully deterministic given no new launches.
"""
import jax
import jax.numpy as jnp

from training.config import FORECAST_STEPS, FORECAST_GAMMA, MAX_PLANETS, MAX_AGENTS
from engine.orbit_wars_jax import (
    process_fleet_launches, planet_production, move_fleets_and_detect_collisions,
    compute_planet_positions, sweep_fleets_with_planets, update_comet_positions,
    check_expired_comets, remove_expired_comets, resolve_combat,
)


def step_game_jit_only_with_combat_info(state):
    """
    Identical mechanics to step_game_jit_only, but also returns
    total_combat_matrix and the pre-step fleet_mask, so callers can detect
    exactly which fleet(s) died this step. No new launches are applied here —
    this function forecasts the CURRENT board's trajectory only.
    """
    fleet_mask_before = state.fleet_mask

    # from_id = -1 is process_fleet_launches's actual "no action" sentinel
    # (valid_action = from_ids >= 0). Zero-filling would be interpreted as
    # "launch from planet id 0" for every action slot — fixed below.
    no_op_actions = jnp.zeros((MAX_AGENTS, 30, 3), dtype=jnp.float32)
    no_op_actions = no_op_actions.at[:, :, 0].set(-1.0)
    state = process_fleet_launches(state, no_op_actions)

    state = planet_production(state)
    state, fleet_combat_matrix = move_fleets_and_detect_collisions(state)

    step_for_rotation = state.step
    planet_old_pos_xy = state.planets[:, 2:4]
    planet_new_pos_xy = compute_planet_positions(state, step_for_rotation)
    planets = state.planets.at[:, 2:4].set(planet_new_pos_xy)
    state = state._replace(planets=planets)

    state, planet_sweep_matrix = sweep_fleets_with_planets(state, planet_old_pos_xy, planet_new_pos_xy)
    state, comet_old_pos_xy, comet_new_pos_xy = update_comet_positions(state)
    state, comet_sweep_matrix = sweep_fleets_with_planets(state, comet_old_pos_xy, comet_new_pos_xy)

    expired_mask = check_expired_comets(state)
    state = remove_expired_comets(state, expired_mask)

    total_combat_matrix = fleet_combat_matrix | planet_sweep_matrix | comet_sweep_matrix
    state = resolve_combat(state, total_combat_matrix)
    state = state._replace(step=state.step + 1)

    return state, total_combat_matrix, fleet_mask_before


def run_discounted_forecast(state):
    """
    Returns:
      forecast_instability: (MAX_PLANETS,) float32 — discounted cumulative
        ownership-change signal per planet over the forecast window
      forecast_fleet_loss_risk: (MAX_PLANETS,) float32 — discounted ship-value
        of losses attributed to each planet's OWN currently-in-flight fleets
        (indexed by from_planet_id), reflecting "fleets I already launched
        that are predicted to be destroyed by an obstacle before arriving"
      forecast_future_ownership: (MAX_PLANETS,) float32 — raw owner id at
        the FORECAST_STEPS horizon (feed through the same relative-ownership
        one-hot encoding used for current ownership, downstream)
    """
    def scan_body(carry, t):
        s, disc_instability, disc_loss_risk = carry
        prev_owner = s.planets[:, 1]
        prev_fleet_mask = s.fleet_mask
        from_ids = s.fleets[:, 5]
        fleet_ships = s.fleets[:, 6]

        new_s, combat_matrix, _ = step_game_jit_only_with_combat_info(s)

        owner_changed = (new_s.planets[:, 1] != prev_owner).astype(jnp.float32)
        discount = FORECAST_GAMMA ** (t + 1).astype(jnp.float32)
        disc_instability = disc_instability + discount * owner_changed

        just_died = prev_fleet_mask & (~new_s.fleet_mask)
        # attribute lost ship value back to the planet the fleet launched FROM
        losses_per_planet = jax.vmap(
            lambda pid: jnp.sum(jnp.where(just_died & (from_ids == pid), fleet_ships, 0.0))
        )(s.planets[:, 0])
        disc_loss_risk = disc_loss_risk + discount * losses_per_planet

        return (new_s, disc_instability, disc_loss_risk), None

    init = (state, jnp.zeros(MAX_PLANETS), jnp.zeros(MAX_PLANETS))
    (final_state, disc_instability, disc_loss_risk), _ = jax.lax.scan(
        scan_body, init, jnp.arange(FORECAST_STEPS), length=FORECAST_STEPS
    )

    forecast_future_ownership = final_state.planets[:, 1]
    return disc_instability, disc_loss_risk, forecast_future_ownership