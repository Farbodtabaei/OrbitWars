"""Credit attribution: which source planet delivered which ships where.

The engine discards the fleet/planet collision matrix, and it deliberately does
not know about rewards. So this module re-composes the engine's OWN primitives in
the engine's order to recover the arrival matrix, exactly as physics/forecast.py
already does for its forecast rollout. No physics is reimplemented here — only
the call order — and test_step_equivalence in tests/attribution_test.py asserts
the recomposed step is bit-identical to step_game so the order cannot drift.
"""
import jax
import jax.numpy as jnp

from engine.orbit_wars_jax import (
    COMET_SPAWN_STEPS, spawn_comet, process_fleet_launches, planet_production,
    move_fleets_and_detect_collisions, compute_planet_positions,
    sweep_fleets_with_planets, update_comet_positions, check_expired_comets,
    remove_expired_comets, resolve_combat, check_termination,
)


def step_with_arrivals(state, actions, rng_key):
    """step_game, plus the arrival attribution the engine throws away.

    Returns (new_state, rewards, terminated, arrivals) where arrivals is
      arrival_matrix: (MAX_PLANETS, MAX_FLEETS) bool — fleet f reached planet p
      arrival_fleets: (MAX_FLEETS, ...) the fleet rows at the moment of arrival
    Sweep matrices (planet/comet destroying a fleet in flight) are NOT arrivals
    and are excluded; they reach the reward only as ship-value losses.
    """
    is_comet_turn = jnp.any(COMET_SPAWN_STEPS == state.step + 1)
    state = jax.lax.cond(
        is_comet_turn, lambda s: spawn_comet(s, rng_key), lambda s: s, state
    )

    state = process_fleet_launches(state, actions)
    state = planet_production(state)
    state, fleet_combat_matrix = move_fleets_and_detect_collisions(state)

    # Movement rewrites cols 2:4 only, so owner/from_planet_id/ships are intact,
    # and fleet_combat_matrix already ANDs the pre-removal fleet_mask.
    arrivals = (fleet_combat_matrix, state.fleets)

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
    terminated, rewards = check_termination(state)
    return state, rewards, terminated, arrivals


def source_slot_onehot(from_ids, planets, planet_mask) -> jnp.ndarray:
    """(N, MAX_PLANETS) one-hot of the slot holding each fleet's source planet.

    from_planet_id is an engine planet ID, not a slot: comets take IDs past the
    initial planets (up to 45 seen) while sitting in lower slots, so indexing slots by
    ID dropped or misrouted comet-launched fleets.
    """
    return ((from_ids[:, None] == planets[None, :, 0]) & planet_mask[None, :]).astype(jnp.float32)


def delivered_ships_matrix(arrivals, player_id: jnp.ndarray, planets, planet_mask) -> jnp.ndarray:
    """(MAX_PLANETS, MAX_PLANETS) — ships player_id delivered to target t from
    source planet s this step, indexed [target, source].

    Keyed on the fleet's own owner, not the source planet's current owner, so a
    source captured mid-flight still credits the player who actually launched.
    """
    arrival_matrix, fleets = arrivals
    owner_f = fleets[:, 1]
    ships_f = fleets[:, 6]

    mine_f = (owner_f == player_id.astype(jnp.float32)).astype(jnp.float32)
    # (target, fleet): ships this fleet of mine delivered to that target
    contrib = arrival_matrix.astype(jnp.float32) * (mine_f * ships_f)[None, :]
    return contrib @ source_slot_onehot(fleets[:, 5], planets, planet_mask)


def capture_credit_fractions(delivered: jnp.ndarray, eligible_source: jnp.ndarray):
    """Split each target's credit across the sources that delivered ships to it.

    delivered: (target, source) ships delivered, from delivered_ships_matrix
    eligible_source: (MAX_PLANETS,) bool — sources allowed to hold credit
      (the player still owns them, so they still have a value trace to pay into)

    Returns:
      frac: (target, source) — rows sum to 1 over eligible sources, or to 0 if
        no eligible source delivered anything to that target
      unattributable: (target,) bool — True where frac's row sums to 0, so the
        caller must route that target's reward to the shared bucket instead.
        This is what keeps the decomposition closed rather than leaking.
    """
    w = delivered * eligible_source[None, :].astype(jnp.float32)
    row_sum = jnp.sum(w, axis=1)
    unattributable = row_sum <= 0.0
    frac = jnp.where(unattributable[:, None], 0.0, w / jnp.maximum(row_sum, 1e-8)[:, None])
    return frac, unattributable


def scatter_to_sources(per_target_value: jnp.ndarray, frac: jnp.ndarray,
                        unattributable: jnp.ndarray):
    """Distribute a per-target reward onto the sources that earned it.

    Returns (per_source, shared_remainder) with
      sum(per_source) + shared_remainder == sum(per_target_value)
    exactly, which is the invariant the closure test checks.
    """
    attributable = jnp.where(unattributable, 0.0, per_target_value)
    per_source = jnp.sum(frac * attributable[:, None], axis=0)
    shared_remainder = jnp.sum(jnp.where(unattributable, per_target_value, 0.0))
    return per_source, shared_remainder
