"""
Fully JAX/JIT-compatible pairwise (source, target) feature extraction.
Fixed shapes throughout — MAX_PLANETS=40, MAX_AGENTS=4 (2 or 4 player games
only). Now includes discounted-forecast channels (computed once per env per
step via physics/forecast.py and passed in, NOT recomputed per player).
"""
import jax
import jax.numpy as jnp

from training.config import (
    MAX_PLANETS, MAX_AGENTS, MAX_PRODUCTION, MAX_STEPS, CENTER, BOARD_SIZE,
    ROTATION_RADIUS_LIMIT, MAX_DISTANCE, NUM_OWNERSHIP_FEATURES,
    NUM_SCALAR_FEATURES, NUM_FEATURES, COMET_PROXIMITY_THRESH,
    FORECAST_GAMMA, FORECAST_STEPS,
)
from physics.physics_masking_jax import (
    predict_all_fleet_arrival_timelines, arrival_cumulative, window_bounds,
    arrivals_within,
)

# Theoretical max of forecast_instability = sum of per-step discounts (its
# per-step increment owner_changed is 0/1), so dividing by this bounds the
# channel to [0,1]. Kept in lockstep with the forecast constants.
_INSTABILITY_MAX = float(jnp.sum(FORECAST_GAMMA ** jnp.arange(1, FORECAST_STEPS + 1)))


def _relative_ownership_onehot(owner, self_player, num_agents):
    is_neutral = owner < -0.5
    owner_int = owner.astype(jnp.int32)
    rel = jnp.mod(owner_int - self_player, jnp.maximum(num_agents, 1))
    is_self = (rel == 0) & (~is_neutral)

    k_range = jnp.arange(1, MAX_AGENTS)
    opp_active = (k_range[None, :] < num_agents)
    opp_match = (rel[:, None] == k_range[None, :]) & (~is_neutral[:, None])
    opp_onehot = (opp_match & opp_active).astype(jnp.float32)

    return jnp.concatenate([
        is_self.astype(jnp.float32)[:, None],
        opp_onehot,
        is_neutral.astype(jnp.float32)[:, None],
    ], axis=-1)


def _comet_risk_on_path(state, x, y):
    comet_active = state.comet_active
    comet_paths = state.comet_paths
    comet_path_lengths = state.comet_path_lengths

    num_comets, num_sym, path_len, _ = comet_paths.shape
    flat_paths = comet_paths.reshape(num_comets, num_sym * path_len, 2)
    flat_valid = (
        jnp.arange(path_len)[None, :] < comet_path_lengths[:, :, None]
    ).reshape(num_comets, num_sym * path_len)
    flat_valid = flat_valid & comet_active[:, None]

    comet_x = flat_paths[..., 0].reshape(-1)
    comet_y = flat_paths[..., 1].reshape(-1)
    valid_flat = flat_valid.reshape(-1)

    src_x_grid = jnp.broadcast_to(x[:, None], (MAX_PLANETS, MAX_PLANETS))
    src_y_grid = jnp.broadcast_to(y[:, None], (MAX_PLANETS, MAX_PLANETS))
    tgt_x_grid = jnp.broadcast_to(x[None, :], (MAX_PLANETS, MAX_PLANETS))
    tgt_y_grid = jnp.broadcast_to(y[None, :], (MAX_PLANETS, MAX_PLANETS))

    seg_dx = tgt_x_grid - src_x_grid
    seg_dy = tgt_y_grid - src_y_grid
    seg_len_sq = jnp.maximum(seg_dx ** 2 + seg_dy ** 2, 1e-6)

    def point_min_dist(cx, cy, valid):
        px, py = cx - src_x_grid, cy - src_y_grid
        t = jnp.clip((px * seg_dx + py * seg_dy) / seg_len_sq, 0.0, 1.0)
        closest_x = src_x_grid + t * seg_dx
        closest_y = src_y_grid + t * seg_dy
        dist = jnp.hypot(cx - closest_x, cy - closest_y)
        return jnp.where(valid, dist, jnp.inf)

    all_dists = jax.vmap(point_min_dist)(comet_x, comet_y, valid_flat)
    min_dist = jnp.min(all_dists, axis=0)
    risk = jnp.where(min_dist < COMET_PROXIMITY_THRESH, 1.0 - min_dist / COMET_PROXIMITY_THRESH, 0.0)
    return jnp.clip(risk, 0.0, 1.0)


def _proxy_same_turn_intent(target_capture_value_row, dist_norm, my_source_mask, top_k=2):
    greedy_score = target_capture_value_row[None, :] / jnp.maximum(dist_norm, 1e-3)
    greedy_score = jnp.where(my_source_mask[:, None], greedy_score, -jnp.inf)
    ranks = jnp.argsort(jnp.argsort(-greedy_score, axis=1), axis=1)
    is_top_k = (ranks < top_k) & my_source_mask[:, None]
    contention_per_target = jnp.sum(is_top_k, axis=0)[None, :] - is_top_k.astype(jnp.int32)
    num_my_sources = jnp.sum(my_source_mask)
    normalizer = jnp.maximum(num_my_sources - 1, 1).astype(jnp.float32)
    return contention_per_target.astype(jnp.float32) / normalizer


def compute_pairwise_features(state, self_player: jnp.ndarray, num_agents: jnp.ndarray,
                               forecast_instability: jnp.ndarray,
                               forecast_fleet_loss_risk: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    forecast_instability, forecast_fleet_loss_risk: (MAX_PLANETS,) — outputs of
    physics.forecast.run_discounted_forecast(state), computed ONCE per env per
    step (not per player) and passed in here to avoid redundant recomputation
    across the per-agent/per-player calls to this function.

    Returns:
      features: (MAX_PLANETS, MAX_PLANETS, NUM_FEATURES) float32
      valid_mask: (MAX_PLANETS, MAX_PLANETS) bool
    """
    planets = state.planets
    planet_mask = state.planet_mask

    owner = planets[:, 1]
    x, y = planets[:, 2], planets[:, 3]
    ships = planets[:, 5]
    production = planets[:, 6]

    is_mine = (owner == self_player.astype(jnp.float32)) & planet_mask
    is_neutral = (owner < -0.5) & planet_mask
    is_enemy = planet_mask & (~is_mine) & (~is_neutral)

    total_planets = jnp.maximum(jnp.sum(planet_mask), 1).astype(jnp.float32)
    my_planets_normalized = jnp.sum(is_mine).astype(jnp.float32) / total_planets
    enemy_planets_normalized = jnp.sum(is_enemy).astype(jnp.float32) / total_planets
    time_remaining = (MAX_STEPS - state.step).astype(jnp.float32) / MAX_STEPS
    total_enemy_ships = jnp.sum(jnp.where(is_enemy, ships, 0.0))
    total_neutral_ships = jnp.sum(jnp.where(is_neutral, ships, 0.0))
    total_contestable_ships = total_enemy_ships + total_neutral_ships

    # Time-resolved arrival timelines. Source-side threat signals use a NEAR-TERM
    # sum ("am I about to be hit"), while every target-side signal below is
    # windowed around THAT (source, target) pair's own ETA, so the network can
    # finally distinguish "an allied fleet lands just before mine" from "an
    # allied fleet lands 80 steps after mine" — a distinction the old horizon-wide
    # sums destroyed before the policy ever saw it.
    friendly_timeline, enemy_timeline = predict_all_fleet_arrival_timelines(state, self_player)
    friendly_near = arrivals_within(friendly_timeline)   # (MAX_PLANETS,)
    enemy_near = arrivals_within(enemy_timeline)          # (MAX_PLANETS,)
    friendly_cum = arrival_cumulative(friendly_timeline)  # (MAX_PLANETS, HORIZON+2)
    enemy_cum = arrival_cumulative(enemy_timeline)

    src_x, src_y = x[:, None], y[:, None]
    tgt_x, tgt_y = x[None, :], y[None, :]
    matrix_dist = jnp.hypot(tgt_x - src_x, tgt_y - src_y)
    matrix_dist_norm = matrix_dist / MAX_DISTANCE

    src_ships = ships[:, None]
    f_ships_to_send = src_ships // 2
    clamped_ships = jnp.maximum(f_ships_to_send, 2.0)
    matrix_speed = 1.0 + 5.0 * (jnp.log(clamped_ships) / jnp.log(1000.0)) ** 1.5
    matrix_travel_steps = matrix_dist / matrix_speed
    matrix_travel_time_norm = jnp.clip(matrix_travel_steps / 50.0, 0.0, 1.0)

    # Per-pair windowed arrivals at the TARGET, centred on this pair's own ETA.
    # Gathered from the prefix sums so this stays a (MAX_PLANETS, MAX_PLANETS)
    # pair of gathers rather than a (source, target, step) tensor.
    win_lo, win_hi = window_bounds(matrix_travel_steps)          # (P, P) each
    tgt_axis = jnp.broadcast_to(jnp.arange(MAX_PLANETS)[None, :], (MAX_PLANETS, MAX_PLANETS))
    friendly_at_eta = friendly_cum[tgt_axis, win_hi] - friendly_cum[tgt_axis, win_lo]
    enemy_at_eta = enemy_cum[tgt_axis, win_hi] - enemy_cum[tgt_axis, win_lo]

    tgt_prod = production[None, :]
    tgt_ships_row = ships[None, :]
    growth_while_flying = matrix_travel_steps * tgt_prod

    is_my_planet_row = jnp.broadcast_to(is_mine[None, :], (MAX_PLANETS, MAX_PLANETS))
    is_enemy_planet_row = jnp.broadcast_to(is_enemy[None, :], (MAX_PLANETS, MAX_PLANETS))
    is_neutral_planet_row = jnp.broadcast_to(is_neutral[None, :], (MAX_PLANETS, MAX_PLANETS))

    simulated_target_garrison = jnp.where(
        is_my_planet_row | is_enemy_planet_row, tgt_ships_row + growth_while_flying, tgt_ships_row,
    )

    # tanh-squash the log ship ratio (raw range ~±7) into [-1, 1] so it no
    # longer dominates the trunk's first layer / max-pool over its ~[0,1] peers.
    matrix_safe_ship_ratio = jnp.tanh(
        jnp.log((src_ships + 1.0) / (simulated_target_garrison + 1.0))
    )
    # ratio of source/target production is in [0, MAX_PRODUCTION]; /MAX_PRODUCTION -> [0,1].
    matrix_production_ratio = (production[:, None] / jnp.maximum(tgt_prod, 1.0)) / MAX_PRODUCTION

    net_enemy_threat_tgt = jnp.maximum(enemy_at_eta - friendly_at_eta, 0.0)
    target_defensibility = jnp.where(
        (tgt_ships_row + net_enemy_threat_tgt) > 0,
        tgt_ships_row / jnp.maximum(tgt_ships_row + net_enemy_threat_tgt, 1e-3), 0.5,
    )
    target_threat = jnp.minimum(net_enemy_threat_tgt / (tgt_ships_row + 1.0), 1.0)
    # tgt_prod/(ships+1) is in [0, MAX_PRODUCTION]; /MAX_PRODUCTION -> [0,1].
    target_capture_value = (tgt_prod / jnp.maximum(tgt_ships_row + 1.0, 1.0)) / MAX_PRODUCTION
    target_ships_abs = jnp.minimum(tgt_ships_row / 500.0, 1.0)

    # FIXED: bounded by total contestable (enemy+neutral) ships, not enemy-only
    matrix_global_share = jnp.where(
        is_neutral_planet_row, tgt_ships_row / jnp.maximum(total_contestable_ships, 1.0), 0.0
    )

    dx_p, dy_p = x - CENTER, y - CENTER
    pr = jnp.hypot(dx_p, dy_p)
    is_static_planet = ((pr + planets[:, 4]) >= ROTATION_RADIUS_LIMIT) & planet_mask
    matrix_uncertainty = jnp.clip(jnp.where(
        jnp.broadcast_to(is_static_planet[None, :], (MAX_PLANETS, MAX_PLANETS)),
        0.0, (state.angular_velocity * matrix_travel_steps) / jnp.pi,
    ), 0.0, 1.0)

    # Static/orbiting flag on both axes. matrix_uncertainty above gates on the
    # same predicate, but target-side only and confounded with travel time.
    static_f = is_static_planet.astype(jnp.float32)
    source_is_static = jnp.broadcast_to(static_f[:, None], (MAX_PLANETS, MAX_PLANETS))
    target_is_static = jnp.broadcast_to(static_f[None, :], (MAX_PLANETS, MAX_PLANETS))

    source_ships_abs = jnp.minimum(src_ships / 500.0, 1.0)
    net_enemy_threat_src = jnp.maximum(enemy_near[:, None] - friendly_near[:, None], 0.0)
    source_threat = jnp.minimum(net_enemy_threat_src / (src_ships + 1.0), 1.0)
    source_support = 0.7 * jnp.minimum(src_ships / 200.0, 1.0) + 0.3 * (production[:, None] / MAX_PRODUCTION)

    all_dist = jnp.hypot(x[:, None] - x[None, :], y[:, None] - y[None, :])
    nearby = (all_dist <= 30.0) & (~jnp.eye(MAX_PLANETS, dtype=bool)) & planet_mask[None, :]
    my_ships_bcast = jnp.where(is_mine, ships, 0.0)[None, :]
    enemy_ships_bcast = jnp.where(is_enemy, ships, 0.0)[None, :]
    total_ships_bcast = jnp.where(planet_mask, ships, 0.0)[None, :]
    local_friendly = jnp.sum(jnp.where(nearby, my_ships_bcast, 0.0), axis=1)
    local_enemy = jnp.sum(jnp.where(nearby, enemy_ships_bcast, 0.0), axis=1)
    local_total = jnp.sum(jnp.where(nearby, total_ships_bcast, 0.0), axis=1)
    source_local_balance = jnp.where(local_total > 0, (local_friendly - local_enemy) / jnp.maximum(local_total, 1.0), 0.0)

    total_friendly_pressure = local_friendly[None, :] + friendly_at_eta
    total_enemy_pressure = local_enemy[None, :] + enemy_at_eta
    total_pressure = total_friendly_pressure + total_enemy_pressure
    target_local_balance = jnp.where(
        total_pressure > 0, (total_friendly_pressure - total_enemy_pressure) / jnp.maximum(total_pressure, 1e-3), 0.0
    )

    friendly_inc_norm = jnp.minimum(friendly_at_eta / 200.0, 1.0)

    target_holdability = jnp.where(
        is_my_planet_row,
        jnp.maximum(tgt_ships_row, 0.0) / jnp.maximum(tgt_ships_row + net_enemy_threat_tgt + 1.0, 1e-3), 0.0,
    )
    ship_deficit = net_enemy_threat_tgt - tgt_ships_row
    reinforcement_value = jnp.where(is_my_planet_row & (ship_deficit > 0), jnp.minimum(ship_deficit / 200.0, 1.0), 0.0)

    matrix_fleet_advantage = jnp.where(
        is_my_planet_row,
        (f_ships_to_send + tgt_ships_row - net_enemy_threat_tgt) / jnp.maximum(f_ships_to_send + tgt_ships_row + net_enemy_threat_tgt, 1.0),
        (f_ships_to_send - simulated_target_garrison) / jnp.maximum(f_ships_to_send + simulated_target_garrison, 1.0),
    )

    source_loss_risk_col = jnp.where((src_ships[:, 0] + friendly_near - enemy_near) <= 0, 1.0, -1.0)

    comet_risk = _comet_risk_on_path(state, x, y)
    same_turn_intent = _proxy_same_turn_intent(target_capture_value[0], matrix_dist_norm, is_mine)

    # NEW: forecast channels. instability is a target-side property (row of
    # future signal per potential target); fleet_loss_risk is a source-side
    # property (my own fleets launched from here, predicted attrition).
    matrix_dist_rank_norm = jnp.argsort(jnp.argsort(matrix_dist, axis=1), axis=1).astype(jnp.float32) / jnp.maximum(1.0, MAX_PLANETS - 1)
    forecast_instability_row = jnp.broadcast_to(
        jnp.clip(forecast_instability[None, :] / _INSTABILITY_MAX, 0.0, 1.0),
        (MAX_PLANETS, MAX_PLANETS),
    )
    forecast_loss_risk_col = jnp.broadcast_to(
        jnp.minimum(forecast_fleet_loss_risk[:, None] / 200.0, 1.0), (MAX_PLANETS, MAX_PLANETS)
    )

    ownership_onehot = _relative_ownership_onehot(owner, self_player, num_agents)
    ownership_onehot_bcast = jnp.broadcast_to(
        ownership_onehot[None, :, :], (MAX_PLANETS, MAX_PLANETS, NUM_OWNERSHIP_FEATURES)
    )

    def bcast(v):
        return jnp.broadcast_to(v, (MAX_PLANETS, MAX_PLANETS))

    scalar_features = jnp.stack([
        bcast(source_support), bcast(source_threat), bcast(source_ships_abs),
        bcast(target_capture_value), bcast(target_defensibility), bcast(target_threat),
        bcast(target_ships_abs), matrix_global_share, matrix_safe_ship_ratio,
        matrix_production_ratio, matrix_fleet_advantage, matrix_dist_norm,
        matrix_travel_time_norm, matrix_uncertainty, bcast(friendly_inc_norm),
        matrix_dist_rank_norm, bcast(target_local_balance),
        bcast(jnp.asarray(my_planets_normalized)), bcast(jnp.asarray(enemy_planets_normalized)),
        bcast(jnp.asarray(time_remaining)), bcast(source_loss_risk_col[:, None]),
        bcast(source_local_balance[:, None]), target_holdability, reinforcement_value,
        comet_risk, same_turn_intent,
        forecast_instability_row, forecast_loss_risk_col,   # channels 26, 27
        source_is_static, target_is_static,                 # NEW: channels 28, 29
    ], axis=-1)

    assert scalar_features.shape[-1] == NUM_SCALAR_FEATURES, \
        f"scalar feature count mismatch: got {scalar_features.shape[-1]}, expected {NUM_SCALAR_FEATURES}"

    features = jnp.concatenate([scalar_features, ownership_onehot_bcast], axis=-1)
    valid_mask = is_mine[:, None] & planet_mask[None, :] & (~jnp.eye(MAX_PLANETS, dtype=bool))

    return features.astype(jnp.float32), valid_mask