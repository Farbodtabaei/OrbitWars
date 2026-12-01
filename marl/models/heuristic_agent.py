"""Scripted baseline: every owned planet sends half its ships at the nearest
static planet it does not own. Used as a fixed opponent in tests and benchmarks."""
import jax.numpy as jnp

from training.config import CENTER, ROTATION_RADIUS_LIMIT, MAX_ACTIONS_PER_PLAYER


def agent(obs):
    """Returns (moves, moves_mask): up to MAX_ACTIONS_PER_PLAYER rows of
    [source_planet_id, angle, ships], and which rows are real."""
    player = obs["player"]
    planets = obs["planets"]
    planet_mask = obs["planet_mask"]

    dx = planets[:, 2] - CENTER
    dy = planets[:, 3] - CENTER
    orbital_r = jnp.sqrt(dx**2 + dy**2)

    static_mask = (orbital_r + planets[:, 4] >= ROTATION_RADIUS_LIMIT) & \
                  (planets[:, 1] != player) & planet_mask

    my_mask = (planets[:, 1] == player) & planet_mask & (planets[:, 5] > 0)

    x_diff = planets[:, None, 2] - planets[None, :, 2]
    y_diff = planets[:, None, 3] - planets[None, :, 3]
    dist_matrix = jnp.sqrt(x_diff**2 + y_diff**2)

    dist_matrix_masked = jnp.where(static_mask[None, :], dist_matrix, jnp.inf)
    
    closest_static_indices = jnp.argmin(dist_matrix_masked, axis=1)
    any_static = jnp.any(static_mask)

    ships_int = planets[:, 5].astype(jnp.int32)
    half_ships = ships_int // 2

    action_eligible = (half_ships >= 20) & any_static & my_mask

    target_x = planets[closest_static_indices, 2]
    target_y = planets[closest_static_indices, 3]
    
    angles = jnp.arctan2(target_y - planets[:, 3], target_x - planets[:, 2])

    all_actions = jnp.stack([planets[:, 0], angles, half_ships.astype(jnp.float32)], axis=1)

    valid_action_indices = jnp.where(action_eligible, size=MAX_ACTIONS_PER_PLAYER, fill_value=-1)[0]

    moves_arr = all_actions[valid_action_indices]
    
    moves_mask = valid_action_indices != -1

    moves_arr = jnp.where(moves_mask[:, None], moves_arr, 0.0)

    return moves_arr, moves_mask
