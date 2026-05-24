"""
Dual-Head Policy - Action Generation for Dual-Head Networks

This is the action generation layer that connects the neural network to the game.

Architecture:
- Uses jax_network.py dual-head networks (score + ship_fraction)
- Uses jax_strategic_agent.py for feature encoding
- Fully JIT-compiled with vmap for efficiency

Process:
1. Encode all valid (source, target) planet pairs into 52-feature vectors
2. Score all pairs using dual-head network → (scores, ship_fractions)
3. Select top MAX_ACTIONS pairs by score
4. Generate actions using learned ship fractions from network

Used by: jax_selfplay_trainer.py for training
"""

import jax
import jax.numpy as jnp
from jax import vmap
from functools import partial
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from jax_strategic_agent import encode_pair_features
import orbit_wars_jax as game_jax

MAX_ACTIONS = 20

# Game constants
CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0


@jax.jit
def calculate_fleet_speed(ships):
    """Fleet speed formula from competition."""
    ships = jnp.maximum(ships, 1.0)
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * jnp.power(jnp.log(ships) / jnp.log(1000.0), 1.5)
    return jnp.minimum(speed, MAX_FLEET_SPEED)


# ============================================================================
# Trajectory Validation Functions
# ============================================================================

@jax.jit
def point_to_segment_distance(p: jnp.ndarray, v: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """Minimum distance from point p to line segment v-w."""
    l2 = jnp.sum((v - w) ** 2)
    t = jnp.where(
        l2 < 1e-9,
        0.0,
        jnp.clip(jnp.dot(p - v, w - v) / l2, 0.0, 1.0)
    )
    projection = v + t * (w - v)
    return jnp.sqrt(jnp.sum((p - projection) ** 2))


@jax.jit
def check_sun_collision(source_y, source_x, angle, ships):
    """Check if a fleet launched from source at given angle would hit the sun."""
    # Calculate fleet speed based on ship count
    speed = calculate_fleet_speed(ships)

    # Start position (just outside planet radius - approximate as 3.0)
    # Use Kaggle's movement convention: Y += cos, X += sin
    start_y = source_y + 3.0 * jnp.cos(angle)
    start_x = source_x + 3.0 * jnp.sin(angle)

    # Check fixed number of steps (50 is enough to cross the board)
    num_checks = 50

    def check_step(step):
        # Position after 'step' movements (Kaggle convention: Y += cos, X += sin)
        y = start_y + speed * step * jnp.cos(angle)
        x = start_x + speed * step * jnp.sin(angle)

        # Distance from sun center
        dist_to_sun = jnp.sqrt((y - CENTER) ** 2 + (x - CENTER) ** 2)

        # Out of bounds check (if out of bounds, stop checking)
        out_of_bounds = (x < 0) | (x > BOARD_SIZE) | (y < 0) | (y > BOARD_SIZE)

        return dist_to_sun < SUN_RADIUS, out_of_bounds

    # Check multiple points along trajectory
    steps = jnp.arange(num_checks)
    hits_sun_arr, out_of_bounds_arr = vmap(check_step)(steps)

    # If any point hits sun (and hasn't gone out of bounds yet)
    hits_sun = jnp.any(hits_sun_arr & ~out_of_bounds_arr)

    return hits_sun


@jax.jit
def check_trajectory_valid(source_y, source_x, angle, ships, target_distance):
    """Check if a trajectory is valid (doesn't hit sun, stays in bounds reasonably)."""
    # 1. Check sun collision
    hits_sun = check_sun_collision(source_y, source_x, angle, ships)

    # 2. Check if trajectory would go out of bounds before reaching target
    fleet_speed = calculate_fleet_speed(ships)
    travel_time = target_distance / jnp.maximum(fleet_speed, 0.1)

    # Check fixed 50 points along the trajectory (enough to span board)
    def check_point(step):
        # Fraction of journey (0 to 1)
        fraction = step / 50.0

        # Position at this fraction of travel time
        t = fraction * travel_time
        check_y = source_y + t * fleet_speed * jnp.cos(angle)
        check_x = source_x + t * fleet_speed * jnp.sin(angle)

        # Out of bounds with small margin (allow slightly outside for edge cases)
        out = (check_x < -5.0) | (check_x > BOARD_SIZE + 5.0) | (check_y < -5.0) | (check_y > BOARD_SIZE + 5.0)

        # Only check if within travel time
        return out & (fraction <= 1.0)

    # Check if any point goes out of bounds
    steps = jnp.arange(51)  # 0 to 50 inclusive
    goes_out_of_bounds = jnp.any(jax.vmap(check_point)(steps))

    # Valid if doesn't hit sun and doesn't go out of bounds
    valid = ~hits_sun & ~goes_out_of_bounds

    return valid


@jax.jit
def is_planet_static(planet):
    """Check if planet doesn't orbit (outside rotation limit)."""
    # Planet format: [id, owner, y, x, radius, ...]
    y, x = planet[2], planet[3]
    radius = planet[4]
    dx = x - CENTER
    dy = y - CENTER
    orbital_radius = jnp.sqrt(dx * dx + dy * dy)
    return orbital_radius + radius >= ROTATION_RADIUS_LIMIT


@jax.jit
def predict_planet_position(initial_x, initial_y, angular_velocity, future_step, is_static):
    """Predict planet position at a future step.

    CRITICAL: Planets rotate from their INITIAL position, not current position!
    The game engine uses: angle = initial_angle + angular_velocity * step

    Args:
        initial_x, initial_y: Planet's initial position
        angular_velocity: Rotation speed (rad/step)
        future_step: Step number to predict for
        is_static: Whether planet is static (doesn't rotate)

    Returns:
        future_x, future_y: Predicted position
    """
    # Calculate orbital radius from INITIAL position
    dx_initial = initial_x - CENTER
    dy_initial = initial_y - CENTER
    orbital_radius = jnp.sqrt(dx_initial * dx_initial + dy_initial * dy_initial)

    # Calculate initial angle (must match game engine's convention)
    # Game engine uses atan2(delta-X, delta-Y) due to Kaggle's coordinate system
    initial_angle = jnp.arctan2(dx_initial, dy_initial)

    # Calculate angle at future step
    future_angle = initial_angle + angular_velocity * future_step

    # Calculate future position (match Kaggle's swapped polar coordinates)
    # Kaggle uses: Y = r*cos(angle), X = r*sin(angle)
    rotated_x = CENTER + orbital_radius * jnp.sin(future_angle)
    rotated_y = CENTER + orbital_radius * jnp.cos(future_angle)

    # If static, return initial position; otherwise return rotated position
    # (Static planets stay at their initial position)
    future_x = jnp.where(is_static, initial_x, rotated_x)
    future_y = jnp.where(is_static, initial_y, rotated_y)

    return future_x, future_y


@jax.jit
def calculate_interception_angle(source_planet, target_planet, initial_target, ships,
                                 angular_velocity, current_step,
                                 max_iterations=20, lookahead_steps=0, initial_source=None):
    """Calculate angle for fleet to intercept moving target.

    CRITICAL: Planets rotate from their INITIAL position, not current position!
    The game engine rotates planets using: angle = initial_angle + angular_velocity * step_for_rotation
    where step_for_rotation = max(step+1, 1) in our JAX engine.

    Timeline when launching at step N:
    1. Fleet is created and moves (1st movement)
    2. Planets rotate to position(max(N+1, 1))
    3. Step counter becomes N+1

    After K complete game steps from launch at step N:
    - We're now at step N+K
    - Fleet has moved K times
    - Planets have rotated to position(max(N+K, 1))

    So for fleet arriving after travel_time movements:
    - arrival_step_for_rotation = max(current_step + travel_time + 1, 1)

    Args:
        source_planet: Current source planet state
        target_planet: Current target planet state
        initial_target: Initial target planet state (for rotation)
        ships: Number of ships to send
        angular_velocity: Planet rotation speed
        current_step: Current game step
        max_iterations: Max iterations for convergence
        lookahead_steps: Additional look-ahead steps
        initial_source: Initial source planet state (optional, for moving sources)
    """
    # IMPORTANT: Planets are stored as [id, owner, y, x, ...] (y before x!)
    source_y = source_planet[2]
    source_x = source_planet[3]

    target_y = target_planet[2]
    target_x = target_planet[3]
    initial_target_y = initial_target[2]
    initial_target_x = initial_target[3]
    target_is_static = is_planet_static(target_planet)

    # Check if source is also moving
    source_is_static = is_planet_static(source_planet)
    # Use initial_source if provided, otherwise use current (assumes static)
    initial_source_y = source_y if initial_source is None else initial_source[2]
    initial_source_x = source_x if initial_source is None else initial_source[3]

    fleet_speed = calculate_fleet_speed(ships)

    # Calculate current distance
    dx = target_x - source_x
    dy = target_y - source_y
    distance = jnp.sqrt(dx * dx + dy * dy)

    # For STATIC targets: shoot directly at current position (no prediction needed)
    # For MOVING targets: use iterative interception
    def calculate_for_static():
        # Simple: aim at current position
        # CRITICAL: Due to Kaggle's [Y,X] storage with swapped namedtuple labels,
        # the effective convention is atan2(delta_X, delta_Y) in real coordinates
        # Our dx/dy are calculated from [Y,X] arrays, so we use atan2(dx, dy)
        angle = jnp.arctan2(dx, dy)
        return angle

    def calculate_for_moving():
        # Iterative interception using DISCRETE time steps (more accurate for game)
        # Start with simple estimate
        travel_time = distance / jnp.maximum(fleet_speed, 0.1)

        # Iteratively refine the arrival time
        # Use discrete steps since the game runs in discrete time
        def iteration_body(carry):
            t, _ = carry

            # Round to discrete steps for more accurate prediction
            discrete_steps = jnp.round(t)

            # Predict target position at discrete step
            # CRITICAL: Fleet moves THEN planets rotate
            # So if launching at step N, after K fleet movements, we're at step N+K
            # and planets have rotated to their position at step N+K
            arrival_step = current_step + discrete_steps + lookahead_steps

            future_target_x, future_target_y = predict_planet_position(
                initial_target_x, initial_target_y,
                angular_velocity, arrival_step, target_is_static
            )

            # Fleet launches from current source position
            launch_x = source_x
            launch_y = source_y

            # Recalculate distance and required time from launch point to future target
            dx_new = future_target_x - launch_x
            dy_new = future_target_y - launch_y
            distance_new = jnp.sqrt(dx_new * dx_new + dy_new * dy_new)
            new_t = distance_new / jnp.maximum(fleet_speed, 0.1)

            # Converged when discrete step stops changing
            converged = jnp.abs(jnp.round(new_t) - discrete_steps) < 0.5

            return (new_t, converged)

        # Run up to max_iterations
        def iteration_step(i, carry):
            t, converged = carry
            new_carry = jax.lax.cond(
                converged,
                lambda c: c,  # Already converged, skip
                lambda c: iteration_body(c),  # Continue iterating
                (t, converged)
            )
            return new_carry

        carry_init = (travel_time, False)  # Not converged yet
        final_time, _ = jax.lax.fori_loop(
            0, 20,  # Max iterations
            iteration_step, carry_init
        )

        # Use discrete steps for final prediction
        discrete_arrival = jnp.round(final_time)
        arrival_step = current_step + discrete_arrival + lookahead_steps

        future_x, future_y = predict_planet_position(
            initial_target_x, initial_target_y,
            angular_velocity, arrival_step, target_is_static
        )

        dx_final = future_x - source_x
        dy_final = future_y - source_y
        # CRITICAL: Due to Kaggle's [Y,X] storage with swapped namedtuple labels,
        # the effective convention is atan2(delta_X, delta_Y) in real coordinates
        # Our dx/dy are calculated from [Y,X] arrays, so we use atan2(dx, dy)
        angle = jnp.arctan2(dx_final, dy_final)

        return angle

    # Choose calculation based on whether target is static
    angle = jax.lax.cond(
        target_is_static,
        calculate_for_static,
        calculate_for_moving
    )

    # Validate trajectory (distance > 0 AND trajectory is safe)
    distance_valid = distance > 0.01
    trajectory_valid = check_trajectory_valid(source_y, source_x, angle, ships, distance)

    valid = distance_valid & trajectory_valid
    return angle, valid


@partial(jax.jit, static_argnums=(1,))
def generate_actions_from_dual_network(params, network, state, player_id):
    """
    Generate actions using dual-head network (JIT-compatible)

    Args:
        params: Network parameters
        network: Dual-head network instance
        state: Game state
        player_id: Player ID (0-3)

    Returns:
        actions: [MAX_ACTIONS, 3] array of [planet_idx_from, planet_idx_to, ships]
    """
    planets = state.planets
    planet_mask = state.planet_mask
    fleets = state.fleets
    fleet_mask = state.fleet_mask

    # Global state features
    step_norm = state.step.astype(jnp.float32) / state.episode_steps.astype(jnp.float32)
    time_remaining = 1.0 - step_norm

    def count_player_ships(pid):
        planet_ships = jnp.sum(jnp.where((planets[:, 1] == pid) & planet_mask, planets[:, 5], 0))
        fleet_ships = jnp.sum(jnp.where((fleets[:, 1] == pid) & fleet_mask, fleets[:, 6], 0))
        return planet_ships + fleet_ships

    all_player_ships = vmap(count_player_ships)(jnp.arange(4))
    my_ships = all_player_ships[player_id]
    enemy_ships = jnp.sum(all_player_ships) - my_ships

    leader_id_raw = jnp.argmax(all_player_ships)
    leader_id = jnp.where(all_player_ships[leader_id_raw] > my_ships * 1.2, leader_id_raw, -1)

    global_state = jnp.array([
        step_norm, time_remaining,
        my_ships / 1000.0, enemy_ships / 1000.0,
        (my_ships - enemy_ships) / 1000.0
    ])

    # Identify comets by checking if planet ID is in comet_planet_ids
    comet_ids = state.comet_planet_ids.flatten()  # Shape: [MAX_COMETS * 4]

    # For each planet, check if its ID matches any comet ID
    def is_not_comet(planet_id):
        # Comet IDs are typically > 100 (assigned after initial planets)
        # But safer to check the actual comet_planet_ids array
        is_comet = jnp.any(comet_ids == planet_id)
        return ~is_comet

    # Vectorized check for all planets
    not_comet_mask = jax.vmap(lambda idx: jnp.where(
        planet_mask[idx],
        is_not_comet(planets[idx, 0]),
        True
    ))(jnp.arange(len(planets)))

    # Find my planets (sources) - exclude comets
    my_planet_mask = (planets[:, 1] == player_id) & planet_mask & not_comet_mask
    my_planet_indices = jnp.where(my_planet_mask, size=10, fill_value=-1)[0]

    # Find target planets (not mine) - exclude comets
    target_mask = (planets[:, 1] != player_id) & planet_mask & not_comet_mask
    target_indices = jnp.where(target_mask, size=10, fill_value=-1)[0]

    # Score all pairs (up to 10x10=100 pairs) using DUAL HEAD
    def score_pair(src_idx, tgt_idx):
        valid = (src_idx >= 0) & (tgt_idx >= 0)

        source = planets[src_idx]
        target = planets[tgt_idx]

        # Encode features
        features = encode_pair_features(
            source, target, global_state, player_id,
            fleets, fleet_mask, leader_id
        )

        # Get score AND ship_fraction from dual-head network
        score, ship_fraction = network.apply(params, features[None, :])
        score = score[0]
        ship_fraction = ship_fraction[0]

        return (
            jnp.where(valid, score, -1e9),
            jnp.where(valid, ship_fraction, 0.5)
        )

    # Score all pairs
    scores_and_fractions = jax.vmap(
        lambda src: jax.vmap(lambda tgt: score_pair(src, tgt))(target_indices)
    )(my_planet_indices)

    scores = scores_and_fractions[0]  # [10 sources, 10 targets]
    ship_fractions = scores_and_fractions[1]  # [10 sources, 10 targets]

    # Select top MAX_ACTIONS pairs
    flat_scores = scores.flatten()
    flat_fractions = ship_fractions.flatten()
    flat_indices = jnp.argsort(-flat_scores)[:MAX_ACTIONS]

    def make_action(idx):
        flat_idx = flat_indices[idx]
        valid = flat_scores[flat_idx] > -1e8

        src_i = flat_idx // 10
        tgt_i = flat_idx % 10

        src_planet_idx = my_planet_indices[src_i]
        tgt_planet_idx = target_indices[tgt_i]

        # Get source and target planets
        source = planets[src_planet_idx]
        target = planets[tgt_planet_idx]
        initial_target = state.initial_planets[tgt_planet_idx]

        # Get ships to send using learned fraction from dual-head
        available_ships = source[5]

        # Use ship fraction from network
        fraction = flat_fractions[flat_idx]
        ships_to_send = jnp.floor(available_ships * fraction)
        ships_to_send = jnp.maximum(1.0, ships_to_send)  # At least 1
        ships_to_send = jnp.minimum(ships_to_send, available_ships)  # At most available

        # Calculate interception angle using INITIAL target position for rotation
        angle, angle_valid = calculate_interception_angle(
            source, target, initial_target, ships_to_send,
            state.angular_velocity, state.step
        )

        # Get planet ID (not index!)
        planet_id = source[0]

        # Return [planet_id, angle, ships] format expected by game engine
        return jnp.where(
            valid & angle_valid,
            jnp.array([planet_id, angle, ships_to_send], dtype=jnp.float32),
            jnp.array([-1.0, -1.0, -1.0], dtype=jnp.float32)
        )

    actions = jax.vmap(make_action)(jnp.arange(MAX_ACTIONS))
    return actions


if __name__ == "__main__":
    print("="*80)
    print("Dual-Head Policy Test")
    print("="*80)
    print()

    from jax import random
    from jax_network import StrategicNetworkDualHead
    import orbit_wars_jax as game_jax

    # Initialize network
    key = random.PRNGKey(0)
    network = StrategicNetworkDualHead(hidden_size=64)
    dummy = jnp.ones((1, 52))
    params = network.init(key, dummy)

    print("Testing dual-head policy generation...")

    # Create test game
    config = game_jax.Configuration(num_agents=2, episodeSteps=500)
    state = game_jax.init_game_state(42, config)

    # Generate actions
    actions = generate_actions_from_dual_network(params, network, state, 0)

    print(f"Actions shape: {actions.shape}")
    print(f"Expected: (20, 3)")

    # Count valid actions
    valid = jnp.sum(actions[:, 0] >= 0)
    print(f"Valid actions: {int(valid)}")

    # Show first few actions
    print("\nFirst 5 actions:")
    for i in range(min(5, int(valid))):
        from_idx, to_idx, ships = actions[i]
        print(f"  {i+1}. From planet {int(from_idx)} to planet {int(to_idx)}, ships {int(ships)}")

    # Check ship fractions are being used
    if int(valid) > 0:
        action_ships = actions[actions[:, 0] >= 0, 2]
        print(f"\nShips being sent: {[int(s) for s in action_ships[:5]]}")
        print("  (These should vary based on learned fractions, not always 100%)")

    print()
    print("="*80)
    print("Policy Features:")
    print("  • Dual-head network: score + ship_fraction")
    print("  • JIT-compiled: vmap for all operations")
    print("  • Learned allocation: ships per target")
    print("  • Reserves: keeps 5-90% based on policy")
    print("="*80)
