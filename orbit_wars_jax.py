"""JAX implementation of Orbit Wars game engine.

This is a pure functional implementation compatible with JAX JIT compilation.
All operations use JAX arrays and are differentiable where applicable.
"""

import jax
import jax.numpy as jnp
from jax import random
from typing import NamedTuple, Tuple, Dict, List
import json
from pathlib import Path

# Constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1
PLANET_CLEARANCE = 7
MIN_PLANET_GROUPS = 5
MAX_PLANET_GROUPS = 10
MIN_STATIC_GROUPS = 3
COMET_SPAWN_STEPS = jnp.array([50, 150, 250, 350, 450], dtype=jnp.int32)
MAX_PLANETS = 100
MAX_FLEETS = 1000
MAX_COMETS = 20
MAX_COMET_PATH_LENGTH = 100


class Planet(NamedTuple):
    """Planet state: [id, owner, x, y, radius, ships, production]"""
    id: int
    owner: int  # -1 for neutral, 0-3 for players
    x: float
    y: float
    radius: float
    ships: int
    production: int


class Fleet(NamedTuple):
    """Fleet state: [id, owner, x, y, angle, from_planet_id, ships]"""
    id: int
    owner: int
    x: float
    y: float
    angle: float
    from_planet_id: int
    ships: int


class CometGroup(NamedTuple):
    """Comet group with 4 symmetric paths"""
    planet_ids: jnp.ndarray  # [4] planet IDs
    paths: jnp.ndarray  # [4, MAX_PATH_LEN, 2] position arrays
    path_lengths: jnp.ndarray  # [4] actual lengths of each path
    path_index: int  # current position along path
    active: bool  # whether this group is active


class GameState(NamedTuple):
    """Complete game state"""
    # Planets: shape [MAX_PLANETS, 7] - stores [id, owner, x, y, radius, ships, production]
    planets: jnp.ndarray
    planet_mask: jnp.ndarray  # [MAX_PLANETS] - 1 if planet exists, 0 otherwise

    # Initial planets (for rotation computation)
    initial_planets: jnp.ndarray  # [MAX_PLANETS, 7]

    # Fleets: shape [MAX_FLEETS, 7] - stores [id, owner, x, y, angle, from_planet_id, ships]
    fleets: jnp.ndarray
    fleet_mask: jnp.ndarray  # [MAX_FLEETS] - 1 if fleet exists, 0 otherwise

    # Comets
    comets: Tuple[CometGroup, ...]  # Up to MAX_COMETS groups
    num_comet_groups: int

    # Game metadata
    angular_velocity: float
    next_fleet_id: int
    next_planet_id: int
    step: int

    # Configuration
    num_agents: int
    episode_steps: int
    ship_speed: float
    comet_speed: float


class Configuration(NamedTuple):
    """Game configuration"""
    episodeSteps: int = 500
    shipSpeed: float = 6.0
    cometSpeed: float = 4.0
    num_agents: int = 2


@jax.jit
def distance(p1: jnp.ndarray, p2: jnp.ndarray) -> jnp.ndarray:
    """Compute Euclidean distance between two 2D points."""
    return jnp.sqrt(jnp.sum((p1 - p2) ** 2))


@jax.jit
def point_to_segment_distance(p: jnp.ndarray, v: jnp.ndarray, w: jnp.ndarray) -> jnp.ndarray:
    """Minimum distance from point p to line segment v-w."""
    l2 = jnp.sum((v - w) ** 2)

    # If segment is a point, return distance to that point
    t = jnp.where(
        l2 < 1e-9,
        0.0,
        jnp.clip(jnp.dot(p - v, w - v) / l2, 0.0, 1.0)
    )

    projection = v + t * (w - v)
    return distance(p, projection)


@jax.jit
def swept_pair_hit(A: jnp.ndarray, B: jnp.ndarray, P0: jnp.ndarray,
                   P1: jnp.ndarray, r: float) -> jnp.ndarray:
    """Check if fleet moving A->B and planet moving P0->P1 come within r.

    Returns True iff objects come within r of each other for some t in [0, 1].
    """
    d0 = A - P0
    dv = (B - A) - (P1 - P0)

    a = jnp.sum(dv ** 2)
    b = 2.0 * jnp.dot(d0, dv)
    c = jnp.sum(d0 ** 2) - r * r

    # If barely moving relative to each other
    def check_static():
        return c <= 0.0

    # Quadratic formula
    def check_dynamic():
        disc = b * b - 4.0 * a * c
        hit = jnp.where(
            disc < 0.0,
            False,
            lambda: check_intersection(a, b, disc)
        )
        return hit

    def check_intersection(a, b, disc):
        sq = jnp.sqrt(disc)
        t1 = (-b - sq) / (2.0 * a)
        t2 = (-b + sq) / (2.0 * a)
        return (t2 >= 0.0) & (t1 <= 1.0)

    return jax.lax.cond(
        a < 1e-12,
        check_static,
        check_dynamic
    )


def generate_planets_non_jit(rng_key: jax.random.PRNGKey,
                             num_groups_target: int = None) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Generate initial planet configuration (not JIT-compatible due to variable output size).

    Returns:
        planets: [N, 7] array of planet data
        mask: [N] boolean mask
    """
    import numpy as np

    if num_groups_target is None:
        num_groups_target = int(jax.random.randint(rng_key, (), MIN_PLANET_GROUPS, MAX_PLANET_GROUPS + 1))
        rng_key, _ = jax.random.split(rng_key)

    planets = []
    id_counter = 0

    # Phase 1: Generate guaranteed static planet groups
    static_groups = 0
    for _ in range(5000):
        if static_groups >= MIN_STATIC_GROUPS:
            break

        rng_key, k1, k2, k3, k4, k5 = jax.random.split(rng_key, 6)

        prod = int(jax.random.randint(k1, (), 1, 6))
        r = 1 + np.log(prod)
        angle = float(jax.random.uniform(k2, (), minval=0.0, maxval=np.pi / 2))

        min_orbital = ROTATION_RADIUS_LIMIT - r
        max_orbital = (BOARD_SIZE - CENTER - r) / max(np.cos(angle), np.sin(angle))

        if min_orbital > max_orbital:
            continue

        orbital_r = float(jax.random.uniform(k3, (), minval=min_orbital, maxval=max_orbital))
        x = CENTER + orbital_r * np.cos(angle)
        y = CENTER + orbital_r * np.sin(angle)

        # Verify bounds
        if (x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0 or
            (BOARD_SIZE - x) - r < 0 or (BOARD_SIZE - y) - r < 0 or
            (x - CENTER) < r + 5 or (y - CENTER) < r + 5):
            continue

        ships1 = int(jax.random.randint(k4, (), 5, 100))
        ships2 = int(jax.random.randint(k5, (), 5, 100))
        ships = min(ships1, ships2)

        temp_planets = [
            [id_counter, -1, y, x, r, ships, prod],
            [id_counter + 1, -1, BOARD_SIZE - x, y, r, ships, prod],
            [id_counter + 2, -1, x, BOARD_SIZE - y, r, ships, prod],
            [id_counter + 3, -1, BOARD_SIZE - y, BOARD_SIZE - x, r, ships, prod],
        ]

        # Check overlap
        valid = True
        for tp in temp_planets:
            for p in planets:
                dist = np.sqrt((p[2] - tp[2])**2 + (p[3] - tp[3])**2)
                if dist < p[4] + tp[4] + PLANET_CLEARANCE:
                    valid = False
                    break
            if not valid:
                break

        if valid:
            planets.extend(temp_planets)
            id_counter += 4
            static_groups += 1

    # Phase 2: Fill remaining groups
    attempts = 0
    max_attempts = 5000
    has_orbiting = False

    while (len(planets) < num_groups_target * 4 or not has_orbiting) and attempts < max_attempts:
        attempts += 1

        rng_key, k1, k2, k3, k4 = jax.random.split(rng_key, 5)

        prod = int(jax.random.randint(k1, (), 1, 6))
        r = 1 + np.log(prod)
        x = float(jax.random.uniform(k2, (), minval=CENTER + 15, maxval=BOARD_SIZE - r - 5))
        y = float(jax.random.uniform(k3, (), minval=CENTER + 15, maxval=BOARD_SIZE - r - 5))

        orbital_radius = np.sqrt((x - CENTER)**2 + (y - CENTER)**2)

        # Reject if too close to sun
        if orbital_radius < SUN_RADIUS + r + 10:
            continue

        # Check rotation bounds
        if orbital_radius + r >= ROTATION_RADIUS_LIMIT:
            if x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0:
                continue

        ships = int(jax.random.randint(k4, (), 5, 31))
        temp_planets = [
            [id_counter, -1, y, x, r, ships, prod],
            [id_counter + 1, -1, BOARD_SIZE - x, y, r, ships, prod],
            [id_counter + 2, -1, x, BOARD_SIZE - y, r, ships, prod],
            [id_counter + 3, -1, BOARD_SIZE - y, BOARD_SIZE - x, r, ships, prod],
        ]

        valid = True
        for tp in temp_planets:
            tp_orbital = np.sqrt((tp[2] - CENTER)**2 + (tp[3] - CENTER)**2)
            tp_is_rotating = tp_orbital + tp[4] < ROTATION_RADIUS_LIMIT

            for p in planets:
                p_orbital = np.sqrt((p[2] - CENTER)**2 + (p[3] - CENTER)**2)
                p_is_rotating = p_orbital + p[4] < ROTATION_RADIUS_LIMIT

                dist = np.sqrt((p[2] - tp[2])**2 + (p[3] - tp[3])**2)
                if dist < p[4] + tp[4] + PLANET_CLEARANCE:
                    valid = False
                    break

                if tp_is_rotating != p_is_rotating:
                    if abs(tp_orbital - p_orbital) < tp[4] + p[4] + PLANET_CLEARANCE:
                        valid = False
                        break

            if not valid:
                break

        if valid:
            if orbital_radius + r < ROTATION_RADIUS_LIMIT:
                has_orbiting = True
            planets.extend(temp_planets)
            id_counter += 4

    # Convert to JAX arrays
    if not planets:
        # Return empty arrays
        return jnp.zeros((0, 7), dtype=jnp.float32), jnp.zeros(0, dtype=jnp.bool_)

    planets_array = jnp.array(planets, dtype=jnp.float32)
    mask = jnp.ones(len(planets), dtype=jnp.bool_)

    return planets_array, mask


def init_game_state(rng_key: jax.random.PRNGKey,
                   config: Configuration) -> GameState:
    """Initialize game state (not JIT-compatible)."""

    # Generate planets
    rng_key, planet_key = jax.random.split(rng_key)
    planets, planet_mask = generate_planets_non_jit(planet_key)

    # Pad to MAX_PLANETS
    num_planets = len(planets)
    if num_planets < MAX_PLANETS:
        padding = jnp.zeros((MAX_PLANETS - num_planets, 7), dtype=jnp.float32)
        planets = jnp.concatenate([planets, padding], axis=0)
        mask_padding = jnp.zeros(MAX_PLANETS - num_planets, dtype=jnp.bool_)
        planet_mask = jnp.concatenate([planet_mask, mask_padding])
    else:
        planets = planets[:MAX_PLANETS]
        planet_mask = planet_mask[:MAX_PLANETS]

    # Angular velocity
    rng_key, vel_key = jax.random.split(rng_key)
    angular_velocity = jax.random.uniform(vel_key, (), minval=0.025, maxval=0.05)

    # Assign home planets
    rng_key, home_key = jax.random.split(rng_key)
    planets = assign_home_planets(planets, planet_mask, home_key, config.num_agents)

    # Initialize empty fleets
    fleets = jnp.zeros((MAX_FLEETS, 7), dtype=jnp.float32)
    fleet_mask = jnp.zeros(MAX_FLEETS, dtype=jnp.bool_)

    # Initialize empty comets (create placeholder groups)
    empty_comet = CometGroup(
        planet_ids=jnp.full(4, -1, dtype=jnp.int32),
        paths=jnp.zeros((4, MAX_COMET_PATH_LENGTH, 2), dtype=jnp.float32),
        path_lengths=jnp.zeros(4, dtype=jnp.int32),
        path_index=int(0),
        active=bool(False)
    )
    comets = tuple([empty_comet] * MAX_COMETS)

    return GameState(
        planets=planets,
        planet_mask=planet_mask,
        initial_planets=planets.copy(),
        fleets=fleets,
        fleet_mask=fleet_mask,
        comets=comets,
        num_comet_groups=int(0),
        angular_velocity=float(angular_velocity),
        next_fleet_id=int(0),
        next_planet_id=int(num_planets),
        step=int(0),
        num_agents=int(config.num_agents),
        episode_steps=int(config.episodeSteps),
        ship_speed=float(config.shipSpeed),
        comet_speed=float(config.cometSpeed)
    )


@jax.jit
def assign_home_planets(planets: jnp.ndarray, planet_mask: jnp.ndarray,
                       rng_key: jax.random.PRNGKey, num_agents: int) -> jnp.ndarray:
    """Assign home planets to players."""
    num_groups = jnp.sum(planet_mask) // 4

    def assign_homes(planets):
        home_group = jax.random.randint(rng_key, (), 0, num_groups)
        base = home_group * 4

        # For 2 players
        def assign_2p(planets):
            planets = planets.at[base, 1].set(0)  # owner
            planets = planets.at[base, 5].set(10)  # ships
            planets = planets.at[base + 3, 1].set(1)
            planets = planets.at[base + 3, 5].set(10)
            return planets

        # For 4 players
        def assign_4p(planets):
            for j in range(4):
                planets = planets.at[base + j, 1].set(j)
                planets = planets.at[base + j, 5].set(10)
            return planets

        return jax.lax.cond(
            num_agents == 2,
            assign_2p,
            assign_4p,
            planets
        )

    return jax.lax.cond(
        num_groups > 0,
        assign_homes,
        lambda p: p,
        planets
    )


@jax.jit
def process_fleet_launches(state: GameState, actions: jnp.ndarray) -> GameState:
    """Process fleet launch actions for all players.

    Args:
        state: Current game state
        actions: [num_agents, max_moves, 3] array where each move is [from_id, angle, ships]
                 Use -1 for from_id to indicate no move
    """
    planets = state.planets
    fleets = state.fleets
    fleet_mask = state.fleet_mask
    next_fleet_id = state.next_fleet_id

    def process_single_move(carry, move_data):
        planets, fleets, fleet_mask, next_fleet_id = carry
        player_id, from_id, angle, ships = move_data

        # Check if this is a valid move
        valid_move = from_id >= 0

        # Find the planet
        planet_idx = jnp.argmax(planets[:, 0] == from_id)
        planet = planets[planet_idx]
        planet_exists = state.planet_mask[planet_idx]

        # Check ownership and ship count
        owns_planet = planet[1] == player_id
        has_ships = planet[5] >= ships
        ships_positive = ships > 0

        can_launch = valid_move & planet_exists & owns_planet & has_ships & ships_positive

        # Update planet ships
        planets = jax.lax.cond(
            can_launch,
            lambda p: p.at[planet_idx, 5].add(-ships),
            lambda p: p,
            planets
        )

        # Create fleet
        def add_fleet(state_tuple):
            planets, fleets, fleet_mask, next_fleet_id = state_tuple

            # Find first free fleet slot
            free_idx = jnp.argmax(~fleet_mask)

            # Calculate start position (just outside planet)
            start_x = planet[2] + jnp.cos(angle) * (planet[4] + 0.1)
            start_y = planet[3] + jnp.sin(angle) * (planet[4] + 0.1)

            new_fleet = jnp.array([
                next_fleet_id, player_id, start_x, start_y, angle, from_id, ships
            ], dtype=jnp.float32)

            fleets = fleets.at[free_idx].set(new_fleet)
            fleet_mask = fleet_mask.at[free_idx].set(True)
            next_fleet_id = next_fleet_id + 1

            return planets, fleets, fleet_mask, next_fleet_id

        return jax.lax.cond(
            can_launch,
            add_fleet,
            lambda s: s,
            (planets, fleets, fleet_mask, next_fleet_id)
        )

    # Flatten all moves from all players
    num_agents = actions.shape[0]
    max_moves = actions.shape[1]

    # Create player_id array for each move
    player_ids = jnp.repeat(jnp.arange(num_agents)[:, None], max_moves, axis=1).flatten()
    all_moves = actions.reshape(-1, 3)
    move_data = jnp.concatenate([player_ids[:, None], all_moves], axis=1)

    planets, fleets, fleet_mask, next_fleet_id = jax.lax.scan(
        process_single_move,
        (planets, fleets, fleet_mask, next_fleet_id),
        move_data
    )[0]

    return state._replace(
        planets=planets,
        fleets=fleets,
        fleet_mask=fleet_mask,
        next_fleet_id=next_fleet_id
    )


@jax.jit
def planet_production(state: GameState) -> GameState:
    """Add production to owned planets."""
    planets = state.planets
    planet_mask = state.planet_mask

    # Add production where owner != -1
    owned_mask = (planets[:, 1] != -1) & planet_mask
    production_delta = jnp.where(owned_mask, planets[:, 6], 0)
    planets = planets.at[:, 5].add(production_delta)

    return state._replace(planets=planets)


@jax.jit
def compute_planet_positions(state: GameState) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute old and new positions for all planets.

    Returns:
        old_positions: [MAX_PLANETS, 2]
        new_positions: [MAX_PLANETS, 2]
    """
    planets = state.planets
    initial_planets = state.initial_planets
    step = state.step
    angular_velocity = state.angular_velocity

    # Old positions are current positions
    old_positions = planets[:, 2:4]

    # Compute orbital radius for each planet
    dx = initial_planets[:, 2] - CENTER
    dy = initial_planets[:, 3] - CENTER
    orbital_r = jnp.sqrt(dx**2 + dy**2)

    # Check if planet rotates
    is_rotating = (orbital_r + planets[:, 4]) < ROTATION_RADIUS_LIMIT

    # Compute rotated positions
    initial_angle = jnp.arctan2(dy, dx)
    current_angle = initial_angle + angular_velocity * step
    rotated_x = CENTER + orbital_r * jnp.cos(current_angle)
    rotated_y = CENTER + orbital_r * jnp.sin(current_angle)

    # Use rotated position if rotating, else keep old position
    new_x = jnp.where(is_rotating, rotated_x, old_positions[:, 0])
    new_y = jnp.where(is_rotating, rotated_y, old_positions[:, 1])
    new_positions = jnp.stack([new_x, new_y], axis=1)

    return old_positions, new_positions


@jax.jit
def move_fleets_and_detect_collisions(state: GameState,
                                      planet_old_pos: jnp.ndarray,
                                      planet_new_pos: jnp.ndarray) -> Tuple[GameState, jnp.ndarray]:
    """Move fleets and detect collisions with planets.

    Returns:
        updated_state: State with moved fleets
        combat_matrix: [MAX_PLANETS, MAX_FLEETS] - 1 if fleet collided with planet
    """
    fleets = state.fleets
    fleet_mask = state.fleet_mask
    planets = state.planets
    planet_mask = state.planet_mask
    max_speed = state.ship_speed

    # Compute fleet speeds
    ships = fleets[:, 6]
    speed = 1.0 + (max_speed - 1.0) * (jnp.log(jnp.maximum(ships, 1)) / jnp.log(1000.0)) ** 1.5
    speed = jnp.minimum(speed, max_speed)

    # Old positions
    old_fleet_pos = fleets[:, 2:4]

    # Move fleets
    angles = fleets[:, 4]
    dx = jnp.cos(angles) * speed
    dy = jnp.sin(angles) * speed
    new_x = fleets[:, 2] + dx
    new_y = fleets[:, 3] + dy

    fleets = fleets.at[:, 2].set(new_x)
    fleets = fleets.at[:, 3].set(new_y)

    new_fleet_pos = fleets[:, 2:4]

    # Check collisions with planets (vectorized)
    # For each fleet-planet pair, check swept collision
    def check_fleet_planet_collision(fleet_idx, planet_idx):
        f_old = old_fleet_pos[fleet_idx]
        f_new = new_fleet_pos[fleet_idx]
        p_old = planet_old_pos[planet_idx]
        p_new = planet_new_pos[planet_idx]
        p_radius = planets[planet_idx, 4]

        hit = swept_pair_hit(f_old, f_new, p_old, p_new, p_radius)
        return hit & fleet_mask[fleet_idx] & planet_mask[planet_idx]

    # Vectorized collision matrix
    fleet_indices = jnp.arange(MAX_FLEETS)
    planet_indices = jnp.arange(MAX_PLANETS)

    # Create collision matrix using vmap
    check_collision_vec = jax.vmap(
        jax.vmap(check_fleet_planet_collision, in_axes=(None, 0)),
        in_axes=(0, None)
    )
    combat_matrix = check_collision_vec(fleet_indices, planet_indices)

    # Check out of bounds
    out_of_bounds = (new_x < 0) | (new_x > BOARD_SIZE) | (new_y < 0) | (new_y > BOARD_SIZE)

    # Check sun collision
    center_pos = jnp.array([CENTER, CENTER])
    sun_hit = jax.vmap(
        lambda old, new: point_to_segment_distance(center_pos, old, new) < SUN_RADIUS
    )(old_fleet_pos, new_fleet_pos)

    # Remove fleets that hit planets, went out of bounds, or hit sun
    hit_planet = jnp.any(combat_matrix, axis=0)
    remove_fleet = hit_planet | out_of_bounds | sun_hit
    fleet_mask = fleet_mask & ~remove_fleet

    return state._replace(fleets=fleets, fleet_mask=fleet_mask), combat_matrix.T


@jax.jit
def update_planet_positions(state: GameState, new_positions: jnp.ndarray) -> GameState:
    """Update planet positions to their new locations."""
    planets = state.planets.at[:, 2:4].set(new_positions)
    return state._replace(planets=planets)


@jax.jit
def resolve_combat(state: GameState, combat_matrix: jnp.ndarray) -> GameState:
    """Resolve combat at all planets.

    Args:
        combat_matrix: [MAX_PLANETS, MAX_FLEETS] - 1 if fleet hit planet
    """
    planets = state.planets
    planet_mask = state.planet_mask
    fleets = state.fleets

    def resolve_single_planet(planet_idx):
        planet = planets[planet_idx]
        planet_active = planet_mask[planet_idx]

        # Get fleets that hit this planet
        hitting_fleets = combat_matrix[planet_idx]

        # Sum ships per player (0-3 players + neutral)
        def sum_player_ships(player_id):
            is_player_fleet = (fleets[:, 1] == player_id) & hitting_fleets
            return jnp.sum(jnp.where(is_player_fleet, fleets[:, 6], 0))

        player_ships = jax.vmap(sum_player_ships)(jnp.arange(4))

        # Find top two players
        sorted_indices = jnp.argsort(-player_ships)
        top_player = sorted_indices[0]
        top_ships = player_ships[top_player]
        second_ships = player_ships[sorted_indices[1]]

        # Compute survivors
        survivor_ships = top_ships - second_ships
        is_tie = top_ships == second_ships
        survivor_ships = jnp.where(is_tie & (top_ships > 0), 0, survivor_ships)
        survivor_owner = jnp.where(survivor_ships > 0, top_player, -1)

        # Update planet
        has_combat = jnp.any(hitting_fleets)

        def apply_combat(planet):
            same_owner = planet[1] == survivor_owner

            def same_owner_case(p):
                return p.at[5].add(survivor_ships)

            def different_owner_case(p):
                new_ships = p[5] - survivor_ships
                captured = new_ships < 0
                return jnp.where(
                    captured,
                    p.at[1].set(survivor_owner).at[5].set(-new_ships),
                    p.at[5].set(new_ships)
                )

            return jax.lax.cond(
                (survivor_ships > 0) & same_owner,
                same_owner_case,
                different_owner_case,
                planet
            )

        return jax.lax.cond(
            planet_active & has_combat,
            apply_combat,
            lambda p: p,
            planet
        )

    # Process all planets
    planets = jax.vmap(resolve_single_planet)(jnp.arange(MAX_PLANETS))

    return state._replace(planets=planets)


@jax.jit
def check_termination(state: GameState) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Check if game should terminate and compute rewards.

    Returns:
        terminated: Whether game is over (scalar bool array)
        rewards: [num_agents] rewards (-1 or 1)
    """
    # Check step limit
    at_step_limit = state.step >= state.episode_steps - 2

    # Count alive players
    planet_owners = jnp.where(state.planet_mask, state.planets[:, 1], -1)
    fleet_owners = jnp.where(state.fleet_mask, state.fleets[:, 1], -1)

    def player_alive(player_id):
        has_planet = jnp.any((planet_owners == player_id))
        has_fleet = jnp.any((fleet_owners == player_id))
        return has_planet | has_fleet

    alive = jax.vmap(player_alive)(jnp.arange(state.num_agents))
    num_alive = jnp.sum(alive)

    only_one_alive = num_alive <= 1
    terminated = at_step_limit | only_one_alive

    # Compute scores
    def compute_player_score(player_id):
        planet_ships = jnp.sum(
            jnp.where(
                (planet_owners == player_id),
                state.planets[:, 5],
                0
            )
        )
        fleet_ships = jnp.sum(
            jnp.where(
                (fleet_owners == player_id),
                state.fleets[:, 6],
                0
            )
        )
        return planet_ships + fleet_ships

    scores = jax.vmap(compute_player_score)(jnp.arange(state.num_agents))
    max_score = jnp.max(scores)

    # Winners get 1, losers get -1
    rewards = jnp.where(
        (scores == max_score) & (max_score > 0),
        1.0,
        -1.0
    )

    return terminated, rewards


@jax.jit
def step_game(state: GameState, actions: jnp.ndarray) -> Tuple[GameState, jnp.ndarray, jnp.ndarray]:
    """Execute one game step.

    Args:
        state: Current game state
        actions: [num_agents, max_moves, 3] action array

    Returns:
        new_state: Updated game state
        terminated: Whether game ended (scalar bool array)
        rewards: [num_agents] rewards
    """
    # 0. Fleet launches
    state = process_fleet_launches(state, actions)

    # 1. Production
    state = planet_production(state)

    # 2. Compute planet trajectories
    planet_old_pos, planet_new_pos = compute_planet_positions(state)

    # 3. Fleet movement and collision detection
    state, combat_matrix = move_fleets_and_detect_collisions(state, planet_old_pos, planet_new_pos)

    # 4. Update planet positions
    state = update_planet_positions(state, planet_new_pos)

    # 5. Combat resolution
    state = resolve_combat(state, combat_matrix)

    # 6. Increment step
    state = state._replace(step=state.step + 1)

    # 7. Check termination
    terminated, rewards = check_termination(state)

    return state, terminated, rewards


# Agent functions (for compatibility)
def random_agent_jax(state: GameState, player_id: int, rng_key: jax.random.PRNGKey) -> jnp.ndarray:
    """Random agent that launches fleets in random directions.

    Returns:
        actions: [max_moves, 3] array of [from_id, angle, ships]
    """
    planets = state.planets
    planet_mask = state.planet_mask

    # Find owned planets
    owned = (planets[:, 1] == player_id) & planet_mask & (planets[:, 5] > 0)
    owned_indices = jnp.where(owned, size=10, fill_value=-1)[0]

    # Generate random moves
    def make_move(idx, key):
        planet_idx = owned_indices[idx]
        valid = planet_idx >= 0

        k1, k2 = jax.random.split(key)
        angle = jax.random.uniform(k1, (), minval=0.0, maxval=2 * jnp.pi)

        planet_id = planets[planet_idx, 0]
        ships = planets[planet_idx, 5] // 2
        launch = ships >= 20

        return jnp.where(
            valid & launch,
            jnp.array([planet_id, angle, ships]),
            jnp.array([-1.0, 0.0, 0.0])
        )

    keys = jax.random.split(rng_key, 10)
    actions = jax.vmap(make_move)(jnp.arange(10), keys)

    return actions


def export_for_kaggle(state: GameState, player_id: int) -> Dict:
    """Convert GameState to Kaggle observation format."""
    planets = []
    for i in range(MAX_PLANETS):
        if state.planet_mask[i]:
            p = state.planets[i]
            planets.append([int(p[0]), int(p[1]), float(p[2]), float(p[3]),
                          float(p[4]), int(p[5]), int(p[6])])

    fleets = []
    for i in range(MAX_FLEETS):
        if state.fleet_mask[i]:
            f = state.fleets[i]
            fleets.append([int(f[0]), int(f[1]), float(f[2]), float(f[3]),
                         float(f[4]), int(f[5]), int(f[6])])

    return {
        'player': int(player_id),
        'step': int(state.step),
        'planets': planets,
        'fleets': fleets,
        'angular_velocity': float(state.angular_velocity),
    }


# Batch operations for training
@jax.jit
def batch_step(states: GameState, actions: jnp.ndarray) -> Tuple[GameState, jnp.ndarray, jnp.ndarray]:
    """Execute a batch of game steps in parallel.

    Args:
        states: PyTree of batched GameState
        actions: [batch, num_agents, max_moves, 3]

    Returns:
        new_states: Batched updated states
        terminated: [batch] termination flags
        rewards: [batch, num_agents] rewards
    """
    return jax.vmap(step_game)(states, actions)


if __name__ == "__main__":
    # Example usage
    key = jax.random.PRNGKey(42)
    config = Configuration(episodeSteps=500, num_agents=2)

    # Initialize game
    state = init_game_state(key, config)
    print(f"Initialized game with {jnp.sum(state.planet_mask)} planets")

    # Run a few steps
    for i in range(10):
        key, k1, k2 = jax.random.split(key, 3)

        # Random actions for both players
        actions_p0 = random_agent_jax(state, 0, k1)
        actions_p1 = random_agent_jax(state, 1, k2)
        actions = jnp.stack([actions_p0, actions_p1])

        state, terminated, rewards = step_game(state, actions)

        if terminated:
            print(f"Game ended at step {state.step}")
            print(f"Rewards: {rewards}")
            break

    print(f"Final step: {state.step}")
    print(f"Active fleets: {jnp.sum(state.fleet_mask)}")
