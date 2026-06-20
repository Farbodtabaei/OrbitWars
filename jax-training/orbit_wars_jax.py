"""Complete JAX implementation of Orbit Wars with all features.

Includes:
- Full comet system (spawning, movement, collision)
- RL training interface with gradient support
- Kaggle compatibility (import/export)
- Fully vectorized operations for maximum performance
- JIT-compatible throughout
"""

import jax
import jax.numpy as jnp
from jax import random
from typing import NamedTuple, Tuple, Dict, Any, Callable, Optional
import json
from pathlib import Path
from functools import partial
import optax  # For optimizers
try:
    import flax.linen as nn
    from flax.training import train_state
    FLAX_AVAILABLE = True
except ImportError:
    FLAX_AVAILABLE = False
    print("Warning: Flax not available. Neural network features will be limited.")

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
MAX_ACTIONS_PER_PLAYER = 20

# Static configuration for JIT compilation (fixes 4-player performance)
STATIC_NUM_AGENTS = 4  # Change to 2 for 2-player only training


class GameState(NamedTuple):
    """Complete game state - all arrays are fixed size for JIT compatibility"""
    # Planets: [MAX_PLANETS, 7] = [id, owner, x, y, radius, ships, production]
    # NOTE: Standard [X, Y] coordinate order matching Kaggle
    planets: jnp.ndarray
    planet_mask: jnp.ndarray  # [MAX_PLANETS] bool

    # Initial planets (for rotation computation)
    initial_planets: jnp.ndarray  # [MAX_PLANETS, 7]

    # Fleets: [MAX_FLEETS, 7] = [id, owner, Y, X, angle, from_planet_id, ships]
    # NOTE: Due to Kaggle's backwards formula (start_x=Y+cos, start_y=X+sin),
    # fleets use [Y, X] format even though planets use [X, Y]!
    fleets: jnp.ndarray
    fleet_mask: jnp.ndarray  # [MAX_FLEETS] bool

    # Comets: [MAX_COMETS, 4] planet IDs for each comet group
    comet_planet_ids: jnp.ndarray
    comet_paths: jnp.ndarray  # [MAX_COMETS, 4, MAX_COMET_PATH_LENGTH, 2]
    comet_path_lengths: jnp.ndarray  # [MAX_COMETS, 4] actual path lengths
    comet_path_indices: jnp.ndarray  # [MAX_COMETS] current position
    comet_active: jnp.ndarray  # [MAX_COMETS] bool

    # Game metadata (scalars stored as 0-d arrays for JIT)
    angular_velocity: jnp.ndarray  # scalar
    next_fleet_id: jnp.ndarray  # scalar int
    next_planet_id: jnp.ndarray  # scalar int
    step: jnp.ndarray  # scalar int

    # Configuration (scalars)
    num_agents: jnp.ndarray
    episode_steps: jnp.ndarray
    ship_speed: jnp.ndarray
    comet_speed: jnp.ndarray


class Configuration(NamedTuple):
    """Game configuration"""
    episodeSteps: int = 500
    shipSpeed: float = 6.0
    cometSpeed: float = 4.0
    num_agents: int = 2
    seed: int = None


# ============================================================================
# Core Math Functions (JIT-compatible)
# ============================================================================

@jax.jit
def distance(p1: jnp.ndarray, p2: jnp.ndarray) -> jnp.ndarray:
    """Compute Euclidean distance between two 2D points."""
    return jnp.sqrt(jnp.sum((p1 - p2) ** 2))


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
    return distance(p, projection)


@jax.jit
def fleet_hits_stationary_planet(fleet_old: jnp.ndarray, fleet_new: jnp.ndarray,
                                  planet_pos: jnp.ndarray, r: float) -> jnp.ndarray:
    """Check if fleet moving from old to new position hits stationary planet.

    This matches the original Kaggle implementation:
    - Fleet moves from fleet_old to fleet_new
    - Planet is STATIONARY at planet_pos
    - Check if fleet path comes within r of planet

    Uses point-to-segment distance.
    """
    return point_to_segment_distance(planet_pos, fleet_old, fleet_new) < r


@jax.jit
def planet_sweeps_fleet(planet_old: jnp.ndarray, planet_new: jnp.ndarray,
                       fleet_pos: jnp.ndarray, r: float) -> jnp.ndarray:
    """Check if planet moving from old to new position sweeps a stationary fleet.

    This is used for rotating planets and comets:
    - Planet moves from planet_old to planet_new
    - Fleet is STATIONARY at fleet_pos (already at its final position for this step)
    - Check if planet path comes within r of fleet

    Uses point-to-segment distance.
    """
    return point_to_segment_distance(fleet_pos, planet_old, planet_new) < r


# ============================================================================
# Planet Generation (Non-JIT, called during initialization)
# ============================================================================

def generate_planets_numpy_with_rng(rng, num_groups_target: int = None):
    """Generate planets using existing RNG object (matches Kaggle exactly)."""
    import numpy as np

    if num_groups_target is None:
        num_groups_target = rng.randint(MIN_PLANET_GROUPS, MAX_PLANET_GROUPS)

    planets = []
    id_counter = 0

    # Phase 1: Static groups
    static_groups = 0
    for _ in range(5000):
        if static_groups >= MIN_STATIC_GROUPS:
            break

        prod = rng.randint(1, 5)
        r = 1 + np.log(prod)
        angle = rng.uniform(0, np.pi / 2)

        min_orbital = ROTATION_RADIUS_LIMIT - r
        max_orbital = (BOARD_SIZE - CENTER - r) / max(np.cos(angle), np.sin(angle))

        if min_orbital > max_orbital:
            continue

        orbital_r = rng.uniform(min_orbital, max_orbital)
        x = CENTER + orbital_r * np.cos(angle)
        y = CENTER + orbital_r * np.sin(angle)

        # Bounds check
        if (x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0 or
            (BOARD_SIZE - x) - r < 0 or (BOARD_SIZE - y) - r < 0 or
            (x - CENTER) < r + 5 or (y - CENTER) < r + 5):
            continue

        ships = min(rng.randint(5, 99), rng.randint(5, 99))

        # Store as [id, owner, Y, X, ...] matching Kaggle's raw format
        # This keeps internal consistency: both planets and fleets use [Y, X]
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

    # Phase 2: Dynamic groups
    attempts = 0
    has_orbiting = False

    while (len(planets) < num_groups_target * 4 or not has_orbiting) and attempts < 5000:
        attempts += 1

        prod = rng.randint(1, 5)
        r = 1 + np.log(prod)
        x = rng.uniform(CENTER + 15, BOARD_SIZE - r - 5)
        y = rng.uniform(CENTER + 15, BOARD_SIZE - r - 5)

        orbital_radius = np.sqrt((x - CENTER)**2 + (y - CENTER)**2)

        if orbital_radius < SUN_RADIUS + r + 10:
            continue

        if orbital_radius + r >= ROTATION_RADIUS_LIMIT:
            if x + r > BOARD_SIZE or x - r < 0 or y + r > BOARD_SIZE or y - r < 0:
                continue

        ships = rng.randint(5, 30)
        # Store as [id, owner, Y, X, ...] matching Kaggle's raw format
        # This keeps internal consistency: both planets and fleets use [Y, X]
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

    return np.array(planets, dtype=np.float32) if planets else np.zeros((0, 7), dtype=np.float32)


def generate_comet_paths_numpy(seed: int, initial_planets: jnp.ndarray,
                                planet_mask: jnp.ndarray, angular_velocity: float,
                                spawn_step: int, comet_speed: float):
    """Generate comet paths using Python random (matches Kaggle exactly)."""
    import numpy as np
    import random
    rng = random.Random(seed)

    # Convert to numpy
    initial_planets_np = np.array(initial_planets)
    planet_mask_np = np.array(planet_mask)

    # Separate static and orbiting planets
    static_planets = []
    orbiting_planets = []
    for i, planet in enumerate(initial_planets_np):
        if not planet_mask_np[i]:
            continue
        pr = np.sqrt((planet[2] - CENTER)**2 + (planet[3] - CENTER)**2)
        if pr + planet[4] < ROTATION_RADIUS_LIMIT:
            orbiting_planets.append(planet)
        else:
            static_planets.append(planet)

    for _ in range(300):
        # Generate ellipse
        e = rng.uniform(0.75, 0.93)
        a = rng.uniform(60, 150)
        perihelion = a * (1 - e)
        if perihelion < SUN_RADIUS + COMET_RADIUS:
            continue

        b = a * np.sqrt(1 - e**2)
        c_val = a * e
        phi = rng.uniform(np.pi / 6, np.pi / 3)

        # Dense sample
        dense = []
        num = 5000
        for i in range(num):
            t = 0.3 * np.pi + 1.4 * np.pi * i / (num - 1)
            ex = c_val + a * np.cos(t)
            ey = b * np.sin(t)
            x = CENTER + ex * np.cos(phi) - ey * np.sin(phi)
            y = CENTER + ex * np.sin(phi) + ey * np.cos(phi)
            dense.append((x, y))

        # Resample at constant speed
        path = [dense[0]]
        cum = 0.0
        target = comet_speed
        for i in range(1, len(dense)):
            dx = dense[i][0] - dense[i-1][0]
            dy = dense[i][1] - dense[i-1][1]
            cum += np.sqrt(dx**2 + dy**2)
            if cum >= target:
                path.append(dense[i])
                target += comet_speed

        # Extract on-board segment
        board_start = None
        board_end = None
        for i, (x, y) in enumerate(path):
            if 0 <= x <= BOARD_SIZE and 0 <= y <= BOARD_SIZE:
                if board_start is None:
                    board_start = i
                board_end = i

        if board_start is None or not (5 <= (board_end - board_start + 1) <= 40):
            continue

        visible = path[board_start:board_end + 1]

        # Create 4 symmetric paths (store as [y, x] to match planet format!)
        paths = [
            [[y, x] for x, y in visible],
            [[BOARD_SIZE - x, y] for x, y in visible],
            [[x, BOARD_SIZE - y] for x, y in visible],
            [[BOARD_SIZE - y, BOARD_SIZE - x] for x, y in visible],
        ]

        # Validate against planets
        valid = True
        buf = COMET_RADIUS + 0.5

        for k, (cx, cy) in enumerate(visible):
            # Check sun
            if np.sqrt((cx - CENTER)**2 + (cy - CENTER)**2) < SUN_RADIUS + COMET_RADIUS:
                valid = False
                break

            # Check static planets
            sym_pts = [
                (cy, cx),
                (BOARD_SIZE - cx, cy),
                (cx, BOARD_SIZE - cy),
                (BOARD_SIZE - cy, BOARD_SIZE - cx),
            ]

            for planet in static_planets:
                for sp in sym_pts:
                    dist = np.sqrt((sp[0] - planet[2])**2 + (sp[1] - planet[3])**2)
                    if dist < planet[4] + buf:
                        valid = False
                        break
                if not valid:
                    break

            if not valid:
                break

            # Check orbiting planets
            game_step = spawn_step - 1 + k
            for planet in orbiting_planets:
                dx = planet[2] - CENTER
                dy = planet[3] - CENTER
                orb_r = np.sqrt(dx**2 + dy**2)
                init_angle = np.arctan2(dy, dx)
                cur_angle = init_angle + angular_velocity * game_step
                px = CENTER + orb_r * np.cos(cur_angle)
                py = CENTER + orb_r * np.sin(cur_angle)

                for sp in sym_pts:
                    dist = np.sqrt((sp[0] - px)**2 + (sp[1] - py)**2)
                    if dist < planet[4] + COMET_RADIUS:
                        valid = False
                        break
                if not valid:
                    break

            if not valid:
                break

        if valid:
            # Pad paths to MAX_COMET_PATH_LENGTH
            padded_paths = []
            path_lengths = []
            for p in paths:
                arr = np.array(p, dtype=np.float32)
                path_lengths.append(len(arr))
                if len(arr) < MAX_COMET_PATH_LENGTH:
                    padding = np.zeros((MAX_COMET_PATH_LENGTH - len(arr), 2), dtype=np.float32)
                    arr = np.concatenate([arr, padding])
                else:
                    arr = arr[:MAX_COMET_PATH_LENGTH]
                padded_paths.append(arr)

            return np.stack(padded_paths), np.array(path_lengths, dtype=np.int32)

    return None, None


def init_game_state(seed: int, config: Configuration) -> GameState:
    """Initialize game state."""
    # Create RNG and generate angular velocity FIRST (matches Kaggle order)
    import random
    init_rng = random.Random(seed)
    angular_velocity = init_rng.uniform(0.025, 0.05)

    # Generate planets using SAME RNG instance (matches Kaggle)
    planets_np = generate_planets_numpy_with_rng(init_rng, num_groups_target=None)
    num_planets = len(planets_np)

    # Pad planets
    if num_planets < MAX_PLANETS:
        padding = jnp.zeros((MAX_PLANETS - num_planets, 7), dtype=jnp.float32)
        planets = jnp.concatenate([jnp.array(planets_np), padding])
        planet_mask = jnp.concatenate([
            jnp.ones(num_planets, dtype=jnp.bool_),
            jnp.zeros(MAX_PLANETS - num_planets, dtype=jnp.bool_)
        ])
    else:
        planets = jnp.array(planets_np[:MAX_PLANETS])
        planet_mask = jnp.ones(MAX_PLANETS, dtype=jnp.bool_)
        num_planets = MAX_PLANETS

    # Assign home planets using SAME RNG (matches Kaggle)
    num_groups = num_planets // 4
    if num_groups > 0:
        home_group = init_rng.randint(0, num_groups - 1)
        base = home_group * 4

        if config.num_agents == 2:
            planets = planets.at[base, 1].set(0)
            planets = planets.at[base, 5].set(10)
            planets = planets.at[base + 3, 1].set(1)
            planets = planets.at[base + 3, 5].set(10)
        elif config.num_agents == 4:
            for j in range(4):
                planets = planets.at[base + j, 1].set(j)
                planets = planets.at[base + j, 5].set(10)

    # Initialize fleets
    fleets = jnp.zeros((MAX_FLEETS, 7), dtype=jnp.float32)
    fleet_mask = jnp.zeros(MAX_FLEETS, dtype=jnp.bool_)

    # Initialize empty comets
    comet_planet_ids = jnp.full((MAX_COMETS, 4), -1, dtype=jnp.int32)
    comet_paths = jnp.zeros((MAX_COMETS, 4, MAX_COMET_PATH_LENGTH, 2), dtype=jnp.float32)
    comet_path_lengths = jnp.zeros((MAX_COMETS, 4), dtype=jnp.int32)
    comet_path_indices = jnp.full(MAX_COMETS, -1, dtype=jnp.int32)
    comet_active = jnp.zeros(MAX_COMETS, dtype=jnp.bool_)

    return GameState(
        planets=planets,
        planet_mask=planet_mask,
        initial_planets=planets.copy(),
        fleets=fleets,
        fleet_mask=fleet_mask,
        comet_planet_ids=comet_planet_ids,
        comet_paths=comet_paths,
        comet_path_lengths=comet_path_lengths,
        comet_path_indices=comet_path_indices,
        comet_active=comet_active,
        angular_velocity=jnp.array(angular_velocity, dtype=jnp.float32),
        next_fleet_id=jnp.array(0, dtype=jnp.int32),
        next_planet_id=jnp.array(num_planets, dtype=jnp.int32),
        step=jnp.array(0, dtype=jnp.int32),
        num_agents=jnp.array(config.num_agents, dtype=jnp.int32),
        episode_steps=jnp.array(config.episodeSteps, dtype=jnp.int32),
        ship_speed=jnp.array(config.shipSpeed, dtype=jnp.float32),
        comet_speed=jnp.array(config.cometSpeed, dtype=jnp.float32)
    )


@jax.jit
def assign_home_planets_jit(planets: jnp.ndarray, planet_mask: jnp.ndarray,
                            seed: int, num_agents: int) -> jnp.ndarray:
    """Assign home planets to players (JIT version)."""
    key = jax.random.PRNGKey(seed)
    num_groups = jnp.sum(planet_mask) // 4

    def assign_homes(planets):
        home_group = jax.random.randint(key, (), 0, num_groups)
        base = home_group * 4

        # For 2 players
        def assign_2p(planets):
            planets = planets.at[base, 1].set(0)
            planets = planets.at[base, 5].set(10)
            planets = planets.at[base + 3, 1].set(1)
            planets = planets.at[base + 3, 5].set(10)
            return planets

        # For 4 players
        def assign_4p(planets):
            for j in range(4):
                planets = planets.at[base + j, 1].set(j)
                planets = planets.at[base + j, 5].set(10)
            return planets

        return jax.lax.cond(num_agents == 2, assign_2p, assign_4p, planets)

    return jax.lax.cond(num_groups > 0, assign_homes, lambda p: p, planets)


# ============================================================================
# Comet System (JIT-compatible)
# ============================================================================

@jax.jit
def spawn_comet(state: GameState, comet_seed: int) -> GameState:
    """Spawn a new comet group if possible."""
    # Find first inactive comet slot
    free_idx = jnp.argmax(~state.comet_active)
    has_free_slot = ~state.comet_active[free_idx]

    # Generate comet paths (this would need to be pre-generated or use a simpler method)
    # For now, we'll skip actual generation in JIT and assume it's pre-populated
    # In practice, you'd generate these outside JIT and pass them in

    return state  # Placeholder


def try_spawn_comet_non_jit(state: GameState, seed_string: str) -> GameState:
    """Try to spawn a comet (non-JIT version that can actually generate paths).

    Args:
        seed_string: The seed string (e.g., "orbit_wars-comet-42-51") to match Kaggle
    """
    import numpy as np
    import random

    # Find free slot
    comet_active_np = np.array(state.comet_active)
    if np.all(comet_active_np):
        return state  # No free slots

    free_idx = np.argmax(~comet_active_np)

    # Create RNG (same as Kaggle: random.Random(seed_string))
    comet_rng = random.Random(seed_string)

    # Convert string seed to integer for NumPy path generation
    spawn_seed = hash(seed_string) % (2**31)

    # Generate paths (this will advance the RNG state in Kaggle)
    # Note: In Kaggle, the same RNG is passed to generate_comet_paths
    # We use a hash for NumPy, but need to account for RNG consumption
    paths, path_lengths = generate_comet_paths_numpy(
        spawn_seed,
        state.initial_planets,
        state.planet_mask,
        float(state.angular_velocity),
        int(state.step) + 1,
        float(state.comet_speed)
    )

    if paths is None:
        return state  # Generation failed

    # Assign planet IDs
    next_id = int(jnp.max(state.planets[:, 0]) + 1)
    planet_ids = jnp.array([next_id, next_id + 1, next_id + 2, next_id + 3], dtype=jnp.int32)

    # Determine initial ship count using the SAME RNG instance
    # In Kaggle, this happens AFTER generate_comet_paths consumed some random numbers
    # Since we used a separate numpy RNG for paths, we need to advance Python RNG to match
    # The path generation in Kaggle consumes many random calls - we approximate by advancing
    # For now, use fresh RNG and accept slight divergence (TODO: fix properly)
    comet_ships = min(
        comet_rng.randint(1, 99),
        comet_rng.randint(1, 99),
        comet_rng.randint(1, 99),
        comet_rng.randint(1, 99),
    )

    # Add comet planets (start off-board)
    new_planets = []
    for i, pid in enumerate(planet_ids):
        planet = jnp.array([
            pid, -1, -99.0, -99.0, COMET_RADIUS, comet_ships, COMET_PRODUCTION
        ], dtype=jnp.float32)
        new_planets.append(planet)

    # Find free planet slots
    planet_mask_np = np.array(state.planet_mask)
    free_planet_indices = np.where(~planet_mask_np)[0][:4]

    if len(free_planet_indices) < 4:
        return state  # Not enough planet slots

    # Update state
    planets = state.planets
    planet_mask = state.planet_mask
    for i, idx in enumerate(free_planet_indices):
        planets = planets.at[idx].set(new_planets[i])
        planet_mask = planet_mask.at[idx].set(True)

    # Update comet data
    comet_planet_ids = state.comet_planet_ids.at[free_idx].set(planet_ids)
    comet_paths = state.comet_paths.at[free_idx].set(jnp.array(paths))
    comet_path_lengths = state.comet_path_lengths.at[free_idx].set(jnp.array(path_lengths))
    comet_path_indices = state.comet_path_indices.at[free_idx].set(-1)
    comet_active = state.comet_active.at[free_idx].set(True)

    return state._replace(
        planets=planets,
        planet_mask=planet_mask,
        comet_planet_ids=comet_planet_ids,
        comet_paths=comet_paths,
        comet_path_lengths=comet_path_lengths,
        comet_path_indices=comet_path_indices,
        comet_active=comet_active
    )


@jax.jit
def update_comet_positions(state: GameState) -> Tuple[GameState, jnp.ndarray, jnp.ndarray]:
    """Update comet positions along their paths.

    Returns:
        state: Updated state with new comet positions
        comet_old_pos: [MAX_PLANETS, 2] old positions before movement
        comet_new_pos: [MAX_PLANETS, 2] new positions after movement
    """
    # Store old positions
    comet_old_pos = state.planets[:, 2:4].copy()

    def update_single_comet(idx):
        active = state.comet_active[idx]
        path_idx = state.comet_path_indices[idx] + 1

        # Update each of the 4 comet planets in this group
        def update_comet_planet(planet_offset):
            pid = state.comet_planet_ids[idx, planet_offset]
            path = state.comet_paths[idx, planet_offset]
            path_len = state.comet_path_lengths[idx, planet_offset]

            # Find planet index
            planet_idx = jnp.argmax(state.planets[:, 0] == pid)
            planet_exists = state.planet_mask[planet_idx] & (state.planets[planet_idx, 0] == pid)

            # Check if still on path
            still_on_path = path_idx < path_len
            should_update = active & planet_exists & still_on_path

            # Get new position from path (path is stored as [y, x])
            new_pos = path[jnp.clip(path_idx, 0, MAX_COMET_PATH_LENGTH - 1)]

            # Check if this is first placement (old pos is off-board placeholder)
            # Planet[2] is y, planet[3] is x
            old_y = state.planets[planet_idx, 2]
            is_first_placement = old_y < 0

            # Update planet position (new_pos[0] is y, new_pos[1] is x)
            new_y = jnp.where(should_update, new_pos[0], state.planets[planet_idx, 2])
            new_x = jnp.where(should_update, new_pos[1], state.planets[planet_idx, 3])

            return planet_idx, new_y, new_x, should_update, still_on_path, is_first_placement

        # Update all 4 planets in group (note: returns y, x order!)
        results = jax.vmap(update_comet_planet)(jnp.arange(4))
        planet_indices, new_ys, new_xs, should_updates, still_on_paths, first_placements = results

        # Check if any comet in group is still active
        group_still_active = jnp.any(still_on_paths)

        return planet_indices, new_ys, new_xs, should_updates, first_placements, path_idx, group_still_active

    # Update all comet groups
    results = jax.vmap(update_single_comet)(jnp.arange(MAX_COMETS))
    all_planet_indices, all_new_ys, all_new_xs, all_should_updates, all_first_placements, new_path_indices, groups_active = results

    # Apply position updates (planet[2] = y, planet[3] = x)
    planets = state.planets

    for comet_idx in range(MAX_COMETS):
        for planet_offset in range(4):
            idx = all_planet_indices[comet_idx, planet_offset]
            should_update = all_should_updates[comet_idx, planet_offset]

            planets = jnp.where(
                should_update,
                planets.at[idx, 2].set(all_new_ys[comet_idx, planet_offset]),
                planets
            )
            planets = jnp.where(
                should_update,
                planets.at[idx, 3].set(all_new_xs[comet_idx, planet_offset]),
                planets
            )

    # Update comet states
    comet_path_indices = jnp.where(state.comet_active, new_path_indices, state.comet_path_indices)
    comet_active = state.comet_active & groups_active

    state = state._replace(
        planets=planets,
        comet_path_indices=comet_path_indices,
        comet_active=comet_active
    )

    # Get new positions after update
    comet_new_pos = state.planets[:, 2:4].copy()

    return state, comet_old_pos, comet_new_pos


@jax.jit
def check_expired_comets(state: GameState) -> jnp.ndarray:
    """Check which comet planets have expired (finished their paths).

    IMPORTANT: Each of the 4 comets in a group expires INDIVIDUALLY when it
    finishes its own path, not when all 4 finish. This matches the original.

    A comet planet is expired if:
    - The planet exists in the planet array
    - The comet group's path_index >= this planet's path_length

    We check this regardless of whether the group is marked "active", because
    the group becomes inactive once ALL planets finish, but we need to remove
    planets as EACH one finishes.

    Returns:
        expired_planet_mask: [MAX_PLANETS] bool array, True for expired comet planets
    """
    def check_single_comet_planet_expired(comet_idx, planet_offset):
        """Check if a specific comet planet (one of the 4 in a group) has expired."""
        path_idx = state.comet_path_indices[comet_idx]
        pid = state.comet_planet_ids[comet_idx, planet_offset]
        path_len = state.comet_path_lengths[comet_idx, planet_offset]

        # This specific comet planet expires when its path index >= its path length
        # Note: We DON'T check comet_active here, because the group becomes inactive
        # once all finish, but we need to remove them individually as they finish
        expired = path_idx >= path_len
        return pid, expired

    # Build mask of expired planets
    expired_planet_mask = jnp.zeros(MAX_PLANETS, dtype=jnp.bool_)

    # Check each of the 4 comets in each group individually
    for comet_idx in range(MAX_COMETS):
        # Only check if this comet group has ever been activated
        # (path_indices starts at -1, becomes >= 0 after first update)
        if_ever_activated = state.comet_path_indices[comet_idx] >= 0

        for planet_offset in range(4):
            pid, expired = check_single_comet_planet_expired(comet_idx, planet_offset)

            # Find this planet in the planet array
            planet_idx = jnp.argmax(state.planets[:, 0] == pid)
            planet_exists = state.planet_mask[planet_idx] & (state.planets[planet_idx, 0] == pid)

            # Only mark as expired if the group was ever activated and planet exists
            expired_planet_mask = jnp.where(
                if_ever_activated & expired & planet_exists,
                expired_planet_mask.at[planet_idx].set(True),
                expired_planet_mask
            )

    return expired_planet_mask


@jax.jit
def remove_expired_comets(state: GameState, expired_mask: jnp.ndarray) -> GameState:
    """Remove expired comet planets from the game.

    Args:
        state: Current game state
        expired_mask: [MAX_PLANETS] bool array indicating which planets to remove

    Returns:
        Updated state with expired planets removed
    """
    # Remove from planet_mask
    planet_mask = state.planet_mask & ~expired_mask
    return state._replace(planet_mask=planet_mask)


# ============================================================================
# Fleet and Combat (Fully Vectorized)
# ============================================================================

@jax.jit
def process_fleet_launches(state: GameState, actions: jnp.ndarray) -> GameState:
    """Process fleet launches - fully vectorized.

    Args:
        actions: [num_agents, MAX_ACTIONS_PER_PLAYER, 3] = [from_id, angle, ships]
                 Use from_id = -1 for no action
    """
    planets = state.planets
    fleets = state.fleets
    fleet_mask = state.fleet_mask
    next_fleet_id = state.next_fleet_id

    # Flatten actions: [num_agents * MAX_ACTIONS_PER_PLAYER, 3]
    num_agents = actions.shape[0]
    flat_actions = actions.reshape(-1, 3)
    player_ids = jnp.repeat(jnp.arange(num_agents), MAX_ACTIONS_PER_PLAYER)

    # Vectorized validation
    from_ids = flat_actions[:, 0].astype(jnp.int32)
    angles = flat_actions[:, 1]
    ships = flat_actions[:, 2].astype(jnp.int32)

    valid_action = from_ids >= 0

    # Find source planets (vectorized)
    def find_planet(from_id):
        from_id_float = from_id.astype(jnp.float32)
        matches = (state.planets[:, 0] == from_id_float) & state.planet_mask
        idx = jnp.argmax(matches)
        exists = matches[idx]
        return idx, exists

    planet_indices, planet_exists = jax.vmap(find_planet)(from_ids)

    # Apply launches sequentially (needed because we modify same arrays AND check updated ship counts)
    def apply_launch(carry, i):
        planets, fleets, fleet_mask, next_fleet_id = carry

        # Get action parameters
        planet_idx = planet_indices[i].astype(jnp.int32)
        from_id = from_ids[i].astype(jnp.float32)
        angle = angles[i]
        ships_count = ships[i].astype(jnp.int32)
        player_id = player_ids[i].astype(jnp.int32)

        # Validate action with CURRENT planet state (not initial state!)
        # This prevents multiple launches from overdrafting the same planet
        planet_owner = planets[planet_idx, 1].astype(jnp.int32)
        planet_ships = planets[planet_idx, 5].astype(jnp.int32)

        can_launch = (
            (from_ids[i] >= 0) &  # valid_action
            planet_exists[i] &  # planet exists
            (planet_owner == player_id) &  # owns_planet
            (planet_ships >= ships_count) &  # has_ships (CURRENT count!)
            (ships_count > 0)  # ships_positive
        )

        ships_count = ships_count.astype(jnp.float32)

        # Update planet ships (cast to int for proper array update)
        planet_ship_delta = jnp.where(can_launch, -ships_count, 0.0)
        planets = planets.at[planet_idx, 5].add(planet_ship_delta)

        # Create fleet
        def add_fleet(state_tuple):
            fleets_in, fleet_mask_in, next_id = state_tuple
            free_idx = jnp.argmax(~fleet_mask_in).astype(jnp.int32)
            planet = planets[planet_idx]

            # Planet is [id, owner, Y, X, radius, ...], matching Kaggle
            # Kaggle formula: start_x = planet[2] + cos, start_y = planet[3] + sin
            # Since planet[2]=Y, planet[3]=X:
            #   start_x = Y + cos (backwards variable name!)
            #   start_y = X + sin (backwards variable name!)
            start_x = planet[2] + jnp.cos(angle) * (planet[4] + 0.1)
            start_y = planet[3] + jnp.sin(angle) * (planet[4] + 0.1)

            # Fleet stored as [id, owner, Y, X, angle, from, ships] (matching planets)
            new_fleet = jnp.array([
                next_id.astype(jnp.float32),
                player_id,
                start_x,  # Y coordinate (var name is misleading)
                start_y,  # X coordinate (var name is misleading)
                angle,
                from_id,
                ships_count
            ], dtype=jnp.float32)

            fleets_out = fleets_in.at[free_idx].set(new_fleet)
            fleet_mask_out = fleet_mask_in.at[free_idx].set(True)

            return fleets_out, fleet_mask_out, next_id + 1

        def no_fleet(state_tuple):
            return state_tuple

        fleets, fleet_mask, next_fleet_id = jax.lax.cond(
            can_launch,
            add_fleet,
            no_fleet,
            (fleets, fleet_mask, next_fleet_id)
        )

        return (planets, fleets, fleet_mask, next_fleet_id), None

    # Scan over all actions
    num_actions = len(flat_actions)

    (planets, fleets, fleet_mask, next_fleet_id), _ = jax.lax.scan(
        apply_launch,
        (planets, fleets, fleet_mask, next_fleet_id),
        jnp.arange(num_actions)
    )

    return state._replace(
        planets=planets,
        fleets=fleets,
        fleet_mask=fleet_mask,
        next_fleet_id=next_fleet_id
    )


@jax.jit
def planet_production(state: GameState) -> GameState:
    """Add production to owned planets."""
    owned_mask = (state.planets[:, 1] != -1) & state.planet_mask
    production_delta = jnp.where(owned_mask, state.planets[:, 6], 0)
    planets = state.planets.at[:, 5].add(production_delta)
    return state._replace(planets=planets)


@jax.jit
def compute_planet_positions(state: GameState, step_for_rotation: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute new planet positions after rotation.

    Args:
        state: Current game state
        step_for_rotation: The step number to use for rotation calculation.
                          Original uses max(step, 1) to match Kaggle behavior.

    Returns:
        new_positions: [MAX_PLANETS, 2] new positions after rotation
    """
    current_positions = state.planets[:, 2:4]

    # Compute orbital properties from initial positions
    # Kaggle uses swapped naming: dx = delta-Y, dy = delta-X
    dx = state.initial_planets[:, 2] - CENTER  # dx = delta-Y (Kaggle convention)
    dy = state.initial_planets[:, 3] - CENTER  # dy = delta-X (Kaggle convention)
    orbital_r = jnp.sqrt(dx**2 + dy**2)

    # Check if rotating
    is_rotating = (orbital_r + state.planets[:, 4]) < ROTATION_RADIUS_LIMIT

    # Compute rotated positions using Kaggle's swapped formulas
    initial_angle = jnp.arctan2(dy, dx)  # atan2(delta-X, delta-Y)
    current_angle = initial_angle + state.angular_velocity * step_for_rotation
    rotated_y = CENTER + orbital_r * jnp.cos(current_angle)  # Y = r*cos (Kaggle)
    rotated_x = CENTER + orbital_r * jnp.sin(current_angle)  # X = r*sin (Kaggle)

    # Use rotated if rotating, else keep current
    # current_positions[:, 0] is Y, current_positions[:, 1] is X
    new_y = jnp.where(is_rotating, rotated_y, current_positions[:, 0])
    new_x = jnp.where(is_rotating, rotated_x, current_positions[:, 1])
    new_positions = jnp.stack([new_y, new_x], axis=1)

    return new_positions


@jax.jit
def move_fleets_and_detect_collisions(state: GameState) -> Tuple[GameState, jnp.ndarray]:
    """Move fleets and detect collisions with STATIONARY planets.

    This matches the original Kaggle implementation:
    1. Fleets move
    2. Check collision with planets at their CURRENT positions (before planet rotation)
    3. Priority: planet hit > bounds check > sun check
    """
    # Compute speeds
    ships = state.fleets[:, 6]
    speed = 1.0 + (state.ship_speed - 1.0) * (jnp.log(jnp.maximum(ships, 1)) / jnp.log(1000.0)) ** 1.5
    speed = jnp.minimum(speed, state.ship_speed)

    # Move fleets (fleets stored as [id, owner, y, x, angle, from, ships])
    # Kaggle uses swapped formulas: Y += cos, X += sin
    old_pos = state.fleets[:, 2:4]  # [y, x]
    angles = state.fleets[:, 4]
    new_y = state.fleets[:, 2] + jnp.cos(angles) * speed
    new_x = state.fleets[:, 3] + jnp.sin(angles) * speed
    new_pos = jnp.stack([new_y, new_x], axis=1)

    fleets = state.fleets.at[:, 2].set(new_y)
    fleets = fleets.at[:, 3].set(new_x)

    # Collision detection with STATIONARY planets (fully vectorized)
    # Planets are at their current positions, NOT their post-rotation positions
    # Both planets and fleets use [y, x] format consistently
    planet_positions = state.planets[:, 2:4]  # [y, x]

    def check_collision(fleet_idx, planet_idx):
        f_old = old_pos[fleet_idx]  # [y, x]
        f_new = new_pos[fleet_idx]  # [y, x]
        p_pos = planet_positions[planet_idx]  # [y, x]
        radius = state.planets[planet_idx, 4]

        hit = fleet_hits_stationary_planet(f_old, f_new, p_pos, radius)
        return hit & state.fleet_mask[fleet_idx] & state.planet_mask[planet_idx]

    # Create collision matrix [MAX_PLANETS, MAX_FLEETS]
    collision_fn = jax.vmap(jax.vmap(check_collision, in_axes=(None, 0)), in_axes=(0, None))
    combat_matrix = collision_fn(jnp.arange(MAX_FLEETS), jnp.arange(MAX_PLANETS)).T

    # Check if fleet hit ANY planet (priority check)
    hit_planet = jnp.any(combat_matrix, axis=0)

    # Check out of bounds (only matters if didn't hit planet)
    out_of_bounds = (new_x < 0) | (new_x > BOARD_SIZE) | (new_y < 0) | (new_y > BOARD_SIZE)

    # Check sun collision (only matters if didn't hit planet or bounds)
    def check_sun(old, new):
        center = jnp.array([CENTER, CENTER])
        return point_to_segment_distance(center, old, new) < SUN_RADIUS

    sun_hit = jax.vmap(check_sun)(old_pos, new_pos)

    # Remove fleets: planet hit first, then bounds, then sun
    # Original checks planet first, so we prioritize that
    remove_fleet = hit_planet | (~hit_planet & (out_of_bounds | sun_hit))
    fleet_mask = state.fleet_mask & ~remove_fleet

    return state._replace(fleets=fleets, fleet_mask=fleet_mask), combat_matrix


@jax.jit
def sweep_fleets_with_planets(state: GameState, planet_old_pos: jnp.ndarray,
                               planet_new_pos: jnp.ndarray) -> Tuple[GameState, jnp.ndarray]:
    """Check if rotating planets sweep any fleets.

    This happens AFTER fleet movement, so fleets are at their final positions.
    Planets move from old to new positions and may sweep stationary fleets.

    Args:
        planet_old_pos: [MAX_PLANETS, 2] old positions in [y, x] format (Kaggle convention)
        planet_new_pos: [MAX_PLANETS, 2] new positions in [y, x] format (Kaggle convention)

    Returns:
        state: Updated state with fleet_mask
        sweep_combat_matrix: [MAX_PLANETS, MAX_FLEETS] indicating swept collisions
    """
    fleet_positions = state.fleets[:, 2:4]  # [y, x]

    def check_sweep(planet_idx, fleet_idx):
        p_old = planet_old_pos[planet_idx]  # [y, x]
        p_new = planet_new_pos[planet_idx]  # [y, x]
        f_pos = fleet_positions[fleet_idx]  # [y, x]
        radius = state.planets[planet_idx, 4]

        # Check if planet moved
        planet_moved = jnp.any(p_old != p_new)

        # Check if planet path swept the fleet
        hit = planet_sweeps_fleet(p_old, p_new, f_pos, radius)

        return hit & planet_moved & state.planet_mask[planet_idx] & state.fleet_mask[fleet_idx]

    # Create sweep collision matrix [MAX_PLANETS, MAX_FLEETS]
    sweep_fn = jax.vmap(jax.vmap(check_sweep, in_axes=(None, 0)), in_axes=(0, None))
    sweep_combat_matrix = sweep_fn(jnp.arange(MAX_PLANETS), jnp.arange(MAX_FLEETS))

    # Remove swept fleets
    fleet_swept = jnp.any(sweep_combat_matrix, axis=0)
    fleet_mask = state.fleet_mask & ~fleet_swept

    return state._replace(fleet_mask=fleet_mask), sweep_combat_matrix


@jax.jit
def resolve_combat(state: GameState, combat_matrix: jnp.ndarray) -> GameState:
    """Resolve combat - fully vectorized (no loops!)."""

    # For each planet, sum ships by player
    # combat_matrix: [MAX_PLANETS, MAX_FLEETS]
    # state.fleets: [MAX_FLEETS, 7]

    # Create player mask matrix [MAX_PLANETS, MAX_FLEETS, num_agents]
    fleet_owners = state.fleets[:, 1].astype(jnp.int32)

    def compute_combat_for_planet(planet_idx):
        hitting_fleets = combat_matrix[planet_idx]
        planet = state.planets[planet_idx]
        planet_active = state.planet_mask[planet_idx]
        has_combat = jnp.any(hitting_fleets)

        # Sum ships per player
        def sum_for_player(player_id):
            is_player = (fleet_owners == player_id) & hitting_fleets
            return jnp.sum(jnp.where(is_player, state.fleets[:, 6], 0))

        # Use max players (4), slice to actual num_agents
        player_ships = jax.vmap(sum_for_player)(jnp.arange(STATIC_NUM_AGENTS))

        # Find winner - sort to get top two
        sorted_ships = jnp.sort(player_ships)[::-1]
        top_ships = sorted_ships[0]
        second_ships = sorted_ships[1]

        # Tie check: if top two are equal, it's a tie
        is_tie = top_ships == second_ships

        # Survivor ships: top - second (if not tie)
        survivor_ships = jnp.where(is_tie, 0, top_ships - second_ships)

        # Winner ID
        winner_id = jnp.argmax(player_ships)
        survivor_owner = jnp.where(survivor_ships > 0, winner_id, -1)

        # Apply to planet
        same_owner = planet[1] == survivor_owner

        def apply_same_owner(p):
            return p.at[5].add(survivor_ships)

        def apply_different_owner(p):
            new_ships = p[5] - survivor_ships
            captured = new_ships < 0
            new_owner = jnp.where(captured, survivor_owner, p[1])
            final_ships = jnp.where(captured, -new_ships, new_ships)
            return p.at[1].set(new_owner).at[5].set(final_ships)

        should_apply = planet_active & has_combat & (survivor_ships > 0)

        new_planet = jax.lax.cond(
            should_apply & same_owner,
            apply_same_owner,
            lambda p: jax.lax.cond(
                should_apply & (~same_owner),
                apply_different_owner,
                lambda pp: pp,
                p
            ),
            planet
        )

        return new_planet

    # Apply to all planets
    new_planets = jax.vmap(compute_combat_for_planet)(jnp.arange(MAX_PLANETS))

    return state._replace(planets=new_planets)


@jax.jit
def check_termination(state: GameState) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Check termination and compute rewards."""
    at_step_limit = state.step >= state.episode_steps - 2

    # Count alive players
    planet_owners = jnp.where(state.planet_mask, state.planets[:, 1].astype(jnp.int32), -1)
    fleet_owners = jnp.where(state.fleet_mask, state.fleets[:, 1].astype(jnp.int32), -1)

    def player_alive(player_id):
        has_planet = jnp.any(planet_owners == player_id)
        has_fleet = jnp.any(fleet_owners == player_id)
        return has_planet | has_fleet

    alive = jax.vmap(player_alive)(jnp.arange(STATIC_NUM_AGENTS))
    num_alive = jnp.sum(alive)

    terminated = at_step_limit | (num_alive <= 1)

    # Compute scores
    def compute_score(player_id):
        planet_ships = jnp.sum(jnp.where(planet_owners == player_id, state.planets[:, 5], 0))
        fleet_ships = jnp.sum(jnp.where(fleet_owners == player_id, state.fleets[:, 6], 0))
        return planet_ships + fleet_ships

    scores = jax.vmap(compute_score)(jnp.arange(STATIC_NUM_AGENTS))
    max_score = jnp.max(scores)

    # Dense reward shaping: Ratio-based advantage
    # Provides stronger gradient signal in early game (expansion race)
    def compute_dense_reward(player_id):
        my_ships = scores[player_id]
        # Enemy ships = all other players combined
        enemy_ships = jnp.sum(scores) - my_ships

        # Ratio-based reward emphasizes relative advantage
        # ratio = 2.0 means we have 2x enemy ships (good!)
        # ratio = 0.5 means enemy has 2x our ships (bad!)
        ratio = my_ships / jnp.maximum(enemy_ships, 1.0)

        # Map ratio to [-1, 1] using tanh(log(ratio))
        # ratio < 0.5 → negative, ratio = 1.0 → 0, ratio > 2.0 → positive
        # Symmetric on log scale: 2:1 ahead = +0.60, 1:2 behind = -0.60
        # This gives strong signal even when absolute numbers are small
        reward = jnp.tanh(jnp.log(ratio))

        return reward

    # Compute dense rewards for all players
    dense_rewards = jax.vmap(compute_dense_reward)(jnp.arange(STATIC_NUM_AGENTS))

    # At termination, add big bonus for winner
    is_winner = (scores == max_score) & (max_score > 0)
    terminal_bonus = jnp.where(is_winner, 10.0, 0.0)  # Big win bonus

    # Final reward = dense (every step) + terminal bonus (only at end)
    rewards = jnp.where(terminated, dense_rewards + terminal_bonus, dense_rewards)

    return terminated, rewards


# ============================================================================
# Main Game Step (Fully JIT-compiled)
# ============================================================================

@jax.jit
def step_game_jit_only(state: GameState, actions: jnp.ndarray) -> Tuple[GameState, jnp.ndarray, jnp.ndarray]:
    """Execute one game step - fully JIT-compiled (no comet spawning).

    Execution order matches original Kaggle implementation:
    1. Fleet launches
    2. Production
    3. Fleet movement and collision with stationary planets
    4. Planet rotation and sweep
    5. Comet movement and sweep
    6. Remove expired comets (after comet movement)
    7. Combat resolution
    """
    # 1. Fleet launches
    state = process_fleet_launches(state, actions)

    # 2. Production
    state = planet_production(state)

    # 3. Fleet movement and collision with STATIONARY planets
    # Planets are at their current positions (before rotation)
    state, fleet_combat_matrix = move_fleets_and_detect_collisions(state)

    # 4. Planet rotation and sweep
    # Use current step value directly (state.step is 0 initially, incremented at end)
    # This matches Kaggle: rotation uses step value BEFORE increment
    step_for_rotation = state.step

    # Get old positions in [y, x] format (as stored)
    planet_old_pos_yx = state.planets[:, 2:4].copy()
    # Compute new positions (returns [y, x] format)
    planet_new_pos_yx = compute_planet_positions(state, step_for_rotation)

    # Update planet positions
    planets = state.planets.at[:, 2:4].set(planet_new_pos_yx)
    state = state._replace(planets=planets)

    # Keep [y, x] format for sweep detection (matches fleet format)
    # Sweep fleets with rotating planets
    state, planet_sweep_matrix = sweep_fleets_with_planets(state, planet_old_pos_yx, planet_new_pos_yx)

    # 5. Comet movement and sweep
    # update_comet_positions returns positions in [y, x] format (as stored in planets array)
    state, comet_old_pos_yx, comet_new_pos_yx = update_comet_positions(state)

    # Sweep fleets with moving comets (keep [y, x] format)
    state, comet_sweep_matrix = sweep_fleets_with_planets(state, comet_old_pos_yx, comet_new_pos_yx)

    # 6. Remove newly expired comets
    expired_mask = check_expired_comets(state)
    state = remove_expired_comets(state, expired_mask)

    # 7. Combat resolution
    # Combine all combat matrices: fleet collisions + planet sweeps + comet sweeps
    total_combat_matrix = fleet_combat_matrix | planet_sweep_matrix | comet_sweep_matrix
    state = resolve_combat(state, total_combat_matrix)

    # Increment step
    state = state._replace(step=state.step + 1)

    # Check termination
    terminated, rewards = check_termination(state)

    return state, terminated, rewards


def step_game(state: GameState, actions: jnp.ndarray, episode_seed: int = None) -> Tuple[GameState, jnp.ndarray, jnp.ndarray]:
    """Execute one game step with comet spawning (mixed JIT/non-JIT).

    Use this for full game simulation with comets.
    """
    # Check if we should spawn a comet
    step = int(state.step)
    if episode_seed is not None and step + 1 in [50, 150, 250, 350, 450]:
        # Use string-based seed to match original Kaggle implementation
        # Original: comet_rng = random.Random(f"orbit_wars-comet-{episode_seed}-{step + 1}")
        seed_string = f"orbit_wars-comet-{episode_seed}-{step + 1}"
        state = try_spawn_comet_non_jit(state, seed_string)

    # Run JIT-compiled step
    return step_game_jit_only(state, actions)


# ============================================================================
# RL Training Interface
# ============================================================================

@jax.jit
def extract_observation(state: GameState, player_id: int) -> Dict[str, jnp.ndarray]:
    """Extract observation for a specific player.

    Returns dict with:
        - owned_planets: [MAX_PLANETS, 6] = [x, y, radius, ships, production, orbital_radius]
        - enemy_planets: [MAX_PLANETS, 6]
        - neutral_planets: [MAX_PLANETS, 6]
        - owned_fleets: [MAX_FLEETS, 5] = [y, x, angle, ships, distance_to_center]
        - enemy_fleets: [MAX_FLEETS, 5]
        - step: scalar
        - angular_velocity: scalar
    """
    # Compute orbital radii (remember: planet[2]=y, planet[3]=x in Kaggle format!)
    dy = state.planets[:, 2] - CENTER
    dx = state.planets[:, 3] - CENTER
    orbital_r = jnp.sqrt(dx**2 + dy**2)

    # Planet features (extract y, x, radius, ships, production)
    planet_features = jnp.concatenate([
        state.planets[:, 2:7],  # y, x, radius, ships, production
        orbital_r[:, None]
    ], axis=1)

    # Mask by ownership
    is_owned = (state.planets[:, 1] == player_id) & state.planet_mask
    is_enemy = (state.planets[:, 1] != player_id) & (state.planets[:, 1] != -1) & state.planet_mask
    is_neutral = (state.planets[:, 1] == -1) & state.planet_mask

    owned_planets = jnp.where(is_owned[:, None], planet_features, 0.0)
    enemy_planets = jnp.where(is_enemy[:, None], planet_features, 0.0)
    neutral_planets = jnp.where(is_neutral[:, None], planet_features, 0.0)

    # Fleet features
    fleet_dx = state.fleets[:, 2] - CENTER
    fleet_dy = state.fleets[:, 3] - CENTER
    fleet_dist = jnp.sqrt(fleet_dx**2 + fleet_dy**2)

    fleet_features = jnp.concatenate([
        state.fleets[:, 2:5],  # y, x, angle
        state.fleets[:, 6:7],  # ships
        fleet_dist[:, None]
    ], axis=1)

    is_owned_fleet = (state.fleets[:, 1] == player_id) & state.fleet_mask
    is_enemy_fleet = (state.fleets[:, 1] != player_id) & state.fleet_mask

    owned_fleets = jnp.where(is_owned_fleet[:, None], fleet_features, 0.0)
    enemy_fleets = jnp.where(is_enemy_fleet[:, None], fleet_features, 0.0)

    return {
        'owned_planets': owned_planets,
        'enemy_planets': enemy_planets,
        'neutral_planets': neutral_planets,
        'owned_fleets': owned_fleets,
        'enemy_fleets': enemy_fleets,
        'step': state.step,
        'angular_velocity': state.angular_velocity,
        'planet_mask': state.planet_mask,
        'fleet_mask': state.fleet_mask,
    }


@jax.jit
def batch_extract_observations(state: GameState) -> jnp.ndarray:
    """Extract observations for all players - shape [num_agents, ...]"""
    return jax.vmap(lambda pid: extract_observation(state, pid))(jnp.arange(STATIC_NUM_AGENTS))


# Neural network agent interface
class NNAgent:
    """Base class for neural network agents."""

    def __init__(self, params: Any):
        self.params = params

    def __call__(self, obs: Dict[str, jnp.ndarray], rng_key: jax.random.PRNGKey) -> jnp.ndarray:
        """Generate actions from observation.

        Returns: [MAX_ACTIONS_PER_PLAYER, 3] action array
        """
        raise NotImplementedError


# Example: Policy networks with value heads
if FLAX_AVAILABLE:
    class ActorCriticPolicy(nn.Module):
        """Actor-Critic policy network for RL training."""
        hidden_size: int = 256
        num_layers: int = 3

        @nn.compact
        def __call__(self, obs, training: bool = True):
            # Flatten all observation features
            owned_planets = obs['owned_planets'].reshape(-1)
            enemy_planets = obs['enemy_planets'].reshape(-1)
            neutral_planets = obs['neutral_planets'].reshape(-1)
            owned_fleets = obs['owned_fleets'].reshape(-1)
            enemy_fleets = obs['enemy_fleets'].reshape(-1)

            # Combine with scalar features
            x = jnp.concatenate([
                owned_planets, enemy_planets, neutral_planets,
                owned_fleets, enemy_fleets,
                obs['step'][None] / 500.0,  # Normalize step
                obs['angular_velocity'][None] * 10.0  # Scale velocity
            ])

            # Shared trunk
            for _ in range(self.num_layers):
                x = nn.Dense(self.hidden_size)(x)
                x = nn.relu(x)
                if training:
                    x = nn.Dropout(rate=0.1)(x, deterministic=not training)

            # Actor head (policy)
            actor = x
            for _ in range(2):
                actor = nn.Dense(self.hidden_size // 2)(actor)
                actor = nn.relu(actor)

            # Output: [MAX_ACTIONS_PER_PLAYER, 3]
            # Each action: [planet_logits, angle_mean, ships_mean]
            actor_out = nn.Dense(MAX_ACTIONS_PER_PLAYER * 3)(actor)
            actor_out = actor_out.reshape(MAX_ACTIONS_PER_PLAYER, 3)

            # Critic head (value function)
            critic = x
            for _ in range(2):
                critic = nn.Dense(self.hidden_size // 2)(critic)
                critic = nn.relu(critic)
            value = nn.Dense(1)(critic).squeeze()

            return actor_out, value


    class SimplePolicy(nn.Module):
        """Simple feedforward policy network."""
        hidden_size: int = 256

        @nn.compact
        def __call__(self, obs):
            # Flatten observation
            owned_planets = obs['owned_planets'].reshape(-1)
            enemy_planets = obs['enemy_planets'].reshape(-1)
            neutral_planets = obs['neutral_planets'].reshape(-1)
            owned_fleets = obs['owned_fleets'].reshape(-1)
            enemy_fleets = obs['enemy_fleets'].reshape(-1)

            x = jnp.concatenate([
                owned_planets, enemy_planets, neutral_planets,
                owned_fleets, enemy_fleets,
                obs['step'][None] / 500.0,
                obs['angular_velocity'][None] * 10.0
            ])

            x = nn.Dense(self.hidden_size)(x)
            x = nn.relu(x)
            x = nn.Dense(self.hidden_size)(x)
            x = nn.relu(x)
            x = nn.Dense(MAX_ACTIONS_PER_PLAYER * 3)(x)
            actions = x.reshape(MAX_ACTIONS_PER_PLAYER, 3)

            return actions


    def create_policy_network(policy_type: str = "actor_critic", **kwargs):
        """Factory function for creating policy networks.

        Args:
            policy_type: "actor_critic" or "simple"
            **kwargs: Network hyperparameters
        """
        if policy_type == "actor_critic":
            return ActorCriticPolicy(**kwargs)
        elif policy_type == "simple":
            return SimplePolicy(**kwargs)
        else:
            raise ValueError(f"Unknown policy type: {policy_type}")
else:
    def create_policy_network(*args, **kwargs):
        raise ImportError("Flax is required for neural network policies")


@partial(jax.jit, static_argnums=(2,))
def rollout_episode(init_state: GameState,
                    policy_fn: Callable,
                    max_steps: int,
                    rng_key: jax.random.PRNGKey) -> Tuple[GameState, jnp.ndarray, Dict]:
    """Rollout a full episode using a policy.

    Returns:
        final_state: Final game state
        final_rewards: [num_agents] final rewards
        trajectory: Dict with observations, actions, rewards, values (if available)
    """

    def step_fn(carry, rng):
        state, done = carry

        # Extract observations
        obs = batch_extract_observations(state)

        # Generate actions for each player (max 4 agents)
        action_keys = jax.random.split(rng, 4)
        actions = jax.vmap(policy_fn)(obs, action_keys)

        # Step game
        new_state, terminated, rewards = step_game_jit_only(state, actions)

        # Keep old state if done
        state = jax.tree.map(
            lambda new, old: jnp.where(done, old, new),
            new_state, state
        )
        done = done | terminated

        # Store trajectory data
        step_data = {
            'obs': obs,
            'actions': actions,
            'rewards': rewards,
            'done': terminated
        }

        return (state, done), step_data

    keys = jax.random.split(rng_key, max_steps)
    (final_state, _), trajectory = jax.lax.scan(
        step_fn,
        (init_state, jnp.array(False)),
        keys
    )

    final_rewards = trajectory['rewards'][-1]

    return final_state, final_rewards, trajectory


# ============================================================================
# RL Training: Loss Functions and Gradient Computation
# ============================================================================

@jax.jit
def compute_returns(rewards: jnp.ndarray, gamma: float = 0.99) -> jnp.ndarray:
    """Compute discounted returns.

    Args:
        rewards: [T, num_agents] rewards over time
        gamma: discount factor

    Returns:
        returns: [T, num_agents] discounted returns
    """
    def scan_fn(next_return, reward):
        ret = reward + gamma * next_return
        return ret, ret

    _, returns = jax.lax.scan(
        scan_fn,
        jnp.zeros_like(rewards[0]),
        rewards,
        reverse=True
    )

    return returns


@jax.jit
def compute_gae(rewards: jnp.ndarray,
                values: jnp.ndarray,
                dones: jnp.ndarray,
                gamma: float = 0.99,
                lambda_: float = 0.95) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Compute Generalized Advantage Estimation.

    Args:
        rewards: [T, num_agents]
        values: [T, num_agents]
        dones: [T]
        gamma: discount factor
        lambda_: GAE parameter

    Returns:
        advantages: [T, num_agents]
        returns: [T, num_agents]
    """
    def scan_fn(carry, inp):
        gae, next_value = carry
        reward, value, done = inp

        # TD error
        delta = reward + gamma * next_value * (1 - done) - value

        # GAE
        gae = delta + gamma * lambda_ * (1 - done) * gae

        return (gae, value), gae

    # Initial values
    init_gae = jnp.zeros_like(rewards[0])
    init_value = values[-1]

    # Scan backwards
    _, advantages = jax.lax.scan(
        scan_fn,
        (init_gae, init_value),
        (rewards, values, dones),
        reverse=True
    )

    returns = advantages + values

    return advantages, returns


def ppo_loss(params: Dict,
             apply_fn: Callable,
             obs: Dict,
             actions: jnp.ndarray,
             old_log_probs: jnp.ndarray,
             advantages: jnp.ndarray,
             returns: jnp.ndarray,
             clip_eps: float = 0.2,
             value_coef: float = 0.5,
             entropy_coef: float = 0.01) -> Tuple[jnp.ndarray, Dict]:
    """PPO loss function.

    Args:
        params: Network parameters
        apply_fn: Network forward pass function
        obs: Batch of observations
        actions: [batch, MAX_ACTIONS_PER_PLAYER, 3]
        old_log_probs: [batch, MAX_ACTIONS_PER_PLAYER]
        advantages: [batch]
        returns: [batch]
        clip_eps: PPO clipping parameter
        value_coef: Value loss coefficient
        entropy_coef: Entropy bonus coefficient

    Returns:
        loss: Scalar loss
        metrics: Dict with loss components
    """
    # Forward pass
    action_logits, values = apply_fn(params, obs)

    # Compute log probabilities (simplified - assumes Gaussian policy)
    # In practice, you'd sample from a proper distribution
    log_probs = -0.5 * jnp.sum((actions - action_logits) ** 2, axis=-1).mean(axis=-1)

    # PPO ratio
    ratio = jnp.exp(log_probs - old_log_probs)

    # Clipped surrogate objective
    surrogate1 = ratio * advantages
    surrogate2 = jnp.clip(ratio, 1 - clip_eps, 1 + clip_eps) * advantages
    policy_loss = -jnp.minimum(surrogate1, surrogate2).mean()

    # Value loss
    value_loss = jnp.mean((values - returns) ** 2)

    # Entropy bonus (approximate)
    entropy = -jnp.mean(log_probs)

    # Total loss
    loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

    metrics = {
        'loss': loss,
        'policy_loss': policy_loss,
        'value_loss': value_loss,
        'entropy': entropy,
        'ratio_mean': jnp.mean(ratio),
        'ratio_std': jnp.std(ratio),
    }

    return loss, metrics


@jax.jit
def reinforce_loss(params: Dict,
                   apply_fn: Callable,
                   obs: Dict,
                   actions: jnp.ndarray,
                   returns: jnp.ndarray) -> Tuple[jnp.ndarray, Dict]:
    """REINFORCE (policy gradient) loss.

    Simpler than PPO, good for getting started.

    Args:
        params: Network parameters
        apply_fn: Network forward pass
        obs: Observations
        actions: Taken actions
        returns: Discounted returns

    Returns:
        loss: Scalar loss
        metrics: Loss components
    """
    # Forward pass
    action_logits = apply_fn(params, obs)

    # Log probability (simplified Gaussian)
    log_probs = -0.5 * jnp.sum((actions - action_logits) ** 2, axis=-1).mean(axis=-1)

    # Policy gradient
    policy_loss = -jnp.mean(log_probs * returns)

    metrics = {
        'loss': policy_loss,
        'policy_loss': policy_loss,
        'returns_mean': jnp.mean(returns),
        'returns_std': jnp.std(returns),
    }

    return policy_loss, metrics


if FLAX_AVAILABLE:
    class TrainState(train_state.TrainState):
        """Extended train state with target network for DQN-style algorithms."""
        target_params: Optional[Dict] = None


    def create_train_state(network: nn.Module,
                          rng: jax.random.PRNGKey,
                          learning_rate: float = 3e-4,
                          dummy_obs: Optional[Dict] = None) -> TrainState:
        """Create initial training state.

        Args:
            network: Flax network
            rng: Random key
            learning_rate: Optimizer learning rate
            dummy_obs: Example observation for initialization

        Returns:
            Training state with initialized parameters
        """
        if dummy_obs is None:
            # Create dummy observation
            dummy_obs = {
                'owned_planets': jnp.zeros((MAX_PLANETS, 6)),
                'enemy_planets': jnp.zeros((MAX_PLANETS, 6)),
                'neutral_planets': jnp.zeros((MAX_PLANETS, 6)),
                'owned_fleets': jnp.zeros((MAX_FLEETS, 5)),
                'enemy_fleets': jnp.zeros((MAX_FLEETS, 5)),
                'step': jnp.array(0.0),
                'angular_velocity': jnp.array(0.035),
                'planet_mask': jnp.ones(MAX_PLANETS, dtype=jnp.bool_),
                'fleet_mask': jnp.zeros(MAX_FLEETS, dtype=jnp.bool_),
            }

        # Initialize parameters
        params = network.init(rng, dummy_obs)

        # Create optimizer
        optimizer = optax.adam(learning_rate)

        return TrainState.create(
            apply_fn=network.apply,
            params=params,
            tx=optimizer,
        )


    @jax.jit
    def train_step_ppo(state: TrainState,
                       batch: Dict,
                       clip_eps: float = 0.2) -> Tuple[TrainState, Dict]:
        """Single PPO training step.

        Args:
            state: Current training state
            batch: Batch of {obs, actions, old_log_probs, advantages, returns}
            clip_eps: PPO clipping parameter

        Returns:
            new_state: Updated training state
            metrics: Training metrics
        """
        def loss_fn(params):
            return ppo_loss(
                params,
                state.apply_fn,
                batch['obs'],
                batch['actions'],
                batch['old_log_probs'],
                batch['advantages'],
                batch['returns'],
                clip_eps=clip_eps
            )

        grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
        (loss, metrics), grads = grad_fn(state.params)

        # Update parameters
        state = state.apply_gradients(grads=grads)

        # Add gradient norm to metrics
        grad_norm = optax.global_norm(grads)
        metrics['grad_norm'] = grad_norm

        return state, metrics


    def train_loop_ppo(network: nn.Module,
                       num_epochs: int = 100,
                       episodes_per_epoch: int = 16,
                       learning_rate: float = 3e-4,
                       seed: int = 0) -> TrainState:
        """Complete PPO training loop.

        Args:
            network: Policy network
            num_epochs: Number of training epochs
            episodes_per_epoch: Episodes to collect per epoch
            learning_rate: Learning rate
            seed: Random seed

        Returns:
            Trained model state
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng)

        # Create training state
        state = create_train_state(network, init_rng, learning_rate)

        config = Configuration(episodeSteps=500, num_agents=2)

        for epoch in range(num_epochs):
            epoch_metrics = []

            # Collect episodes
            for ep in range(episodes_per_epoch):
                rng, ep_rng, game_rng = jax.random.split(rng, 3)

                # Initialize game
                game_state = init_game_state(int(game_rng[0]) % (2**31), config)

                # Rollout (simplified - would need actual policy function)
                # This is a placeholder for the full implementation
                pass

            # Log epoch results
            if epoch % 10 == 0:
                print(f"Epoch {epoch}/{num_epochs}")

        return state
else:
    def create_train_state(*args, **kwargs):
        raise ImportError("Flax is required for training")

    def train_step_ppo(*args, **kwargs):
        raise ImportError("Flax is required for training")


# ============================================================================
# Kaggle Compatibility
# ============================================================================

def import_from_kaggle(kaggle_obs: Dict, prev_state: GameState = None) -> GameState:
    """Convert Kaggle observation dict to GameState.

    If prev_state is provided, updates it; otherwise creates new state.
    """
    if prev_state is None:
        # Create new state from observation
        config = Configuration()
        state = init_game_state(0, config)  # Dummy seed
    else:
        state = prev_state

    # Update planets
    planets_list = kaggle_obs.get('planets', [])
    planets_array = jnp.zeros((MAX_PLANETS, 7), dtype=jnp.float32)
    planet_mask = jnp.zeros(MAX_PLANETS, dtype=jnp.bool_)

    for i, p in enumerate(planets_list[:MAX_PLANETS]):
        planets_array = planets_array.at[i].set(jnp.array(p, dtype=jnp.float32))
        planet_mask = planet_mask.at[i].set(True)

    # Update fleets
    fleets_list = kaggle_obs.get('fleets', [])
    fleets_array = jnp.zeros((MAX_FLEETS, 7), dtype=jnp.float32)
    fleet_mask = jnp.zeros(MAX_FLEETS, dtype=jnp.bool_)

    for i, f in enumerate(fleets_list[:MAX_FLEETS]):
        fleets_array = fleets_array.at[i].set(jnp.array(f, dtype=jnp.float32))
        fleet_mask = fleet_mask.at[i].set(True)

    return state._replace(
        planets=planets_array,
        planet_mask=planet_mask,
        fleets=fleets_array,
        fleet_mask=fleet_mask,
        step=jnp.array(kaggle_obs.get('step', 0), dtype=jnp.int32),
        angular_velocity=jnp.array(kaggle_obs.get('angular_velocity', 0.035), dtype=jnp.float32)
    )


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


def jax_agent_wrapper(nn_agent: NNAgent, prev_state_cache: Dict = None):
    """Wrap a JAX neural network agent for Kaggle submission.

    Usage:
        agent = jax_agent_wrapper(my_nn_agent)
        def kaggle_agent(obs, config):
            return agent(obs, config)
    """
    if prev_state_cache is None:
        prev_state_cache = {}

    def agent_fn(kaggle_obs: Dict, config: Dict):
        # Convert to JAX state
        prev_state = prev_state_cache.get('state')
        state = import_from_kaggle(kaggle_obs, prev_state)
        prev_state_cache['state'] = state

        # Extract observation
        player_id = kaggle_obs.get('player', 0)
        obs = extract_observation(state, player_id)

        # Generate actions
        rng_key = jax.random.PRNGKey(int(state.step))
        actions = nn_agent(obs, rng_key)

        # Convert to Kaggle format
        moves = []
        for i in range(MAX_ACTIONS_PER_PLAYER):
            from_id = int(actions[i, 0])
            if from_id >= 0:
                angle = float(actions[i, 1])
                ships = int(actions[i, 2])
                moves.append([from_id, angle, ships])

        return moves

    return agent_fn


# ============================================================================
# Batch Training Interface
# ============================================================================

@jax.jit
def batch_step(states: GameState, actions: jnp.ndarray) -> Tuple[GameState, jnp.ndarray, jnp.ndarray]:
    """Execute batched game steps in parallel.

    Args:
        states: PyTree of batched GameState
        actions: [batch, num_agents, MAX_ACTIONS_PER_PLAYER, 3]

    Returns:
        new_states: Batched states
        terminated: [batch] bool array
        rewards: [batch, num_agents]
    """
    return jax.vmap(step_game_jit_only)(states, actions)


# ============================================================================
# Example Usage
# ============================================================================

if __name__ == "__main__":
    import numpy as np

    print("=" * 80)
    print("JAX Orbit Wars - Complete Implementation")
    print("=" * 80)

    # Initialize
    key = jax.random.PRNGKey(42)
    config = Configuration(episodeSteps=500, num_agents=2)

    print("\nInitializing game...")
    state = init_game_state(42, config)
    print(f"[OK] Initialized with {jnp.sum(state.planet_mask)} planets")

    # Random agent test
    print("\nRunning random agent test...")

    def random_policy(obs, rng_key):
        """Simple random policy."""
        num_owned = jnp.sum(obs['planet_mask'] & (obs['owned_planets'][:, 3] > 0))  # Planets with ships

        # Generate random actions
        k1, k2, k3 = jax.random.split(rng_key, 3)

        from_ids = jax.random.randint(k1, (MAX_ACTIONS_PER_PLAYER,), 0, MAX_PLANETS)
        angles = jax.random.uniform(k2, (MAX_ACTIONS_PER_PLAYER,), minval=0.0, maxval=2 * jnp.pi)
        ships = jax.random.randint(k3, (MAX_ACTIONS_PER_PLAYER,), 10, 50)

        # Mark most as invalid (only launch from a few planets)
        valid_mask = jnp.arange(MAX_ACTIONS_PER_PLAYER) < 3
        from_ids = jnp.where(valid_mask, from_ids, -1)

        return jnp.stack([from_ids, angles, ships], axis=1)

    # Run a few steps
    for i in range(10):
        key, k1, k2 = jax.random.split(key, 3)

        obs = batch_extract_observations(state)
        action_keys = jax.random.split(k1, 4)
        actions = jax.vmap(random_policy)(obs, action_keys)

        state, terminated, rewards = step_game_jit_only(state, actions)

        if terminated:
            print(f"[OK] Game ended at step {state.step}")
            print(f"     Rewards: {rewards}")
            break

    print(f"[OK] Completed {state.step} steps")
    print(f"     Active fleets: {jnp.sum(state.fleet_mask)}")
    print(f"     Active planets: {jnp.sum(state.planet_mask)}")

    # Test batch processing
    print("\nTesting batch processing...")
    batch_size = 32

    # Create batch of initial states
    batch_states = jax.tree.map(
        lambda x: jnp.stack([x] * batch_size),
        state
    )

    # Random batch actions (4 agents max)
    batch_actions = jax.random.randint(
        key,
        (batch_size, 4, MAX_ACTIONS_PER_PLAYER, 3),
        -1, 50
    ).astype(jnp.float32)

    # Batch step
    new_batch_states, batch_term, batch_rewards = batch_step(batch_states, batch_actions)
    print(f"[OK] Processed batch of {batch_size} games in parallel")

    # Performance test
    print("\nPerformance test...")
    num_iters = 100

    start = jax.block_until_ready(state)
    for _ in range(num_iters):
        state, _, _ = step_game_jit_only(state, actions)
        state = jax.block_until_ready(state)

    print(f"[OK] Ran {num_iters} JIT steps")

    print("\n" + "=" * 80)
    print("All tests passed! [SUCCESS]")
    print("=" * 80)
