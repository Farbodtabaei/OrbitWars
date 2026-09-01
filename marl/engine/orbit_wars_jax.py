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
from jax import lax
from typing import NamedTuple, Tuple, Dict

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
MAX_PLANETS = 40
MAX_FLEETS = 500
MAX_COMETS = 4
MAX_COMET_PATH_LENGTH = 33
MAX_ACTIONS_PER_PLAYER = 30
MAX_FLEET_SPEED = 6
MAX_RESAMPLE_STEPS = 150
MAX_EPISODE_COMET_SPAWNS = 5

# Static configuration for JIT compilation (fixes 4-player performance)
STATIC_NUM_AGENTS = 4  # Change to 2 for 2-player only training


class GameState(NamedTuple):
    """Complete game state - all arrays are fixed size for JIT compatibility"""

    planets: jnp.ndarray
    planet_mask: jnp.ndarray  # [MAX_PLANETS] bool

    # Initial planets (for rotation computation)
    initial_planets: jnp.ndarray  # [MAX_PLANETS, 7]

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
    comet_speed: jnp.ndarray

    # Assuming an episode has a maximum possible number of comets spawning (e.g., 20 max groups)
    precomputed_comet_paths: jnp.ndarray   # Shape: [MAX_SPAWNS, 4, MAX_COMET_PATH_LENGTH, 2]
    precomputed_path_lengths: jnp.ndarray  # Shape: [MAX_SPAWNS, 4]
    current_comet_spawn_counter: jnp.ndarray   # scalar tracking current spawn index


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
# Planet Generation
# ============================================================================
def generate_planets_jax(key, num_groups_target=None):
    if num_groups_target is None:
        key, subkey = jax.random.split(key)
        num_groups_target = jax.random.randint(subkey, (), MIN_PLANET_GROUPS, MAX_PLANET_GROUPS + 1)
    num_groups_target = jnp.asarray(num_groups_target, dtype=jnp.int32)

    planets = jnp.zeros((MAX_PLANETS, 7), dtype=jnp.float32)
    planets = planets.at[:, 0].set(jnp.arange(MAX_PLANETS, dtype=jnp.float32))
    planets = planets.at[:, 1].set(-1.0)
    count = jnp.int32(0)

    # ---------- Phase 1: Static groups (fixed-length scan, was while_loop) ----------
    MAX_STATIC_ATTEMPTS = 32  # tune this — see note below

    def scan_body_static(state, _):
        key, planets, count = state
        still_needed = count // 4 < MIN_STATIC_GROUPS

        key, subkey = jax.random.split(key)
        pkey, akey, rkey, sk1, sk2 = jax.random.split(subkey, 5)
        prod = jax.random.randint(pkey, (), 1, 5)
        r = 1.0 + jnp.log(prod.astype(jnp.float32))
        angle = jax.random.uniform(akey, ()) * (jnp.pi / 2)

        min_orb = ROTATION_RADIUS_LIMIT - r
        max_orb = (BOARD_SIZE - CENTER - r) / jnp.maximum(jnp.cos(angle), jnp.sin(angle))
        orb_r = jax.random.uniform(rkey, (), minval=min_orb, maxval=jnp.maximum(min_orb, max_orb))
        x = CENTER + orb_r * jnp.cos(angle)
        y = CENTER + orb_r * jnp.sin(angle)

        bounds_ok = (x + r <= BOARD_SIZE) & (x - r >= 0) & \
                    (y + r <= BOARD_SIZE) & (y - r >= 0) & \
                    ((x - CENTER) >= r + 5) & ((y - CENTER) >= r + 5)
        valid_bounds = (min_orb <= max_orb) & bounds_ok

        ships = jnp.minimum(jax.random.randint(sk1, (), 5, 99), jax.random.randint(sk2, (), 5, 99))

        ids = count + jnp.arange(4, dtype=jnp.int32)
        xv = jnp.array([y, BOARD_SIZE - x, x, BOARD_SIZE - y], dtype=jnp.float32)
        yv = jnp.array([x, y, BOARD_SIZE - y, BOARD_SIZE - x], dtype=jnp.float32)

        candidate = jnp.stack([
            ids.astype(jnp.float32), jnp.full(4, -1.0), xv, yv,
            jnp.full(4, r), jnp.full(4, ships.astype(jnp.float32)), jnp.full(4, prod.astype(jnp.float32))
        ], axis=1)

        valid_mask = (jnp.arange(MAX_PLANETS) < count)[None, :]
        cx, cy = candidate[:, 2:3], candidate[:, 3:4]
        ex, ey = planets[None, :, 2], planets[None, :, 3]
        dists = jnp.sqrt((cx - ex) ** 2 + (cy - ey) ** 2)
        radii_sum = candidate[:, 4:5] + planets[None, :, 4]
        safe_dists = jnp.where(valid_mask, dists, jnp.inf)
        overlap = safe_dists < radii_sum + PLANET_CLEARANCE
        valid_overlap = ~jnp.any(overlap)

        # Gate on both geometric validity AND whether this lane still needs planets
        valid = valid_bounds & valid_overlap & still_needed

        new_planets = jnp.where(
            valid,
            lax.dynamic_update_slice(planets, candidate, (count, 0)),
            planets
        )
        new_count = jnp.where(valid, count + 4, count)

        return (key, new_planets, new_count), None

    (key, planets, count), _ = lax.scan(
        scan_body_static, (key, planets, count), xs=None, length=MAX_STATIC_ATTEMPTS
    )

    # ---------- Phase 2: Dynamic groups (fixed-length scan, was while_loop) ----------
    MAX_DYNAMIC_ATTEMPTS = 200  # tune this — see note below
    has_orbiting = jnp.bool_(False)

    def scan_body_dynamic(state, _):
        key, planets, count, has_orbiting = state
        still_needed = (count // 4 < num_groups_target) | (~has_orbiting)

        key, subkey = jax.random.split(key)
        pkey, xkey, ykey, skey = jax.random.split(subkey, 4)
        prod = jax.random.randint(pkey, (), 1, 5)
        r = 1.0 + jnp.log(prod.astype(jnp.float32))

        max_x = BOARD_SIZE - r - 5
        max_y = BOARD_SIZE - r - 5
        x = jax.random.uniform(xkey, (), minval=CENTER + 15, maxval=jnp.maximum(CENTER + 15, max_x))
        y = jax.random.uniform(ykey, (), minval=CENTER + 15, maxval=jnp.maximum(CENTER + 15, max_y))
        orb_rad = jnp.sqrt((x - CENTER) ** 2 + (y - CENTER) ** 2)

        sun_ok = orb_rad >= SUN_RADIUS + r + 10
        not_rot_bad = (orb_rad + r >= ROTATION_RADIUS_LIMIT) & \
                      ((x + r > BOARD_SIZE) | (x - r < 0) | (y + r > BOARD_SIZE) | (y - r < 0))
        valid_bounds = sun_ok & ~not_rot_bad

        ships = jax.random.randint(skey, (), 5, 30)
        ids = count + jnp.arange(4, dtype=jnp.int32)
        xv = jnp.array([y, BOARD_SIZE - x, x, BOARD_SIZE - y], dtype=jnp.float32)
        yv = jnp.array([x, y, BOARD_SIZE - y, BOARD_SIZE - x], dtype=jnp.float32)

        candidate = jnp.stack([
            ids.astype(jnp.float32), jnp.full(4, -1.0), xv, yv,
            jnp.full(4, r), jnp.full(4, ships.astype(jnp.float32)), jnp.full(4, prod.astype(jnp.float32))
        ], axis=1)

        valid_mask = (jnp.arange(MAX_PLANETS) < count)[None, :]
        cx, cy = candidate[:, 2:3], candidate[:, 3:4]
        ex, ey = planets[None, :, 2], planets[None, :, 3]
        dists = jnp.sqrt((cx - ex) ** 2 + (cy - ey) ** 2)
        radii_sum = candidate[:, 4:5] + planets[None, :, 4]
        safe_dists = jnp.where(valid_mask, dists, jnp.inf)
        overlap = safe_dists < radii_sum + PLANET_CLEARANCE

        cand_orb = jnp.sqrt((cx - CENTER) ** 2 + (cy - CENTER) ** 2)
        exist_orb = jnp.sqrt((ex - CENTER) ** 2 + (ey - CENTER) ** 2)
        cand_rot = cand_orb + candidate[:, 4:5] < ROTATION_RADIUS_LIMIT
        exist_rot = exist_orb + planets[None, :, 4] < ROTATION_RADIUS_LIMIT
        orb_diff = jnp.abs(cand_orb - exist_orb)
        safe_orb_diff = jnp.where(valid_mask, orb_diff, jnp.inf)
        conflict = (cand_rot != exist_rot) & (safe_orb_diff < radii_sum + PLANET_CLEARANCE)

        valid_overlap = ~(jnp.any(overlap) | jnp.any(conflict))
        valid = valid_bounds & valid_overlap & still_needed

        new_planets = jnp.where(
            valid,
            lax.dynamic_update_slice(planets, candidate, (count, 0)),
            planets
        )
        new_count = jnp.where(valid, count + 4, count)
        is_orb = orb_rad + r < ROTATION_RADIUS_LIMIT
        new_has_orbiting = has_orbiting | (valid & is_orb)

        return (key, new_planets, new_count, new_has_orbiting), None

    (key, planets, count, has_orbiting), _ = lax.scan(
        scan_body_dynamic, (key, planets, count, has_orbiting), xs=None, length=MAX_DYNAMIC_ATTEMPTS
    )

    return planets, count


def generate_comet_paths_jax(key, initial_planets, planet_mask, angular_velocity, 
                             spawn_step, comet_speed, num_candidates=300):
    """
    Optimized JIT-compatible version.
    Utilizes squared distance math, implicit broadcasting, and direct symmetry construction.
    """
    key_e, key_a, key_phi, _ = jax.random.split(key, 4)

    # 1. Parallel sampling matching original ranges
    e = jax.random.uniform(key_e, (num_candidates,), minval=0.75, maxval=0.93)
    a = jax.random.uniform(key_a, (num_candidates,), minval=60.0, maxval=150.0)
    phi = jax.random.uniform(key_phi, (num_candidates,), minval=jnp.pi / 6.0, maxval=jnp.pi / 3.0)

    dense_resolution = 2000

    def compute_candidate_path(e_i, a_i, phi_i):
        """Per-candidate: dense orbit sampling -> resampled path_x/path_y.
        Called once per candidate; chunked via lax.map below instead of one
        giant vmap over all num_candidates at once."""
        perihelion_i = a_i * (1.0 - e_i)
        geometric_valid_i = perihelion_i >= (SUN_RADIUS + COMET_RADIUS)

        b_i = a_i * jnp.sqrt(1.0 - e_i**2)
        c_i = a_i * e_i

        t_steps = jnp.linspace(0.3 * jnp.pi, 1.7 * jnp.pi, dense_resolution)
        ex = c_i + a_i * jnp.cos(t_steps)
        ey = b_i * jnp.sin(t_steps)

        cos_phi_i = jnp.cos(phi_i)
        sin_phi_i = jnp.sin(phi_i)
        dense_x_i = CENTER + ex * cos_phi_i - ey * sin_phi_i
        dense_y_i = CENTER + ex * sin_phi_i + ey * cos_phi_i

        dx_i = jnp.diff(dense_x_i)
        dy_i = jnp.diff(dense_y_i)
        step_dists_i = jnp.sqrt(dx_i**2 + dy_i**2)
        step_dists_i = jnp.concatenate([jnp.zeros((1,)), step_dists_i])
        cum_dists_i = jnp.cumsum(step_dists_i)

        target_dists = jnp.arange(MAX_RESAMPLE_STEPS, dtype=jnp.float32) * comet_speed
        resample_idx_i = jnp.searchsorted(cum_dists_i, target_dists)
        resample_idx_i = jnp.clip(resample_idx_i, 0, dense_resolution - 1)

        path_x_i = dense_x_i[resample_idx_i]
        path_y_i = dense_y_i[resample_idx_i]

        return path_x_i, path_y_i, geometric_valid_i

    PATH_CHUNK_SIZE = 25  # reuse the same chunk size as evaluate_candidate,
                                # or tune independently if needed

    path_x, path_y, geometric_valid_mask = jax.lax.map(
    lambda args: compute_candidate_path(*args), (e, a, phi), batch_size=PATH_CHUNK_SIZE
    )

    # 4. Extract contiguous on-board segment
    on_board = (path_x >= 0.0) & (path_x <= BOARD_SIZE) & (path_y >= 0.0) & (path_y <= BOARD_SIZE)
    
    first_on_board_idx = jnp.argmax(on_board, axis=1)
    last_on_board_idx = MAX_RESAMPLE_STEPS - 1 - jnp.argmax(on_board[:, ::-1], axis=1)
    
    any_on_board = jnp.any(on_board, axis=1)
    segment_lengths = jnp.where(any_on_board, last_on_board_idx - first_on_board_idx + 1, 0)

    window_valid = (segment_lengths >= 5) & (segment_lengths <= 40) & any_on_board

    # 5. Extract the window chunk and pad/clip to MAX_COMET_PATH_LENGTH (40)
    idx_grid = jnp.arange(MAX_COMET_PATH_LENGTH)[None, :]
    shifted_idx = idx_grid + first_on_board_idx[:, None]
    clipped_idx = jnp.clip(shifted_idx, 0, MAX_RESAMPLE_STEPS - 1)

    visible_x = jnp.take_along_axis(path_x, clipped_idx, axis=1)
    visible_y = jnp.take_along_axis(path_y, clipped_idx, axis=1)
    
    valid_node_mask = idx_grid < segment_lengths[:, None]
    visible_x = jnp.where(valid_node_mask, visible_x, 0.0)
    visible_y = jnp.where(valid_node_mask, visible_y, 0.0)

    # 6. Build 4 rotationally symmetric paths (Returned output format left completely untouched)
    paths_sym = jnp.stack([
        jnp.stack([visible_y, visible_x], axis=-1),                  
        jnp.stack([BOARD_SIZE - visible_x, visible_y], axis=-1),     
        jnp.stack([visible_x, BOARD_SIZE - visible_y], axis=-1),     
        jnp.stack([BOARD_SIZE - visible_y, BOARD_SIZE - visible_x], axis=-1) 
    ], axis=1)

    # OPTIMIZATION 2: Direct matrix generation avoids slow, complex 4D scattered indexing
    comet_x_positions = jnp.stack([
        visible_x, 
        BOARD_SIZE - visible_x, 
        visible_x, 
        BOARD_SIZE - visible_x
    ], axis=1)

    comet_y_positions = jnp.stack([
        visible_y, 
        visible_y, 
        BOARD_SIZE - visible_y, 
        BOARD_SIZE - visible_y
    ], axis=1)

    # OPTIMIZATION 3: Squared distance removes jnp.sqrt
    sun_dist_sq = (comet_x_positions - CENTER)**2 + (comet_y_positions - CENTER)**2
    sun_thresh_sq = (SUN_RADIUS + COMET_RADIUS)**2
    sun_collision = jnp.any((sun_dist_sq < sun_thresh_sq) & valid_node_mask[:, None, :], axis=(1, 2))

    # Planet Classification (Maintained strict Index 2=X, Index 3=Y mapping)
    dx_p = initial_planets[:, 2] - CENTER  
    dy_p = initial_planets[:, 3] - CENTER  
    pr = jnp.hypot(dx_p, dy_p)
    initial_angle = jnp.arctan2(dy_p, dx_p)
    
    # Static vs. dynamic categorization masks
    is_orbiting = ((pr + initial_planets[:, 4]) < ROTATION_RADIUS_LIMIT) & planet_mask
    is_static = (~is_orbiting) & planet_mask

    idx_grid_timeline = jnp.arange(MAX_COMET_PATH_LENGTH)

    # OPTIMIZATION 4: Pre-compute static and orbiting collision threshold boundaries outside vmap
    s_px = initial_planets[:, 2]
    s_py = initial_planets[:, 3]
    static_thresh_sq = (initial_planets[:, 4] + COMET_RADIUS + 0.5)**2
    orb_thresh_sq = (initial_planets[:, 4] + COMET_RADIUS)**2

    def evaluate_candidate(c_idx):
        """Pure isolated evaluation per candidate to guarantee clean shapes."""
        cx_slice = comet_x_positions[c_idx]
        cy_slice = comet_y_positions[c_idx]
        v_mask = valid_node_mask[c_idx]

        # STATIC PLANET COLLISIONS (using fast squared distance)
        dx_stat = cx_slice[..., None] - s_px[None, None, :]
        dy_stat = cy_slice[..., None] - s_py[None, None, :]
        d_stat_sq = dx_stat**2 + dy_stat**2
        
        s_hit = (d_stat_sq < static_thresh_sq[None, None, :]) & is_static[None, None, :]
        hit_static = jnp.any(s_hit & v_mask[None, :, None])

        # ORBITING PLANET COLLISIONS (using fast squared distance)
        t_start = first_on_board_idx[c_idx]
        steps = spawn_step - 1 + idx_grid_timeline + t_start
        
        c_angles = initial_angle[None, :] + angular_velocity * steps[:, None]
        o_px = CENTER + pr[None, :] * jnp.cos(c_angles)
        o_py = CENTER + pr[None, :] * jnp.sin(c_angles)

        dx_orb = cx_slice[..., None] - o_px[None, :, :]
        dy_orb = cy_slice[..., None] - o_py[None, :, :]
        d_orb_sq = dx_orb**2 + dy_orb**2
        
        o_hit = (d_orb_sq < orb_thresh_sq[None, None, :]) & is_orbiting[None, None, :]
        hit_orb = jnp.any(o_hit & v_mask[None, :, None])

        return hit_static | hit_orb

    # Run parallel candidate verification completely on-device
    COLLISION_CHUNK_SIZE = 50  # tune: smaller = less memory, more sequential overhead

    any_planet_collision = jax.lax.map(
        evaluate_candidate, jnp.arange(num_candidates), batch_size=COLLISION_CHUNK_SIZE
    )

    # 8. Combined Validity Check
    all_valid = geometric_valid_mask & window_valid & (~sun_collision) & (~any_planet_collision)

    # 9. Selection of the first working candidate
    valid_indices = jnp.where(all_valid, size=1, fill_value=-1)[0]
    
    # Extract the scalar index safely without unpacking a tuple or leaving the GPU device
    first_valid_candidate_idx = valid_indices[0]

    fail_paths = jnp.zeros((4, MAX_COMET_PATH_LENGTH, 2), dtype=jnp.float32)
    fail_lengths = jnp.zeros((4,), dtype=jnp.int32)

    def success_fn():
        # Cleanly index paths_sym using our pure-device tracer integer
        out_paths = paths_sym[first_valid_candidate_idx]
        out_len = jnp.repeat(segment_lengths[first_valid_candidate_idx], 4)
        return out_paths, out_len

    def fail_fn():
        return fail_paths, fail_lengths

    # Clean device routing
    return jax.lax.cond(first_valid_candidate_idx != -1, success_fn, fail_fn)


def init_game_state_jax(
    key,
    num_agents,
    episode_steps,
    comet_speed,
):
    # 0. Generate angular_velocity internally using the PRNG key
    key, av_key = jax.random.split(key)
    angular_velocity = jax.random.uniform(
        av_key, (), minval=0.025, maxval=0.05, dtype=jnp.float32
    )

    # 1. Generate planets
    key, planet_key = jax.random.split(key)
    planets, num_planets = generate_planets_jax(planet_key)   

    # 2. Planet mask
    planet_mask = jnp.arange(MAX_PLANETS) < num_planets

    # 3. Assign home planets
    num_groups = num_planets // 4
    planets = assign_home_planets(key, planets, num_groups, num_agents)

    # 4. Remainder of the state (all static shapes)
    fleets      = jnp.zeros((MAX_FLEETS, 7), dtype=jnp.float32)
    fleet_mask  = jnp.zeros(MAX_FLEETS, dtype=jnp.bool_)

    comet_planet_ids   = jnp.full((MAX_COMETS, 4), -1, dtype=jnp.int32)
    comet_paths        = jnp.zeros((MAX_COMETS, 4, MAX_COMET_PATH_LENGTH, 2), dtype=jnp.float32)
    comet_path_lengths = jnp.zeros((MAX_COMETS, 4), dtype=jnp.int32)
    comet_path_indices = jnp.full(MAX_COMETS, -1, dtype=jnp.int32)
    comet_active       = jnp.zeros(MAX_COMETS, dtype=jnp.bool_)

    # 1. Generate a grid of unique keys for every possible spawn event ahead of time
    key, cache_key = jax.random.split(key)
    precomputed_keys = jax.random.split(cache_key, MAX_EPISODE_COMET_SPAWNS)

    # 2. Map out the exact steps: [50, 150, 250, 350, 450]
    spawn_intervals = 50 + jnp.arange(MAX_EPISODE_COMET_SPAWNS, dtype=jnp.int32) * 100
    
    # Add +1 to match the future step execution framework!
    scheduled_spawn_steps = spawn_intervals + 1

    # 3. By passing the clean, raw 'planets' matrix and 'planet_mask' directly into a standalone vmap,
    generate_all_comets_vmap = jax.vmap(lambda k, s_step: generate_comet_paths_jax(
        key=k, 
        initial_planets=planets,
        planet_mask=planet_mask, 
        angular_velocity=angular_velocity, 
        spawn_step=s_step, 
        comet_speed=jnp.array(comet_speed, dtype=jnp.float32)
    ))
    
    precomputed_comet_paths, precomputed_path_lengths = generate_all_comets_vmap(
        precomputed_keys, 
        scheduled_spawn_steps
    )

    return GameState(
        planets=planets,
        planet_mask=planet_mask,
        initial_planets=planets,
        fleets=fleets,
        fleet_mask=fleet_mask,
        comet_planet_ids=comet_planet_ids,
        comet_paths=comet_paths,
        comet_path_lengths=comet_path_lengths,
        comet_path_indices=comet_path_indices,
        comet_active=comet_active,
        angular_velocity=angular_velocity,
        next_fleet_id=jnp.array(0, dtype=jnp.int32),
        next_planet_id=num_planets,
        step=jnp.array(0, dtype=jnp.int32),
        num_agents=jnp.array(num_agents, dtype=jnp.int32),
        episode_steps=jnp.array(episode_steps, dtype=jnp.int32),
        comet_speed=jnp.array(comet_speed, dtype=jnp.float32),
        precomputed_comet_paths=precomputed_comet_paths,
        precomputed_path_lengths=precomputed_path_lengths,
        current_comet_spawn_counter=jnp.array(0, dtype=jnp.int32)
    )


def assign_home_planets(key, planets, num_groups, num_agents):
    """Set owner and ships for one home group. Static num_agents allows Python if."""
    key, subkey = jax.random.split(key)
    
    # Generate dynamic base offset safely
    home_group = jax.random.randint(subkey, (), 0, jnp.maximum(1, num_groups))
    base = home_group * 4

    if num_agents == 2:
        # Explicitly assign ALL 4 planets in the group to avoid accidental Player 0 ownership
        # Indices: [base+0, base+1, base+2, base+3]
        idx_owners = base + jnp.arange(4)
        owners     = jnp.array([0.0, -1.0, -1.0, 1.0], dtype=jnp.float32) # -1.0 is Neutral
        
        idx_ships  = base + jnp.arange(4)
        ships      = jnp.array([10.0, 0.0, 0.0, 10.0], dtype=jnp.float32)
        
    elif num_agents == 4:
        # Math-based addition to dynamic 'base' tracer is JIT-safe
        idx_owners = base + jnp.arange(4)
        owners     = jnp.arange(4, dtype=jnp.float32)
        idx_ships  = base + jnp.arange(4)
        ships      = jnp.full(4, 10.0, dtype=jnp.float32)
    else:
        return planets

    # Update owner (column 1) and ships (column 5)
    planets = planets.at[idx_owners, 1].set(owners)
    planets = planets.at[idx_ships, 5].set(ships)
    
    return planets

@jax.jit
def planet_production(state: GameState) -> GameState:
    """Add production to owned planets."""
    owned_mask = (state.planets[:, 1] != -1) & state.planet_mask
    production_delta = jnp.where(owned_mask, state.planets[:, 6], 0)
    planets = state.planets.at[:, 5].add(production_delta)
    return state._replace(planets=planets)

@jax.jit
def compute_planet_positions(state: GameState, step_for_rotation: jnp.ndarray) -> jnp.ndarray:
    """Compute new planet positions after rotation using standard [X, Y] coordinates.

    Args:
        state: Current game state
        step_for_rotation: The step number to use for rotation calculation.

    Returns:
        new_positions: [MAX_PLANETS, 2] new positions after rotation in [X, Y] format
    """
    current_positions = state.planets[:, 2:4]  # Strictly [X, Y]

    # Compute orbital properties using standard axes
    dx = state.initial_planets[:, 2] - CENTER  # X - CENTER
    dy = state.initial_planets[:, 3] - CENTER  # Y - CENTER
    
    # jnp.hypot is slightly faster and more numerically stable than sqrt(dx**2 + dy**2)
    orbital_r = jnp.hypot(dx, dy)

    # Check if rotating
    is_rotating = (orbital_r + state.planets[:, 4]) < ROTATION_RADIUS_LIMIT

    # Standard Trigonometry
    initial_angle = jnp.arctan2(dy, dx)
    current_angle = initial_angle + state.angular_velocity * step_for_rotation
    
    rotated_x = CENTER + orbital_r * jnp.cos(current_angle)
    rotated_y = CENTER + orbital_r * jnp.sin(current_angle)

    # current_positions[:, 0] is X, current_positions[:, 1] is Y
    new_x = jnp.where(is_rotating, rotated_x, current_positions[:, 0])
    new_y = jnp.where(is_rotating, rotated_y, current_positions[:, 1])
    
    # Return strictly as [X, Y]
    new_positions = jnp.stack([new_x, new_y], axis=1)

    return new_positions



# ============================================================================
# Comet System (JIT-compatible)
# ============================================================================
def spawn_comet(state: GameState, rng_key: jax.random.PRNGKey) -> GameState:
    """Ultra-fast O(1) comet spawner using precomputed trajectories."""
    key_ships, _ = jax.random.split(rng_key, 2)

    # 1. Find the first inactive comet slot
    free_comet_idx = jnp.argmax(~state.comet_active)
    has_comet_slot = ~state.comet_active[free_comet_idx]

    # 2. Vectorized sample with lower bias
    ship_samples = jax.random.randint(key_ships, (4,), 1, 100).astype(jnp.float32)
    comet_ships = jnp.min(ship_samples)

    # -----------------------------------------------------------------
    # THE FAST DEVICE FIX: Pure GPU ID allocation (Zero CPU handshakes!)
    # -----------------------------------------------------------------
    # Generate [0, 1, 2, 3] and add to base_pid vectorially on the GPU device
    comet_planet_ids = state.next_planet_id + jnp.arange(4, dtype=jnp.int32)

    # 3. Locate open layout rows using the cumsum trick
    inactive = ~state.planet_mask
    has_enough_planets = jnp.sum(inactive) >= 4

    # Natively extracts the first 4 True indices in one GPU pass
    target_slots = jnp.nonzero(inactive, size=4, fill_value=0)[0]

    # 4. Fast table lookup cache extraction
    safe_spawn_idx = jnp.clip(state.current_comet_spawn_counter, 0, 4)
    comet_path_group = state.precomputed_comet_paths[safe_spawn_idx]
    path_lengths = state.precomputed_path_lengths[safe_spawn_idx]

    path_found = jnp.all(path_lengths > 0)
    can_spawn = has_comet_slot & has_enough_planets & path_found

    # 5. Clean array grid construction using direct matrix stacking
    # Instead of slicing item updates inside a loop, construct the whole block in parallel
    p_ids_float = comet_planet_ids.astype(jnp.float32)
    new_planets_block = jnp.stack([
        p_ids_float,
        jnp.full((4,), -1.0, dtype=jnp.float32),
        jnp.full((4,), -99.0, dtype=jnp.float32),
        jnp.full((4,), -99.0, dtype=jnp.float32),
        jnp.full((4,), COMET_RADIUS, dtype=jnp.float32),
        jnp.full((4,), comet_ships, dtype=jnp.float32),
        jnp.full((4,), COMET_PRODUCTION, dtype=jnp.float32),
    ], axis=1) # Shape: (4, 7)

    def update_state_fn(s):
        # Batch rewrite your target slots instantly
        planets = s.planets.at[target_slots].set(new_planets_block)
        planet_mask = s.planet_mask.at[target_slots].set(True)

        # Update metadata maps
        c_ids = s.comet_planet_ids.at[free_comet_idx].set(comet_planet_ids)
        c_paths = s.comet_paths.at[free_comet_idx].set(comet_path_group)
        c_lens = s.comet_path_lengths.at[free_comet_idx].set(path_lengths)
        c_idxs = s.comet_path_indices.at[free_comet_idx].set(-1) 
        c_active = s.comet_active.at[free_comet_idx].set(True)
        
        return s._replace(
            planets=planets,
            planet_mask=planet_mask,
            comet_planet_ids=c_ids,
            comet_paths=c_paths,
            comet_path_lengths=c_lens,
            comet_path_indices=c_idxs,
            comet_active=c_active,
            next_planet_id=s.next_planet_id + 4,
            current_comet_spawn_counter=s.current_comet_spawn_counter + 1
        )

    return jax.lax.cond(can_spawn, update_state_fn, lambda s: s, state)


@jax.jit
def update_comet_positions(state: GameState) -> Tuple[GameState, jnp.ndarray, jnp.ndarray]:
    """Update comet positions along their paths using pure vectorized [X, Y] coordinates.

    Returns:
        state: Updated state with new comet positions
        comet_old_pos: [MAX_PLANETS, 2] old positions before movement in [X, Y] format
        comet_new_pos: [MAX_PLANETS, 2] new positions after movement in [X, Y] format
    """
    # 1. Store old positions strictly as [X, Y]
    comet_old_pos = state.planets[:, 2:4]

    # 2. Advance path indices for active comets
    next_path_indices = state.comet_path_indices + 1
    
    # Check if comets are still within their max path length for all 4 planets
    still_on_path = next_path_indices[:, None] < state.comet_path_lengths
    
    # A comet group is still active if all 4 of its planets are still on path and it was active
    group_still_active = state.comet_active & jnp.all(still_on_path, axis=-1)

    # 3. Compute new positions for all comet paths [MAX_COMETS, 4, 2]
    safe_path_indices = jnp.clip(next_path_indices, 0, MAX_COMET_PATH_LENGTH - 1)
    
    # Gather new [X, Y] positions. Explicitly add dimension to safe_path_indices 
    # to guarantee correct (MAX_COMETS, 4) broadcasting during gather.
    new_comet_positions = state.comet_paths[
        jnp.arange(MAX_COMETS)[:, None], 
        jnp.arange(4)[None, :], 
        safe_path_indices[:, None], 
        :
    ] # Shape: (MAX_COMETS, 4, 2)

    # 4. Update planet positions ENTIRELY vectorially (No vmap!)
    # Flatten the comet groups to easily match against planets
    flat_comet_ids = state.comet_planet_ids.reshape(-1)       # (MAX_COMETS * 4,)
    flat_comet_pos = new_comet_positions.reshape(-1, 2)       # (MAX_COMETS * 4, 2)
    
    # Create active mask for the flattened comets
    active_mask = jnp.repeat(state.comet_active, 4)           # (MAX_COMETS * 4,)
    
    # Create a match matrix: (MAX_PLANETS, MAX_COMETS * 4)
    # True where a planet's ID matches a comet's ID AND that comet is active
    match = (state.planets[:, 0:1] == flat_comet_ids[None, :]) & active_mask[None, :]
    
    # Determine which planets should actually be updated
    has_match = jnp.any(match, axis=1) # (MAX_PLANETS,)
    should_update = state.planet_mask & (state.planets[:, 0] > 0) & has_match

    # Get the new positions for matching planets
    # match[..., None] is (MAX_PLANETS, MAX_COMETS * 4, 1)
    # flat_comet_pos[None, :, :] is (1, MAX_COMETS * 4, 2)
    # Multiplying and summing over axis 1 perfectly extracts the matching position!
    new_positions = jnp.sum(match[..., None] * flat_comet_pos[None, :, :], axis=1) # (MAX_PLANETS, 2)
    
    # Apply update using jnp.where
    current_xy = state.planets[:, 2:4]
    new_xy = jnp.where(should_update[:, None], new_positions, current_xy)
    
    # Update the planets array
    new_planets = state.planets.at[:, 2:4].set(new_xy)

    # 5. Update comet metadata in state
    comet_path_indices = jnp.where(state.comet_active, next_path_indices, state.comet_path_indices)
    comet_active = state.comet_active & group_still_active

    state = state._replace(
        planets=new_planets,
        comet_path_indices=comet_path_indices,
        comet_active=comet_active
    )

    comet_new_pos = state.planets[:, 2:4]

    return state, comet_old_pos, comet_new_pos


@jax.jit
def check_expired_comets(state: GameState) -> jnp.ndarray:
    """Check which comet planets have expired (finished their paths) - Fully Vectorized.

    Returns:
        expired_planet_mask: [MAX_PLANETS] bool array, True for expired comet planets
    """
    # 1. Check which individual comet slots have ever been activated and exceeded their path length
    # comet_path_indices: [MAX_COMETS] -> [MAX_COMETS, 1]
    # comet_path_lengths: [MAX_COMETS, 4]
    ever_activated = state.comet_path_indices[:, None] >= 0
    exceeded_path = state.comet_path_indices[:, None] >= state.comet_path_lengths
    
    comet_planet_expired = ever_activated & exceeded_path  # [MAX_COMETS, 4]

    # 2. Match planet IDs in state.planets with comet planet IDs using broadcasted comparison
    planet_ids = state.planets[:, 0]  # [MAX_PLANETS]
    
    # Broadcast match shape: [MAX_PLANETS, MAX_COMETS, 4]
    matches = (planet_ids[:, None, None] == state.comet_planet_ids[None, :, :])
    
    # Must also be an active planet in the planet mask
    valid_planets = state.planet_mask[:, None, None]  # [MAX_PLANETS, 1, 1]
    
    # Combine match, valid planet mask, and comet planet expiration status
    expired_matches = matches & valid_planets & comet_planet_expired[None, :, :]  # [MAX_PLANETS, MAX_COMETS, 4]

    # 3. A planet is expired if it matches any expired comet slot across groups or offsets
    expired_planet_mask = jnp.any(expired_matches, axis=(1, 2))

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
    """Process fleet launches - fully vectorized using [X, Y] coordinates.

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
            valid_action[i] &
            planet_exists[i] &
            (planet_owner == player_id) &
            (planet_ships >= ships_count) &
            (ships_count > 0)
        )

        # jax.debug.print("Player: {x} | owner: {y}", x=player_id, y=planet_owner)

        ships_count = ships_count.astype(jnp.float32)

        # Update planet ships (cast to int for proper array update)
        planet_ship_delta = jnp.where(can_launch, -ships_count, 0.0)
        planets = planets.at[planet_idx, 5].add(planet_ship_delta)

        # Create fleet
        def add_fleet(state_tuple):
            fleets_in, fleet_mask_in, next_id = state_tuple
            free_idx = jnp.argmax(~fleet_mask_in).astype(jnp.int32)
            planet = planets[planet_idx]

            # Planet format: [id, owner, X, Y, radius, ...]
            # Standard movement: X changes with cosine, Y changes with sine
            start_x = planet[2] + jnp.cos(angle) * (planet[4] + 0.1)
            start_y = planet[3] + jnp.sin(angle) * (planet[4] + 0.1)

            # Fleet stored as [id, owner, X, Y, angle, from, ships]
            new_fleet = jnp.array([
                next_id.astype(jnp.float32),
                player_id,
                start_x,
                start_y,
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
def move_fleets_and_detect_collisions(state: GameState) -> Tuple[GameState, jnp.ndarray]:
    """Move fleets and detect collisions with STATIONARY planets using [X, Y] coordinates.

    1. Fleets move
    2. Check collision with planets at their CURRENT positions (before planet rotation)
    3. Priority: planet hit > bounds check > sun check
    """
    # Compute speeds
    ships = state.fleets[:, 6]
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (jnp.log(jnp.maximum(ships, 1)) / jnp.log(1000.0)) ** 1.5
    speed = jnp.minimum(speed, MAX_FLEET_SPEED)

    # Move fleets (fleets stored as [id, owner, x, y, angle, from, ships])
    # Standard 2D movement: X uses cosine, Y uses sine
    old_pos = state.fleets[:, 2:4]  # [x, y]
    angles = state.fleets[:, 4]
    new_x = state.fleets[:, 2] + jnp.cos(angles) * speed
    new_y = state.fleets[:, 3] + jnp.sin(angles) * speed
    new_pos = jnp.stack([new_x, new_y], axis=1)

    fleets = state.fleets.at[:, 2].set(new_x)
    fleets = fleets.at[:, 3].set(new_y)

    # Collision detection with STATIONARY planets (fully vectorized)
    # Planets are at their current positions, NOT their post-rotation positions
    # Both planets and fleets use [X, Y] format consistently
    planet_positions = state.planets[:, 2:4]  # [x, y]

    def check_collision(fleet_idx, planet_idx):
        f_old = old_pos[fleet_idx]  # [x, y]
        f_new = new_pos[fleet_idx]  # [x, y]
        p_pos = planet_positions[planet_idx]  # [x, y]
        radius = state.planets[planet_idx, 4]

        hit = fleet_hits_stationary_planet(f_old, f_new, p_pos, radius)
        return hit & state.fleet_mask[fleet_idx] & state.planet_mask[planet_idx]

    # Create collision matrix [MAX_PLANETS, MAX_FLEETS]
    collision_fn = jax.vmap(jax.vmap(check_collision, in_axes=(None, 0)), in_axes=(0, None))
    combat_matrix = collision_fn(jnp.arange(MAX_FLEETS), jnp.arange(MAX_PLANETS)).T

    # Check if fleet hit ANY planet (priority check)
    hit_planet = jnp.any(combat_matrix, axis=0)

    # Check out of bounds using [X, Y] coordinates
    out_of_bounds = (new_x < 0) | (new_x > BOARD_SIZE) | (new_y < 0) | (new_y > BOARD_SIZE)

    # Check sun collision (only matters if didn't hit planet or bounds)
    def check_sun(old, new):
        center = jnp.array([CENTER, CENTER])
        return point_to_segment_distance(center, old, new) < SUN_RADIUS

    sun_hit = jax.vmap(check_sun)(old_pos, new_pos)

    # Remove fleets: planet hit first, then bounds, then sun
    remove_fleet = hit_planet | (~hit_planet & (out_of_bounds | sun_hit))
    fleet_mask = state.fleet_mask & ~remove_fleet

    return state._replace(fleets=fleets, fleet_mask=fleet_mask), combat_matrix


@jax.jit
def sweep_fleets_with_planets(state: GameState, planet_old_pos: jnp.ndarray,
                              planet_new_pos: jnp.ndarray) -> Tuple[GameState, jnp.ndarray]:
    """Check if rotating planets sweep any fleets using [X, Y] coordinates.

    This happens AFTER fleet movement, so fleets are at their final positions.
    Planets move from old to new positions and may sweep stationary fleets.

    Args:
        planet_old_pos: [MAX_PLANETS, 2] old positions in [X, Y] format
        planet_new_pos: [MAX_PLANETS, 2] new positions in [X, Y] format

    Returns:
        state: Updated state with fleet_mask
        sweep_combat_matrix: [MAX_PLANETS, MAX_FLEETS] indicating swept collisions
    """
    fleet_positions = state.fleets[:, 2:4]  # [X, Y]

    def check_sweep(planet_idx, fleet_idx):
        p_old = planet_old_pos[planet_idx]  # [X, Y]
        p_new = planet_new_pos[planet_idx]  # [X, Y]
        f_pos = fleet_positions[fleet_idx]  # [X, Y]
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
    at_step_limit = state.step >= state.episode_steps - 1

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
        safe_ratio = jnp.maximum(ratio, 1e-6)
        reward = jnp.tanh(jnp.log(safe_ratio))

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
def step_game_jit_only(state: GameState, actions: jnp.ndarray) -> Tuple[GameState, jnp.ndarray, jnp.ndarray, Dict]:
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
    state = process_fleet_launches(state, actions)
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

    total_combat_matrix = fleet_combat_matrix | planet_sweep_matrix  | comet_sweep_matrix
    state = resolve_combat(state, total_combat_matrix)

    state = state._replace(step=state.step + 1)
    terminated, rewards = check_termination(state)
    return state, rewards, terminated, {}


def step_game(state, actions, rng_key):
    """Used by single-env JAXAutoResetWrapper.step() for debug/replay.
    Not used by the batched runner — that path uses spawn_comet + 
    step_game_jit_only directly via scan_step's own cond."""

    is_comet_turn = jnp.any(COMET_SPAWN_STEPS == state.step + 1)
    state = jax.lax.cond(
        is_comet_turn,
        lambda s: spawn_comet(s, rng_key),
        lambda s: s,
        state
    )
    return step_game_jit_only(state, actions)

# ==========================================
# OBSERVATION EXTRACTION
# ==========================================
@jax.jit
def extract_observation(state: GameState) -> Dict[str, jnp.ndarray]:
    """
    Unpacks the rigid GameState into a raw dictionary of JAX arrays 
    including all required board state and metadata fields without normalization.
    """
    # 1. PLANETS OBSERVATION [MAX_PLANETS, 8]
    # Format: [id, owner, x, y, radius, ships, production, mask]
    p_id = state.planets[:, 0]
    p_owner = state.planets[:, 1]
    p_x = state.planets[:, 2]
    p_y = state.planets[:, 3]
    p_radius = state.planets[:, 4]
    p_ships = state.planets[:, 5]
    p_prod = state.planets[:, 6]
    p_mask = state.planet_mask.astype(jnp.float32)

    planet_obs = jnp.stack([
        p_id, p_owner, p_x, p_y, p_radius, p_ships, p_prod, p_mask
    ], axis=-1)

    # 2. FLEETS OBSERVATION [MAX_FLEETS, 8]
    # Format: [id, owner, x, y, angle, from_planet_id, ships, mask]
    f_id = state.fleets[:, 0]
    f_owner = state.fleets[:, 1]
    f_x = state.fleets[:, 2]
    f_y = state.fleets[:, 3]
    f_angle = state.fleets[:, 4]
    f_from_id = state.fleets[:, 5]
    f_ships = state.fleets[:, 6]
    f_mask = state.fleet_mask.astype(jnp.float32)

    fleet_obs = jnp.stack([
        f_id, f_owner, f_x, f_y, f_angle, f_from_id, f_ships, f_mask
    ], axis=-1)

    return {
        "planets": planet_obs,
        "fleets": fleet_obs,
        "step": state.step,
        "player": getattr(state, "player", jnp.array(0, dtype=jnp.int32)),
        "angular_velocity": state.angular_velocity,
        "initial_planets": state.initial_planets,
        "next_fleet_id": state.next_fleet_id,
        "comets": getattr(state, "comets", state.comet_paths),
        "comet_planet_ids": state.comet_planet_ids,
    }