import geometry
import numpy as np

MAX_AGENTS = 4
MAX_PRODUCTION = 5
MAX_STEPS = 500

CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MIN_SOURCE_SHIPS = 10.0

def _get_all_rotating_and_static_planets_id(planets):
    """Identify rotating and static planets based on their orbital radius."""
    static_planet_ids = set()
    rotating_planet_ids = set()
    for planet in planets:
        radius = planet[4]
        orbital_radius = geometry._get_planet_orbital_radius(planet)
        if (orbital_radius + radius) >= ROTATION_RADIUS_LIMIT:
            static_planet_ids.add(planet[0])
        else:
            rotating_planet_ids.add(planet[0])
    return rotating_planet_ids, static_planet_ids

def _get_source_planets(planets, comet_planet_ids, player_id):
    # Filter planets owned by the player
    return [planet for planet in planets if (planet[1] == player_id and planet[0] not in comet_planet_ids)]

def _get_target_planets(planets, comet_planet_ids):
    # We can target any planet except the comet planets.
    return [planet for planet in planets if planet[0] not in comet_planet_ids]

def batch_extract_all_possible_pairs(history, angular_velocity):
    """
    Computes 72-feature vectors (24 features * 3 frames) for ALL valid pairs.
    """
    # 1. Process each frame in history individually
    # list_of_pair_dicts will hold the output of your existing logic for each frame
    list_of_pair_dicts = []
    for obs in history:
        # We assume your existing logic is contained in a helper or 
        # we repeat the core logic for the single frame here.
        # For this example, I'm calling a hypothetical 'process_single_frame' 
        # that contains your 24-feature extraction logic.
        list_of_pair_dicts.append(_process_single_frame(obs, angular_velocity))

    if not list_of_pair_dicts or not list_of_pair_dicts[0]:
        return {}

    # 2. Align keys (pairs that exist in all 3 frames)
    # We only want pairs that are currently valid across the whole window
    common_keys = set(list_of_pair_dicts[0].keys())
    for d in list_of_pair_dicts[1:]:
        common_keys &= set(d.keys())

    # 3. Concatenate features for each pair
    # result structure: {(src, tgt): np.array([f1_T, f1_T-1, f1_T-2, ...])}
    final_features = {}
    for key in common_keys:
        # Get the feature vectors for this pair from each frame
        f_T = list_of_pair_dicts[0][key]    # Frame T
        f_Tm1 = list_of_pair_dicts[1][key]  # Frame T-1
        f_Tm2 = list_of_pair_dicts[2][key]  # Frame T-2
        
        # Concatenate into a single 72-element vector
        final_features[key] = np.concatenate([f_T, f_Tm1, f_Tm2])

    return final_features

def _process_single_frame(obs, angular_velocity):
    """
    Computes 24-feature vectors for ALL valid (source, target) permutations.
    Completely optimized using unique Source and Target lookahead caching blocks.
    
    Returns:
        dict: A nested dictionary mapped as {(source_id, target_id): 24_feature_array}
    """
    planets = obs.get("planets", [])
    current_step = obs.get("step", 0)
    
    # 1. IDENTIFY ALL CANDIDATE ROLE ENVELOPE POOLS
    # My controlled planets can be SOURCES (owner == 0)
    my_sources = [p for p in planets if p[1] == 0]
    if not my_sources:
        return {}  # Lost all bases, exit immediately

    # Global environment configuration limits
    MAX_PRODUCTION = 5.0  
    MAX_STEPS = 500.0     
    MAX_DISTANCE = 141.4  
    
    total_planets = len(planets)
    my_planets_count = len(my_sources)
    enemy_planets_count = sum(1 for p in planets if p[1] > 0)

    # NEW GLOBAL METRIC: Sum of all enemy garrisons currently on the board
    total_enemy_ships_on_board = sum(p[5] for p in planets if p[1] > 0)
    
    my_planets_normalized = my_planets_count / max(total_planets, 1)
    enemy_planets_normalized = enemy_planets_count / max(total_planets, 1)
    time_remaining = (MAX_STEPS - current_step) / MAX_STEPS
    all_p_arr = np.asarray(planets)

    # =========================================================================
    # STEP 2: CACHE SOURCE-SPECIFIC DATA (Run exactly once per owned planet)
    # =========================================================================
    source_caches = {}
    for src in my_sources:
        src_id, _, src_x, src_y, _, src_ships, src_production = src
        
        # Calculate incoming deep-space threats targeting this source
        src_obstacles = geometry._prepare_obstacle_planets(planets, src, src, obs)
        src_arrivals = geometry._calculate_vectorized_fleet_arrivals(obs, src, src_obstacles, angular_velocity)
        
        friendly_to_src = sum(src_arrivals['friendly'].values())
        enemy_to_src = sum(src_arrivals['enemy'].values())

        # TIMELINE SIMULATION: Factor production over time until fleet arrival ticks
        all_src_ticks = sorted(list(set(list(src_arrivals['friendly'].keys()) + list(src_arrivals['enemy'].keys()))))
        
        running_src_garrison = float(src_ships)
        last_tick = 0
        source_is_doomed = False
        
        for tick in all_src_ticks:
            # Accumulate production generated while fleets were traveling
            running_src_garrison += (tick - last_tick) * src_production
            
            # Resolve arrivals on this specific frame
            f_land = src_arrivals['friendly'].get(tick, 0.0)
            e_land = src_arrivals['enemy'].get(tick, 0.0)
            running_src_garrison += (f_land - e_land)
            
            if running_src_garrison <= 0:
                source_is_doomed = True
                break
            last_tick = tick
            
        source_loss_risk = 1.0 if source_is_doomed else -1.0
        
        # Local cluster neighborhood metrics around source
        dist_to_src_all = np.hypot(all_p_arr[:, 2] - src_x, all_p_arr[:, 3] - src_y)
        src_nearby_mask = (dist_to_src_all <= 30.0) & (all_p_arr[:, 0] != src_id)
        
        if np.any(src_nearby_mask):
            s_owners = all_p_arr[src_nearby_mask, 1]
            s_ships = all_p_arr[src_nearby_mask, 5]
            source_local_balance = (np.sum(s_ships[s_owners == 0]) - np.sum(s_ships[s_owners > 0])) / max(np.sum(s_ships), 1.0)
        else:
            source_local_balance = 0.0

        # Pre-compute static attributes
        source_support_capacity = 0.7 * np.minimum(src_ships / 200.0, 1.0) + 0.3 * (src_production / MAX_PRODUCTION)
        source_threat = np.minimum(enemy_to_src / (src_ships + 1.0), 1.0)
        source_ships_absolute = np.minimum(src_ships / 500.0, 1.0)
        
        source_caches[src_id] = {
            'data': src,
            'support': source_support_capacity,
            'threat': source_threat,
            'ships_abs': source_ships_absolute,
            'loss_risk': source_loss_risk,
            'local_balance': source_local_balance,
            'ships': src_ships,
            'production': src_production,
            'x': src_x,
            'y': src_y
        }

    # =========================================================================
    # STEP 3: CACHE TARGET-SPECIFIC DATA (Fleet-Aware & Production Timeline)
    # =========================================================================
    target_caches = {}
    for tgt in planets:
        tgt_id, tgt_owner, tgt_x, tgt_y, tgt_radius, tgt_ships, tgt_production = tgt
        
        # Pull incoming target fleet schedules
        tgt_obstacles_base = geometry._prepare_obstacle_planets(planets, tgt, tgt, obs)
        tgt_arrivals = geometry._calculate_vectorized_fleet_arrivals(obs, tgt, tgt_obstacles_base, angular_velocity)
        
        friendly_to_tgt = sum(tgt_arrivals['friendly'].values())
        enemy_to_tgt = sum(tgt_arrivals['enemy'].values())
        
        # TIMELINE SIMULATION: Project target garrison growth and defenses over time
        all_tgt_ticks = sorted(list(set(list(tgt_arrivals['friendly'].keys()) + list(tgt_arrivals['enemy'].keys()))))
        
        running_tgt_garrison = float(tgt_ships)
        last_tick = 0
        
        for tick in all_tgt_ticks:
            # Neutrals don't produce ships over time until captured!
            if tgt_owner != -1:
                running_tgt_garrison += (tick - last_tick) * tgt_production
                
            f_land = tgt_arrivals['friendly'].get(tick, 0.0)
            e_land = tgt_arrivals['enemy'].get(tick, 0.0)
            
            # Basic collision mapping depending on current owner
            if tgt_owner == 0:    # Friendly planet receiving help or attacks
                running_tgt_garrison += (f_land - e_land)
            elif tgt_owner > 0:  # Enemy planet receiving reinforcement or attacks
                running_tgt_garrison += (e_land - f_land)
            else:                # Neutral planet being drained by both parties
                running_tgt_garrison -= (f_land + e_land)
                
            last_tick = tick

        # Local cluster neighborhood metrics around target (Fixed to include active fleets)
        dist_to_tgt_all = np.hypot(all_p_arr[:, 2] - tgt_x, all_p_arr[:, 3] - tgt_y)
        tgt_nearby_mask = (dist_to_tgt_all <= 30.0) & (all_p_arr[:, 0] != tgt_id)
        
        if np.any(tgt_nearby_mask):
            nearby_owners = all_p_arr[tgt_nearby_mask, 1]
            nearby_ships = all_p_arr[tgt_nearby_mask, 5]
            n_friendly = np.sum(nearby_ships[nearby_owners == 0])
            n_enemy = np.sum(nearby_ships[nearby_owners > 0])
        else:
            n_friendly = 0.0
            n_enemy = 0.0

        # Combine static layout with the integrated fleet counts
        total_friendly_pressure = n_friendly + friendly_to_tgt
        total_enemy_pressure = n_enemy + enemy_to_tgt
        total_pressure_ships = total_friendly_pressure + total_enemy_pressure

        if total_pressure_ships == 0:
            target_defensibility = 0.5
            local_balance = 0.0
        else:
            target_defensibility = total_friendly_pressure / total_pressure_ships
            local_balance = (total_friendly_pressure - total_enemy_pressure) / total_pressure_ships

        target_ownership = 1.0 if tgt_owner == 0 else (-1.0 if tgt_owner > 0 else 0.0)
        target_ships_absolute = np.minimum(tgt_ships / 500.0, 1.0)
        target_capture_value = tgt_production / max(tgt_ships + 1.0, 1.0)
        target_threat = np.minimum(enemy_to_tgt / (tgt_ships + 1.0), 1.0)
        
        # Holdability reflects if simulated projected status survives positive
        if tgt_owner == 0:
            # If no ships are involved anywhere, it's perfectly safe
            if (running_tgt_garrison + friendly_to_tgt + enemy_to_tgt) == 0:
                target_holdability = 1.0
            else:
                # What percentage of the active/projected ecosystem is friendly?
                target_holdability = max(running_tgt_garrison, 0.0) / (max(running_tgt_garrison, 0.0) + enemy_to_tgt + 1.0)
        else:
            target_holdability = 0.0  # Not our planet to hold
        
        if tgt_owner == 0:
            ship_deficit = enemy_to_tgt - tgt_ships
            if ship_deficit <= 0:
                reinforcement_value = 0.0  # No emergency, we have a surplus
            else:
                # Scale the panic level. A deficit of 200+ ships means maximum emergency (1.0)
                reinforcement_value = min(ship_deficit / 200.0, 1.0)
        else:
            reinforcement_value = 0.0  # Cannot reinforce an enemy or neutral planet
        
        target_caches[tgt_id] = {
            'data': tgt,
            'defensibility': target_defensibility,
            'local_balance': local_balance,
            'ownership': target_ownership,
            'ships_abs': target_ships_absolute,
            'capture_val': target_capture_value,
            'threat': target_threat,
            'holdability': target_holdability,
            'reinforce_val': reinforcement_value,
            'friendly_incoming': friendly_to_tgt,
            'ships': tgt_ships,
            'production': tgt_production,
            'x': tgt_x,
            'y': tgt_y
        }

    # =========================================================================
    # STEP 4: VECTORIZED CROSS-PRODUCT MATRIX ENGINE (Zero Python For-Loops)
    # =========================================================================
    static_planets = globals().get('STATIC_PLANETS_ID', set())

    src_ids = list(source_caches.keys())
    tgt_ids = list(target_caches.keys())
    
    num_src = len(src_ids)
    num_tgt = len(tgt_ids)
    
    if num_src == 0 or num_tgt == 0:
        return {}

    # 1. Broadside Stack Caches into N-Dimensional Dense Vectors
    src_x_arr = np.array([source_caches[s]['x'] for s in src_ids], dtype=np.float32)[:, np.newaxis]
    src_y_arr = np.array([source_caches[s]['y'] for s in src_ids], dtype=np.float32)[:, np.newaxis]
    src_ships_arr = np.array([source_caches[s]['ships'] for s in src_ids], dtype=np.float32)[:, np.newaxis]
    src_prod_arr = np.array([source_caches[s]['production'] for s in src_ids], dtype=np.float32)[:, np.newaxis]
    
    tgt_x_arr = np.array([target_caches[t]['x'] for t in tgt_ids], dtype=np.float32)[np.newaxis, :]
    tgt_y_arr = np.array([target_caches[t]['y'] for t in tgt_ids], dtype=np.float32)[np.newaxis, :]
    tgt_ships_arr = np.array([target_caches[t]['ships'] for t in tgt_ids], dtype=np.float32)[np.newaxis, :]
    tgt_prod_arr = np.array([target_caches[t]['production'] for t in tgt_ids], dtype=np.float32)[np.newaxis, :]
    tgt_owner_arr = np.array([target_caches[t]['ownership'] for t in tgt_ids], dtype=np.float32)[np.newaxis, :]

    matrix_global_share = tgt_ships_arr / max(total_enemy_ships_on_board, 1.0)
    # If the target is not owned by an enemy, set its enemy-power share to 0.0
    matrix_global_share = np.where(tgt_owner_arr == -1.0, matrix_global_share, 0.0)

    # 2. Build Mesh-Grid Matrices via Broadcast Subtraction
    matrix_dx = tgt_x_arr - src_x_arr
    matrix_dy = tgt_y_arr - src_y_arr
    matrix_dist = np.hypot(matrix_dx, matrix_dy)
    matrix_dist_norm = matrix_dist / MAX_DISTANCE

    # ---> ADD THESE TWO LINES <---
    # np.argsort twice gives the integer rank of each element in the row (0 = closest)
    matrix_dist_rank = np.argsort(np.argsort(matrix_dist, axis=1), axis=1)
    matrix_dist_rank_norm = matrix_dist_rank.astype(np.float32) / max(1.0, float(num_tgt - 1))

    # 3. Vectorized Fleet Speed & Intercept Flight Steps
    f_ships_to_send = src_ships_arr // 2
    clamped_ships = np.maximum(f_ships_to_send, 2.0)
    matrix_speed = 1.0 + 5.0 * (np.log(clamped_ships) / np.log(1000.0))**1.5
    matrix_travel_steps = matrix_dist / matrix_speed
    matrix_travel_time_norm = matrix_travel_steps / 50.0

    # 4. TIMELINE FIX: Resolve true battle projections based on ownership tracks
    is_my_planet = (tgt_owner_arr == 1.0)
    is_enemy_planet = (tgt_owner_arr == -1.0)
    is_neutral_planet = (tgt_owner_arr == 0.0)

    growth_while_flying = matrix_travel_steps * tgt_prod_arr
    
    simulated_target_garrison = np.zeros_like(tgt_ships_arr)
    simulated_target_garrison = np.where(is_my_planet, tgt_ships_arr + growth_while_flying, simulated_target_garrison)
    simulated_target_garrison = np.where(is_enemy_planet, tgt_ships_arr + growth_while_flying, simulated_target_garrison)
    simulated_target_garrison = np.where(is_neutral_planet, tgt_ships_arr, simulated_target_garrison)

    # 5. Pairwise Tactical Performance Features (Recalculated with true physics alignment)
    matrix_safe_ship_ratio = np.log((src_ships_arr + 1.0) / (simulated_target_garrison + 1.0))
    matrix_production_ratio = src_prod_arr / np.maximum(tgt_prod_arr, 1.0)
    
    matrix_fleet_advantage = np.where(
        is_my_planet,
        (f_ships_to_send + tgt_ships_arr + growth_while_flying) / np.maximum(f_ships_to_send + tgt_ships_arr + growth_while_flying, 1.0),
        (f_ships_to_send - simulated_target_garrison) / np.maximum(f_ships_to_send + simulated_target_garrison, 1.0)
    )

    # 6. Orbital Intercept Disruption Tracking
    static_mask = np.array([[t in static_planets for t in tgt_ids]], dtype=np.float32)
    matrix_uncertainty = np.where(static_mask, 0.0, (angular_velocity * matrix_travel_steps) / np.pi)

    # =========================================================================
    # STEP 7: VECTORIZED TENSOR ASSEMBLY & DICT MAPPING 
    # =========================================================================
    
    # 7.1 Extract source and target attributes into broadcastable arrays
    # Source arrays become shape (num_src, 1)
    s_support = np.array([source_caches[s]['support'] for s in src_ids], dtype=np.float32)[:, None]
    s_threat = np.array([source_caches[s]['threat'] for s in src_ids], dtype=np.float32)[:, None]
    s_ships_abs = np.array([source_caches[s]['ships_abs'] for s in src_ids], dtype=np.float32)[:, None]
    s_loss_risk = np.array([source_caches[s]['loss_risk'] for s in src_ids], dtype=np.float32)[:, None]
    s_local_balance_src = np.array([source_caches[s]['local_balance'] for s in src_ids], dtype=np.float32)[:, None]

    # Target arrays become shape (1, num_tgt)
    t_capture_val = np.array([target_caches[t]['capture_val'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_defensibility = np.array([target_caches[t]['defensibility'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_threat = np.array([target_caches[t]['threat'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_ships_abs = np.array([target_caches[t]['ships_abs'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_ownership = np.array([target_caches[t]['ownership'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_local_balance_tgt = np.array([target_caches[t]['local_balance'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_holdability = np.array([target_caches[t]['holdability'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_reinforce_val = np.array([target_caches[t]['reinforce_val'] for t in tgt_ids], dtype=np.float32)[None, :]
    
    # Process target friendly incoming array directly in NumPy
    t_friendly_inc = np.array([target_caches[t]['friendly_incoming'] for t in tgt_ids], dtype=np.float32)[None, :]
    t_friendly_inc_norm = np.minimum(t_friendly_inc / 200.0, 1.0)
    
    # 7.2 Helper for zero-copy broadcasting to (num_src, num_tgt)
    def b(arr):
        return np.broadcast_to(arr, (num_src, num_tgt))

    # 7.3 Stack everything into a single (num_src, num_tgt, 24) tensor
    feature_tensor = np.stack([
        # Source Metrics
        b(s_support), b(s_threat), b(s_ships_abs),
        
        # Target Metrics
        b(t_capture_val), b(t_defensibility), b(t_threat), 
        b(t_ships_abs), b(matrix_global_share), b(t_ownership),
        
        # Pairwise / Geometric Vectors (Already correctly shaped)
        matrix_safe_ship_ratio, matrix_production_ratio, matrix_fleet_advantage, 
        matrix_dist_norm, matrix_travel_time_norm, matrix_uncertainty, 
        b(t_friendly_inc_norm),

        # ---> ADD THE NEW RANK FEATURE HERE <---
        matrix_dist_rank_norm,
        
        # Global Environment Maps
        b(t_local_balance_tgt), b(np.float32(my_planets_normalized)), 
        b(np.float32(enemy_planets_normalized)), b(np.float32(time_remaining)),
        
        # Strategic Security Anchors
        b(s_loss_risk), b(s_local_balance_src), b(t_holdability), b(t_reinforce_val)
    ], axis=-1)

    # 7.4 Create ID meshgrids to match the tensor coordinates
    src_grid, tgt_grid = np.meshgrid(src_ids, tgt_ids, indexing='ij')
    
    # Flatten both grids and the tensor to 1D
    flat_src = src_grid.ravel()
    flat_tgt = tgt_grid.ravel()
    flat_features = feature_tensor.reshape(-1, 25)
    
    # 7.5 Create a boolean mask to filter out self-pairs (src == tgt)
    valid_mask = flat_src != flat_tgt
    
    valid_src = flat_src[valid_mask]
    valid_tgt = flat_tgt[valid_mask]
    valid_features = flat_features[valid_mask]
    
    # 7.6 Zip into the final dictionary
    all_pairs_features = dict(zip(zip(valid_src, valid_tgt), valid_features))

    return all_pairs_features

def debug_print_pair_features(step, source_id, target_id, features_array):
    """
    Formats and prints the 24 extracted features for a specific pair 
    so you can easily inspect and verify the math values.
    """
    feature_names = [
        # Source Planet Metrics (Indices 0 - 2)
        "source_support_capacity", "source_threat", "source_ships_absolute",
        
        # Target Planet Metrics (Indices 3 - 8)
        "target_capture_value", "target_defensibility", "target_threat", 
        "target_ships_absolute", "target_global_share", "target_ownership",
        
        # Pair/Tactical - Production Adjusted for Flight Time (Indices 9 - 15)
        "sim_safe_ship_ratio", "production_ratio", "sim_fleet_advantage", 
        "distance_normalized", "travel_time_normalized", "position_uncertainty", 
        "ally_support_normalized",
        
        # Global/Strategic & Target Context (Indices 16 - 19)
        "target_local_balance", "my_planets_normalized", "enemy_planets_normalized", "time_remaining",
        
        # Defense / Holdability Timeline Blocks (Indices 20 - 23)
        "source_loss_risk", "source_local_balance", "target_holdability", "reinforcement_value"
    ]
    
    # Updated print statement to utilize the 'step' parameter cleanly
    print(f"\nStep {step} === DEBUG FEATURES FOR PAIR: (Source: {source_id} -> Target: {target_id}) ===", flush=True)
    
    # Print them side by side in pairs for scannability
    for i in range(0, len(feature_names), 2):
        name1 = feature_names[i]
        val1 = features_array[i]
        
        if i + 1 < len(feature_names):
            name2 = feature_names[i+1]
            val2 = features_array[i+1]
            print(f"  {name1:<26}: {val1:>7.3f}  |  {name2:<24}: {val2:>7.3f}", flush=True)
        else:
            print(f"  {name1:<26}: {val1:>7.3f}", flush=True)
            
    print("====================================================================\n", flush=True)