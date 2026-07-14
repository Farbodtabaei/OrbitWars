import torch
import geometry
import numpy as np
from imitation_training import FleetCommanderNet
from utils import _get_all_rotating_and_static_planets_id, batch_extract_all_possible_pairs
from collections import deque

ROTATING_PLANETS_ID = set()
STATIC_PLANETS_ID = set()

MAX_AGENTS = 4
MAX_PRODUCTION = 5
MAX_STEPS = 500

CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MIN_SOURCE_SHIPS = 10.0
attack_cooldowns = {}

# Store the last 3 frames of observation data
history = deque(maxlen=3)

def agent(obs):
    """Agent function to process observations and return actions."""
    global ROTATING_PLANETS_ID, STATIC_PLANETS_ID, attack_cooldowns, history

    current_step = obs.get("step", 0)

    # =========================================================================
    # STEP 0: INITIALIZATION (Run exactly once)
    # =========================================================================

    # Wipe the global cache on Step 0 so clean maps can generate properly
    if current_step == 0:
        ROTATING_PLANETS_ID = set()
        STATIC_PLANETS_ID = set()
        attack_cooldowns = {}

        # Reset and prime the history buffer so we can act on turn 0
        history.clear()
        history.extend([obs, obs, obs])
    else:
        # For all other turns, just push the new frame
        history.append(obs)

    # Load the PyTorch model once
    # Note: We force map_location="cpu" because passing small tensors on CPU 
    # is usually faster than the CPU-to-GPU memory transfer overhead per-tick.
    device = torch.device("cpu")
    command_model = FleetCommanderNet().to(device)
    command_model.load_state_dict(torch.load("fleet_commander_weights.pth", map_location=device))
    command_model.eval()  # CRITICAL: Disables dropout and batchnorm updates
    
    if obs.get("player") != 0:
        return []  # Only act for player 0

    planets = obs.get("planets", [])
    comets = obs.get("comets", [])
    angular_velocity = obs.get("angular_velocity", 0.0)

    # 3. USE LOCAL SCRIPT GLOBALS INSTEAD OF MODULE GLOBALS
    if not ROTATING_PLANETS_ID or not STATIC_PLANETS_ID:
        ROTATING_PLANETS_ID, STATIC_PLANETS_ID = _get_all_rotating_and_static_planets_id(planets)
        geometry.ROTATING_PLANETS_ID = ROTATING_PLANETS_ID
        geometry.STATIC_PLANETS_ID = STATIC_PLANETS_ID

    # =========================================================================
    # EXTRACT FEATURES
    # =========================================================================
    
    # pass the entire history to your feature extractor
    all_pairs_features = batch_extract_all_possible_pairs(history, angular_velocity)
    if not all_pairs_features:
        return []

    my_sources = [p for p in planets if p[1] == 0]
    # If there are no comets, all planets are valid targets
    if len(comets) == 0:
        valid_targets = planets.copy() # or just planets, if you don't need a shallow copy
    else:
        comet_ids = comets[0].get("planet_ids", [])
        valid_targets = [p for p in planets if p[0] not in comet_ids]

    # =========================================================================
    # BATCHED NEURAL NETWORK INFERENCE
    # =========================================================================
    pair_keys = []
    features_list = []
    
    # Gather all valid pairs into a single list
    for src in my_sources:
        for tgt in valid_targets:
            if src[0] == tgt[0]:
                continue
            pair_key = (src[0], tgt[0])
            
            # ---> SAFETY CHECK (Fixes the KeyError) <---
            if pair_key not in all_pairs_features:
                continue
                
            pair_keys.append((src, tgt))
            features_list.append(all_pairs_features[pair_key])

    if not features_list:
        return []

    # Convert to a single batched PyTorch tensor
    x_tensor = torch.tensor(np.array(features_list), dtype=torch.float32)

    with torch.no_grad():  # Disables gradient tracking for much faster execution
        logits, predicted_ship_logits = command_model(x_tensor)
        
        # Convert raw logits to probability (0.0 to 1.0) via Sigmoid
        action_probs = torch.sigmoid(logits).numpy().flatten()
        ship_percentages = torch.sigmoid(predicted_ship_logits).numpy().flatten()

    # =========================================================================
    # ACTION FILTERING & GEOMETRY (With Fallback Logic)
    # =========================================================================
    from collections import defaultdict
    
    actions = []
    ACTION_THRESHOLD = 0.5
    
    # Find the single best action this frame (helpful for early game expansion)
    best_idx = np.argmax(action_probs) if len(action_probs) > 0 else -1
    
    # 1. Group all predictions by source planet
    moves_by_source = defaultdict(list)
    for idx, (src_planet, tgt_planet) in enumerate(pair_keys):
        moves_by_source[src_planet[0]].append({
            'idx': idx,
            'prob': action_probs[idx],
            'src_planet': src_planet,
            'tgt_planet': tgt_planet
        })

    # 2. Let each friendly planet evaluate its targets independently
    for src_id, potential_moves in moves_by_source.items():
        
        # COOLDOWN CHECK: Has this planet fired recently?
        last_fired = attack_cooldowns.get(src_id, -999)
        if current_step - last_fired < 10:  
            continue

        # SORTING: Rank this planet's moves from highest confidence to lowest
        potential_moves.sort(key=lambda x: x['prob'], reverse=True)

        # 3. FALLBACK LOOP: Try the best move. If blocked, try the next best.
        for move in potential_moves:
            prob = move['prob']
            idx = move['idx']
            src_planet = move['src_planet']
            tgt_planet = move['tgt_planet']
            
            # Stop checking if the best remaining move isn't good enough
            # (Unless it happens to be the global best move for the whole frame)
            if prob < ACTION_THRESHOLD and idx != best_idx:
                break 

            percentage_to_send = ship_percentages[idx]
            available_ships = src_planet[5]
            ships_to_send = int(percentage_to_send * available_ships)
            
            # MINIMUM FLEET SIZE
            if ships_to_send < 5:
                continue 
            
            # PHYSICS CHECK
            obstacles = geometry._prepare_obstacle_planets(planets, src_planet, tgt_planet, obs)
            shooting_angle, hit = geometry._calculate_interception_angle(
                src_planet, tgt_planet, ships_to_send, angular_velocity, obstacles
            )
            
            if hit:
                # WE FOUND A VALID MOVE!
                print(f"Step {current_step}: Planet {src_id} sending {ships_to_send} ships to {tgt_planet[0]}! (Prob: {prob:.3f})", flush=True)
                
                attack_cooldowns[src_id] = current_step
                actions.append([src_id, shooting_angle, ships_to_send])
                
                # CRITICAL: Break out of the target loop for this planet since it just fired.
                break

    return actions