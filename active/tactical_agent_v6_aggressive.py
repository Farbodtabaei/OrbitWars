"""
V6_ultra_aggressive - Even more aggressive than V6_adaptive

Differences from V6_adaptive:
- Threshold 1 (attacks ASAP)
- Max 30 simultaneous attacks (vs 20)
- NO safety margin (pure minimum)
- Greedy allocation
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from physics_engine_adaptive import find_safe_fleet_size_adaptive
from fleet_utils import calculate_minimum_ships_needed as calc_min_ships_timing


def tactical_agent_v6_aggressive(obs):
    """V6 with ULTRA aggressive settings"""
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    threshold = 1  # Attack with ANY ships

    my_planets = [p for p in planets if p[1] == player_id and p[5] >= threshold]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

    if not my_planets:
        return []

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # Build target list - NO pre-filtering, score ALL targets
    all_targets = []

    # Dummy calculation for scoring (will recalculate with proper source later)
    for neutral in neutral_planets:
        score = neutral[6] * 10  # Higher weight on production
        all_targets.append((neutral, 0, score, 'neutral'))

    for enemy in enemy_planets:
        score = enemy[6] * 8
        if enemy[5] < 30:  # Weak enemies = high priority
            score += 20
        all_targets.append((enemy, 0, score, 'enemy'))

    all_targets.sort(key=lambda x: x[2], reverse=True)

    # Track availability (greedy)
    source_availability = {p[0]: p[5] for p in my_planets}
    targets_attacked = set()

    # Attack up to 30 targets (MORE than V6's 20)
    attacks_made = 0
    max_attacks = min(30, len(all_targets))

    for target, _, score, target_type in all_targets[:max_attacks]:
        if attacks_made >= max_attacks:
            break

        target_id = target[0]
        if target_id in targets_attacked:
            continue

        tgt_x, tgt_y = target[2], target[3]

        # Find best source
        best_source = None
        best_dist = float('inf')

        for source in my_planets:
            source_id = source[0]
            available = source_availability.get(source_id, 0)

            if available < threshold:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < best_dist:
                best_dist = dist
                best_source = source

        if best_source:
            source_id = best_source[0]
            available = source_availability.get(source_id, 0)

            initial_source = initial_by_id.get(source_id, best_source)
            initial_target = initial_by_id.get(target_id, target)

            # Calculate with proper timing
            min_needed = calc_min_ships_timing(best_source, target, fleets, player_id)

            if min_needed >= 999999:
                continue

            # ULTRA AGGRESSIVE: NO MARGIN, pure minimum
            desired_ships = min(min_needed, available)

            if available < min_needed:
                continue  # Skip if not enough

            result = find_safe_fleet_size_adaptive(
                best_source, target, initial_source, initial_target,
                desired_ships, available, angular_velocity, comets,
                current_path_indices, comet_planet_ids
            )

            if result:
                angle, _, ships = result

                if ships >= min_needed - 1:  # Tiny tolerance
                    moves.append([source_id, angle, ships])
                    source_availability[source_id] -= ships
                    targets_attacked.add(target_id)
                    attacks_made += 1

    return moves
