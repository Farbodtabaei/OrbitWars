"""
Tactical Agent V7 - WITH ADAPTIVE PHYSICS

Uses new adaptive physics engine that allows sending exact amounts
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from physics_engine_adaptive import find_safe_fleet_size_adaptive


def analyze_incoming_fleets(my_planet, fleets, player_id):
    """Check if enemy fleets are heading to this planet"""
    my_id = my_planet[0]
    my_x, my_y = my_planet[2], my_planet[3]

    enemy_incoming_ships = 0
    ally_incoming_ships = 0

    for fleet in fleets:
        fleet_owner = fleet[0]
        fleet_ships = fleet[1]
        fleet_x, fleet_y = fleet[2], fleet[3]
        fleet_angle = fleet[4]

        dx = my_x - fleet_x
        dy = my_y - fleet_y
        distance = math.sqrt(dx*dx + dy*dy)

        if distance < 1:
            continue

        target_angle = math.atan2(dy, dx)
        angle_diff = abs(target_angle - fleet_angle)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff

        if angle_diff < 0.26:
            if fleet_owner == player_id:
                ally_incoming_ships += fleet_ships
            else:
                enemy_incoming_ships += fleet_ships

    return enemy_incoming_ships, ally_incoming_ships


def calculate_minimum_ships_needed(target, fleets, player_id):
    """Calculate minimum ships needed to capture target"""
    enemy_incoming, ally_incoming = analyze_incoming_fleets(target, fleets, player_id)

    if ally_incoming > target[5] + enemy_incoming + 10:
        return 999999

    needed = target[5] + enemy_incoming - ally_incoming + 5
    return max(10, int(needed))


def tactical_agent_v7_adaptive(obs):
    """V7 with adaptive physics - send exact amounts"""
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    # Low threshold (can send fleets as small as 10 ships now!)
    threshold = 10

    my_planets = [p for p in planets if p[1] == player_id and p[5] >= threshold]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

    if not my_planets:
        return []

    my_planet_count = len([p for p in planets if p[1] == player_id])

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # Build target list with exact ship calculations
    all_targets = []

    for neutral in neutral_planets:
        min_needed = calculate_minimum_ships_needed(neutral, fleets, player_id)
        if min_needed < 900000:
            score = neutral[6] * 5 - min_needed * 0.1
            all_targets.append((neutral, min_needed, score, 'neutral'))

    for enemy in enemy_planets:
        min_needed = calculate_minimum_ships_needed(enemy, fleets, player_id)
        if min_needed < 900000:
            score = enemy[6] * 3 - min_needed * 0.2
            if enemy[5] < 20:
                score += 10
            all_targets.append((enemy, min_needed, score, 'enemy'))

    all_targets.sort(key=lambda x: x[2], reverse=True)

    # Track availability
    source_availability = {p[0]: p[5] for p in my_planets}
    targets_attacked = set()

    # Attack up to 30 targets (more than V6's 20)
    attacks_made = 0
    max_attacks = min(30, len(all_targets))

    for target, min_needed, score, target_type in all_targets[:max_attacks]:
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

        if not best_source:
            continue

        source_id = best_source[0]
        available = source_availability.get(source_id, 0)

        initial_source = initial_by_id.get(source_id, best_source)
        initial_target = initial_by_id.get(target_id, target)

        # Use adaptive physics: specify EXACT amount we want to send
        desired_ships = min(min_needed + 5, available)

        result = find_safe_fleet_size_adaptive(
            best_source, target, initial_source, initial_target,
            desired_ships, available, angular_velocity, comets,
            current_path_indices, comet_planet_ids
        )

        if result:
            angle, _, ships = result

            # Accept if we can send at least the minimum
            if ships >= min_needed:
                moves.append([source_id, angle, ships])
                source_availability[source_id] -= ships
                targets_attacked.add(target_id)
                attacks_made += 1

    return moves


if __name__ == "__main__":
    print("Tactical Agent V7 - ADAPTIVE PHYSICS")
    print("="*80)
    print()
    print("Strategy:")
    print("  1. THRESHOLD 10: Can move with just 10 ships!")
    print("  2. EXACT AMOUNTS: Send exactly what's needed, not 50%")
    print("  3. MORE ATTACKS: 30 simultaneous targets")
    print("  4. EFFICIENT: Each planet can attack 3-5 targets")
    print()
    print("Physics improvements:")
    print("  - Try desired amount first (not forced 50%)")
    print("  - Minimum 10 ships (was 20 in old physics)")
    print("  - Smart fallbacks if desired amount blocked")
