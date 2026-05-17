"""
Tactical Agent V3 - Counter to V1 with SPEED + HARASSMENT + DISTRIBUTION

Core insight: V1's weakness is its 5-planet wait time before main attacks
- V1 waits until 5 planets → we PUNISH this by attacking at 2 planets
- V1 focus-fires best planet → we DISTRIBUTE power (no juicy target)
- V1 double-teams → we SWARM (many small attacks, maintain defense)

Winning strategy:
1. SPEED: Ultra-fast nearby expansion (threshold 15, grab nearest 5 planets)
2. HARASSMENT: Attack enemy's WEAKEST planets at 2+ (before V1 reaches 5)
3. DISTRIBUTION: Keep ships evenly spread (deny V1's focus-fire strategy)
4. SWARM: Attack 10 targets with 30% ships (maintain reserves for defense)
5. ATTRITION: Force V1 to defend multiple fronts (while we have head start)

Philosophy: Get planet count advantage BEFORE V1 activates, then maintain pressure
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from physics_engine import find_safe_fleet_size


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


def tactical_agent_v3(obs):
    """
    V3: Speed + Harassment + Distribution counter to V1
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    # Lower threshold than V1 (15 vs 20) - faster moves
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 15]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]
    all_targets = enemy_planets + neutral_planets

    if not my_planets:
        return []

    my_planet_count = len([p for p in planets if p[1] == player_id])

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # PHASE 1: ULTRA-FAST NEARBY EXPANSION (1-3 planets)
    # Goal: Get to 5+ planets BEFORE V1 does (V1 waits until 5 to attack)
    if my_planet_count <= 3:
        for source in my_planets:
            if source[5] < 15:
                continue

            src_x, src_y = source[2], source[3]

            # Find NEAREST target (any type, just get planets fast)
            nearest_target = None
            min_dist = float('inf')

            for target in all_targets:
                tgt_x, tgt_y = target[2], target[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)

                if dist < min_dist:
                    min_dist = dist
                    nearest_target = target

            if not nearest_target:
                continue

            initial_source = initial_by_id.get(source[0], source)
            initial_target = initial_by_id.get(nearest_target[0], nearest_target)

            # Use 50% of ships for expansion
            result = find_safe_fleet_size(
                source, nearest_target, initial_source, initial_target,
                source[5], angular_velocity, comets, current_path_indices,
                comet_planet_ids
            )

            if result:
                angle, _, ships = result
                moves.append([source[0], angle, ships])
                source[5] -= ships

        return moves

    # PHASE 2: EARLY HARASSMENT (2-4 planets)
    # Attack enemy's WEAKEST planets to slow them down before they reach 5
    if my_planet_count >= 2 and my_planet_count <= 4 and enemy_planets:
        # Target WEAKEST enemy planets (opposite of V1 which targets strongest)
        # This forces V1 to defend instead of preparing big attack
        weak_enemies = sorted(enemy_planets, key=lambda p: p[5])[:5]  # 5 weakest

        attacks_made = 0
        for target in weak_enemies[:5]:  # Attack 5 weak targets
            if attacks_made >= 5:
                break

            tgt_x, tgt_y = target[2], target[3]

            # Find nearest source
            nearest_source = None
            min_dist = float('inf')

            for source in my_planets:
                if source[5] < 15:
                    continue

                src_x, src_y = source[2], source[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)

                if dist < min_dist:
                    min_dist = dist
                    nearest_source = source

            if not nearest_source:
                continue

            initial_source = initial_by_id.get(nearest_source[0], nearest_source)
            initial_target = initial_by_id.get(target[0], target)

            # Use only 30% of ships (maintain reserves)
            max_ships = int(nearest_source[5] * 0.3)
            if max_ships < 15:
                continue

            result = find_safe_fleet_size(
                nearest_source, target, initial_source, initial_target,
                max_ships * 2, angular_velocity, comets, current_path_indices,
                comet_planet_ids
            )

            if result:
                angle, _, ships = result
                ships = min(ships, max_ships)  # Cap at 30%
                moves.append([nearest_source[0], angle, ships])
                nearest_source[5] -= ships
                attacks_made += 1

        return moves

    # PHASE 3: DISTRIBUTED SWARM (5+ planets)
    # Attack MANY targets with small forces to:
    # 1. Deny V1 a clear "best planet" to focus-fire
    # 2. Force V1 to defend multiple fronts
    # 3. Maintain reserves on all our planets

    # Distribute power: Keep ships spread evenly across our planets
    total_my_ships = sum(p[5] for p in my_planets)
    target_ships_per_planet = total_my_ships / max(len(my_planets), 1)

    # Attack high-production targets but with SWARM strategy
    high_value_targets = sorted(all_targets, key=lambda p: p[6], reverse=True)[:10]

    attacks_made = 0
    for target in high_value_targets:
        if attacks_made >= 10 or not my_planets:
            break

        tgt_x, tgt_y = target[2], target[3]

        # Find sources with EXCESS ships (above average)
        excess_sources = []
        for source in my_planets:
            if source[5] < 15:
                continue

            # Only attack if we have above-average ships
            if source[5] > target_ships_per_planet * 0.8:
                src_x, src_y = source[2], source[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)
                excess_sources.append((source, dist))

        if not excess_sources:
            continue

        # Sort by distance
        excess_sources.sort(key=lambda x: x[1])

        # Send from nearest source with 30% ships (maintain reserves)
        source, dist = excess_sources[0]

        if source[5] < 15:
            continue

        initial_source = initial_by_id.get(source[0], source)
        initial_target = initial_by_id.get(target[0], target)

        # Use 30% of ships (keep 70% for defense)
        max_ships = int(source[5] * 0.3)
        if max_ships < 15:
            continue

        result = find_safe_fleet_size(
            source, target, initial_source, initial_target,
            max_ships * 2, angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result:
            angle, _, ships = result
            ships = min(ships, max_ships)  # Cap at 30%
            moves.append([source[0], angle, ships])
            source[5] -= ships
            attacks_made += 1

            if source[5] < 15:
                my_planets.remove(source)

    return moves


if __name__ == "__main__":
    print("Tactical Agent V3 - Counter to V1")
    print("="*80)
    print()
    print("Strategy:")
    print("  1. SPEED: Ultra-fast nearby expansion (threshold 15)")
    print("  2. HARASSMENT: Attack weak enemies at 2+ planets (before V1 activates)")
    print("  3. DISTRIBUTION: Keep ships spread evenly (deny focus-fire target)")
    print("  4. SWARM: Attack 10 targets with 30% ships (maintain reserves)")
    print("  5. ATTRITION: Force V1 to defend multiple fronts")
    print()
    print("Key advantage: Get 5 planets BEFORE V1, then maintain pressure")
