"""
Tactical Agent V5 - ULTRA-LOW THRESHOLD (Counter to V1)

Core insight from replay analysis (episode-76507382):
- V1 threshold 20 → FIRST MOVE at step 31 (too slow!)
- Jiri threshold ~12 → FIRST MOVE at step 3 (captured 3 planets before V1 moved once!)
- By step 50: Jiri 7 planets, V1 still 1 planet
- Game over by step 88: Jiri won with 28 planets

Winning strategy: THRESHOLD 12 + CONTINUOUS EXPANSION
1. Move with 12 ships (V1 needs 20) - 8 ship advantage
2. Expand continuously (every planet sends when ready)
3. Target nearest planets (speed > value in early game)
4. Keep expanding until 8+ planets
5. THEN start attacking (by then we have huge lead)

Philosophy: In Orbit Wars, speed > strategy. Get planets FIRST, optimize LATER.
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


def tactical_agent_v5(obs):
    """
    V5: Ultra-low threshold (12 ships) to expand faster than V1
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    # Low threshold: 15 ships (compromise between Jiri's 12 and V1's 20)
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 15]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]
    all_targets = neutral_planets + enemy_planets  # Prioritize neutrals

    if not my_planets:
        return []

    my_planet_count = len([p for p in planets if p[1] == player_id])
    enemy_planet_count = len([p for p in planets if p[1] != player_id and p[1] != -1])

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # PHASE 1: RAPID EXPANSION (< 8 planets)
    # Keep expanding until we have strong planet count advantage
    if my_planet_count < 8:
        for source in my_planets:
            if source[5] < 15:
                continue

            src_x, src_y = source[2], source[3]

            # Find NEAREST target (speed is everything)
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

    # PHASE 2: DOMINATION (8+ planets)
    # Now we have planet advantage, start smart targeting

    # If we have significant planet advantage, finish them off
    if my_planet_count >= enemy_planet_count * 2 or enemy_planet_count == 0:
        # Aggressive mop-up: take everything
        for source in my_planets:
            if source[5] < 15:
                continue

            src_x, src_y = source[2], source[3]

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

    # Otherwise, focus-fire on enemy's best planet (V1 strategy)
    enemy_best = None
    if enemy_planets:
        enemy_best = max(enemy_planets, key=lambda p: p[6])

    if enemy_best:
        tgt_x, tgt_y = enemy_best[2], enemy_best[3]

        enemy_incoming, ally_incoming = analyze_incoming_fleets(enemy_best, fleets, player_id)
        force_needed = enemy_best[5] + enemy_incoming + 10

        sources_for_attack = []
        total_available = 0

        for source in my_planets:
            if source[5] < 15:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < 80:
                sources_for_attack.append((source, dist))
                total_available += source[5]

        if total_available >= force_needed:
            sources_for_attack.sort(key=lambda x: x[1])

            ships_sent = 0
            for source, dist in sources_for_attack:
                if ships_sent >= force_needed:
                    break

                initial_source = initial_by_id.get(source[0], source)
                initial_target = initial_by_id.get(enemy_best[0], enemy_best)

                result = find_safe_fleet_size(
                    source, enemy_best, initial_source, initial_target,
                    source[5], angular_velocity, comets, current_path_indices,
                    comet_planet_ids
                )

                if result:
                    angle, _, ships = result
                    moves.append([source[0], angle, ships])
                    source[5] -= ships
                    ships_sent += ships

            if moves:
                return moves

    # Fallback: expand to remaining neutrals
    for source in my_planets:
        if source[5] < 12:
            continue

        src_x, src_y = source[2], source[3]

        nearest_neutral = None
        min_dist = float('inf')

        for target in neutral_planets:
            tgt_x, tgt_y = target[2], target[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < min_dist:
                min_dist = dist
                nearest_neutral = target

        if not nearest_neutral:
            continue

        initial_source = initial_by_id.get(source[0], source)
        initial_target = initial_by_id.get(nearest_neutral[0], nearest_neutral)

        result = find_safe_fleet_size(
            source, nearest_neutral, initial_source, initial_target,
            source[5], angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result:
            angle, _, ships = result
            moves.append([source[0], angle, ships])
            source[5] -= ships

    return moves


if __name__ == "__main__":
    print("Tactical Agent V5 - ULTRA-LOW THRESHOLD")
    print("="*80)
    print()
    print("Strategy based on replay analysis:")
    print("  - Threshold 12 (V1 uses 20) - FIRST MOVER ADVANTAGE")
    print("  - Continuous expansion (every planet sends when ready)")
    print("  - Target nearest planets (speed > value)")
    print("  - Expand until 8 planets (establish dominance)")
    print("  - Then focus-fire to finish")
    print()
    print("Replay evidence:")
    print("  - Jiri moved step 3, V1 moved step 31 (28 step advantage!)")
    print("  - Step 50: Jiri 7 planets, V1 1 planet")
    print("  - Step 88: Jiri won with 28 planets")
