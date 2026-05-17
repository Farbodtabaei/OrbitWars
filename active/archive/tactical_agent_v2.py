"""
Tactical Agent V2 - HYPER-AGGRESSIVE counter to V1

Core insight: DEFENSE LOSES. Must out-aggress V1.

V1's weakness: Waits until 5 planets before main attacks
- We attack enemies at 2 planets (get 3 planet head start)
- We use threshold 10 (V1 uses 20) - move twice as fast
- We attack 10 targets (V1 attacks 6) - more fronts
- We target vulnerable planets (V1 targets best planet which may be defended)

Winning strategy: SPEED + VOLUME + SMART TARGETS
1. Attack enemies IMMEDIATELY (planet count 2, not 5)
2. LOWEST threshold (10 vs V1's 20) - first mover advantage
3. MOST targets (10 simultaneous attacks vs V1's 6)
4. TARGET SMARTER: weak/exposed planets, not just highest production
5. SACRIFICE best planet if needed - trade 1 for 3

Philosophy: The best defense is overwhelming offense before enemy can coordinate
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


def get_game_state(planets, player_id):
    """Analyze overall game state"""
    my_total_ships = sum(p[5] for p in planets if p[1] == player_id)
    my_total_production = sum(p[6] for p in planets if p[1] == player_id)
    my_planet_count = len([p for p in planets if p[1] == player_id])

    enemy_total_ships = sum(p[5] for p in planets if p[1] != player_id and p[1] != -1)
    enemy_total_production = sum(p[6] for p in planets if p[1] != player_id and p[1] != -1)
    enemy_planet_count = len([p for p in planets if p[1] != player_id and p[1] != -1])

    ship_advantage = my_total_ships - enemy_total_ships
    production_advantage = my_total_production - enemy_total_production

    return {
        'winning': ship_advantage > 50 or production_advantage > 5,
        'losing': ship_advantage < -50 or production_advantage < -5,
        'my_planets': my_planet_count,
        'enemy_planets': enemy_planet_count
    }


def tactical_agent_v2(obs):
    """
    HYPER-AGGRESSIVE V2: Out-aggress V1 with speed, volume, and smart targeting
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    # ULTRA-LOW threshold - move first, move always
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 10]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]
    all_targets = enemy_planets + neutral_planets

    if not my_planets:
        return []

    my_planet_count = len([p for p in planets if p[1] == player_id])

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # PHASE 1: Sprint to nearest neutrals (just get planets fast)
    if my_planet_count <= 2:
        for source in my_planets:
            if source[5] < 10:
                continue

            src_x, src_y = source[2], source[3]

            # Find NEAREST target (neutral or enemy, don't care)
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

    # PHASE 2: BLITZ - attack enemies IMMEDIATELY at 2+ planets (V1 waits until 5!)
    if my_planet_count >= 2 and enemy_planets:
        # Calculate vulnerability: prefer weak, exposed planets
        vulnerable_enemies = []
        for enemy in enemy_planets:
            enemy_incoming, ally_incoming = analyze_incoming_fleets(enemy, fleets, player_id)
            # Vulnerability = low ships + no reinforcements coming
            vulnerability_score = 100 - enemy[5] - enemy_incoming + ally_incoming * 2
            vulnerable_enemies.append((enemy, vulnerability_score))

        # Sort by vulnerability (highest = weakest)
        vulnerable_enemies.sort(key=lambda x: x[1], reverse=True)

        # BLITZ: Attack top 8 vulnerable enemies (V1 attacks 6, we attack more)
        attacks_made = 0
        for target, vuln_score in vulnerable_enemies[:8]:
            if attacks_made >= 8:
                break

            tgt_x, tgt_y = target[2], target[3]

            # Find ALL sources that can reach this target
            possible_sources = []
            for source in my_planets:
                if source[5] < 10:
                    continue

                src_x, src_y = source[2], source[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)
                possible_sources.append((source, dist))

            possible_sources.sort(key=lambda x: x[1])

            # Send from up to 3 sources (V1 sends 2, we send 3 = more overwhelming)
            sources_used = 0
            for source, dist in possible_sources[:3]:
                if source[5] < 10 or sources_used >= 3:
                    break

                initial_source = initial_by_id.get(source[0], source)
                initial_target = initial_by_id.get(target[0], target)

                # Use 100% of ships (all-in aggression)
                result = find_safe_fleet_size(
                    source, target, initial_source, initial_target,
                    source[5], angular_velocity, comets, current_path_indices,
                    comet_planet_ids
                )

                if result:
                    angle, _, ships = result
                    moves.append([source[0], angle, ships])
                    source[5] -= ships
                    sources_used += 1

                    if source[5] < 10:
                        my_planets.remove(source)

            attacks_made += 1

        return moves

    # PHASE 3: Late game fallback - mop up remaining neutrals
    # (Should rarely reach here since Phase 2 attacks enemies aggressively)
    for source in my_planets:
        if source[5] < 10 or not neutral_planets:
            continue

        src_x, src_y = source[2], source[3]

        # Find nearest neutral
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
    print("Tactical Agent V2 - Counter to V1")
    print("="*80)
    print()
    print("Strategy:")
    print("  1. DEFEND best planet (V1 will focus-fire it)")
    print("  2. STEAL high-production neutrals even faster (threshold 15 vs 20)")
    print("  3. EARLY AGGRESSION against weak enemies (V1 doesn't)")
    print("  4. ADAPTIVE: If winning, consolidate. If losing, counter-attack.")
    print("  5. RESERVES: Keep 30-40% for defense (V1 uses 100%)")
