"""
Tactical Agent V4 - MIRROR V1 BUT FASTER

Core insight: V1's strategy is near-optimal. Don't try to be different - be FASTER.
- V1 waits until 5 planets → We attack at 3 (2-planet head start)
- V1 threshold 20 → We threshold 18 (slightly faster)
- V1 focus-fires best → We focus-fire best BUT 2 planets earlier
- V1 double-teams → We double-team

Winning strategy: SAME tactics, EARLIER timing
1. Early: Race to high-production neutrals (same as V1)
2. Attack at 3 planets (V1 waits until 5) - 2 PLANET ADVANTAGE
3. Focus-fire enemy's best planet (same target selection as V1)
4. Double-team (same concentration as V1)
5. Threshold 18 (slightly more aggressive)

Philosophy: If V1's strategy is optimal, beat it by executing SOONER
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


def tactical_agent_v4(obs):
    """
    V4: Mirror V1 but attack 2 planets earlier (at 3 instead of 5)
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    # Slightly lower threshold (18 vs V1's 20)
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 18]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]
    all_non_mine = [p for p in planets if p[1] != player_id and p[0] not in comet_planet_ids]

    if not my_planets:
        return []

    my_planet_count = len([p for p in planets if p[1] == player_id])
    enemy_planet_count = len([p for p in planets if p[1] != player_id and p[1] != -1])

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # PHASE 1: Early game - Same as V1 (race to high-production neutrals)
    # But threshold is 18 instead of 20, so we're slightly faster
    if my_planet_count < 3:  # V1 uses < 5, we use < 3
        high_prod_neutrals = sorted(neutral_planets, key=lambda p: p[6], reverse=True)[:4]

        for source in my_planets:
            if source[5] < 18:
                continue

            if not high_prod_neutrals:
                break

            src_x, src_y = source[2], source[3]

            best_target = None
            best_score = -float('inf')

            for target in high_prod_neutrals:
                tgt_x, tgt_y = target[2], target[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)

                # Same scoring as V1
                score = target[6] * 10 - dist * 0.3

                if score > best_score:
                    best_score = score
                    best_target = target

            if not best_target:
                continue

            initial_source = initial_by_id.get(source[0], source)
            initial_target = initial_by_id.get(best_target[0], best_target)

            result = find_safe_fleet_size(
                source, best_target, initial_source, initial_target,
                source[5], angular_velocity, comets, current_path_indices,
                comet_planet_ids
            )

            if result:
                angle, _, ships = result
                moves.append([source[0], angle, ships])
                source[5] -= ships
                if best_target in high_prod_neutrals:
                    high_prod_neutrals.remove(best_target)

        return moves

    # PHASE 2: Attack phase - Same as V1 but EARLIER (at 3 planets, not 5)
    # This is the KEY difference - we get 2-planet head start on attacks

    # Same strategy: Focus-fire on enemy's best planet
    enemy_best = None
    if enemy_planets:
        enemy_best = max(enemy_planets, key=lambda p: p[6])

    # Attack at 3+ planets (V1 waits until 5)
    if enemy_best and my_planet_count >= 3:  # V1 uses >= 3, but we already attack here
        tgt_x, tgt_y = enemy_best[2], enemy_best[3]

        enemy_incoming, ally_incoming = analyze_incoming_fleets(enemy_best, fleets, player_id)
        force_needed = enemy_best[5] + enemy_incoming + 10

        sources_for_attack = []
        total_available = 0

        for source in my_planets:
            if source[5] < 18:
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

    # Secondary: Same as V1 (attack top 6 production targets with double-team)
    all_targets = sorted(all_non_mine, key=lambda p: p[6], reverse=True)

    attacks_made = 0
    for target in all_targets[:6]:
        if attacks_made >= 6 or not my_planets:
            break

        tgt_x, tgt_y = target[2], target[3]

        nearest_sources = []
        for source in my_planets:
            if source[5] < 18:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)
            nearest_sources.append((source, dist))

        nearest_sources.sort(key=lambda x: x[1])

        for source, dist in nearest_sources[:2]:
            if source[5] < 18:
                continue

            initial_source = initial_by_id.get(source[0], source)
            initial_target = initial_by_id.get(target[0], target)

            result = find_safe_fleet_size(
                source, target, initial_source, initial_target,
                source[5], angular_velocity, comets, current_path_indices,
                comet_planet_ids
            )

            if result:
                angle, _, ships = result
                moves.append([source[0], angle, ships])
                source[5] -= ships

                if source[5] < 18:
                    my_planets.remove(source)

        attacks_made += 1

    return moves


if __name__ == "__main__":
    print("Tactical Agent V4 - Mirror V1 but FASTER")
    print("="*80)
    print()
    print("Strategy:")
    print("  1. Same targeting as V1 (high-production neutrals)")
    print("  2. Attack at 3 planets (V1 waits until 5) - 2 PLANET ADVANTAGE")
    print("  3. Same focus-fire (enemy's best planet)")
    print("  4. Same double-team (2 sources)")
    print("  5. Threshold 18 (V1 uses 20) - slightly faster")
    print()
    print("Key advantage: Execute V1's strategy 2 planets earlier")
