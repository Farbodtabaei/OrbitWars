"""
Tactical Agent - Optimized counter to economic_agent

Core insight: Economic agent is PREDICTABLE (always top 3 production)
- We can predict its moves and counter them

Winning strategy:
1. Early: RACE to capture highest-production neutrals FIRST (beat economic to them)
2. Mid: CONCENTRATE forces - multiple sources attack same target (overwhelming force)
3. Late: DENY growth - focus fire on enemy's highest production planet
4. Always: PREDICT - defend planets economic will attack, steal targets it wants

Why this beats economic:
- We target same high-value planets but GET THERE FIRST (lower thresholds)
- Concentrated attacks overwhelm (economic spreads across 3 targets)
- We actively deny economic's growth by targeting its best planet
- Predictability is exploited (we know what it will do)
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

        # Calculate direction from fleet to planet
        dx = my_x - fleet_x
        dy = my_y - fleet_y
        distance = math.sqrt(dx*dx + dy*dy)

        if distance < 1:
            continue

        # Check if fleet is heading towards this planet
        target_angle = math.atan2(dy, dx)
        angle_diff = abs(target_angle - fleet_angle)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff

        # Fleet is heading to this planet if angle difference < 15 degrees
        if angle_diff < 0.26:  # ~15 degrees
            if fleet_owner == player_id:
                ally_incoming_ships += fleet_ships
            else:
                enemy_incoming_ships += fleet_ships

    return enemy_incoming_ships, ally_incoming_ships


def tactical_agent(obs):
    """
    Optimized tactical agent that exploits economic_agent's predictability
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    # Lower threshold - be more aggressive than economic
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 20]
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

    # PHASE 1: Early game - RACE to HIGH-PRODUCTION neutrals (beat economic to best ones)
    if my_planet_count < 5:
        # Target highest production neutrals, not just nearest
        # This directly contests economic's strategy
        high_prod_neutrals = sorted(neutral_planets, key=lambda p: p[6], reverse=True)[:4]

        for source in my_planets:
            if source[5] < 20:  # Lower threshold than economic (25)
                continue

            if not high_prod_neutrals:
                break

            src_x, src_y = source[2], source[3]

            # Find nearest HIGH-PRODUCTION neutral (prioritize both value AND distance)
            best_target = None
            best_score = -float('inf')

            for target in high_prod_neutrals:
                tgt_x, tgt_y = target[2], target[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)

                # Score: production value - distance penalty
                # We want high production but also reachable
                score = target[6] * 10 - dist * 0.3

                if score > best_score:
                    best_score = score
                    best_target = target

            if not best_target:
                continue

            # Use physics engine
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
                # Remove from available targets
                if best_target in high_prod_neutrals:
                    high_prod_neutrals.remove(best_target)

        return moves

    # PHASE 2: Mid/Late game - DENY enemy growth + CONCENTRATE attacks

    # Key strategy: Find enemy's BEST planet and FOCUS FIRE on it (deny their growth)
    enemy_best = None
    if enemy_planets:
        enemy_best = max(enemy_planets, key=lambda p: p[6])  # Highest production enemy

    # Primary objective: DESTROY enemy's best planet with OVERWHELMING FORCE
    if enemy_best and my_planet_count >= 3:
        # Concentrate ALL available forces on enemy's best planet
        tgt_x, tgt_y = enemy_best[2], enemy_best[3]

        # Calculate total force needed
        enemy_incoming, ally_incoming = analyze_incoming_fleets(enemy_best, fleets, player_id)
        force_needed = enemy_best[5] + enemy_incoming + 10

        # Gather forces from ALL planets
        sources_for_attack = []
        total_available = 0

        for source in my_planets:
            if source[5] < 20:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            # Only use planets that can reach target
            if dist < 80:
                sources_for_attack.append((source, dist))
                total_available += source[5]

        # If we have enough force, LAUNCH COORDINATED ATTACK
        if total_available >= force_needed:
            # Sort by distance (closest attacks first)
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

            # If we successfully launched the attack, we're done
            if moves:
                return moves

    # Secondary objective: If can't focus-fire enemy, aggressively take ALL high-production targets
    # Sort ALL non-mine planets by production
    all_targets = sorted(all_non_mine, key=lambda p: p[6], reverse=True)

    # Attack top production targets aggressively
    attacks_made = 0
    for target in all_targets[:6]:  # Attack MORE targets than economic (which does 3)
        if attacks_made >= 6 or not my_planets:
            break

        tgt_x, tgt_y = target[2], target[3]

        # Find 2 nearest sources (DOUBLE-TEAM high-value targets)
        nearest_sources = []
        for source in my_planets:
            if source[5] < 20:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)
            nearest_sources.append((source, dist))

        nearest_sources.sort(key=lambda x: x[1])

        # Send from up to 2 nearest sources (overwhelming force)
        for source, dist in nearest_sources[:2]:
            if source[5] < 20:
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

                if source[5] < 20:
                    my_planets.remove(source)

        attacks_made += 1

    return moves


if __name__ == "__main__":
    print("Tactical Agent - Counter to Economic Agent")
    print("="*80)
    print()
    print("Strategy:")
    print("  1. Early: Rapid nearby expansion (speed > production value)")
    print("  2. Mid: Defend high-production planets from predictable attacks")
    print("  3. Late: Multi-target attacks to overwhelm focused strategies")
    print("  4. Uses fleet awareness to avoid bad timing")
