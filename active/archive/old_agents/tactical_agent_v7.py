"""
Tactical Agent V7 - PREDICTIVE INTERCEPTION

V6's predictable behavior:
- Always targets highest production first
- Sends minimum ships needed
- Threshold 15 means it moves slower

V7's counter-strategy: STEAL V6'S TARGETS
1. PREDICT: Identify V6's top 5 targets (highest production)
2. RUSH: Send EXTRA ships (150% needed) to secure them first
3. SPEED: Threshold 13 (move 2 steps before V6)
4. DENY: Take V6's best targets, force it to settle for scraps
5. CLEANUP: Use adaptive sizing for remaining targets

Philosophy: Don't compete with V6 - be AHEAD of V6. Get its targets first.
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


def calculate_minimum_ships_needed(target, fleets, player_id):
    """Calculate minimum ships needed to capture target"""
    enemy_incoming, ally_incoming = analyze_incoming_fleets(target, fleets, player_id)

    if ally_incoming > target[5] + enemy_incoming + 10:
        return 999999

    needed = target[5] + enemy_incoming - ally_incoming + 5
    return max(10, int(needed))


def predict_v6_targets(neutral_planets, enemy_planets):
    """Predict which targets V6 will prioritize (it targets high production)"""
    all_targets = []

    # V6 prioritizes neutrals by production
    for neutral in neutral_planets:
        score = neutral[6] * 5
        all_targets.append((neutral, score, 'neutral'))

    # V6 also targets weak enemies
    for enemy in enemy_planets:
        score = enemy[6] * 3
        if enemy[5] < 20:
            score += 10
        all_targets.append((enemy, score, 'enemy'))

    # Sort by V6's scoring (high to low)
    all_targets.sort(key=lambda x: x[1], reverse=True)

    # Top 8 are V6's likely targets
    return [t[0] for t in all_targets[:8]]


def tactical_agent_v7(obs):
    """
    V7: Predictive interception - steal V6's targets before it can
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    my_planet_count = len([p for p in planets if p[1] == player_id])

    # Lower threshold for speed advantage (13 vs V6's 15)
    threshold = 13

    my_planets = [p for p in planets if p[1] == player_id and p[5] >= threshold]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

    if not my_planets:
        return []

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # PHASE 1: Early expansion - grab nearest (speed over value)
    if my_planet_count < 4:
        for source in my_planets:
            if source[5] < threshold:
                continue

            src_x, src_y = source[2], source[3]

            # Find nearest target
            all_targets = neutral_planets + enemy_planets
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

            # Pass source[5] * 2 to ensure find_safe_fleet_size works (needs >= 40)
            result = find_safe_fleet_size(
                source, nearest_target, initial_source, initial_target,
                max(source[5] * 2, 40), angular_velocity, comets, current_path_indices,
                comet_planet_ids
            )

            if result:
                angle, _, ships = result
                moves.append([source[0], angle, ships])
                source[5] -= ships

        return moves

    # PHASE 2: PREDICTIVE INTERCEPTION
    # Predict what V6 will target and steal those targets

    v6_predicted_targets = predict_v6_targets(neutral_planets, enemy_planets)

    # Priority 1: Intercept V6's top targets with EXTRA ships
    priority_targets = []
    for target in v6_predicted_targets[:5]:  # Top 5 V6 targets
        min_ships = calculate_minimum_ships_needed(target, fleets, player_id)
        if min_ships < 900000:
            # Send 150% of minimum to SECURE the target (V6 sends 100%)
            secure_ships = int(min_ships * 1.5)
            priority_targets.append((target, secure_ships, 'priority'))

    # Priority 2: Remaining high-value targets
    remaining_targets = []
    for neutral in neutral_planets:
        if neutral not in v6_predicted_targets[:5]:
            min_ships = calculate_minimum_ships_needed(neutral, fleets, player_id)
            if min_ships < 900000:
                score = neutral[6] * 5 - min_ships * 0.1
                remaining_targets.append((neutral, min_ships, score, 'normal'))

    for enemy in enemy_planets:
        if enemy not in v6_predicted_targets[:5]:
            min_ships = calculate_minimum_ships_needed(enemy, fleets, player_id)
            if min_ships < 900000:
                score = enemy[6] * 3 - min_ships * 0.2
                if enemy[5] < 20:
                    score += 10
                remaining_targets.append((enemy, min_ships, score, 'normal'))

    remaining_targets.sort(key=lambda x: x[2], reverse=True)

    # Combine: priority targets first, then remaining
    all_target_plans = []
    for target, ships_needed, ptype in priority_targets:
        all_target_plans.append((target, ships_needed, 1000, ptype))  # High score for priority

    for target, ships_needed, score, ttype in remaining_targets:
        all_target_plans.append((target, ships_needed, score, ttype))

    # Execute attacks
    source_availability = {p[0]: p[5] for p in my_planets}
    targets_attacked = set()
    attacks_made = 0
    max_attacks = 25  # More than V6's 20

    for target, min_ships_needed, score, target_type in all_target_plans:
        if attacks_made >= max_attacks:
            break

        target_id = target[0]
        if target_id in targets_attacked:
            continue

        tgt_x, tgt_y = target[2], target[3]

        # Find best source (closest with enough ships)
        best_source = None
        best_dist = float('inf')

        for source in my_planets:
            source_id = source[0]
            available = source_availability.get(source_id, 0)

            if available < min_ships_needed + 5:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < best_dist:
                best_dist = dist
                best_source = source

        if not best_source:
            # Try multi-source for expensive targets
            if min_ships_needed > 35:
                sources_for_attack = []
                total_available = 0

                for source in my_planets:
                    source_id = source[0]
                    available = source_availability.get(source_id, 0)

                    if available >= threshold:
                        src_x, src_y = source[2], source[3]
                        dx = tgt_x - src_x
                        dy = tgt_y - src_y
                        dist = math.sqrt(dx*dx + dy*dy)

                        if dist < 75:
                            sources_for_attack.append((source, dist, available))
                            total_available += available

                if total_available >= min_ships_needed:
                    sources_for_attack.sort(key=lambda x: x[1])

                    ships_sent = 0
                    for source, dist, available in sources_for_attack[:2]:
                        if ships_sent >= min_ships_needed:
                            break

                        source_id = source[0]
                        initial_source = initial_by_id.get(source_id, source)
                        initial_target = initial_by_id.get(target_id, target)

                        ships_to_send = min(available - 5, min_ships_needed - ships_sent + 5)

                        result = find_safe_fleet_size(
                            source, target, initial_source, initial_target,
                            ships_to_send * 2, angular_velocity, comets, current_path_indices,
                            comet_planet_ids
                        )

                        if result:
                            angle, _, ships = result
                            ships = min(ships, ships_to_send)
                            moves.append([source_id, angle, ships])
                            source_availability[source_id] -= ships
                            ships_sent += ships

                    if ships_sent > 0:
                        targets_attacked.add(target_id)
                        attacks_made += 1
            continue

        # Send from best source
        source_id = best_source[0]
        initial_source = initial_by_id.get(source_id, best_source)
        initial_target = initial_by_id.get(target_id, target)

        max_to_send = min_ships_needed + 5

        result = find_safe_fleet_size(
            best_source, target, initial_source, initial_target,
            max_to_send * 2, angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result:
            angle, _, ships = result
            ships = min(ships, max_to_send)

            if ships >= min_ships_needed:
                moves.append([source_id, angle, ships])
                source_availability[source_id] -= ships
                targets_attacked.add(target_id)
                attacks_made += 1

    return moves


if __name__ == "__main__":
    print("Tactical Agent V7 - PREDICTIVE INTERCEPTION")
    print("="*80)
    print()
    print("Strategy:")
    print("  1. PREDICT: Identify V6's top 5 targets (highest production)")
    print("  2. RUSH: Send 150% needed to secure them (V6 sends 100%)")
    print("  3. SPEED: Threshold 13 (move before V6's threshold 15)")
    print("  4. DENY: Take best targets, force V6 to settle for scraps")
    print("  5. VOLUME: 25 attacks (more than V6's 20)")
    print()
    print("Why this beats V6:")
    print("  - We predict V6's moves (it's predictable)")
    print("  - We get there first (threshold 13 vs 15)")
    print("  - We over-commit to secure targets (150% vs 100%)")
    print("  - V6 wastes ships attacking secured planets")
