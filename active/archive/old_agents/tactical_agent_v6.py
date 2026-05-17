"""
Tactical Agent V6 - ADAPTIVE FLEET SIZING + RAPID SWARM

Core insight: Don't wait to build large fleets - send small swarms IMMEDIATELY
- Weak target (10 ships) → send 12 ships NOW (not wait for 50 ships to send 25)
- Strong target (50 ships) → coordinate multiple sources
- Keep all planets active (swarm from everywhere)

Winning strategy: CALCULATE MINIMUM NEEDED + SEND IMMEDIATELY
1. Threshold 15 (lower than V1's 20)
2. For each target: calculate exact ships needed (target_ships + safety_margin)
3. Send MINIMUM needed (not 50% of source)
4. This allows 3-4x more attacks per turn
5. Rapid expansion through small efficient fleets

Philosophy: Many small attacks > few large attacks. Speed through efficiency.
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

    # Current defenders + enemy reinforcements - our reinforcements + safety margin
    needed = target[5] + enemy_incoming - ally_incoming + 5

    # Minimum 10 ships for any attack
    return max(10, int(needed))


def tactical_agent_v6(obs):
    """
    V6: Adaptive fleet sizing - send minimum needed, attack more targets
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])
    fleets = obs.get('fleets', [])

    # Threshold 15 (lower than V1)
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 15]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

    if not my_planets:
        return []

    my_planet_count = len([p for p in planets if p[1] == player_id])
    enemy_planet_count = len([p for p in planets if p[1] != player_id and p[1] != -1])

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # STRATEGY: Attack ALL reachable targets with minimal forces
    # This creates swarm effect - multiple simultaneous expansions

    # Prioritize targets: high production neutrals > weak enemies > strong enemies
    all_targets = []

    # Add neutrals with production score
    for neutral in neutral_planets:
        ships_needed = calculate_minimum_ships_needed(neutral, fleets, player_id)
        # Score: high production, low cost
        score = neutral[6] * 5 - ships_needed * 0.1
        all_targets.append((neutral, ships_needed, score, 'neutral'))

    # Add enemies with aggression score
    for enemy in enemy_planets:
        ships_needed = calculate_minimum_ships_needed(enemy, fleets, player_id)
        # Score: high production enemies, penalize if too costly
        score = enemy[6] * 3 - ships_needed * 0.2

        # Bonus: target weak enemies early (denial strategy)
        if enemy[5] < 20:
            score += 10

        all_targets.append((enemy, ships_needed, score, 'enemy'))

    # Sort by score (highest first)
    all_targets.sort(key=lambda x: x[2], reverse=True)

    # Track which sources we've used and how much they have left
    source_availability = {p[0]: p[5] for p in my_planets}

    # Try to attack top targets
    attacks_made = 0
    max_attacks = min(20, len(all_targets))  # Attack up to 20 targets if possible

    for target, min_ships_needed, score, target_type in all_targets[:max_attacks]:
        if attacks_made >= max_attacks:
            break

        tgt_x, tgt_y = target[2], target[3]

        # Find best source: closest with enough ships
        best_source = None
        best_source_dist = float('inf')

        for source in my_planets:
            source_id = source[0]
            available_ships = source_availability.get(source_id, 0)

            # Source must have at least min_ships_needed + 10 (keep some reserve)
            if available_ships < min_ships_needed + 10:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < best_source_dist:
                best_source_dist = dist
                best_source = source

        if not best_source:
            # Try multi-source attack for expensive targets
            if min_ships_needed > 40 and target_type == 'enemy':
                # Find multiple sources
                sources_for_attack = []
                total_available = 0

                for source in my_planets:
                    source_id = source[0]
                    available_ships = source_availability.get(source_id, 0)

                    if available_ships >= 15:
                        src_x, src_y = source[2], source[3]
                        dx = tgt_x - src_x
                        dy = tgt_y - src_y
                        dist = math.sqrt(dx*dx + dy*dy)

                        if dist < 80:
                            sources_for_attack.append((source, dist, available_ships))
                            total_available += available_ships

                if total_available >= min_ships_needed:
                    sources_for_attack.sort(key=lambda x: x[1])

                    ships_sent = 0
                    for source, dist, available in sources_for_attack[:3]:  # Max 3 sources
                        if ships_sent >= min_ships_needed:
                            break

                        source_id = source[0]
                        initial_source = initial_by_id.get(source_id, source)
                        initial_target = initial_by_id.get(target[0], target)

                        # Send what's needed
                        ships_to_send = min(available - 10, min_ships_needed - ships_sent + 5)

                        if ships_to_send < 10:
                            continue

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
                        attacks_made += 1

            continue

        # Send minimum needed (adaptive sizing!)
        source_id = best_source[0]
        initial_source = initial_by_id.get(source_id, best_source)
        initial_target = initial_by_id.get(target[0], target)

        # Use physics engine but cap at min_needed
        max_to_send = min_ships_needed + 10  # Small buffer

        result = find_safe_fleet_size(
            best_source, target, initial_source, initial_target,
            max_to_send * 2, angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result:
            angle, _, ships = result
            # Cap at calculated minimum (don't send more than needed)
            ships = min(ships, max_to_send)

            # Make sure we're sending enough
            if ships >= min_ships_needed:
                moves.append([source_id, angle, ships])
                source_availability[source_id] -= ships
                attacks_made += 1

    return moves


if __name__ == "__main__":
    print("Tactical Agent V6 - ADAPTIVE FLEET SIZING")
    print("="*80)
    print()
    print("Strategy:")
    print("  1. Threshold 15 (lower than V1's 20)")
    print("  2. Calculate MINIMUM ships needed for each target")
    print("  3. Send EXACT amount (not 50% of source)")
    print("  4. Attack 20+ targets per turn (vs V1's 6)")
    print("  5. Small efficient fleets = rapid swarm expansion")
    print()
    print("Example:")
    print("  - Target has 10 ships → send 15 ships (not 50)")
    print("  - This leaves 35 ships for other attacks")
    print("  - Result: 3-4x more attacks per turn")
