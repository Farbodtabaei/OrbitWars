"""
Shared fleet calculation utilities with proper timing
"""
import math

MAX_FLEET_SPEED = 6.0  # From orbit_wars.json


def analyze_incoming_fleets_with_timing(source_planet, target_planet, fleets, player_id):
    """
    Calculate enemy/ally ships incoming to target, considering arrival timing

    Only counts fleets that will arrive BEFORE or WITH our fleet from source

    Args:
        source_planet: Where we're sending from
        target_planet: Where we're attacking
        fleets: All current fleets in game
        player_id: Our player ID

    Returns:
        (enemy_incoming, ally_incoming): Ships arriving before/with us
    """
    target_x, target_y = target_planet[2], target_planet[3]
    source_x, source_y = source_planet[2], source_planet[3]

    # Calculate when OUR fleet will arrive
    dx = target_x - source_x
    dy = target_y - source_y
    our_distance = math.sqrt(dx*dx + dy*dy)
    our_arrival_time = our_distance / MAX_FLEET_SPEED

    enemy_incoming = 0
    ally_incoming = 0

    # Check each fleet
    for fleet in fleets:
        fleet_owner = fleet[0]
        fleet_ships = fleet[1]
        fleet_x, fleet_y = fleet[2], fleet[3]
        fleet_angle = fleet[4]

        # Calculate distance from fleet to target
        dx = target_x - fleet_x
        dy = target_y - fleet_y
        fleet_distance = math.sqrt(dx*dx + dy*dy)

        if fleet_distance < 1:
            continue

        # Check if fleet is heading toward target
        target_angle = math.atan2(dy, dx)
        angle_diff = abs(target_angle - fleet_angle)
        if angle_diff > math.pi:
            angle_diff = 2 * math.pi - angle_diff

        if angle_diff < 0.26:  # Fleet heading to target
            # Calculate when THIS fleet arrives
            fleet_arrival_time = fleet_distance / MAX_FLEET_SPEED

            # Only count if arrives before us (with 1-step tolerance for simultaneous)
            if fleet_arrival_time <= our_arrival_time + 1.0:
                if fleet_owner == player_id:
                    ally_incoming += fleet_ships
                else:
                    enemy_incoming += fleet_ships

    return enemy_incoming, ally_incoming


def calculate_minimum_ships_needed(source_planet, target_planet, fleets, player_id):
    """
    Calculate minimum ships needed to capture target

    Considers:
    - Target's current defenders
    - Enemy fleets arriving before/with us
    - Ally fleets arriving before/with us
    - Tactical overshooting: 1.1x minimum (top competitor strategy)

    Returns minimum with 10% tactical margin for timing/rounding safety.
    """
    enemy_incoming, ally_incoming = analyze_incoming_fleets_with_timing(
        source_planet, target_planet, fleets, player_id
    )

    target_ships = target_planet[5]

    # If ally fleet already overwhelming, don't send more
    if ally_incoming > target_ships + enemy_incoming + 10:
        return 999999

    # Calculate base minimum: defenders + enemy reinforcements - our reinforcements
    base_needed = target_ships + enemy_incoming - ally_incoming

    # Tactical overshooting: 1.1x minimum (10% margin)
    # This accounts for timing uncertainties and guarantees garrison on arrival
    needed = int(base_needed * 1.1) + 1
    return max(1, needed)
