"""
Analyze fleet timing to properly calculate min_needed

Key insight: Only count fleets that arrive BEFORE or WITH our fleet
"""
import math

def calculate_fleet_arrival_time(fleet_x, fleet_y, fleet_angle, target_x, target_y, fleet_speed=6.0):
    """
    Calculate when a fleet will arrive at target

    Returns:
        steps_to_arrival (float)
    """
    # Calculate distance from fleet to target
    dx = target_x - fleet_x
    dy = target_y - fleet_y
    distance = math.sqrt(dx*dx + dy*dy)

    # Verify fleet is heading toward target
    target_angle = math.atan2(dy, dx)
    angle_diff = abs(target_angle - fleet_angle)
    if angle_diff > math.pi:
        angle_diff = 2 * math.pi - angle_diff

    if angle_diff > 0.26:  # Not heading to target
        return float('inf')

    # Fleet travels at constant speed
    steps_to_arrival = distance / fleet_speed
    return steps_to_arrival


def calculate_our_arrival_time(source_x, source_y, target_x, target_y, fleet_speed=6.0):
    """
    Calculate when OUR new fleet will arrive
    """
    dx = target_x - source_x
    dy = target_y - source_y
    distance = math.sqrt(dx*dx + dy*dy)

    steps_to_arrival = distance / fleet_speed
    return steps_to_arrival


def calculate_min_needed_with_timing(source, target, fleets, player_id):
    """
    Calculate minimum ships needed, considering WHEN fleets arrive

    Only counts fleets that arrive before or with our fleet
    """
    target_x, target_y = target[2], target[3]
    target_ships = target[5]

    source_x, source_y = source[2], source[3]

    # Calculate when OUR fleet will arrive
    our_arrival_time = calculate_our_arrival_time(source_x, source_y, target_x, target_y)

    # Only count fleets arriving BEFORE our fleet (with small tolerance)
    enemy_incoming = 0
    ally_incoming = 0

    for fleet in fleets:
        fleet_owner = fleet[0]
        fleet_ships = fleet[1]
        fleet_x, fleet_y = fleet[2], fleet[3]
        fleet_angle = fleet[4]

        # Calculate when THIS fleet arrives
        fleet_arrival_time = calculate_fleet_arrival_time(
            fleet_x, fleet_y, fleet_angle, target_x, target_y
        )

        # Only count if arrives before us (or roughly same time)
        if fleet_arrival_time <= our_arrival_time + 1.0:  # +1 step tolerance
            if fleet_owner == player_id:
                ally_incoming += fleet_ships
            else:
                enemy_incoming += fleet_ships

    # Check if ally already overwhelming
    if ally_incoming > target_ships + enemy_incoming + 10:
        return 999999  # Skip, already covered

    # Calculate minimum needed
    min_needed = max(1, int(target_ships + enemy_incoming - ally_incoming + 3))
    return min_needed


# Example usage
if __name__ == "__main__":
    # Test scenario
    source = [0, 0, 52.0, 52.0, 5.0, 50, 1.0]  # Our planet at (52,52) with 50 ships
    target = [1, -1, 50.0, 50.0, 5.0, 10, 1.0]  # Neutral at (50,50) with 10 ships

    fleets = [
        [1, 30, 45.0, 50.0, 0.0, 2],  # Enemy fleet, 30 ships, close (arrives ~0.8 steps)
        [0, 40, 10.0, 50.0, 0.0, 3],  # Ally fleet, 40 ships, far (arrives ~6.7 steps)
    ]

    player_id = 0

    # Our arrival time
    our_time = calculate_our_arrival_time(52.0, 52.0, 50.0, 50.0)
    print(f"Our fleet arrival time: {our_time:.2f} steps")
    print()

    # Check each fleet
    print("Fleet analysis:")
    enemy_fleet = fleets[0]
    enemy_time = calculate_fleet_arrival_time(45.0, 50.0, 0.0, 50.0, 50.0)
    print(f"  Enemy fleet: arrives in {enemy_time:.2f} steps (before us: {enemy_time < our_time})")

    ally_fleet = fleets[1]
    ally_time = calculate_fleet_arrival_time(10.0, 50.0, 0.0, 50.0, 50.0)
    print(f"  Ally fleet:  arrives in {ally_time:.2f} steps (before us: {ally_time < our_time})")
    print()

    # Calculate min needed
    min_needed = calculate_min_needed_with_timing(source, target, fleets, player_id)
    print(f"Min needed WITH timing: {min_needed} ships")
    print(f"  (target: 10, enemy arriving: 30, ally arriving: 0, margin: 3)")
    print()

    # Compare to OLD calculation (no timing)
    old_min = 10 + 30 - 40 + 3
    print(f"Min needed WITHOUT timing: {old_min} ships (WRONG!)")
    print(f"  (target: 10, ALL enemy: 30, ALL ally: 40, margin: 3)")
