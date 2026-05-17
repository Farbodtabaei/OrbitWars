"""
Diverse opponent strategies for robust training

All agents use the same physics engine as perfect_agent for accurate aiming.
They differ only in their TARGET SELECTION strategy:
- aggressive: prioritizes enemy planets
- defensive: prioritizes neutrals, keeps reserves
- economic: prioritizes high-production planets
- random: picks random targets
"""
import random
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from physics_engine_adaptive import find_safe_fleet_size


def aggressive_agent(obs):
    """
    Aggressive strategy: prioritizes attacking enemy planets
    - Attacks enemies when strong enough (3+ planets)
    - Captures neutrals early game to build strength
    - Sends fleets from all available planets
    - Uses physics engine for accurate aiming
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])

    # Identify planets (lower threshold for early game)
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 25]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

    if not my_planets:
        return []

    # Strategy: Build up by taking neutrals first, then aggressively attack enemies
    my_planet_count = len([p for p in planets if p[1] == player_id])

    if my_planet_count < 3:
        # Early game: prioritize neutrals to build strength
        targets = neutral_planets if neutral_planets else enemy_planets
    else:
        # Mid/late game: prioritize enemies, but also take nearby neutrals
        targets = enemy_planets + neutral_planets[:2]  # Enemies + up to 2 neutrals

    if not targets:
        return []

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # Attack from all sources
    for source in my_planets:
        if source[5] < 25:
            continue

        # Find closest target
        src_x, src_y = source[2], source[3]
        closest_target = None
        min_dist = float('inf')

        for target in targets:
            tgt_x, tgt_y = target[2], target[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < min_dist:
                min_dist = dist
                closest_target = target

        if not closest_target:
            continue

        # Use physics engine for execution
        initial_source = initial_by_id.get(source[0], source)
        initial_target = initial_by_id.get(closest_target[0], closest_target)

        result = find_safe_fleet_size(
            source, closest_target, initial_source, initial_target,
            source[5], angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result:
            angle, _, ships = result
            moves.append([source[0], angle, ships])
            source[5] -= ships

    return moves


def defensive_agent(obs):
    """
    Defensive strategy: only attacks neutrals, keeps large reserves
    - Never attacks enemy planets
    - Requires 80+ ships before sending
    - Sends only 50% of available ships (keeps reserves)
    - Uses physics engine for accurate aiming
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])

    # Only consider planets with enough ships (defensive, but not too passive)
    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 50]
    neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

    if not my_planets or not neutral_planets:
        return []

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # Only attack from strongest planets, one at a time
    for source in sorted(my_planets, key=lambda p: p[5], reverse=True)[:2]:
        if source[5] < 50:
            continue

        # Find closest neutral
        src_x, src_y = source[2], source[3]
        closest_neutral = None
        min_dist = float('inf')

        for target in neutral_planets:
            tgt_x, tgt_y = target[2], target[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < min_dist:
                min_dist = dist
                closest_neutral = target

        if not closest_neutral:
            continue

        # Use physics engine
        initial_source = initial_by_id.get(source[0], source)
        initial_target = initial_by_id.get(closest_neutral[0], closest_neutral)

        # Defensive: only send 50% of ships
        max_ships_to_send = int(source[5] * 0.5)

        result = find_safe_fleet_size(
            source, closest_neutral, initial_source, initial_target,
            max_ships_to_send, angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result:
            angle, _, ships = result
            moves.append([source[0], angle, ships])
            source[5] -= ships

    return moves


def economic_agent(obs):
    """
    Economic strategy: prioritizes high-production planets
    - Targets sorted by production value (highest first)
    - Attacks both enemy and neutral high-value targets
    - Uses physics engine for accurate aiming
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])

    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 25]
    all_targets = [p for p in planets if p[1] != player_id and p[0] not in comet_planet_ids]

    if not my_planets or not all_targets:
        return []

    # Sort targets by production (highest first)
    all_targets.sort(key=lambda p: p[6], reverse=True)

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # Attack top 3 highest production planets
    for target in all_targets[:3]:
        if not my_planets:
            break

        # Find closest source to this high-value target
        tgt_x, tgt_y = target[2], target[3]
        closest_source = None
        min_dist = float('inf')

        for source in my_planets:
            if source[5] < 25:
                continue

            src_x, src_y = source[2], source[3]
            dx = tgt_x - src_x
            dy = tgt_y - src_y
            dist = math.sqrt(dx*dx + dy*dy)

            if dist < min_dist:
                min_dist = dist
                closest_source = source

        if not closest_source:
            continue

        # Use physics engine
        initial_source = initial_by_id.get(closest_source[0], closest_source)
        initial_target = initial_by_id.get(target[0], target)

        result = find_safe_fleet_size(
            closest_source, target, initial_source, initial_target,
            closest_source[5], angular_velocity, comets, current_path_indices,
            comet_planet_ids
        )

        if result:
            angle, _, ships = result
            moves.append([closest_source[0], angle, ships])
            closest_source[5] -= ships

            if closest_source[5] < 25:
                my_planets.remove(closest_source)

    return moves


def random_agent(obs):
    """
    Random strategy: picks random valid targets
    - Random source and target selection
    - Uses physics engine for accurate aiming (not random angles)
    - Good for testing robustness against unpredictable play
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    initial_planets = obs.get('initial_planets', [])
    angular_velocity = obs.get('angular_velocity', 0.03)
    comet_planet_ids = obs.get('comet_planet_ids', [])
    comets = obs.get('comets', [])

    my_planets = [p for p in planets if p[1] == player_id and p[5] >= 25]
    all_targets = [p for p in planets if p[1] != player_id and p[0] not in comet_planet_ids]

    if not my_planets or not all_targets:
        return []

    initial_by_id = {p[0]: p for p in initial_planets}
    current_path_indices = [group['path_index'] for group in comets]

    moves = []

    # Make up to 3 random attacks
    for _ in range(min(3, len(my_planets))):
        if not my_planets or not all_targets:
            break

        source = random.choice(my_planets)
        target = random.choice(all_targets)

        if source[5] < 25:
            my_planets.remove(source)
            continue

        # Use physics engine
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

            if source[5] < 25:
                my_planets.remove(source)

    return moves


# Export all opponents
DIVERSE_OPPONENTS = {
    'random': random_agent,
    'aggressive': aggressive_agent,
    'defensive': defensive_agent,
    'economic': economic_agent,
}


if __name__ == "__main__":
    print("="*80)
    print("DIVERSE OPPONENT STRATEGIES")
    print("="*80)
    print()
    print("All agents use physics engine for accurate aiming.")
    print("They differ only in target selection strategy:")
    print()
    for name, agent_fn in DIVERSE_OPPONENTS.items():
        doc = agent_fn.__doc__.strip().split('\n')[0]
        print(f"  {name:12s}: {doc}")
