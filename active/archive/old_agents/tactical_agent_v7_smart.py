"""
Tactical Agent V7 - SMART DESIRED FLEET SIZING

Key insight: desired_ships should be STRATEGIC, not just minimum needed

Strategic considerations:
1. EXPANSION VALUE: High-production planets deserve extra ships (secure them fast)
2. BLOCKING: If enemy likely targets it, send extra to beat them there
3. TIMING: Closer targets need less, distant targets need more (race consideration)
4. PRESSURE: Early game = aggressive (more ships), late game = efficient (minimum)

Hyperparameters to tune:
- expansion_factor: Multiplier for high-production targets (1.0 = min, 1.5 = 50% extra)
- blocking_bonus: Extra ships when racing enemy (0-20 ships)
- distance_scaling: How much distance affects desired amount
- aggression_mode: 'conservative', 'balanced', 'aggressive'
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from physics_engine_adaptive import find_safe_fleet_size_adaptive


class SmartFleetConfig:
    """Hyperparameters for smart fleet sizing"""
    def __init__(
        self,
        expansion_factor=1.3,      # Send 30% extra for high-production targets
        blocking_bonus=10,         # Extra ships to beat enemy to target
        security_margin=5,         # Base safety margin
        early_aggression=1.5,      # Multiplier in early game (< 5 planets)
        distance_threshold=30.0,   # Far targets (>30 dist) get extra
        distance_bonus=5,          # Extra ships for far targets
        max_attacks=30,            # Maximum simultaneous attacks
        threshold=10               # Minimum ships to send fleet
    ):
        self.expansion_factor = expansion_factor
        self.blocking_bonus = blocking_bonus
        self.security_margin = security_margin
        self.early_aggression = early_aggression
        self.distance_threshold = distance_threshold
        self.distance_bonus = distance_bonus
        self.max_attacks = max_attacks
        self.threshold = threshold


def analyze_incoming_fleets(my_planet, fleets, player_id):
    """Check if enemy fleets are heading to this planet"""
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
    """Calculate MINIMUM ships needed to capture target"""
    enemy_incoming, ally_incoming = analyze_incoming_fleets(target, fleets, player_id)

    if ally_incoming > target[5] + enemy_incoming + 10:
        return 999999

    needed = target[5] + enemy_incoming - ally_incoming + 5
    return max(10, int(needed))


def calculate_strategic_desired_ships(target, min_needed, distance, my_planet_count,
                                     enemy_planets, config):
    """
    STRATEGIC calculation of desired ships

    Takes into account:
    - Target value (production)
    - Distance (race consideration)
    - Game phase (early vs late)
    - Enemy threat level
    """
    desired = min_needed + config.security_margin

    # 1. EXPANSION VALUE: High-production targets get extra (secure them!)
    if target[6] >= 2.0:  # High production (>= 2)
        production_bonus = int((target[6] - 1.0) * 3)  # +3 ships per production point
        desired += production_bonus

    # 2. EXPANSION FACTOR: Multiply by config factor for valuable targets
    if target[6] >= 1.5:
        desired = int(desired * config.expansion_factor)

    # 3. BLOCKING: If enemy planets nearby, they might target this too
    # Send extra to beat them there
    target_x, target_y = target[2], target[3]
    closest_enemy_dist = float('inf')

    for enemy in enemy_planets:
        enemy_x, enemy_y = enemy[2], enemy[3]
        dx = target_x - enemy_x
        dy = target_y - enemy_y
        enemy_dist = math.sqrt(dx*dx + dy*dy)
        closest_enemy_dist = min(closest_enemy_dist, enemy_dist)

    # If enemy is close to target, we're racing them
    if closest_enemy_dist < distance * 1.2:  # Enemy is competitive distance
        desired += config.blocking_bonus

    # 4. DISTANCE: Far targets need extra (commit to secure them)
    if distance > config.distance_threshold:
        desired += config.distance_bonus

    # 5. EARLY GAME AGGRESSION: Send more in early game to expand fast
    if my_planet_count < 5:
        desired = int(desired * config.early_aggression)

    return max(min_needed, int(desired))


def create_tactical_agent_v7_smart(config=None):
    """Factory function to create V7 with custom config"""
    if config is None:
        config = SmartFleetConfig()

    def tactical_agent_v7_smart(obs):
        """V7 with smart strategic fleet sizing"""
        player_id = obs.get('player', 0)
        planets = obs.get('planets', [])
        initial_planets = obs.get('initial_planets', [])
        angular_velocity = obs.get('angular_velocity', 0.03)
        comet_planet_ids = obs.get('comet_planet_ids', [])
        comets = obs.get('comets', [])
        fleets = obs.get('fleets', [])

        my_planets = [p for p in planets if p[1] == player_id and p[5] >= config.threshold]
        enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
        neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

        if not my_planets:
            return []

        my_planet_count = len([p for p in planets if p[1] == player_id])

        initial_by_id = {p[0]: p for p in initial_planets}
        current_path_indices = [group['path_index'] for group in comets]

        moves = []

        # Build target list with strategic scoring
        all_targets = []

        for neutral in neutral_planets:
            min_needed = calculate_minimum_ships_needed(neutral, fleets, player_id)
            if min_needed < 900000:
                score = neutral[6] * 5 - min_needed * 0.1
                all_targets.append((neutral, min_needed, score, 'neutral'))

        for enemy in enemy_planets:
            min_needed = calculate_minimum_ships_needed(enemy, fleets, player_id)
            if min_needed < 900000:
                score = enemy[6] * 3 - min_needed * 0.2
                if enemy[5] < 20:
                    score += 10
                all_targets.append((enemy, min_needed, score, 'enemy'))

        all_targets.sort(key=lambda x: x[2], reverse=True)

        # Track availability
        source_availability = {p[0]: p[5] for p in my_planets}
        targets_attacked = set()

        # Attack targets
        attacks_made = 0
        max_attacks = min(config.max_attacks, len(all_targets))

        for target, min_needed, score, target_type in all_targets[:max_attacks]:
            if attacks_made >= max_attacks:
                break

            target_id = target[0]
            if target_id in targets_attacked:
                continue

            tgt_x, tgt_y = target[2], target[3]

            # Find best source
            best_source = None
            best_dist = float('inf')

            for source in my_planets:
                source_id = source[0]
                available = source_availability.get(source_id, 0)

                if available < config.threshold:
                    continue

                src_x, src_y = source[2], source[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)

                if dist < best_dist:
                    best_dist = dist
                    best_source = source

            if not best_source:
                continue

            source_id = best_source[0]
            available = source_availability.get(source_id, 0)

            initial_source = initial_by_id.get(source_id, best_source)
            initial_target = initial_by_id.get(target_id, target)

            # STRATEGIC desired ships calculation
            desired_ships = calculate_strategic_desired_ships(
                target, min_needed, best_dist, my_planet_count,
                enemy_planets, config
            )

            # Cap at available
            desired_ships = min(desired_ships, available)

            result = find_safe_fleet_size_adaptive(
                best_source, target, initial_source, initial_target,
                desired_ships, available, angular_velocity, comets,
                current_path_indices, comet_planet_ids
            )

            if result:
                angle, _, ships = result

                if ships >= min_needed:
                    moves.append([source_id, angle, ships])
                    source_availability[source_id] -= ships
                    targets_attacked.add(target_id)
                    attacks_made += 1

        return moves

    return tactical_agent_v7_smart


# Default V7 agent
tactical_agent_v7_smart = create_tactical_agent_v7_smart()


# Preset configurations to test
CONFIGS = {
    'balanced': SmartFleetConfig(
        expansion_factor=1.3,
        blocking_bonus=10,
        early_aggression=1.5,
        max_attacks=30
    ),

    'aggressive': SmartFleetConfig(
        expansion_factor=1.5,
        blocking_bonus=15,
        early_aggression=1.8,
        max_attacks=35
    ),

    'expansion_focus': SmartFleetConfig(
        expansion_factor=1.6,
        blocking_bonus=12,
        early_aggression=2.0,
        max_attacks=25
    ),

    'blocking_focus': SmartFleetConfig(
        expansion_factor=1.2,
        blocking_bonus=20,
        early_aggression=1.4,
        max_attacks=30
    ),
}


if __name__ == "__main__":
    print("Tactical Agent V7 - SMART FLEET SIZING")
    print("="*80)
    print()
    print("Strategic considerations:")
    print("  1. High-production targets get extra ships (secure them fast)")
    print("  2. Blocking bonus when racing enemy to target")
    print("  3. Distance bonus for far targets (commit to secure)")
    print("  4. Early game aggression (expand fast)")
    print()
    print("Hyperparameters:")
    print("  - expansion_factor: Multiplier for valuable targets")
    print("  - blocking_bonus: Extra ships when racing enemy")
    print("  - early_aggression: Multiplier in early game")
    print("  - max_attacks: Simultaneous attack limit")
