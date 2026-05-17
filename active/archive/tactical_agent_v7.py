"""
Tactical Agent V7 - HYPERPARAMETER TUNABLE VERSION

Configurable parameters to optimize:
- threshold: Minimum ships before sending fleet
- safety_margin: Extra ships beyond minimum needed
- reserve_ratio: Percentage of ships to keep at each planet
- max_attacks: Maximum simultaneous attacks
- production_weight: How much to value high-production planets
- distance_penalty: How much distance matters in target selection
- enemy_bonus: Extra score for attacking enemies vs neutrals
- multi_source_threshold: When to coordinate multiple sources

Goal: Find optimal hyperparameters that beat V6
"""
import math
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from physics_engine import find_safe_fleet_size


class TacticalV7Config:
    """Hyperparameters for V7"""
    def __init__(
        self,
        threshold=15,              # Minimum ships before sending (V6 uses 15)
        safety_margin=5,           # Extra ships beyond minimum (V6 uses 5)
        reserve_ratio=0.0,         # Keep % of ships at source (V6 uses 0)
        max_attacks=20,            # Max simultaneous attacks (V6 uses 20)
        production_weight=5.0,     # Multiplier for production value (V6 uses 5)
        distance_penalty=0.1,      # Penalty per distance unit (V6 uses 0.1)
        enemy_bonus=3.0,           # Extra score for enemies (V6 uses 3)
        weak_enemy_bonus=10.0,     # Bonus for weak enemies (V6 uses 10)
        multi_source_threshold=40, # Coordinate sources for targets needing 40+ ships
        expansion_planet_limit=8,  # Expand aggressively until this many planets
        aggression_mode='balanced' # 'aggressive', 'balanced', 'defensive'
    ):
        self.threshold = threshold
        self.safety_margin = safety_margin
        self.reserve_ratio = reserve_ratio
        self.max_attacks = max_attacks
        self.production_weight = production_weight
        self.distance_penalty = distance_penalty
        self.enemy_bonus = enemy_bonus
        self.weak_enemy_bonus = weak_enemy_bonus
        self.multi_source_threshold = multi_source_threshold
        self.expansion_planet_limit = expansion_planet_limit
        self.aggression_mode = aggression_mode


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


def calculate_minimum_ships_needed(target, fleets, player_id, config):
    """Calculate minimum ships needed to capture target"""
    enemy_incoming, ally_incoming = analyze_incoming_fleets(target, fleets, player_id)

    # Current defenders + enemy reinforcements - our reinforcements + safety margin
    needed = target[5] + enemy_incoming - ally_incoming + config.safety_margin

    # Minimum threshold
    return max(10, int(needed))


def create_tactical_agent_v7(config=None):
    """Factory function to create V7 agent with custom config"""
    if config is None:
        config = TacticalV7Config()

    def tactical_agent_v7(obs):
        """V7: Hyperparameter-tunable tactical agent"""
        player_id = obs.get('player', 0)
        planets = obs.get('planets', [])
        initial_planets = obs.get('initial_planets', [])
        angular_velocity = obs.get('angular_velocity', 0.03)
        comet_planet_ids = obs.get('comet_planet_ids', [])
        comets = obs.get('comets', [])
        fleets = obs.get('fleets', [])

        # Use configurable threshold
        my_planets = [p for p in planets if p[1] == player_id and p[5] >= config.threshold]
        enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]
        neutral_planets = [p for p in planets if p[1] == -1 and p[0] not in comet_planet_ids]

        if not my_planets:
            return []

        my_planet_count = len([p for p in planets if p[1] == player_id])
        enemy_planet_count = len([p for p in planets if p[1] != player_id and p[1] != -1])

        initial_by_id = {p[0]: p for p in initial_planets}
        current_path_indices = [group['path_index'] for group in comets]

        moves = []

        # Adaptive strategy based on aggression mode
        if config.aggression_mode == 'aggressive':
            neutral_weight = config.production_weight * 0.8
            enemy_weight = config.enemy_bonus * 1.5
        elif config.aggression_mode == 'defensive':
            neutral_weight = config.production_weight * 1.2
            enemy_weight = config.enemy_bonus * 0.5
        else:  # balanced
            neutral_weight = config.production_weight
            enemy_weight = config.enemy_bonus

        # Build target list with configurable scoring
        all_targets = []

        # Add neutrals
        for neutral in neutral_planets:
            ships_needed = calculate_minimum_ships_needed(neutral, fleets, player_id, config)
            # Configurable scoring
            score = neutral[6] * neutral_weight - ships_needed * config.distance_penalty
            all_targets.append((neutral, ships_needed, score, 'neutral'))

        # Add enemies
        for enemy in enemy_planets:
            ships_needed = calculate_minimum_ships_needed(enemy, fleets, player_id, config)
            # Configurable enemy scoring
            score = enemy[6] * enemy_weight - ships_needed * config.distance_penalty

            # Configurable weak enemy bonus
            if enemy[5] < 20:
                score += config.weak_enemy_bonus

            all_targets.append((enemy, ships_needed, score, 'enemy'))

        # Sort by score
        all_targets.sort(key=lambda x: x[2], reverse=True)

        # Track source availability
        source_availability = {}
        for p in my_planets:
            # Apply reserve ratio
            available = int(p[5] * (1.0 - config.reserve_ratio))
            source_availability[p[0]] = max(0, available)

        # Attack phase
        attacks_made = 0
        max_attacks = min(config.max_attacks, len(all_targets))

        for target, min_ships_needed, score, target_type in all_targets[:max_attacks]:
            if attacks_made >= max_attacks:
                break

            tgt_x, tgt_y = target[2], target[3]

            # Find best source
            best_source = None
            best_source_dist = float('inf')

            for source in my_planets:
                source_id = source[0]
                available_ships = source_availability.get(source_id, 0)

                if available_ships < min_ships_needed + 10:
                    continue

                src_x, src_y = source[2], source[3]
                dx = tgt_x - src_x
                dy = tgt_y - src_y
                dist = math.sqrt(dx*dx + dy*dy)

                if dist < best_source_dist:
                    best_source_dist = dist
                    best_source = source

            # Try single-source attack
            if best_source:
                source_id = best_source[0]
                initial_source = initial_by_id.get(source_id, best_source)
                initial_target = initial_by_id.get(target[0], target)

                max_to_send = min_ships_needed + config.safety_margin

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
                        attacks_made += 1
                        continue

            # Multi-source attack for expensive targets
            if min_ships_needed >= config.multi_source_threshold and target_type == 'enemy':
                sources_for_attack = []
                total_available = 0

                for source in my_planets:
                    source_id = source[0]
                    available_ships = source_availability.get(source_id, 0)

                    if available_ships >= config.threshold:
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
                    for source, dist, available in sources_for_attack[:3]:
                        if ships_sent >= min_ships_needed:
                            break

                        source_id = source[0]
                        initial_source = initial_by_id.get(source_id, source)
                        initial_target = initial_by_id.get(target[0], target)

                        ships_to_send = min(available - 10, min_ships_needed - ships_sent + config.safety_margin)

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

        return moves

    return tactical_agent_v7


# Default V7 agent (same config as V6 for baseline)
tactical_agent_v7 = create_tactical_agent_v7()


# Optimized configurations to try
CONFIGS = {
    'v6_baseline': TacticalV7Config(),  # Same as V6

    'ultra_aggressive': TacticalV7Config(
        threshold=12,
        safety_margin=3,
        reserve_ratio=0.0,
        max_attacks=30,
        production_weight=4.0,
        distance_penalty=0.05,
        enemy_bonus=5.0,
        weak_enemy_bonus=15.0,
        aggression_mode='aggressive'
    ),

    'rapid_swarm': TacticalV7Config(
        threshold=13,
        safety_margin=4,
        reserve_ratio=0.1,
        max_attacks=25,
        production_weight=6.0,
        distance_penalty=0.08,
        enemy_bonus=4.0,
        weak_enemy_bonus=12.0,
        aggression_mode='balanced'
    ),

    'economy_first': TacticalV7Config(
        threshold=18,
        safety_margin=8,
        reserve_ratio=0.15,
        max_attacks=15,
        production_weight=8.0,
        distance_penalty=0.15,
        enemy_bonus=2.0,
        weak_enemy_bonus=8.0,
        aggression_mode='defensive'
    ),

    'precision_strike': TacticalV7Config(
        threshold=14,
        safety_margin=3,
        reserve_ratio=0.05,
        max_attacks=35,
        production_weight=5.5,
        distance_penalty=0.12,
        enemy_bonus=4.5,
        weak_enemy_bonus=14.0,
        aggression_mode='balanced'
    ),
}


if __name__ == "__main__":
    print("Tactical Agent V7 - HYPERPARAMETER TUNABLE")
    print("="*80)
    print()
    print("Available configurations:")
    for name, config in CONFIGS.items():
        print(f"  {name}:")
        print(f"    threshold={config.threshold}, safety={config.safety_margin}, reserve={config.reserve_ratio:.1%}")
        print(f"    attacks={config.max_attacks}, prod_weight={config.production_weight}, mode={config.aggression_mode}")
    print()
    print("Create custom agent:")
    print("  config = TacticalV7Config(threshold=13, safety_margin=4, ...)")
    print("  agent = create_tactical_agent_v7(config)")
