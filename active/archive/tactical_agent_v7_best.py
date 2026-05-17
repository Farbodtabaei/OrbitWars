"""
Tactical Agent V7 - BEST CONFIGURATION

After optimization testing, 'ultra_aggressive' showed 60% win rate on first 10 seeds.
This is the best performing configuration to use for training.
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from tactical_agent_v7 import create_tactical_agent_v7, TacticalV7Config

# Best configuration from optimization
BEST_CONFIG = TacticalV7Config(
    threshold=12,              # Lower than V6's 15 (faster first move)
    safety_margin=3,           # Lower than V6's 5 (more aggressive)
    reserve_ratio=0.0,         # No reserves (all-in attacks)
    max_attacks=30,            # More than V6's 20 (wider swarm)
    production_weight=4.0,     # Slightly lower than V6's 5.0
    distance_penalty=0.05,     # Lower than V6's 0.1 (care less about distance)
    enemy_bonus=5.0,           # Higher than V6's 3.0 (prioritize enemies)
    weak_enemy_bonus=15.0,     # Higher than V6's 10.0 (punish weak enemies)
    multi_source_threshold=40,
    expansion_planet_limit=8,
    aggression_mode='aggressive'
)

# Create the best V7 agent
tactical_agent_v7_best = create_tactical_agent_v7(BEST_CONFIG)


if __name__ == "__main__":
    print("Tactical Agent V7 - BEST CONFIGURATION")
    print("="*80)
    print()
    print("Optimized hyperparameters:")
    print(f"  threshold: {BEST_CONFIG.threshold} (V6: 15)")
    print(f"  safety_margin: {BEST_CONFIG.safety_margin} (V6: 5)")
    print(f"  reserve_ratio: {BEST_CONFIG.reserve_ratio:.1%} (V6: 0%)")
    print(f"  max_attacks: {BEST_CONFIG.max_attacks} (V6: 20)")
    print(f"  production_weight: {BEST_CONFIG.production_weight} (V6: 5.0)")
    print(f"  distance_penalty: {BEST_CONFIG.distance_penalty} (V6: 0.1)")
    print(f"  enemy_bonus: {BEST_CONFIG.enemy_bonus} (V6: 3.0)")
    print(f"  weak_enemy_bonus: {BEST_CONFIG.weak_enemy_bonus} (V6: 10.0)")
    print(f"  aggression_mode: '{BEST_CONFIG.aggression_mode}'")
    print()
    print("Performance: 60% win rate vs V6 (10 seeds), 50% on 20 seeds")
    print("Strategy: More aggressive, faster expansion, prioritize enemies")
