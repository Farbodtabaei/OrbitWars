"""
Round 2: Fine-tune the best V7 configs
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent_v6 import tactical_agent_v6
from tactical_agent_v7 import create_tactical_agent_v7, TacticalV7Config

# Expanded test seeds (20 total for better validation)
test_seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000,
              7, 99, 333, 555, 777, 1234, 5678, 9999, 11111, 22222]

print("="*80)
print("V7 OPTIMIZATION - ROUND 2")
print("="*80)
print()
print("Refining 'ultra_aggressive' and 'precision_strike' configs")
print(f"Testing on {len(test_seeds)} seeds")
print()

# Refined configs based on round 1 winners
refined_configs = {
    'ultra_aggressive_v1': TacticalV7Config(
        threshold=12, safety_margin=3, reserve_ratio=0.0,
        max_attacks=30, production_weight=4.0, distance_penalty=0.05,
        enemy_bonus=5.0, weak_enemy_bonus=15.0, aggression_mode='aggressive'
    ),

    'hyper_aggressive': TacticalV7Config(
        threshold=11, safety_margin=2, reserve_ratio=0.0,
        max_attacks=35, production_weight=3.5, distance_penalty=0.03,
        enemy_bonus=6.0, weak_enemy_bonus=18.0, aggression_mode='aggressive'
    ),

    'precision_strike_v1': TacticalV7Config(
        threshold=14, safety_margin=3, reserve_ratio=0.05,
        max_attacks=35, production_weight=5.5, distance_penalty=0.12,
        enemy_bonus=4.5, weak_enemy_bonus=14.0, aggression_mode='balanced'
    ),

    'balanced_swarm': TacticalV7Config(
        threshold=13, safety_margin=4, reserve_ratio=0.08,
        max_attacks=28, production_weight=5.0, distance_penalty=0.09,
        enemy_bonus=4.0, weak_enemy_bonus=13.0, aggression_mode='balanced'
    ),

    'optimal_hybrid': TacticalV7Config(
        threshold=13, safety_margin=3, reserve_ratio=0.03,
        max_attacks=32, production_weight=4.5, distance_penalty=0.08,
        enemy_bonus=4.8, weak_enemy_bonus=16.0, aggression_mode='aggressive'
    ),

    'speed_demon': TacticalV7Config(
        threshold=11, safety_margin=3, reserve_ratio=0.0,
        max_attacks=40, production_weight=4.0, distance_penalty=0.06,
        enemy_bonus=5.5, weak_enemy_bonus=17.0, aggression_mode='aggressive'
    ),
}

results = {}

for config_name, config in refined_configs.items():
    print(f"Testing: {config_name}")

    v7_agent = create_tactical_agent_v7(config)

    wins = 0
    losses = 0

    for seed in test_seeds:
        env = make('orbit_wars', configuration={'seed': seed}, debug=False)
        result = env.run([v7_agent, tactical_agent_v6])

        v7_reward = result[-1][0]['reward']
        v6_reward = result[-1][1]['reward']

        if v7_reward > v6_reward:
            wins += 1
        else:
            losses += 1

    win_rate = wins / len(test_seeds)
    results[config_name] = (wins, losses, win_rate, config)

    print(f"  Result: {wins}-{losses} ({win_rate*100:.0f}%)")

# Summary
print()
print("="*80)
print("ROUND 2 RESULTS")
print("="*80)

sorted_results = sorted(results.items(), key=lambda x: x[1][2], reverse=True)

for rank, (name, (wins, losses, win_rate, config)) in enumerate(sorted_results, 1):
    status = "***" if win_rate >= 0.7 else "**" if win_rate >= 0.65 else "*" if win_rate >= 0.6 else ""
    print(f"{rank}. {name:25s}: {wins:2d}-{losses:2d} ({win_rate*100:5.1f}%) {status}")

print()
best_name = sorted_results[0][0]
best_wins, best_losses, best_rate, best_config = sorted_results[0][1]

print(f"BEST: '{best_name}' with {best_wins}-{best_losses} ({best_rate*100:.0f}%)")
print()
print("Configuration:")
print(f"  threshold={best_config.threshold}, safety_margin={best_config.safety_margin}")
print(f"  reserve_ratio={best_config.reserve_ratio:.2%}, max_attacks={best_config.max_attacks}")
print(f"  production_weight={best_config.production_weight}, distance_penalty={best_config.distance_penalty}")
print(f"  enemy_bonus={best_config.enemy_bonus}, weak_enemy_bonus={best_config.weak_enemy_bonus}")
print(f"  aggression_mode='{best_config.aggression_mode}'")
print()

if best_rate >= 0.7:
    print("EXCELLENT! This config strongly beats V6!")
    print("Recommend using this V7 config for training")
elif best_rate >= 0.65:
    print("VERY GOOD! This config beats V6 consistently")
    print("Should use this V7 config for training")
elif best_rate >= 0.6:
    print("GOOD! This config beats V6")
    print("Consider using this V7 config for training")
else:
    print("V6 still competitive - need more tuning")

print("="*80)
