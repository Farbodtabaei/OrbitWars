"""
Optimize V7_smart hyperparameters to beat V6_adaptive at 80%+
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent_v6_adaptive import tactical_agent_v6_adaptive as v6
from tactical_agent_v7_smart import create_tactical_agent_v7_smart, SmartFleetConfig, CONFIGS

print("="*80)
print("OPTIMIZE V7_SMART HYPERPARAMETERS")
print("="*80)
print()
print("Goal: Find config that beats V6_adaptive at 80%+")
print()

# Test seeds
test_seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000,
              7, 99, 333, 555, 777, 1234, 5678, 9999, 11111, 22222]

results = {}

# Test preset configs
for config_name, config in CONFIGS.items():
    print(f"Testing: {config_name}")
    print(f"  expansion_factor={config.expansion_factor}, blocking_bonus={config.blocking_bonus}")
    print(f"  early_aggression={config.early_aggression}, max_attacks={config.max_attacks}")

    v7_agent = create_tactical_agent_v7_smart(config)

    wins = 0
    for seed in test_seeds:
        env = make('orbit_wars', configuration={'seed': seed}, debug=False)
        result = env.run([v7_agent, v6])

        v7_reward = result[-1][0]['reward']
        v6_reward = result[-1][1]['reward']

        if v7_reward > v6_reward:
            wins += 1

    win_rate = wins / len(test_seeds)
    results[config_name] = (wins, len(test_seeds) - wins, win_rate, config)

    print(f"  Result: {wins}-{len(test_seeds) - wins} ({win_rate*100:.0f}%)")
    print()

# Summary
print("="*80)
print("RESULTS SUMMARY")
print("="*80)

sorted_results = sorted(results.items(), key=lambda x: x[1][2], reverse=True)

for rank, (name, (wins, losses, win_rate, config)) in enumerate(sorted_results, 1):
    status = "***" if win_rate >= 0.8 else "**" if win_rate >= 0.7 else "*" if win_rate >= 0.6 else ""
    print(f"{rank}. {name:20s}: {wins}-{losses} ({win_rate*100:5.1f}%) {status}")

print()
best_name = sorted_results[0][0]
best_wins, best_losses, best_rate, best_config = sorted_results[0][1]

print(f"BEST: '{best_name}' with {best_wins}-{best_losses} ({best_rate*100:.0f}%)")
print()
print("Configuration:")
print(f"  expansion_factor={best_config.expansion_factor}")
print(f"  blocking_bonus={best_config.blocking_bonus}")
print(f"  security_margin={best_config.security_margin}")
print(f"  early_aggression={best_config.early_aggression}")
print(f"  distance_threshold={best_config.distance_threshold}")
print(f"  distance_bonus={best_config.distance_bonus}")
print(f"  max_attacks={best_config.max_attacks}")
print()

if best_rate >= 0.8:
    print("EXCELLENT! Target achieved: >80% win rate!")
    print("This V7_smart config should be used for training!")
elif best_rate >= 0.7:
    print("VERY GOOD! Close to target")
    print("Consider using this V7_smart config for training")
elif best_rate >= 0.6:
    print("GOOD! Beats V6 but needs more tuning for 80%")
else:
    print("Need more hyperparameter exploration")

print("="*80)
