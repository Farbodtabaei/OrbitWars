"""
Optimize V7 hyperparameters to beat V6
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent_v6 import tactical_agent_v6
from tactical_agent_v7 import create_tactical_agent_v7, CONFIGS

# Test seeds
test_seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000]

print("="*80)
print("OPTIMIZING V7 HYPERPARAMETERS")
print("="*80)
print()
print("Goal: Find configuration that beats V6")
print(f"Testing {len(CONFIGS)} configurations on {len(test_seeds)} seeds")
print()

results = {}

for config_name, config in CONFIGS.items():
    print(f"Testing: {config_name}")
    print(f"  threshold={config.threshold}, safety={config.safety_margin}, reserve={config.reserve_ratio:.1%}")
    print(f"  attacks={config.max_attacks}, prod_weight={config.production_weight}")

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
    results[config_name] = (wins, losses, win_rate)

    print(f"  Result: {wins}-{losses} ({win_rate*100:.0f}%)")
    print()

# Summary
print("="*80)
print("RESULTS SUMMARY")
print("="*80)

# Sort by win rate
sorted_results = sorted(results.items(), key=lambda x: x[1][2], reverse=True)

for rank, (name, (wins, losses, win_rate)) in enumerate(sorted_results, 1):
    status = "BEATS V6" if win_rate >= 0.6 else ""
    print(f"{rank}. {name:20s}: {wins}-{losses} ({win_rate*100:5.1f}%) {status}")

print()
best_name = sorted_results[0][0]
best_wins, best_losses, best_rate = sorted_results[0][1]

if best_rate >= 0.7:
    print(f"SUCCESS! '{best_name}' dominates V6 ({best_wins}-{best_losses})")
    print()
    print("Recommended training opponent: V7 with this config")
elif best_rate >= 0.6:
    print(f"GOOD! '{best_name}' beats V6 ({best_wins}-{best_losses})")
    print()
    print("Consider using V7 for training")
else:
    print(f"V6 still competitive (best: {best_name} at {best_rate*100:.0f}%)")
    print()
    print("Need to tune hyperparameters further")

print("="*80)
