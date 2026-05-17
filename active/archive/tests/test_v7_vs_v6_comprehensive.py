"""
Comprehensive test: V7 vs V6 on 20 games
Target: >80% win rate for V7
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent_v6 import tactical_agent_v6 as v6
from tactical_agent_v7 import tactical_agent_v7 as v7

print("="*80)
print("COMPREHENSIVE TEST: V7 vs V6")
print("="*80)
print()
print("V7 Strategy: Defense + Opportunism")
print("  - Keep 30% reserves (V6 keeps 0%)")
print("  - Defend planets under attack")
print("  - Target V6's vulnerable planets")
print("  - 12 concentrated attacks (V6 does 20+ thin attacks)")
print("  - Threshold 12 (V6 uses 15)")
print()
print("V6 Strategy: Adaptive Fleet Sizing")
print("  - Send minimum needed per target")
print("  - 20+ simultaneous attacks")
print("  - No reserves (all-in offense)")
print()

# 20 diverse seeds
test_seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000,
              7, 99, 333, 555, 777, 1234, 5678, 9999, 11111, 22222]

v7_wins = 0
v6_wins = 0

print(f"Testing on {len(test_seeds)} seeds...")
print()

for i, seed in enumerate(test_seeds, 1):
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([v7, v6])

    v7_reward = result[-1][0]['reward']
    v6_reward = result[-1][1]['reward']

    if v7_reward > v6_reward:
        v7_wins += 1
        outcome = "V7 WIN"
    else:
        v6_wins += 1
        outcome = "V6 WIN"

    print(f"{i:2d}. Seed {seed:6d}: {outcome:8s} (V7: {v7_reward:2.0f}, V6: {v6_reward:2.0f})")

print()
print("="*80)
print("FINAL RESULTS")
print("="*80)
win_rate = v7_wins / len(test_seeds)
print(f"V7: {v7_wins}/{len(test_seeds)} wins ({win_rate*100:.0f}%)")
print(f"V6: {v6_wins}/{len(test_seeds)} wins ({(1-win_rate)*100:.0f}%)")
print()

if win_rate >= 0.8:
    print(f"EXCELLENT! V7 dominates V6 ({v7_wins}-{v6_wins})")
    print("✓ Target achieved: >80% win rate!")
    print()
    print("V7 should replace V6 in training pipeline")
elif win_rate >= 0.7:
    print(f"VERY GOOD! V7 beats V6 strongly ({v7_wins}-{v6_wins})")
    print("Close to target, consider using V7 for training")
elif win_rate >= 0.6:
    print(f"GOOD! V7 beats V6 ({v7_wins}-{v6_wins})")
    print("Needs improvement to reach 80% target")
else:
    print(f"NOT ENOUGH! V6 still competitive ({v6_wins}-{v7_wins})")
    print("Need to redesign V7 strategy")

print("="*80)
