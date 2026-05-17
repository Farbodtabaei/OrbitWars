"""
Test V7_adaptive vs V6_adaptive (both using new physics)
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent_v6_adaptive import tactical_agent_v6_adaptive as v6
from tactical_agent_v7_adaptive import tactical_agent_v7_adaptive as v7

print("="*80)
print("TEST: V7_adaptive vs V6_adaptive (BOTH use new physics)")
print("="*80)
print()
print("V7: 30 attacks, threshold 10")
print("V6: 20 attacks, threshold 10")
print("Both: Send exact amounts, adaptive physics")
print()

seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000,
         7, 99, 333, 555, 777, 1234, 5678, 9999, 11111, 22222]

v7_wins = 0
v6_wins = 0

print(f"Testing on {len(seeds)} seeds...")
print()

for i, seed in enumerate(seeds, 1):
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
win_rate = v7_wins / len(seeds)
print(f"V7_adaptive: {v7_wins}/{len(seeds)} wins ({win_rate*100:.0f}%)")
print(f"V6_adaptive: {v6_wins}/{len(seeds)} wins ({(1-win_rate)*100:.0f}%)")
print()

if win_rate >= 0.8:
    print(f"SUCCESS! V7 dominates ({v7_wins}-{v6_wins})")
    print("Adaptive physics + volume (30 attacks) beats V6!")
elif win_rate >= 0.7:
    print(f"VERY GOOD! V7 beats V6 ({v7_wins}-{v6_wins})")
elif win_rate >= 0.6:
    print(f"GOOD! V7 beats V6 ({v7_wins}-{v6_wins})")
else:
    print(f"Close match ({v7_wins}-{v6_wins})")
    print("Both agents benefit equally from adaptive physics")

print("="*80)
