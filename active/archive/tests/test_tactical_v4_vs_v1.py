"""
Test tactical_agent_v4 vs tactical_agent_v1
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from kaggle_environments import make
from tactical_agent import tactical_agent as v1
from tactical_agent_v4 import tactical_agent_v4 as v4

print("="*80)
print("TEST: Tactical V4 vs Tactical V1")
print("="*80)
print()
print("V4 Strategy: MIRROR V1 BUT FASTER")
print("  - Same high-production targeting")
print("  - Same focus-fire on enemy's best planet")
print("  - Same double-team tactics")
print("  - Attack at 3 planets (V1 waits until 5) - 2 PLANET HEAD START")
print("  - Threshold 18 (V1 uses 20)")
print()
print("V1 Strategy:")
print("  - Waits until 5 planets before attacking")
print("  - Focus-fires on enemy's best planet")
print("  - Double-teams with threshold 20")
print()

# Test with same seeds
seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000]

v4_wins = 0
v1_wins = 0
ties = 0

print("Running 10 games...")
print()

for seed in seeds:
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([v4, v1])

    final_step = result[-1]
    v4_reward = final_step[0]['reward']
    v1_reward = final_step[1]['reward']

    if v4_reward > v1_reward:
        v4_wins += 1
        outcome = "V4 WIN"
    elif v1_reward > v4_reward:
        v1_wins += 1
        outcome = "V1 WIN"
    else:
        ties += 1
        outcome = "TIE"

    print(f"Seed {seed:5d}: {outcome:8s} (V4: {v4_reward:3.0f}, V1: {v1_reward:3.0f})")

print()
print("="*80)
print("RESULTS")
print("="*80)
print(f"Tactical V4:  {v4_wins}/10 wins ({v4_wins*10}%)")
print(f"Tactical V1:  {v1_wins}/10 wins ({v1_wins*10}%)")
print(f"Ties:         {ties}/10")
print()

if v4_wins >= 7:
    print(f"SUCCESS! V4 dominates V1 ({v4_wins}-{v1_wins}-{ties})")
    print("Earlier timing wins! Mirror + Speed beats original strategy")
elif v4_wins >= 5:
    print(f"COMPETITIVE! V4 matches V1 ({v4_wins}-{v1_wins}-{ties})")
    print("Timing advantage makes difference")
else:
    print(f"V1 still stronger ({v1_wins}-{v4_wins}-{ties})")
    print("V1 strategy may be near-optimal for rule-based agents")
    print("Time to focus on NN training to find better strategies")
print("="*80)
