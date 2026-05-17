"""
Test tactical_agent_v3 vs tactical_agent_v1
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from kaggle_environments import make
from tactical_agent import tactical_agent as v1
from tactical_agent_v3 import tactical_agent_v3 as v3

print("="*80)
print("TEST: Tactical V3 vs Tactical V1")
print("="*80)
print()
print("V3 Strategy:")
print("  - SPEED: Ultra-fast expansion (threshold 15, grab nearest)")
print("  - HARASSMENT: Attack weak enemies at 2+ planets (before V1 hits 5)")
print("  - DISTRIBUTION: Keep ships spread (deny V1's focus-fire)")
print("  - SWARM: Attack 10 targets with 30% ships (maintain defense)")
print()
print("V1 Strategy:")
print("  - Waits until 5 planets before attacking")
print("  - Focus-fires on enemy's best planet")
print("  - Double-teams with 50% ships")
print()

# Test with same seeds as previous tests
seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000]

v3_wins = 0
v1_wins = 0
ties = 0

print("Running 10 games...")
print()

for seed in seeds:
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([v3, v1])

    final_step = result[-1]
    v3_reward = final_step[0]['reward']
    v1_reward = final_step[1]['reward']

    if v3_reward > v1_reward:
        v3_wins += 1
        outcome = "V3 WIN"
    elif v1_reward > v3_reward:
        v1_wins += 1
        outcome = "V1 WIN"
    else:
        ties += 1
        outcome = "TIE"

    print(f"Seed {seed:5d}: {outcome:8s} (V3: {v3_reward:3.0f}, V1: {v1_reward:3.0f})")

print()
print("="*80)
print("RESULTS")
print("="*80)
print(f"Tactical V3:  {v3_wins}/10 wins ({v3_wins*10}%)")
print(f"Tactical V1:  {v1_wins}/10 wins ({v1_wins*10}%)")
print(f"Ties:         {ties}/10")
print()

if v3_wins >= 7:
    print(f"SUCCESS! V3 dominates V1 ({v3_wins}-{v1_wins}-{ties})")
    print("V3 strategy WORKS: Speed + Harassment + Distribution beats focus-fire")
elif v3_wins >= 5:
    print(f"COMPETITIVE! V3 matches V1 ({v3_wins}-{v1_wins}-{ties})")
    print("V3 needs refinement but core strategy is viable")
else:
    print(f"V1 still stronger ({v1_wins}-{v3_wins}-{ties})")
    print("V3 needs different approach")
print("="*80)
