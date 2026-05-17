"""
Test tactical_agent_v2 vs tactical_agent_v1
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from kaggle_environments import make
from tactical_agent import tactical_agent as v1
from tactical_agent_v2 import tactical_agent_v2 as v2

print("="*80)
print("TEST: Tactical V2 vs Tactical V1")
print("="*80)
print()

# Test with same seeds as previous tests
seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000]

v2_wins = 0
v1_wins = 0
ties = 0

print("Running 10 games...")
print()

for seed in seeds:
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([v2, v1])

    final_step = result[-1]
    v2_reward = final_step[0]['reward']
    v1_reward = final_step[1]['reward']

    if v2_reward > v1_reward:
        v2_wins += 1
        outcome = "V2 WIN"
    elif v1_reward > v2_reward:
        v1_wins += 1
        outcome = "V1 WIN"
    else:
        ties += 1
        outcome = "TIE"

    print(f"Seed {seed:5d}: {outcome:8s} (V2: {v2_reward:3.0f}, V1: {v1_reward:3.0f})")

print()
print("="*80)
print("RESULTS")
print("="*80)
print(f"Tactical V2:  {v2_wins}/10 wins ({v2_wins*10}%)")
print(f"Tactical V1:  {v1_wins}/10 wins ({v1_wins*10}%)")
print(f"Ties:         {ties}/10")
print()

if v2_wins >= 7:
    print(f"SUCCESS! V2 dominates V1 ({v2_wins}-{v1_wins}-{ties})")
elif v2_wins >= 5:
    print(f"V2 wins but not dominant ({v2_wins}-{v1_wins}-{ties})")
else:
    print(f"V1 still stronger ({v1_wins}-{v2_wins}-{ties})")
print("="*80)
