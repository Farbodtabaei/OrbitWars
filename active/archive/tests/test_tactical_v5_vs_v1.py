"""
Test tactical_agent_v5 vs tactical_agent_v1
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from kaggle_environments import make
from tactical_agent import tactical_agent as v1
from tactical_agent_v5 import tactical_agent_v5 as v5

print("="*80)
print("TEST: Tactical V5 vs Tactical V1")
print("="*80)
print()
print("V5 Strategy: ULTRA-LOW THRESHOLD (based on Jiri's winning replay)")
print("  - Threshold 12 (V1 uses 20) - 8 SHIP ADVANTAGE")
print("  - First move ~step 3 (V1 moves ~step 31) - 28 STEP ADVANTAGE")
print("  - Continuous expansion to 8 planets")
print("  - Speed > strategy in early game")
print()
print("V1 Strategy:")
print("  - Threshold 20 (too slow!)")
print("  - Waits until 5 planets before attacking")
print("  - Focus-fire strategy (but too late)")
print()

# Test with same seeds
seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000]

v5_wins = 0
v1_wins = 0
ties = 0

print("Running 10 games...")
print()

for seed in seeds:
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([v5, v1])

    final_step = result[-1]
    v5_reward = final_step[0]['reward']
    v1_reward = final_step[1]['reward']

    if v5_reward > v1_reward:
        v5_wins += 1
        outcome = "V5 WIN"
    elif v1_reward > v5_reward:
        v1_wins += 1
        outcome = "V1 WIN"
    else:
        ties += 1
        outcome = "TIE"

    print(f"Seed {seed:5d}: {outcome:8s} (V5: {v5_reward:3.0f}, V1: {v1_reward:3.0f})")

print()
print("="*80)
print("RESULTS")
print("="*80)
print(f"Tactical V5:  {v5_wins}/10 wins ({v5_wins*10}%)")
print(f"Tactical V1:  {v1_wins}/10 wins ({v1_wins*10}%)")
print(f"Ties:         {ties}/10")
print()

if v5_wins >= 7:
    print(f"SUCCESS! V5 dominates V1 ({v5_wins}-{v1_wins}-{ties})")
    print("ULTRA-LOW THRESHOLD is the key! Speed beats strategy.")
    print()
    print("This proves: V1's threshold 20 was TOO HIGH for early game")
    print("V5 should be used for training instead of V1!")
elif v5_wins >= 5:
    print(f"COMPETITIVE! V5 matches V1 ({v5_wins}-{v1_wins}-{ties})")
    print("Lower threshold helps, needs refinement")
else:
    print(f"V1 still stronger ({v1_wins}-{v5_wins}-{ties})")
    print("Need to analyze why threshold 12 doesn't work in these seeds")
print("="*80)
