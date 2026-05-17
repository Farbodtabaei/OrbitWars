"""
Test tactical_agent_v6 vs tactical_agent_v1
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from kaggle_environments import make
from tactical_agent import tactical_agent as v1
from tactical_agent_v6 import tactical_agent_v6 as v6

print("="*80)
print("TEST: Tactical V6 vs Tactical V1")
print("="*80)
print()
print("V6 Strategy: ADAPTIVE FLEET SIZING + RAPID SWARM")
print("  - Calculate MINIMUM ships needed per target")
print("  - Send exact amount (not 50% of source)")
print("  - Attack 20+ targets simultaneously (V1 attacks 6)")
print("  - Small efficient fleets = faster expansion")
print()
print("V1 Strategy:")
print("  - Threshold 20")
print("  - Send 50% of source ships")
print("  - Attack 6 targets with double-teaming")
print()

# Test with same seeds
seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000]

v6_wins = 0
v1_wins = 0
ties = 0

print("Running 10 games...")
print()

for seed in seeds:
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([v6, v1])

    final_step = result[-1]
    v6_reward = final_step[0]['reward']
    v1_reward = final_step[1]['reward']

    if v6_reward > v1_reward:
        v6_wins += 1
        outcome = "V6 WIN"
    elif v1_reward > v6_reward:
        v1_wins += 1
        outcome = "V1 WIN"
    else:
        ties += 1
        outcome = "TIE"

    print(f"Seed {seed:5d}: {outcome:8s} (V6: {v6_reward:3.0f}, V1: {v1_reward:3.0f})")

print()
print("="*80)
print("RESULTS")
print("="*80)
print(f"Tactical V6:  {v6_wins}/10 wins ({v6_wins*10}%)")
print(f"Tactical V1:  {v1_wins}/10 wins ({v1_wins*10}%)")
print(f"Ties:         {ties}/10")
print()

if v6_wins >= 7:
    print(f"SUCCESS! V6 dominates V1 ({v6_wins}-{v1_wins}-{ties})")
    print("ADAPTIVE FLEET SIZING is the key!")
    print("Efficient small fleets beat large concentrated attacks")
    print()
    print("V6 should replace V1 in training!")
elif v6_wins >= 5:
    print(f"COMPETITIVE! V6 matches V1 ({v6_wins}-{v1_wins}-{ties})")
    print("Swarm strategy is viable")
else:
    print(f"V1 still stronger ({v1_wins}-{v6_wins}-{ties})")
print("="*80)
