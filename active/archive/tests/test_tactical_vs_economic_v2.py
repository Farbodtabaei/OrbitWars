"""
Test tactical_agent vs economic_agent with DIFFERENT seeds
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from kaggle_environments import make
from diverse_opponents import DIVERSE_OPPONENTS
from tactical_agent import tactical_agent

print("="*80)
print("TEST: Tactical vs Economic (DIFFERENT SEEDS)")
print("="*80)
print()

economic_agent = DIVERSE_OPPONENTS['economic']

# Completely different seeds
seeds = [7, 99, 333, 555, 777, 1234, 5678, 9999, 11111, 22222]

tactical_wins = 0
economic_wins = 0
ties = 0

print("Running 10 games with DIFFERENT seeds...")
print()

for seed in seeds:
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([tactical_agent, economic_agent])

    final_step = result[-1]
    tactical_reward = final_step[0]['reward']
    economic_reward = final_step[1]['reward']

    if tactical_reward > economic_reward:
        tactical_wins += 1
        outcome = "TACTICAL WIN"
    elif economic_reward > tactical_reward:
        economic_wins += 1
        outcome = "ECONOMIC WIN"
    else:
        ties += 1
        outcome = "TIE"

    print(f"Seed {seed:5d}: {outcome:13s} (Tactical: {tactical_reward:3.0f}, Economic: {economic_reward:3.0f})")

print()
print("="*80)
print("RESULTS")
print("="*80)
print(f"Tactical Agent:  {tactical_wins}/10 wins ({tactical_wins*10}%)")
print(f"Economic Agent:  {economic_wins}/10 wins ({economic_wins*10}%)")
print(f"Ties:            {ties}/10")
print()

if tactical_wins >= 7:
    print(f"SUCCESS! Tactical dominates ({tactical_wins}-{economic_wins}-{ties})")
elif tactical_wins >= 5:
    print(f"COMPETITIVE ({tactical_wins}-{economic_wins}-{ties})")
else:
    print(f"NEEDS IMPROVEMENT ({tactical_wins}-{economic_wins}-{ties})")
print("="*80)
