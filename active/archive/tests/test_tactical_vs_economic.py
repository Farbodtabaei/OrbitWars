"""
Test tactical_agent vs economic_agent
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))

from kaggle_environments import make
from diverse_opponents import DIVERSE_OPPONENTS
from tactical_agent import tactical_agent

print("="*80)
print("TEST: Tactical Agent vs Economic Agent")
print("="*80)
print()

economic_agent = DIVERSE_OPPONENTS['economic']

# Test with different seeds
seeds = [42, 123, 456, 789, 1000, 2000, 3000, 4000, 5000, 10000]

tactical_wins = 0
economic_wins = 0
ties = 0

print("Running 10 games with fixed seeds...")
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

if tactical_wins > economic_wins:
    print(f"✓ TACTICAL AGENT WINS! ({tactical_wins}-{economic_wins}-{ties})")
elif economic_wins > tactical_wins:
    print(f"✗ ECONOMIC AGENT WINS! ({economic_wins}-{tactical_wins}-{ties})")
else:
    print(f"= TIE! ({tactical_wins}-{economic_wins}-{ties})")
print("="*80)
