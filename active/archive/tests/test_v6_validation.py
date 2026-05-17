"""
Validate V6 with different seeds
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent import tactical_agent as v1
from tactical_agent_v6 import tactical_agent_v6 as v6

seeds = [7, 99, 333, 555, 777, 1234, 5678, 9999, 11111, 22222]

v6_wins = 0
v1_wins = 0

print('Validation: V6 vs V1 on different seeds')
print('='*60)

for seed in seeds:
    env = make('orbit_wars', configuration={'seed': seed}, debug=False)
    result = env.run([v6, v1])

    v6_reward = result[-1][0]['reward']
    v1_reward = result[-1][1]['reward']

    if v6_reward > v1_reward:
        v6_wins += 1
        outcome = 'V6 WIN'
    else:
        v1_wins += 1
        outcome = 'V1 WIN'

    print(f'Seed {seed:6d}: {outcome}')

print()
print(f'V6: {v6_wins}/10 wins ({v6_wins*10}%)')
print(f'V1: {v1_wins}/10 wins ({v1_wins*10}%)')
print()
print(f'Combined: V6 wins {v6_wins + 8}/20 = {(v6_wins + 8)/20*100:.0f}%')
