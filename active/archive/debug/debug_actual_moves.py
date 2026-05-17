"""
Debug actual moves made by V6 and V7
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent_v6 import tactical_agent_v6 as v6
from tactical_agent_v7 import tactical_agent_v7 as v7

seed = 42
env = make('orbit_wars', configuration={'seed': seed}, debug=False)

print("Detailed move analysis for seed 42")
print("="*80)

# Create instrumented agents
v7_moves_log = []
v6_moves_log = []

def v7_debug(obs):
    step = len(v7_moves_log)
    my_planets = [p for p in obs['planets'] if p[1] == obs['player']]
    moves = v7(obs)
    v7_moves_log.append({
        'step': step,
        'planets': len(my_planets),
        'ships': sum(p[5] for p in my_planets),
        'moves': len(moves),
        'details': moves
    })
    return moves

def v6_debug(obs):
    step = len(v6_moves_log)
    my_planets = [p for p in obs['planets'] if p[1] == obs['player']]
    moves = v6(obs)
    v6_moves_log.append({
        'step': step,
        'planets': len(my_planets),
        'ships': sum(p[5] for p in my_planets),
        'moves': len(moves),
        'details': moves
    })
    return moves

result = env.run([v7_debug, v6_debug])

print("V7 first 15 turns:")
print("Step  Planets  Ships  Moves  Details")
for i in range(min(15, len(v7_moves_log))):
    log = v7_moves_log[i]
    details = f"{log['details'][:2]}..." if len(log['details']) > 2 else str(log['details'])
    print(f"{log['step']:4d}  {log['planets']:2d}       {log['ships']:3.0f}    {log['moves']:2d}     {details if log['moves'] > 0 else ''}")

print()
print("V6 first 15 turns:")
print("Step  Planets  Ships  Moves  Details")
for i in range(min(15, len(v6_moves_log))):
    log = v6_moves_log[i]
    details = f"{log['details'][:2]}..." if len(log['details']) > 2 else str(log['details'])
    print(f"{log['step']:4d}  {log['planets']:2d}       {log['ships']:3.0f}    {log['moves']:2d}     {details if log['moves'] > 0 else ''}")

print()
print("="*80)
print("FINDINGS:")

# Find first non-zero moves
v7_first = next((i for i, log in enumerate(v7_moves_log) if log['moves'] > 0), None)
v6_first = next((i for i, log in enumerate(v6_moves_log) if log['moves'] > 0), None)

print(f"V7 first move: Step {v7_first} ({v7_moves_log[v7_first]['ships']:.0f} ships available)")
print(f"V6 first move: Step {v6_first} ({v6_moves_log[v6_first]['ships']:.0f} ships available)")
print()

if v6_first < v7_first:
    print(f"BUG CONFIRMED: V6 moves {v7_first - v6_first} steps BEFORE V7!")
    print(f"  V7 threshold 13 should move before V6 threshold 15")
elif v7_first < v6_first:
    print(f"OK: V7 moves {v6_first - v7_first} steps before V6 (as expected)")
else:
    print("Both move at same time")
