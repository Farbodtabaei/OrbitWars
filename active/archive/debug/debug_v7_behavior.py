"""
Debug V7 behavior to check for bugs
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from tactical_agent_v6 import tactical_agent_v6 as v6
from tactical_agent_v7 import tactical_agent_v7 as v7

print("="*80)
print("DEBUG: V7 vs V6 on seed 42")
print("="*80)
print()

# Run one game with detailed tracking
seed = 42
env = make('orbit_wars', configuration={'seed': seed}, debug=False)

# Wrap agents to track moves
v7_move_counts = []
v6_move_counts = []

def v7_wrapper(obs):
    moves = v7(obs)
    v7_move_counts.append(len(moves))
    return moves

def v6_wrapper(obs):
    moves = v6(obs)
    v6_move_counts.append(len(moves))
    return moves

result = env.run([v7_wrapper, v6_wrapper])

# Analyze the game
v7_reward = result[-1][0]['reward']
v6_reward = result[-1][1]['reward']
winner = "V7" if v7_reward > v6_reward else "V6"

print(f"Winner: {winner} (V7: {v7_reward}, V6: {v6_reward})")
print(f"Game length: {len(result)} steps")
print()

# Track planet counts over time
print("Planet progression:")
print("Step  V7_planets  V6_planets  V7_ships  V6_ships  V7_moves  V6_moves")
print("-" * 70)

for step_idx in [0, 10, 20, 30, 40, 50, 75, 100, len(result)-1]:
    if step_idx >= len(result):
        continue

    obs_v7 = result[step_idx][0]['observation']
    obs_v6 = result[step_idx][1]['observation']

    planets_v7 = [p for p in obs_v7['planets'] if p[1] == 0]
    planets_v6 = [p for p in obs_v6['planets'] if p[1] == 1]

    ships_v7 = sum(p[5] for p in planets_v7)
    ships_v6 = sum(p[5] for p in planets_v6)

    moves_v7 = v7_move_counts[step_idx] if step_idx < len(v7_move_counts) else 0
    moves_v6 = v6_move_counts[step_idx] if step_idx < len(v6_move_counts) else 0

    print(f"{step_idx:4d}  {len(planets_v7):2d}          {len(planets_v6):2d}          {ships_v7:4.0f}      {ships_v6:4.0f}      {moves_v7:2d}        {moves_v6:2d}")

print()
print("="*80)
print("ANALYSIS")
print("="*80)

# First move timing
for i, moves in enumerate(v7_move_counts):
    if moves > 0:
        print(f"V7 first move: Step {i} ({moves} fleets)")
        break

for i, moves in enumerate(v6_move_counts):
    if moves > 0:
        print(f"V6 first move: Step {i} ({moves} fleets)")
        break

print()

# Average moves per turn (after first 10 steps)
avg_v7_moves = sum(v7_move_counts[10:]) / max(len(v7_move_counts[10:]), 1)
avg_v6_moves = sum(v6_move_counts[10:]) / max(len(v6_move_counts[10:]), 1)

print(f"Average moves per turn (after step 10):")
print(f"  V7: {avg_v7_moves:.1f}")
print(f"  V6: {avg_v6_moves:.1f}")
print()

# Check if V7 is actually attacking more
total_v7_moves = sum(v7_move_counts)
total_v6_moves = sum(v6_move_counts)
print(f"Total moves in game:")
print(f"  V7: {total_v7_moves}")
print(f"  V6: {total_v6_moves}")
print()

# Key checkpoints
print("Key checkpoints:")
if len(result) >= 30:
    obs_v7_30 = result[30][0]['observation']
    obs_v6_30 = result[30][1]['observation']
    planets_v7_30 = len([p for p in obs_v7_30['planets'] if p[1] == 0])
    planets_v6_30 = len([p for p in obs_v6_30['planets'] if p[1] == 1])
    print(f"  Step 30: V7 has {planets_v7_30} planets, V6 has {planets_v6_30} planets")

    if planets_v7_30 <= planets_v6_30:
        print("  ⚠ V7 should have MORE planets by step 30 (threshold 13 vs 15)!")

print()
print("Expected V7 behavior:")
print("  - First move around step 13 (threshold 13)")
print("  - V6 first move around step 15 (threshold 15)")
print("  - V7 should have 2-3 planet advantage by step 30")
print("  - V7 should attack 25 targets per turn")
print("  - V7 should send 150% ships to top 5 targets")
