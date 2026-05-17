"""
Test the submission package locally before uploading
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent

# Import the submission agent
sys.path.insert(0, os.path.dirname(__file__))
from main import agent


def test_submission():
    """Test submission agent works correctly"""
    print("="*80)
    print("TESTING SUBMISSION PACKAGE")
    print("="*80)
    print()

    # Test 1: Agent can be imported
    print("OK Agent imported successfully")
    print()

    # Test 2: Agent can make moves
    print("Testing basic functionality...")
    env = make('orbit_wars', debug=False)
    result = env.run([agent, starter_agent])

    moves_made = sum(1 for step in result if step[0]['action'])
    print(f"  Agent made {moves_made} moves")

    final_step = result[-1]
    won = final_step[0]['reward'] > final_step[1]['reward']
    print(f"  Result: {'WIN' if won else 'LOSS'}")
    print()

    # Test 3: Win rate vs starter_agent (using validation seeds)
    print("Testing win rate vs starter_agent (5 games)...")
    wins = 0
    validation_seeds = [42, 123, 456, 789, 1000]
    for seed in validation_seeds:
        env = make('orbit_wars', configuration={'seed': seed}, debug=False)
        result = env.run([agent, starter_agent])
        final_step = result[-1]
        if final_step[0]['reward'] > final_step[1]['reward']:
            wins += 1
        print(f"  Seed {seed}: {'WIN' if final_step[0]['reward'] > final_step[1]['reward'] else 'LOSS'}")

    win_rate = wins / 5
    print(f"  Win rate: {wins}/5 ({win_rate*100:.1f}%)")
    print()

    # Test 4: Check file sizes
    main_size = os.path.getsize('main.py') / 1024
    weights_size = os.path.getsize('strategic_best.pth') / 1024
    tar_size = os.path.getsize('submission.tar.gz') / 1024

    print("File sizes:")
    print(f"  main.py:            {main_size:.1f} KB")
    print(f"  strategic_best.pth: {weights_size:.1f} KB")
    print(f"  submission.tar.gz:  {tar_size:.1f} KB")
    print()

    # Summary
    print("="*80)
    if win_rate >= 0.6:
        print("OK SUBMISSION READY!")
        print(f"  Agent achieves {win_rate*100:.1f}% win rate vs starter_agent")
        print()
        print("To submit:")
        print('  kaggle competitions submit orbit-wars -f submission.tar.gz -m "Strategic NN Agent v1"')
    else:
        print("WARNING WARNING: Win rate below 60%")
        print("  Wait for training to finish and regenerate submission")
    print("="*80)


if __name__ == "__main__":
    test_submission()
