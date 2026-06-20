"""
Test Gen 55 (2×64) submission bundle to verify it loads and runs correctly.
"""
import sys
sys.path.insert(0, 'submission')

import numpy as np
from network_numpy import load_network_from_file

print("="*80)
print("TESTING GEN 55 (2×64) SUBMISSION BUNDLE")
print("="*80)
print()

# Test 1: Load weights
print("[1/5] Loading Gen 55 weights...")
weights_path = 'submission/model_weights.npy'

try:
    checkpoint = np.load(weights_path, allow_pickle=True)
    print(f"  Checkpoint type: {type(checkpoint)}")
    print(f"  Checkpoint shape: {checkpoint.shape if hasattr(checkpoint, 'shape') else 'N/A'}")

    if isinstance(checkpoint, np.ndarray):
        if checkpoint.ndim == 1:
            param_count = len(checkpoint)
        elif checkpoint.ndim == 0:
            checkpoint_dict = checkpoint.item()
            if 'flat_params' in checkpoint_dict:
                param_count = len(checkpoint_dict['flat_params'])
            else:
                param_count = len(checkpoint)
        else:
            param_count = checkpoint.size

    print(f"  Parameter count: {param_count}")

    if param_count == 9730:
        print("  [SUCCESS] Correct parameter count for 2×64 architecture!")
    else:
        print(f"  [ERROR] Expected 9730 parameters, got {param_count}")
        sys.exit(1)
except Exception as e:
    print(f"  [ERROR] Failed to load weights: {e}")
    sys.exit(1)

print()

# Test 2: Load network with depth=1 (wrong!)
print("[2/5] Testing depth=1 (should fail)...")
try:
    network_wrong = load_network_from_file(weights_path, depth=1)
    print("  [ERROR] Should have failed with depth=1 but didn't!")
    # Try to use it
    test_input = np.random.randn(1, 20).astype(np.float32)
    scores, fracs = network_wrong.forward(test_input)
    print(f"  Scores: {scores}, Fracs: {fracs}")
    print("  [WARNING] depth=1 somehow worked - this might be wrong!")
except Exception as e:
    print(f"  [EXPECTED] depth=1 failed: {type(e).__name__}")
    print("  This is correct - Gen 55 needs depth=2!")

print()

# Test 3: Load network with depth=2 (correct!)
print("[3/5] Testing depth=2 (should work)...")
try:
    network = load_network_from_file(weights_path, depth=2)
    print(f"  [SUCCESS] Network loaded with depth=2")
    print(f"  Network class: {network.__class__.__name__}")
    print(f"  Hidden size: {network.hidden_size}")
    print(f"  Depth: {network.depth}")
except Exception as e:
    print(f"  [ERROR] Failed to load with depth=2: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# Test 4: Test inference
print("[4/5] Testing inference...")
try:
    # Create realistic test input (20 features)
    test_input = np.array([
        [0.5, -0.3, 0.1, 0.0, 0.2, -0.1, 0.4, 0.0, 0.3, 0.1,
         0.0, 0.2, 0.5, 0.3, 0.1, 0.0, 0.2, 0.4, 0.3, 0.1]
    ], dtype=np.float32)

    scores, fracs = network.forward(test_input)

    print(f"  Input shape: {test_input.shape}")
    print(f"  Output scores: {scores}")
    print(f"  Output fractions: {fracs}")

    # Validate outputs
    if np.isnan(scores).any() or np.isnan(fracs).any():
        print("  [ERROR] NaN in outputs!")
        sys.exit(1)

    if np.isinf(scores).any() or np.isinf(fracs).any():
        print("  [ERROR] Inf in outputs!")
        sys.exit(1)

    if not (0.1 <= fracs[0] <= 0.95):
        print(f"  [ERROR] Ship fraction out of range: {fracs[0]}")
        sys.exit(1)

    print("  [SUCCESS] Inference works correctly!")
except Exception as e:
    print(f"  [ERROR] Inference failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()

# Test 5: Batch inference
print("[5/5] Testing batch inference...")
try:
    batch_input = np.random.randn(10, 20).astype(np.float32) * 0.5
    scores, fracs = network.forward(batch_input)

    print(f"  Batch size: {batch_input.shape[0]}")
    print(f"  Output scores shape: {scores.shape}")
    print(f"  Output fractions shape: {fracs.shape}")
    print(f"  Score range: [{scores.min():.3f}, {scores.max():.3f}]")
    print(f"  Fraction range: [{fracs.min():.3f}, {fracs.max():.3f}]")

    if scores.shape != (10,) or fracs.shape != (10,):
        print(f"  [ERROR] Wrong output shapes!")
        sys.exit(1)

    if not all((0.1 <= f <= 0.95) for f in fracs):
        print(f"  [ERROR] Some fractions out of range!")
        sys.exit(1)

    print("  [SUCCESS] Batch inference works!")
except Exception as e:
    print(f"  [ERROR] Batch inference failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print()
print("="*80)
print("ALL TESTS PASSED!")
print("="*80)
print()
print("Summary:")
print(f"  - Gen 55 weights loaded: {param_count} parameters")
print(f"  - Architecture: 2×64 (depth=2)")
print(f"  - Inference working correctly")
print(f"  - Ready for Kaggle submission!")
print()
print("IMPORTANT: Make sure main.py calls load_network_from_file(weights_path, depth=2)")
print()
