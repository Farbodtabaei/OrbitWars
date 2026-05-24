r"""Build standalone viewer with latest replays.

This script:
1. Builds the official Kaggle visualizer as a standalone bundle
2. Copies the latest comparison replays to the bundle
3. Places the result in F:\OrbitWars\replays\viewer_standalone\

The standalone viewer uses the exact same renderer as http://localhost:5173
but works without any installation or server.
"""

import subprocess
import shutil
from pathlib import Path

# Paths
VISUALIZER_DIR = Path("F:/OrbitWars/kaggle-environments/kaggle_environments/envs/orbit_wars/visualizer/default")
DIST_DIR = VISUALIZER_DIR / "dist"
REPLAYS_DIR = Path("F:/OrbitWars/replays")
STANDALONE_DIR = REPLAYS_DIR / "viewer_standalone"

def build_visualizer():
    """Check if visualizer build exists."""
    print("Checking for existing build...")
    print(f"Build directory: {DIST_DIR}")

    # Check if dist exists
    if not DIST_DIR.exists():
        print(f"\n[INFO] Build not found. Running build now...")
        print("\nTo build manually, run:")
        print("-" * 80)
        print(f"cd {VISUALIZER_DIR}")
        print("npx pnpm@9.15.3 run build")
        print("-" * 80)

        # Try to build automatically using os.system
        import os
        original_dir = Path.cwd()
        try:
            os.chdir(VISUALIZER_DIR)
            result = os.system("npx pnpm@9.15.3 run build")
            os.chdir(original_dir)

            if result != 0 or not DIST_DIR.exists():
                print(f"\n[ERROR] Build failed or output not found")
                return False
        except Exception as e:
            print(f"\n[ERROR] Build failed: {e}")
            os.chdir(original_dir)
            return False

    print("[SUCCESS] Build found/completed")
    return True

def copy_dist_to_standalone():
    """Copy dist folder to standalone viewer directory."""
    print(f"\nCopying build to {STANDALONE_DIR}...")

    # Remove old standalone if it exists
    if STANDALONE_DIR.exists():
        shutil.rmtree(STANDALONE_DIR)

    # Copy dist to standalone
    shutil.copytree(DIST_DIR, STANDALONE_DIR)

    print("[SUCCESS] Copied to standalone directory")

def copy_latest_replays():
    """Copy latest comparison replays to standalone viewer."""
    print("\nCopying latest replays...")

    replays_to_copy = [
        "kaggle_replay.json",
        "jax_replay.json"
    ]

    for replay_file in replays_to_copy:
        src = REPLAYS_DIR / replay_file
        dst = STANDALONE_DIR / replay_file

        if src.exists():
            shutil.copy2(src, dst)
            size_mb = src.stat().st_size / (1024 * 1024)
            print(f"  Copied {replay_file} ({size_mb:.2f} MB)")
        else:
            print(f"  [WARN] {replay_file} not found, skipping")

    print("[SUCCESS] Replays updated")

def main():
    print("="*80)
    print("Building Standalone Viewer with Official Renderer")
    print("="*80)

    # Step 1: Build visualizer
    if not build_visualizer():
        print("\n[FAILED] Build process failed")
        return 1

    # Step 2: Copy dist to standalone
    copy_dist_to_standalone()

    # Step 3: Copy latest replays
    copy_latest_replays()

    print("\n" + "="*80)
    print("Standalone Viewer Ready!")
    print("="*80)
    print(f"\nOpen in browser: {STANDALONE_DIR / 'index.html'}")
    print("\nThe standalone viewer includes:")
    print("  - Official Kaggle renderer (same as http://localhost:5173)")
    print("  - Latest kaggle_replay.json")
    print("  - Latest jax_replay.json")
    print("  - No installation or server required!")
    print("="*80)

    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
