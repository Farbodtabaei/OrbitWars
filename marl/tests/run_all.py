"""Run every *_test.py in this directory as its own process.

    python tests/run_all.py            # all tests
    python tests/run_all.py capture    # only files whose name contains "capture"
"""
import os
import subprocess
import sys
import time
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent


def main():
    pattern = sys.argv[1] if len(sys.argv) > 1 else ""
    files = sorted(f for f in TESTS_DIR.glob("*_test.py") if pattern in f.name)
    env = {**os.environ, "WANDB_MODE": "disabled", "PYTHONIOENCODING": "utf-8"}

    failed = []
    for f in files:
        start = time.time()
        result = subprocess.run(
            [sys.executable, str(f)], cwd=TESTS_DIR.parent, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8",
        )
        ok = result.returncode == 0
        print(f"[{'PASS' if ok else 'FAIL'}] {f.name}  ({time.time() - start:.0f}s)", flush=True)
        if not ok:
            failed.append(f.name)
            print(result.stdout[-3000:])

    print(f"\n{len(files) - len(failed)}/{len(files)} test files passed")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
