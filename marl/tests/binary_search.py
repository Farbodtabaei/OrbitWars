import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

"""
Same binary-search structure as before, but now prints the FULL traceback
on failure instead of just the exception type — we need the actual
file/line to know which array is causing the OOM, since the allocator-level
message alone doesn't tell us that.
"""

import os
os.environ["JAX_TRACEBACK_FILTERING"] = "off"

import traceback
import jax
from training.train import reset_one_env

CANDIDATES = [48, 64, 128, 256, 512]  # re-test 8 (previously known-good) too, to check whether
                        # this TypeError is a NEW regression affecting even
                        # small env counts, or specific to something at 48


def try_reset(num_envs):
    try:
        rng = jax.random.PRNGKey(0)
        env_rngs = jax.random.split(rng, num_envs)
        states = jax.vmap(reset_one_env)(env_rngs)
        jax.block_until_ready(states)
        return True
    except Exception as e:
        print(f"    FAILED: {type(e).__name__}: {e}")
        print("    --- FULL TRACEBACK ---")
        traceback.print_exc()
        print("    --- END TRACEBACK ---")
        return False


if __name__ == "__main__":
    print("Backend:", jax.default_backend())
    for n in CANDIDATES:
        print(f"Trying NUM_ENVS={n}...")
        ok = try_reset(n)
        print(f"  {'OK' if ok else 'FAILED'}")