"""Graft the 20-feature 63%-vs-precise weights into a 24-feature network.

Only Dense_0/kernel changes shape (20,64)->(24,64); all other layers are identical.
We copy the 20 trained input-rows and ZERO-init the 4 new rows (for the 4 new defense/
holdability/reinforcement features, which are appended LAST in the feature array). A zero
row means the new feature contributes nothing initially -> the grafted 24-feature net
produces BIT-IDENTICAL actions to the original 63% net, so training resumes from that
proven policy and ES learns the new features' weights from zero (additive, not relearned).

Output: a flat 24-feature param vector saved as .npy, ready for train_selfplay --resume.
"""
import sys
import numpy as np
import jax, jax.numpy as jnp
from jax import random
import jax.flatten_util as fu
from jax_network import StrategicNetworkDualHead

SRC = '/home/ftabaei/OrbitWars/weights/jax/old-weights/smart_best_vs_precise_63.npy'
DST = '/home/ftabaei/OrbitWars/weights/jax/grafted_63_to_24feat.npy'

net = StrategicNetworkDualHead(hidden_size=64, depth=2)

# Reference pytrees to get unravel functions for both sizes.
p20 = net.init(random.PRNGKey(0), jnp.ones((1, 20)))
p24 = net.init(random.PRNGKey(0), jnp.ones((1, 24)))
flat20, unravel20 = fu.ravel_pytree(p20)
flat24, unravel24 = fu.ravel_pytree(p24)

# Load the trained 20-feature flat weights and structure them.
w20 = np.load(SRC, allow_pickle=True)
assert w20.size == flat20.size, f"src size {w20.size} != 20-feat {flat20.size}"
tree20 = unravel20(jnp.array(w20))

# Start the 24-feat tree as a copy of the fresh-init 24 tree (gives correct shapes),
# then OVERWRITE every leaf with the trained 20-feat leaf EXCEPT Dense_0/kernel.
def graft(path, leaf24):
    key = jax.tree_util.keystr(path)
    # find matching leaf in tree20
    leaf20 = {jax.tree_util.keystr(p): l for p, l in jax.tree_util.tree_leaves_with_path(tree20)}[key]
    if key.endswith("['Dense_0']['kernel']"):
        # shape (24,64): rows 0..19 = trained, rows 20..23 = ZERO (new features off)
        new = jnp.zeros_like(leaf24)          # (24,64)
        new = new.at[:20, :].set(leaf20)      # copy trained input weights
        return new
    else:
        # identical shape -> copy trained values verbatim
        assert leaf20.shape == leaf24.shape, f"shape mismatch at {key}: {leaf20.shape} vs {leaf24.shape}"
        return leaf20

grafted = jax.tree_util.tree_map_with_path(graft, p24)
flat_grafted, _ = fu.ravel_pytree(grafted)
np.save(DST, np.array(flat_grafted))
print(f"grafted 24-feat weights saved: {DST}  (size {flat_grafted.size})")

# --- VERIFY: grafted net must produce IDENTICAL actions to the original 63% net ---
# (because the 4 new feature rows are zero, their feature values can't change the output)
import orbit_wars_jax as g
from jax_policy import generate_actions_from_dual_network as netgen

# Build a 20-feat encoder net + a 24-feat encoder net and compare actions on real states.
# We rely on the fact that generate_actions uses encode_pair_features internally, which
# now emits 24 features; the grafted net ignores the 4 new ones (zero weights). To compare
# apples-to-apples we instead check: feeding the SAME 24-feature vector with new-rows-zeroed
# equals feeding the 20-feature vector to the original net at the first layer.
x24 = jnp.array(np.random.RandomState(0).randn(5, 24).astype('float32'))
x20 = x24[:, :20]
s20, f20 = net.apply(tree20, x20)
s24, f24 = net.apply(grafted, x24)
print("score match (zeroed new feats => identical):", bool(jnp.allclose(s20, s24, atol=1e-5)))
print("fraction match:", bool(jnp.allclose(f20, f24, atol=1e-5)))
print("max score diff:", float(jnp.max(jnp.abs(s20 - s24))))
