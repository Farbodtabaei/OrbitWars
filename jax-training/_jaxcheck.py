import jax, jax.numpy as jnp
from jax import vmap, random
import numpy as np
import orbit_wars_jax as g
from jax_network import StrategicNetworkDualHead
from jax_policy import generate_actions_from_dual_network as netgen
from precise_expansion_agent import generate_actions_precise_expansion as precise
import jax.flatten_util as fu
net=StrategicNetworkDualHead(hidden_size=64, depth=2)
ref=net.init(random.PRNGKey(0), jnp.ones((1,20)))
flat,unravel=fu.ravel_pytree(ref)
w=np.load('/home/ftabaei/OrbitWars/weights/jax/old-weights/smart_best_vs_precise_63.npy')
params=unravel(jnp.array(w))
cfg=g.Configuration(num_agents=2, episodeSteps=500)
wins=0
for seed in [111,222,333,444,555]:
    s=g.init_game_state(seed,cfg)
    for t in range(500):
        a0=netgen(params,net,s,0); a1=precise(s,1)
        s,term,_=g.batch_step(jax.tree_util.tree_map(lambda x:x[None],s),jnp.stack([a0,a1])[None]); s=jax.tree_util.tree_map(lambda x:x[0],s)
        if bool(term[0]):break
    po=s.planets[:,1].astype(jnp.int32);pm=s.planet_mask
    p0=int(jnp.sum((po==0)&pm));p1=int(jnp.sum((po==1)&pm))
    won=float(jnp.sum(jnp.where((po==0)&pm,s.planets[:,5],0)))>float(jnp.sum(jnp.where((po==1)&pm,s.planets[:,5],0)))
    wins+=won
    print(f"seed {seed}: JAX-net={p0}pl precise={p1}pl  {'W' if won else 'L'}")
print(f"JAX 63% net vs precise: {wins}/5")
