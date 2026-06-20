"""Generate a replay: Gen 110 network (P0) vs the NumPy precise-expansion agent (P1).

Validates submission-simple-agent/main.py end-to-end by driving it through a real
game via the JAX engine, then writes a Kaggle-format replay JSON.
"""
import sys, os, json
sys.path.insert(0, '..')          # jax-training root (engine, network, jax_policy)
sys.path.insert(0, '.')           # this folder (main.py, *_numpy.py)

import numpy as np
import jax.numpy as jnp
from jax import random
from jax.flatten_util import ravel_pytree

import orbit_wars_jax as game_jax
from jax_network import StrategicNetworkDualHead
from jax_policy import generate_actions_from_dual_network
import main as numpy_agent   # the submission agent

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 2024
MAX_STEPS = 500
MAXA = game_jax.MAX_ACTIONS_PER_PLAYER

# Load network
network = StrategicNetworkDualHead(hidden_size=64, depth=2)
pi = network.init(random.PRNGKey(0), jnp.ones((1, 20)))
_, unravel = ravel_pytree(pi)
flat = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'submission', 'model_weights.npy'), allow_pickle=True)
if flat.ndim == 0:
    flat = flat.item().get('flat_params', flat)
params = unravel(flat)


def state_to_obs(state, pid):
    pe = np.array(state.planets); pm = np.array(state.planet_mask)
    fe = np.array(state.fleets); fm = np.array(state.fleet_mask)
    ie = np.array(state.initial_planets)
    sw = lambda r: [float(r[0]), float(r[1]), float(r[3]), float(r[2]),
                    float(r[4]), float(r[5]), float(r[6])]
    return {
        'player': pid, 'step': int(state.step),
        'planets': [sw(pe[i]) for i in range(len(pm)) if pm[i]],
        'fleets': [sw(fe[i]) for i in range(len(fm)) if fm[i]],
        'initial_planets': [sw(ie[i]) for i in range(len(pm)) if pm[i]],
        'angular_velocity': float(state.angular_velocity),
        'comet_planet_ids': np.array(state.comet_planet_ids).flatten().tolist(),
    }


def numpy_actions_to_array(acts):
    arr = np.full((MAXA, 3), -1.0, dtype=np.float32)
    for i, a in enumerate(acts[:MAXA]):
        arr[i] = [a[0], a[1], a[2]]
    return jnp.array(arr)


cfg = game_jax.Configuration(episodeSteps=MAX_STEPS, num_agents=2, shipSpeed=6.0, cometSpeed=4.0)
state = game_jax.init_game_state(SEED, cfg)

states = [state]
all_actions = []
for step in range(MAX_STEPS):
    a0 = generate_actions_from_dual_network(params, network, state, 0)
    p1_acts = numpy_agent.agent(state_to_obs(state, 1), {})
    a1 = numpy_actions_to_array(p1_acts)
    actions = jnp.stack([a0, a1])
    all_actions.append(actions)
    state, term, _ = game_jax.step_game(state, actions, episode_seed=SEED)
    states.append(state)
    if bool(term):
        break

# Build Kaggle replay JSON
def export(state):
    pe = np.array(state.planets); pm = np.array(state.planet_mask)
    fe = np.array(state.fleets); fm = np.array(state.fleet_mask)
    planets = [[int(pe[i,0]), int(pe[i,1]), float(pe[i,2]), float(pe[i,3]),
                float(pe[i,4]), int(pe[i,5]), int(pe[i,6])] for i in range(len(pm)) if pm[i]]
    fleets = [[int(fe[i,0]), int(fe[i,1]), float(fe[i,2]), float(fe[i,3]),
               float(fe[i,4]), int(fe[i,5]), int(fe[i,6])] for i in range(len(fm)) if fm[i]]
    return planets, fleets

steps_json = []
for si, s in enumerate(states):
    planets, fleets = export(s)
    per_player = []
    for pid in range(2):
        if si == 0:
            alist = []
        else:
            aa = np.array(all_actions[si-1][pid])
            alist = [[int(aa[j,0]), float(aa[j,1]), int(aa[j,2])] for j in range(MAXA) if aa[j,0] >= 0]
        per_player.append({
            'action': alist, 'reward': 0, 'info': {},
            'observation': {'player': pid, 'step': si, 'planets': planets, 'fleets': fleets,
                            'angular_velocity': float(s.angular_velocity),
                            'initial_planets': planets, 'next_fleet_id': int(s.next_fleet_id),
                            'comets': [], 'comet_planet_ids': []},
            'status': 'ACTIVE',
        })
    steps_json.append(per_player)

replay = {
    'name': 'orbit_wars', 'statuses': ['ACTIVE','ACTIVE'], 'rewards': [0,0],
    'configuration': {'episodeSteps': MAX_STEPS, 'shipSpeed': 6.0, 'cometSpeed': 4.0, 'seed': SEED},
    'specification': {'action': {'type':'any'}, 'agents': 2, 'observation': {'type':'any'}, 'reward': {'type':'number'}},
    'steps': steps_json, 'info': {'seed': SEED, 'note': 'Gen110 (P0) vs numpy precise_expansion (P1)'},
}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'replays', 'training', f'numpy_precise_expansion_seed{SEED}.json')
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, 'w') as f:
    json.dump(replay, f, indent=2)

# Summary
def counts(s):
    pe = np.array(s.planets); pm = np.array(s.planet_mask)
    return {o: int(sum(1 for i in range(len(pm)) if pm[i] and int(pe[i,1])==o)) for o in (0,1,-1)}
c = counts(states[-1])
print(f'SEED {SEED}: steps={len(states)-1}  FINAL P0={c[0]} P1={c[1]} neutral={c[-1]}')
print(f'Saved: {out}')
