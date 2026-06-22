"""PPO stochastic policy for Orbit Wars (Option A: per-pair Bernoulli launch + Gaussian
ship-fraction), 2026-06-21.

The deterministic policy (jax_policy.generate_actions_from_dual_network) picks the top-K
pairs by score (argmax) and sizes each fleet by a clipped sigmoid fraction. PPO instead
needs a STOCHASTIC policy it can sample from and compute exact log-probs for, so it can do
the score-function gradient (logprob * advantage).

Action factorization (Option A):
  For each candidate (source, target) pair the network emits:
    - score      -> a LAUNCH LOGIT: P(launch this pair) = sigmoid(score)  [Bernoulli]
    - frac_mean  -> mean of the ship-FRACTION action; sampled from a Gaussian with a
                    learned global log-std, then squashed to (0.1, 0.95)
  A turn's action = the SET of launches sampled this way, applied under a per-source ship
  budget. To keep executed==sampled (so the stored log-prob matches what actually happened),
  launches are applied SEQUENTIALLY in descending score order, deducting ships per source;
  a launch whose source is already drained is recorded as "not launched" for log-prob too.

This module exposes:
  sample_actions(params, network, state, player_id, rng)
     -> engine_actions [MAX_ACTIONS,3], and a `record` dict with everything PPO needs:
        per-pair: launched(bool), frac_raw(pre-squash sample), launch_logit, frac_mean,
        plus the flat pair scores so log-probs can be recomputed during the PPO update.
  action_log_prob(...) / recompute under updated params is done in the trainer.

NOTE: angle is still computed by the deterministic interception solver - PPO does NOT
learn angles (the solver is exact). PPO learns WHICH pairs to launch and HOW MANY ships.
"""
import jax
import jax.numpy as jnp
from jax import vmap
import orbit_wars_jax as game_jax
from jax_policy import (
    swap_coordinates, calculate_interception_angle, is_source_planet_safe,
)
from jax_strategic_agent import encode_pair_features, get_fleet_arrivals_to_planet

MAX_ACTIONS = 20
MIN_SOURCE_SHIPS = 10.0
FRAC_LO, FRAC_HI = 0.1, 0.95


def compute_pair_grid(params, network, state, player_id):
    """Score every (source, target) pair. Returns per-pair launch_logit, frac_mean, value,
    plus the source/target planet indices and a validity mask. Mirrors the deterministic
    policy's enumeration so behavior transfers from the grafted weights.

    Returns dict of [MAX_PLANETS, MAX_PLANETS] arrays (sources x targets).
    """
    planets = vmap(swap_coordinates)(state.planets)
    initial_planets = vmap(swap_coordinates)(state.initial_planets)
    fleets = vmap(swap_coordinates)(state.fleets)
    planet_mask = state.planet_mask
    fleet_mask = state.fleet_mask
    NP = planets.shape[0]

    # global state features (same 4 as deterministic policy)
    step_norm = state.step.astype(jnp.float32) / state.episode_steps.astype(jnp.float32)
    time_remaining = 1.0 - step_norm
    def count_player_ships(pid):
        ps = jnp.sum(jnp.where((planets[:,1]==pid)&planet_mask, planets[:,5], 0))
        fs = jnp.sum(jnp.where((fleets[:,1]==pid)&fleet_mask, fleets[:,6], 0))
        return ps+fs
    all_ships = vmap(count_player_ships)(jnp.arange(4))
    my_ships = all_ships[player_id]
    enemy_ships = jnp.sum(all_ships) - my_ships
    leader_raw = jnp.argmax(all_ships)
    leader_id = jnp.where(all_ships[leader_raw] > my_ships*1.2, leader_raw, -1)
    global_state = jnp.array([time_remaining, my_ships/1000.0, enemy_ships/1000.0,
                              (my_ships-enemy_ships)/1000.0])

    comet_ids = state.comet_planet_ids.flatten()
    not_comet = vmap(lambda i: jnp.where(planet_mask[i], ~jnp.any(comet_ids==planets[i,0]), True))(jnp.arange(NP))
    suff = planets[:,5] >= MIN_SOURCE_SHIPS
    def safe(i):
        cand = planet_mask[i] & (planets[i,1]==player_id) & not_comet[i]
        return jnp.where(cand, is_source_planet_safe(planets[i], fleets, fleet_mask, player_id), False)
    safe_mask = vmap(safe)(jnp.arange(NP))
    valid_source = (planets[:,1]==player_id) & planet_mask & not_comet & suff & safe_mask
    src_idx = jnp.where(valid_source, size=NP, fill_value=-1)[0]
    tgt_mask = planet_mask & not_comet
    tgt_idx = jnp.where(tgt_mask, size=NP, fill_value=-1)[0]

    # precompute arrivals once
    def arrivals_for(pidx):
        valid = planet_mask[pidx]; planet = planets[pidx]
        ii = jnp.argmax(initial_planets[:,0]==planet[0])
        def do(_):
            return get_fleet_arrivals_to_planet(planet, initial_planets[ii], fleets, fleet_mask,
                                                player_id, state.angular_velocity, state.step, 50.0)
        def zero(_):
            nf=fleets.shape[0]; return (jnp.zeros(nf), jnp.zeros(nf), jnp.full(nf,999.0))
        return jax.lax.cond(valid, do, zero, operand=None)
    arr = vmap(arrivals_for)(jnp.arange(NP))

    def score_pair(si, ti):
        valid = (si>=0) & (ti>=0) & (si!=ti)
        source = planets[si]; target = planets[ti]
        sa = (arr[0][si], arr[1][si], arr[2][si])
        ta = (arr[0][ti], arr[1][ti], arr[2][ti])
        feats = encode_pair_features(source, target, global_state, player_id, state,
                                     leader_id, planets, planet_mask, sa, ta)
        logit, frac_mean, value = network.apply(params, feats[None,:])
        return (jnp.where(valid, logit[0], -1e9),
                jnp.where(valid, frac_mean[0], 0.5),
                jnp.where(valid, value[0], 0.0))
    grid = vmap(lambda s: vmap(lambda t: score_pair(s,t))(tgt_idx))(src_idx)
    launch_logits, frac_means, values = grid  # each [NP, NP]
    return {
        'launch_logits': launch_logits, 'frac_means': frac_means, 'values': values,
        'src_idx': src_idx, 'tgt_idx': tgt_idx,
        'planets': planets, 'initial_planets': initial_planets, 'planet_mask': planet_mask,
    }


def _frac_logstd(extra):
    """Global learned log-std for the ship-fraction Gaussian (state-independent).
    `extra` is a small dict of PPO-only params (kept separate from the flax network params
    so the network stays a pure StrategicNetworkActorCritic). Defaults to log(0.5)~-0.69."""
    return extra['frac_log_std']


def default_extra_params():
    """PPO-only learnable params not in the flax network: the global ship-fraction log-std."""
    return {'frac_log_std': jnp.array(-0.7, dtype=jnp.float32)}


def _atanh_clip(x, lo=-0.999, hi=0.999):
    return jnp.arctanh(jnp.clip(x, lo, hi))


# Ship-fraction is produced by squashing a Gaussian latent into (FRAC_LO, FRAC_HI):
#   u ~ Normal(mean_latent, std);  frac = FRAC_LO + (FRAC_HI-FRAC_LO)*sigmoid(u)
# We store the raw latent u in the trajectory so the exact Gaussian log-prob of u is
# reproducible during the PPO update (the squash is deterministic given u). frac_mean from
# the net is in (FRAC_LO,FRAC_HI); invert the squash to get the latent mean.
def _frac_mean_to_latent(frac_mean):
    z = (frac_mean - FRAC_LO) / (FRAC_HI - FRAC_LO)         # in (0,1)
    z = jnp.clip(z, 1e-4, 1 - 1e-4)
    return jnp.log(z / (1.0 - z))                            # logit = inverse sigmoid

def _latent_to_frac(u):
    return FRAC_LO + (FRAC_HI - FRAC_LO) * jax.nn.sigmoid(u)

def gaussian_logprob(x, mean, log_std):
    var = jnp.exp(2.0 * log_std)
    return -0.5 * (((x - mean) ** 2) / var + 2.0 * log_std + jnp.log(2.0 * jnp.pi))


def sample_actions(params, extra, network, state, player_id, rng):
    """Sample a turn's launches stochastically (Option A) and return:
       engine_actions [MAX_ACTIONS,3]  ([planet_id, angle, ships]; -1 rows = no-op)
       record: per-acted-slot data for the PPO update (flat, fixed size MAX_ACTIONS):
         pair_flat_idx, launched(0/1), frac_latent(u), launch_logit, frac_mean_latent,
         src_slot (index into src_idx, for budget grouping)
    Budget-aware: pairs are processed in descending launch-logit order; ships are deducted
    per source so executed==sampled. A pair whose source is drained is recorded launched=0.
    """
    grid = compute_pair_grid(params, network, state, player_id)
    NP = grid['launch_logits'].shape[0]
    logits = grid['launch_logits'].reshape(-1)     # [NP*NP]
    fmeans = grid['frac_means'].reshape(-1)
    src_of = jnp.repeat(jnp.arange(NP), NP)        # source-slot index per flat pair
    tgt_of = jnp.tile(jnp.arange(NP), NP)          # target-slot index per flat pair
    planets = grid['planets']; initial_planets = grid['initial_planets']
    planet_mask = grid['planet_mask']; src_idx = grid['src_idx']; tgt_idx = grid['tgt_idx']
    log_std = _frac_logstd(extra)

    # Consider only the top-MAX_ACTIONS pairs by logit (same budget as deterministic policy).
    order = jnp.argsort(-logits)[:MAX_ACTIONS]

    rng_b, rng_f = jax.random.split(rng)
    bern_u = jax.random.uniform(rng_b, (MAX_ACTIONS,))
    gauss_n = jax.random.normal(rng_f, (MAX_ACTIONS,))

    # carry: ships spent per SOURCE SLOT (length NP)
    def step(carry, k):
        spent = carry
        flat = order[k]
        si_slot = src_of[flat]; ti_slot = tgt_of[flat]
        si = src_idx[si_slot]; ti = tgt_idx[ti_slot]
        logit = logits[flat]; fmean = fmeans[flat]
        valid_pair = logit > -1e8

        # Bernoulli launch decision
        p_launch = jax.nn.sigmoid(logit)
        launch = (bern_u[k] < p_launch) & valid_pair

        # Gaussian ship-fraction (squashed)
        mean_latent = _frac_mean_to_latent(fmean)
        u = mean_latent + jnp.exp(log_std) * gauss_n[k]
        frac = _latent_to_frac(u)

        source = planets[si]; target = planets[ti]; itgt = initial_planets[ti]
        avail = source[5] - spent[si_slot]
        ships = jnp.floor(avail * frac)
        ships = jnp.minimum(ships, avail)
        can = launch & (ships >= 1.0) & (avail >= 1.0)
        ships_final = jnp.where(can, ships, 0.0)

        angle, angle_ok = calculate_interception_angle(
            source, target, itgt, ships_final, state.angular_velocity, state.step,
            initial_planets=initial_planets, planet_mask=planet_mask)
        emit = can & angle_ok & (ships_final >= 1.0)
        ships_emit = jnp.where(emit, ships_final, 0.0)
        new_spent = spent.at[si_slot].add(ships_emit)

        action = jnp.where(emit,
                           jnp.array([source[0], angle, ships_emit], dtype=jnp.float32),
                           jnp.array([-1.0,-1.0,-1.0], dtype=jnp.float32))
        rec = {
            'flat_idx': flat.astype(jnp.int32),
            'launched': emit.astype(jnp.float32),
            'frac_latent': u,
            'launch_logit': logit,
            'frac_mean_latent': mean_latent,
            'valid_pair': valid_pair.astype(jnp.float32),
        }
        return new_spent, (action, rec)

    spent0 = jnp.zeros(NP, dtype=jnp.float32)
    _, (actions, record) = jax.lax.scan(step, spent0, jnp.arange(MAX_ACTIONS))
    return actions, record


def logprob_entropy_from_grid(grid, extra, record):
    """Recompute, under (possibly updated) params, the log-prob and entropy of the SAME
    action stored in `record`. Used in the PPO update so we differentiate wrt params.

    Per acted slot: Bernoulli(launched | p=sigmoid(launch_logit)), and IF launched a
    squashed-Gaussian ship-fraction whose latent u=record['frac_latent'] has log-prob under
    Normal(mean_latent, std). launch_logit and mean_latent are recomputed from the CURRENT
    grid (param-dependent); the sampled outcomes (launched, u) are reused -> this is the
    log-prob of the action actually taken. Invalid-pair slots contribute 0 (masked).

    Returns (total_logprob [MAX_ACTIONS], entropy [MAX_ACTIONS]).
    """
    logits = grid['launch_logits'].reshape(-1)
    fmeans = grid['frac_means'].reshape(-1)
    log_std = _frac_logstd(extra)

    flat = record['flat_idx']
    launched = record['launched']
    u = record['frac_latent']
    valid = record['valid_pair']

    cur_logit_raw = logits[flat]
    # SANITIZE invalid-pair logits BEFORE the log/sigmoid math. Invalid pairs carry -1e9;
    # feeding that into softplus/sigmoid/log gives 0*inf = NaN in the GRADIENT even though
    # the value is later masked by `valid`. Replace invalid logits with 0 so all math is
    # finite, then mask the RESULT with `valid`. (cur_mean_latent is already finite since
    # frac_means defaults to 0.5 for invalid pairs.)
    is_valid = valid > 0.5
    cur_logit = jnp.where(is_valid, cur_logit_raw, 0.0)
    cur_mean_latent = _frac_mean_to_latent(jnp.where(is_valid, fmeans[flat], 0.5))

    # log sigmoid(logit) if launched else log(1-sigmoid(logit))  (softplus form: finite)
    logp_launch = -jax.nn.softplus(-cur_logit) * launched \
                  - jax.nn.softplus(cur_logit) * (1.0 - launched)
    logp_frac = gaussian_logprob(u, cur_mean_latent, log_std) * launched
    total_logp = (logp_launch + logp_frac) * valid

    p = jax.nn.sigmoid(cur_logit)
    bern_ent = -(p * jnp.log(p + 1e-8) + (1 - p) * jnp.log(1 - p + 1e-8))
    gauss_ent = 0.5 * (jnp.log(2.0 * jnp.pi * jnp.e) + 2.0 * log_std)
    ent = (bern_ent + gauss_ent * launched) * valid
    return total_logp, ent
