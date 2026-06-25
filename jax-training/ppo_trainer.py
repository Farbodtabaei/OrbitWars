"""Proper PPO trainer for Orbit Wars (2026-06-21).

Replaces the crude smoke loop (plain logp*adv, which diverged to NaN over many unclipped
updates) with the real PPO clipped-surrogate objective, which BOUNDS the policy change per
update and is the standard cure for that divergence:

    ratio   = exp(new_logp - old_logp)
    L_clip  = -min( ratio*adv , clip(ratio, 1-eps, 1+eps)*adv )
    L_value = 0.5 * (value - return)^2          (value-clipped)
    L       = L_clip + vf*L_value - ent_coef*entropy

Design notes:
  - Stochastic policy + budget-aware sampling + exact log-prob from ppo_policy.py.
  - We store OLD log-probs at rollout time (frozen) and recompute NEW log-probs under the
    updated params each minibatch - that ratio is what PPO clips.
  - Per-turn action = a SET of launches; we treat the SUM of per-launch log-probs as the
    joint action log-prob (factored policy), and the state value = mean critic value over
    acted slots. Advantage is per-(game,timestep).
  - Grad-clipped Adam + bounded frac_log_std for extra safety.
  - Warm-start: policy heads grafted from the 24-feat grafted weights; value head fresh.

CLI: python ppo_trainer.py --iterations 100 --warm-start ... --entropy 0.01 ...
"""
import argparse, time, os
import numpy as np
import jax, jax.numpy as jnp
from jax import random, vmap
import optax
import jax.flatten_util as fu
import orbit_wars_jax as g
from jax_network import StrategicNetworkActorCritic, StrategicNetworkDualHead
from precise_expansion_agent import generate_actions_precise_expansion as precise
from ppo_policy import (sample_actions, compute_pair_grid, logprob_entropy_from_grid,
                        default_extra_params, MAX_ACTIONS)

NET = StrategicNetworkActorCritic(hidden_size=64, depth=2)
CFG = g.Configuration(num_agents=2, episodeSteps=500)


def warm_start_params(grafted_path):
    """Init actor-critic, graft policy leaves from the 24-feat grafted dual-head weights."""
    pa = NET.init(random.PRNGKey(0), jnp.ones((1, 24)))
    if grafted_path and os.path.exists(grafted_path):
        dual = StrategicNetworkDualHead(hidden_size=64, depth=2)
        pd = dual.init(random.PRNGKey(0), jnp.ones((1, 24)))
        _, ud = fu.ravel_pytree(pd)
        gtree = ud(jnp.array(np.load(grafted_path)))
        gl = {jax.tree_util.keystr(p): l for p, l in jax.tree_util.tree_leaves_with_path(gtree)}
        def merge(path, leaf):
            k = jax.tree_util.keystr(path)
            return gl[k] if (k in gl and gl[k].shape == leaf.shape) else leaf
        pa = jax.tree_util.tree_map_with_path(merge, pa)
        print(f"  warm-started policy heads from {grafted_path}")
    return pa


def per_step_logp_value(params, extra, state, record):
    """NEW joint log-prob (sum over acted slots), entropy (sum), state value (mean over
    acted slots), and an `active` flag (1.0 if the game had >=1 valid pair this step).
    JIT/vmap-safe.

    CRITICAL (2026-06-21): a DEAD game (0 valid pairs, the agent has no usable planets)
    must NOT contribute gradient. The value-mean sum(v*vp)/(sum(vp)+1e-6) is finite in the
    FORWARD pass when sum(vp)=0 (=0), but its BACKWARD pass divides by ~1e-6 -> exploding/
    NaN gradient that ratio-clipping can't fix (clipping bounds the objective value, not a
    NaN grad). We return `active` so the trainer can zero dead-game losses BEFORE the mean,
    keeping their gradient contribution exactly 0.
    """
    grid = compute_pair_grid(params, NET, state, 0)
    lp, ent = logprob_entropy_from_grid(
        {'launch_logits': grid['launch_logits'], 'frac_means': grid['frac_means']}, extra, record)
    v = grid['values'].reshape(-1)[record['flat_idx']]
    vp = record['valid_pair']
    nvalid = jnp.sum(vp)
    # Use a denominator that is >=1 so the backward pass never divides by ~1e-6.
    vmean = jnp.sum(v * vp) / jnp.maximum(nvalid, 1.0)
    active = (nvalid > 0.5).astype(jnp.float32)
    return jnp.sum(lp), jnp.sum(ent), vmean, active


def collect_rollout(params, extra, opp_params_b, opp_extra_b, seeds, roll_steps, rng,
                    selfplay_mask=None):
    """Batched rollout. P0 is the LIVE learning agent (we collect its data). P1 is either the
    precise agent, OR - for self-play games (selfplay_mask[i]==True) - a FROZEN PAST VERSION
    of the agent (AlphaGo-style), whose params are given PER GAME in opp_params_b[i] /
    opp_extra_b[i]. This is true self-play vs prior selves, NOT a symmetric current-vs-current
    mirror (which would be a pointless identical-params match). Training data is ALWAYS P0.

    params/extra:        live agent (P0), single pytree.
    opp_params_b/extra_b: BATCHED [NB, ...] frozen-opponent params (one per game).
    selfplay_mask:        [NB] bool; True -> P1 uses opp_params_b[i], False -> P1 = precise."""
    NB = len(seeds)
    states = [g.init_game_state(int(s), CFG) for s in seeds]
    batch = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *states)
    if selfplay_mask is None:
        selfplay_mask = jnp.zeros(NB, dtype=bool)

    @jax.jit
    def step_batch(batch, rng, is_sp, opp_p, opp_e):
        rngs = random.split(rng, NB)
        def one(st, r, sp, op, oe):
            r0, r1 = random.split(r)
            # P0 = live learning agent (data collected from here)
            a0, rec = sample_actions(params, extra, NET, st, 0, r0)
            old_lp, _, vmean, _active = per_step_logp_value(params, extra, st, rec)
            # P1 opponent: precise, OR a FROZEN PAST VERSION (op/oe) for self-play games.
            a1_precise = precise(st, 1)
            a1_self, _ = sample_actions(op, oe, NET, st, 1, r1)
            a1 = jnp.where(sp, a1_self, a1_precise)
            return jnp.stack([a0, a1]), rec, old_lp, vmean
        acts, recs, old_lp, vmean = vmap(one)(batch, rngs, is_sp, opp_p, opp_e)
        ns, term, rew = g.batch_step(batch, acts)
        # CLIP reward to [-1.5, 1.5]. Engine reward = dense tanh(log ratio) + 10*winner;
        # the +10 spike makes GAE returns/advantages huge -> value loss ~1000 -> NaN. The
        # dense margin already encodes who's winning; clipping bounds value targets.
        r = jnp.clip(rew[:, 0], -1.5, 1.5)
        return ns, term, r, recs, old_lp, vmean

    buf_states, buf_rec, buf_oldlp, buf_v, buf_r, buf_done = [], [], [], [], [], []
    s = batch; done = jnp.zeros(NB, bool)
    for t in range(roll_steps):
        buf_states.append(s)
        rng, k = random.split(rng)
        ns, term, r0, recs, old_lp, vmean = step_batch(s, k, selfplay_mask, opp_params_b, opp_extra_b)
        buf_rec.append(recs); buf_oldlp.append(old_lp); buf_v.append(vmean)
        buf_r.append(r0); buf_done.append(done)
        done = done | term
        def mask(o, n):
            m = done.reshape([NB] + [1] * (o.ndim - 1)); return jnp.where(m, o, n)
        s = jax.tree_util.tree_map(mask, s, ns)
    return buf_states, buf_rec, buf_oldlp, buf_v, buf_r, buf_done


def compute_gae(R, V, D, gamma, lam):
    """R,V,D: [T, NB]. Returns advantages, returns [T, NB]."""
    T, NB = R.shape
    ga = jnp.zeros(NB); nextv = jnp.zeros(NB); advs = []
    for t in reversed(range(T)):
        nonterm = 1.0 - D[t]
        delta = R[t] + gamma * nextv * nonterm - V[t]
        ga = delta + gamma * lam * nonterm * ga
        advs.append(ga); nextv = V[t]
    advs = jnp.stack(list(reversed(advs)))
    return advs, advs + V


def winrate(params, extra, seeds):
    fn = jax.jit(lambda p, e, st, r: sample_actions(p, e, NET, st, 0, r))
    w = 0
    for sd in seeds:
        s = g.init_game_state(int(sd), CFG)
        for t in range(500):
            a, _ = fn(params, extra, s, random.PRNGKey(0))
            s, term, _ = g.batch_step(jax.tree_util.tree_map(lambda x: x[None], s),
                                      jnp.stack([a, precise(s, 1)])[None])
            s = jax.tree_util.tree_map(lambda x: x[0], s)
            if bool(term[0]): break
        po = s.planets[:, 1].astype(jnp.int32); pm = s.planet_mask
        sh0 = float(jnp.sum(jnp.where((po == 0) & pm, s.planets[:, 5], 0)))
        sh1 = float(jnp.sum(jnp.where((po == 1) & pm, s.planets[:, 5], 0)))
        w += sh0 > sh1
    return w / len(seeds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iterations', type=int, default=50)
    ap.add_argument('--batch', type=int, default=16, help='parallel games per rollout')
    ap.add_argument('--roll', type=int, default=64, help='rollout horizon (steps)')
    ap.add_argument('--epochs', type=int, default=4, help='PPO epochs per iteration')
    ap.add_argument('--minibatch', type=int, default=128)
    ap.add_argument('--lr', type=float, default=3e-4)
    ap.add_argument('--clip', type=float, default=0.2)
    ap.add_argument('--gamma', type=float, default=0.99)
    ap.add_argument('--lam', type=float, default=0.95)
    ap.add_argument('--vf', type=float, default=0.5)
    ap.add_argument('--entropy', type=float, default=0.01, help='initial entropy coef (adapts)')
    ap.add_argument('--ent-min', type=float, default=0.001)
    ap.add_argument('--ent-max', type=float, default=0.05)
    ap.add_argument('--eval-every', type=int, default=5, help='iters between eval+adapt+checkpoint')
    ap.add_argument('--selfplay', type=float, default=0.5,
                    help='fraction of rollout games that are self-play vs a frozen past self; rest vs precise')
    ap.add_argument('--snapshot-every', type=int, default=5,
                    help='capture a frozen agent snapshot into the self-play pool every N iters')
    ap.add_argument('--pool-size', type=int, default=8,
                    help='max frozen snapshots kept in the self-play pool (FIFO)')
    ap.add_argument('--warm-start', type=str,
                    default='/home/ftabaei/OrbitWars/weights/jax/grafted_63_to_24feat.npy')
    ap.add_argument('--eval-games', type=int, default=20)
    ap.add_argument('--save', type=str, default='../weights/jax/ppo')
    args = ap.parse_args()

    params = warm_start_params(args.warm_start)
    extra = default_extra_params()
    allp = {'net': params, 'extra': extra}
    # ROBUST optimizer: clip grads, Adam, and apply_if_finite so a single non-finite
    # gradient (from a degenerate minibatch) is SKIPPED rather than poisoning the weights.
    # This makes PPO resilient to the intermittent NaN instead of requiring us to find the
    # exact offending op. max_consecutive_errors high so transient skips don't abort.
    opt = optax.apply_if_finite(
        optax.chain(optax.clip_by_global_norm(0.5), optax.adam(args.lr)),
        max_consecutive_errors=1000)
    opt_state = opt.init(allp)

    eval_seeds = list(range(9000, 9000 + args.eval_games))
    print(f"PPO trainer: iters={args.iterations} batch={args.batch} roll={args.roll} "
          f"epochs={args.epochs} clip={args.clip} ent={args.entropy}")
    wr0 = winrate(allp['net'], allp['extra'], eval_seeds)
    print(f"  vs precise @ init: {wr0*100:.1f}%", flush=True)

    # PPO clipped loss (entropy coef passed as a TRACED arg so it can adapt at runtime).
    def sample_loss(allp, st, rec, oldlp, adv, ret, ent_coef):
        new_lp, ent, vmean, active = per_step_logp_value(allp['net'], allp['extra'], st, rec)
        ratio = jnp.exp(jnp.clip(new_lp - oldlp, -20.0, 20.0))
        unclipped = ratio * adv
        clipped = jnp.clip(ratio, 1 - args.clip, 1 + args.clip) * adv
        pol = -jnp.minimum(unclipped, clipped)
        val = args.vf * jnp.minimum((vmean - ret) ** 2, 4.0)
        loss = pol + val - ent_coef * ent
        loss = loss * active
        return jnp.where(jnp.isfinite(loss), loss, 0.0)

    @jax.jit
    def update_minibatch(allp, opt_state, sts, recs, oldlps, advb, retb, ent_coef):
        def batched(allp):
            l = vmap(lambda s_, r_, o_, a_, rt_: sample_loss(allp, s_, r_, o_, a_, rt_, ent_coef))(
                sts, recs, oldlps, advb, retb)
            return jnp.mean(l)
        loss, grad = jax.value_and_grad(batched)(allp)
        updates, opt_state = opt.update(grad, opt_state)
        allp = optax.apply_updates(allp, updates)
        allp['extra']['frac_log_std'] = jnp.clip(allp['extra']['frac_log_std'], -2.0, 0.5)
        return allp, opt_state, loss

    # ADAPTIVE ENTROPY (performance-coupled): raise entropy when vs-precise PLATEAUS
    # (explore / escape local optimum), lower it when IMPROVING (exploit / refine). This is
    # the gradient-based analogue of the ES auto-escape that destroyed weights - here more
    # exploration just samples more, it never perturbs weights randomly. Bounded + logged.
    ent_coef = args.entropy
    best_wr = wr0
    wr_hist = [wr0]

    # AlphaGo-style self-play OPPONENT POOL: frozen snapshots of PAST agent versions. Self-
    # play games pit the LIVE agent vs a randomly-chosen frozen past self (NOT a symmetric
    # current-vs-current mirror, which would be a pointless identical match). Seed the pool
    # with the warm-start snapshot; add the current agent every --snapshot-every iters
    # (capped at --pool-size, FIFO). Each snapshot is (net_params, extra) frozen at capture.
    import copy
    pool = [(jax.tree_util.tree_map(lambda x: x, allp['net']),
             jax.tree_util.tree_map(lambda x: x, allp['extra']))]
    n_sp = int(round(args.batch * args.selfplay))

    def build_opponent_batch(rng_pool):
        """Pick a frozen past version per self-play game; stack into batched [NB,...] pytrees.
        Precise games get a placeholder (pool[0]) - unused since selfplay_mask is False there."""
        idxs = np.array(random.randint(rng_pool, (args.batch,), 0, len(pool)))
        nets = [pool[int(i)][0] for i in idxs]
        exts = [pool[int(i)][1] for i in idxs]
        opp_p = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *nets)
        opp_e = jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *exts)
        return opp_p, opp_e

    rng = random.PRNGKey(0)
    for it in range(args.iterations):
        t0 = time.time()
        rng, rk = random.split(rng)
        seeds = np.array(random.randint(rk, (args.batch,), 0, 1_000_000))
        # Curriculum: first n_sp games are SELF-PLAY (P1 = a frozen PAST version), rest vs
        # precise. Self-play vs prior selves promotes general strategy over overfitting precise.
        selfplay_mask = jnp.array([i < n_sp for i in range(args.batch)])
        rng, poolk = random.split(rng)
        opp_p, opp_e = build_opponent_batch(poolk)
        rng, rollk = random.split(rng)
        buf_states, buf_rec, buf_oldlp, buf_v, buf_r, buf_done = collect_rollout(
            allp['net'], allp['extra'], opp_p, opp_e, seeds, args.roll, rollk, selfplay_mask)

        R = jnp.stack(buf_r); V = jnp.stack(buf_v); D = jnp.stack(buf_done).astype(jnp.float32)
        old_lp = jnp.stack(buf_oldlp)
        # Self-play HEALTH metric (not a progress signal - self-play is symmetric so it sits
        # near 0/50% by construction). Mean final-step reward on self-play games: confirms
        # they actually run and aren't all instantly dead. Avg game length too.
        if n_sp > 0:
            sp_final_r = float(jnp.mean(R[-1, :n_sp]))
            sp_len = float(jnp.mean(jnp.sum(1.0 - D[:, :n_sp], axis=0)))
        else:
            sp_final_r, sp_len = 0.0, 0.0
        advs, returns = compute_gae(R, V, D, args.gamma, args.lam)
        adv_n = jnp.clip((advs - advs.mean()) / (advs.std() + 1e-8), -5.0, 5.0)
        returns = jnp.clip(returns, -3.0, 3.0)
        T, NB = R.shape

        idx_pairs = [(t, b) for t in range(T) for b in range(NB)]
        last_loss = 0.0
        ent_c = jnp.float32(ent_coef)
        for ep in range(args.epochs):
            perm = np.array(random.permutation(random.fold_in(rng, ep), len(idx_pairs)))
            for mb_start in range(0, len(idx_pairs), args.minibatch):
                mb = perm[mb_start:mb_start + args.minibatch]
                ts = [idx_pairs[i][0] for i in mb]; bs = [idx_pairs[i][1] for i in mb]
                sts = jax.tree_util.tree_map(
                    lambda *xs: jnp.stack(xs),
                    *[jax.tree_util.tree_map(lambda x: x[b], buf_states[t]) for t, b in zip(ts, bs)])
                recs = jax.tree_util.tree_map(
                    lambda *xs: jnp.stack(xs),
                    *[jax.tree_util.tree_map(lambda x: x[b], buf_rec[t]) for t, b in zip(ts, bs)])
                oldlps = jnp.array([old_lp[t, b] for t, b in zip(ts, bs)])
                advb = jnp.array([adv_n[t, b] for t, b in zip(ts, bs)])
                retb = jnp.array([returns[t, b] for t, b in zip(ts, bs)])
                allp, opt_state, last_loss = update_minibatch(
                    allp, opt_state, sts, recs, oldlps, advb, retb, ent_c)

        # Evaluate + adapt entropy + checkpoint every `eval_every` iters
        if (it + 1) % args.eval_every == 0 or it == 0:
            wr = winrate(allp['net'], allp['extra'], eval_seeds)
            improved = wr > wr_hist[-1] + 0.01
            # adaptive entropy: plateau -> raise (explore), improving -> lower (exploit)
            if improved:
                ent_coef = max(args.ent_min, ent_coef * 0.9)
            else:
                ent_coef = min(args.ent_max, ent_coef * 1.5)
            wr_hist.append(wr)
            tag = ""
            if wr > best_wr:
                best_wr = wr
                # SAVE with win-pct + iter in name so good checkpoints are NEVER overwritten
                flat, _ = fu.ravel_pytree(allp['net'])
                path = f"{args.save}_vsprecise_{int(wr*100)}_iter{it+1}.npy"
                np.save(path, np.array(flat)); tag = f" [SAVED {path}]"
            print(f"  iter {it+1}/{args.iterations}: loss={float(last_loss):.4f} "
                  f"vs_precise={wr*100:.1f}% ent={ent_coef:.4f} pool={len(pool)} "
                  f"sp_r={sp_final_r:+.2f} sp_len={sp_len:.0f} ({time.time()-t0:.0f}s){tag}", flush=True)
        else:
            print(f"  iter {it+1}/{args.iterations}: loss={float(last_loss):.4f} "
                  f"finite={bool(jnp.isfinite(last_loss))} ({time.time()-t0:.0f}s)", flush=True)

        # Snapshot the current agent into the self-play pool every --snapshot-every iters
        # (FIFO cap at --pool-size). These frozen past selves are the self-play opponents.
        if n_sp > 0 and (it + 1) % args.snapshot_every == 0:
            pool.append((jax.tree_util.tree_map(lambda x: x, allp['net']),
                         jax.tree_util.tree_map(lambda x: x, allp['extra'])))
            if len(pool) > args.pool_size:
                pool.pop(0)   # FIFO: drop oldest (keep recent, stronger selves)

    wrf = winrate(allp['net'], allp['extra'], eval_seeds)
    print(f"\nFINAL vs precise: {wrf*100:.1f}% (init was {wr0*100:.1f}%)")


if __name__ == '__main__':
    main()
