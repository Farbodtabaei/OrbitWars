"""
ACTION-SPACE REACHABILITY DIAGNOSTIC (offline, no training)

Purpose: test the hypothesis that the MARL agent's plateau + persistent
double-targeting are caused by the ACTION MASK, not by credit assignment.

The three code facts under test:
  1. mappo.compute_ship_action_mask: HALF/ALL are legal ONLY on own planets, so
     the only legal action toward an enemy/neutral target is CAPTURE.
  2. rollout.compute_capture_legal_mask: CAPTURE is legal only under SOLO
     sufficiency (src_ships >= floor(tgt_ships + 1)).
  3. rollout.projected_capture_ships: CAPTURE sends the FULL solo requirement.

If (1)+(2) bind often, a coordinated multi-planet assault is structurally
illegal and the agent is forced to WAIT / hoard. If (3) combines with several
planets picking the same target, overkill is MANDATORY (each sends the full
`needed`), which puts a hard floor under double_target_frac that no credit
assignment scheme can lower.

Runs a saved checkpoint forward through full episodes and reports, bucketed by
game phase (so the late-game stall is visible):

  ATTACK REACHABILITY
    no_attack_planet_frac   frac of ACTIVE planets with zero legal CAPTURE
    no_attack_player_frac   frac of player-steps with zero legal CAPTURE anywhere
    forced_wait_frac        frac of ACTIVE planets where EVERY visible candidate
                            offers no legal action at all (WAIT is the only move)
    enemy_unreachable_frac  frac of live ENEMY planets that NO single owned
                            planet can solo-capture -> needs a joint assault
                            that the mask forbids
    neutral_unreachable_frac same, for live NEUTRAL planets

  MANDATORY-OVERKILL POTENTIAL
    multi_solo_target_frac  frac of live non-owned planets that 2+ owned planets
                            could each solo-capture (any two picking it => ~2x
                            overkill by construction)
    mean_capture_pileup     mean number of simultaneous CAPTURE launches per
                            contested target (~= the overkill multiple, since
                            each launcher sends the full `needed`)
    capture_pileup_frac     frac of CAPTURE launches that are redundant pile-ons

  FORCE-CONCENTRATION PRESSURE
    max_own_ships           largest garrison the player holds
    max_enemy_ships         largest enemy garrison
    ships_ratio             max_own / max_enemy (must exceed ~1 to attack at all)

Usage (from the repo root, inside the container or WSL):
    python3 marl/tests/action_space_diagnostic.py
    python3 marl/tests/action_space_diagnostic.py --checkpoint checkpoints/checkpoint_000399.pkl
    python3 marl/tests/action_space_diagnostic.py --envs 8 --steps 500 --greedy
"""
import argparse
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp

from engine.orbit_wars_jax import init_game_state_jax, step_game
from features.vision import select_visible_targets_all_sources
from models.policy_network import ActorCritic, TRUNK_HIDDEN
from physics.forecast import run_discounted_forecast
from training.reward import is_elimination_terminal
from training.rollout import act_for_player
from training.config import (
    MAX_AGENTS, MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES, SHIP_ACTION_CAPTURE,
)

NUM_AGENTS_PER_GAME = 2
EPISODE_STEPS = 500
COMET_SPEED = 4.0
NUM_PHASE_BUCKETS = 5

# Stats that are ratios of two accumulated sums: name -> (numerator, denominator)
RATIO_STATS = [
    ("no_attack_planet_frac", "n_no_attack_planets", "n_active_planets"),
    ("no_attack_player_frac", "n_no_attack_players", "n_active_players"),
    ("forced_wait_frac", "n_forced_wait_planets", "n_active_planets"),
    ("enemy_unreachable_frac", "n_enemy_unreachable", "n_enemy_planets"),
    ("neutral_unreachable_frac", "n_neutral_unreachable", "n_neutral_planets"),
    ("multi_solo_target_frac", "n_multi_solo_targets", "n_nonowned_planets"),
    ("capture_pileup_frac", "capture_pileup_extra", "n_capture_launches"),
    ("mean_capture_pileup", "n_capture_launches", "n_contested_targets"),
    ("max_own_ships", "sum_max_own_ships", "n_active_players"),
    ("max_enemy_ships", "sum_max_enemy_ships", "n_active_players"),
    ("ships_ratio", "sum_max_own_ships", "sum_max_enemy_ships"),
]


def reset_one_env(rng):
    return init_game_state_jax(rng, NUM_AGENTS_PER_GAME, EPISODE_STEPS, COMET_SPEED)


def build_model_and_params(rng):
    """Mirrors train.build_model_and_params (kept local so this script never
    imports train.py, which pulls in wandb)."""
    model = ActorCritic()
    h = TRUNK_HIDDEN[-1]
    params = model.init(
        rng,
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_FEATURES)),
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool),
        jnp.zeros((MAX_PLANETS, MAX_VISIBLE_TARGETS), dtype=bool),
        jnp.zeros((2 * NUM_FEATURES,)),
        jnp.zeros((MAX_PLANETS, 2 * h)),
        jnp.zeros((MAX_PLANETS,), dtype=bool),
        jnp.zeros((MAX_PLANETS,), dtype=bool),
        jnp.zeros((MAX_PLANETS,), dtype=jnp.int32),
        jnp.zeros((MAX_PLANETS,), dtype=jnp.int32),
        method=model.init_all,
    )
    return model, params


def _pileup_counts(target_idx, launched):
    """c[i] = how many of THIS player's `launched` planets aimed at planet i's
    target (i itself included, so c >= 1 for launchers, 0 otherwise). Same
    scatter-free trick as training/metrics.compute_double_targeting."""
    same = (target_idx[:, None] == target_idx[None, :]) & launched[:, None] & launched[None, :]
    return jnp.sum(same.astype(jnp.float32), axis=1)


def diagnose_player(state, self_player, transition_data, candidate_indices, candidate_mask):
    """All action-space statistics for ONE player at ONE state. Returns a dict
    of float32 scalars that are summed across envs/steps by the caller."""
    planets = state.planets
    owner = planets[:, 1]
    ships = planets[:, 5]
    live = state.planet_mask

    self_f = self_player.astype(jnp.float32)
    is_mine = (owner == self_f) & live
    is_neutral = (owner < -0.5) & live
    is_enemy = (~is_mine) & (~is_neutral) & live
    is_nonowned = (~is_mine) & live

    active = transition_data["is_active_agent"]          # (P,)
    capture_legal = transition_data["capture_legal_mask"]  # (P, T)

    n_active_planets = jnp.sum(active.astype(jnp.float32))
    player_active = jnp.any(active).astype(jnp.float32)

    # --- attack reachability ---
    can_attack = jnp.any(capture_legal, axis=1) & active
    n_no_attack_planets = jnp.sum((active & ~can_attack).astype(jnp.float32))
    n_no_attack_players = player_active * (1.0 - jnp.any(can_attack).astype(jnp.float32))

    # A (source, candidate) pair offers SOME legal non-WAIT action iff the target
    # is mine (HALF/ALL transfer) or capture is legal. Mirrors
    # mappo.compute_ship_action_mask exactly.
    tgt_is_mine = is_mine[candidate_indices]              # (P, T)
    pair_has_action = (tgt_is_mine | capture_legal) & candidate_mask
    forced_wait = active & ~jnp.any(pair_has_action, axis=1)
    n_forced_wait_planets = jnp.sum(forced_wait.astype(jnp.float32))

    # --- solo-capturability of every live planet by any single owned planet ---
    # needed[j] = floor(ships[j] + 1) is exactly compute_capture_legal_mask's gate.
    needed = jnp.floor(ships + 1.0)                        # (P,)
    # solo_count[j] = number of owned planets that could legally solo-capture j.
    solo_count = jnp.sum(
        (is_mine[:, None] & (ships[:, None] >= needed[None, :])).astype(jnp.float32), axis=0
    )                                                      # (P,)

    n_enemy_planets = jnp.sum(is_enemy.astype(jnp.float32))
    n_enemy_unreachable = jnp.sum((is_enemy & (solo_count < 0.5)).astype(jnp.float32))
    n_neutral_planets = jnp.sum(is_neutral.astype(jnp.float32))
    n_neutral_unreachable = jnp.sum((is_neutral & (solo_count < 0.5)).astype(jnp.float32))
    n_nonowned_planets = jnp.sum(is_nonowned.astype(jnp.float32))
    n_multi_solo_targets = jnp.sum((is_nonowned & (solo_count >= 2.0)).astype(jnp.float32))

    # --- actual CAPTURE pile-ups this step ---
    capture_launch = transition_data["can_launch"] & (
        transition_data["ship_action"] == SHIP_ACTION_CAPTURE
    )
    c = _pileup_counts(transition_data["sampled_target_idx"], capture_launch)
    n_capture_launches = jnp.sum(capture_launch.astype(jnp.float32))
    # sum(1/c) over launchers counts each contested target exactly once.
    n_contested_targets = jnp.sum(
        jnp.where(capture_launch, 1.0 / jnp.maximum(c, 1.0), 0.0)
    )
    capture_pileup_extra = jnp.sum(
        jnp.where(capture_launch, 1.0 - 1.0 / jnp.maximum(c, 1.0), 0.0)
    )

    # --- force-concentration pressure ---
    max_own_ships = jnp.max(jnp.where(is_mine, ships, 0.0))
    max_enemy_ships = jnp.max(jnp.where(is_enemy, ships, 0.0))

    return {
        "n_active_planets": n_active_planets,
        "n_active_players": player_active,
        "n_no_attack_planets": n_no_attack_planets,
        "n_no_attack_players": n_no_attack_players,
        "n_forced_wait_planets": n_forced_wait_planets,
        "n_enemy_planets": n_enemy_planets,
        "n_enemy_unreachable": n_enemy_unreachable,
        "n_neutral_planets": n_neutral_planets,
        "n_neutral_unreachable": n_neutral_unreachable,
        "n_nonowned_planets": n_nonowned_planets,
        "n_multi_solo_targets": n_multi_solo_targets,
        "n_capture_launches": n_capture_launches,
        "n_contested_targets": n_contested_targets,
        "capture_pileup_extra": capture_pileup_extra,
        "sum_max_own_ships": max_own_ships * player_active,
        "sum_max_enemy_ships": max_enemy_ships * player_active,
    }


def make_step_and_diagnose(model, greedy: bool):
    """One env step + its diagnostics. `alive` gates the stats so a finished
    episode stops contributing (we do NOT auto-reset -- we want to observe the
    natural late-game state, including a stalled endgame)."""
    num_agents = jnp.int32(NUM_AGENTS_PER_GAME)

    def step_and_diagnose(params, state, alive, rng):
        rng, act_rng, step_rng = jax.random.split(rng, 3)
        instability, loss_risk, _ = run_discounted_forecast(state)
        candidate_indices, candidate_mask = select_visible_targets_all_sources(state)

        player_ids = jnp.arange(NUM_AGENTS_PER_GAME)
        act_rngs = jax.random.split(act_rng, NUM_AGENTS_PER_GAME)

        def act_and_diagnose(pid, prng):
            block, transition_data = act_for_player(
                model, params, state, pid, num_agents, prng,
                instability, loss_risk, greedy=greedy,
            )
            stats = diagnose_player(
                state, pid, transition_data, candidate_indices, candidate_mask
            )
            return block, stats

        blocks, per_player = jax.vmap(act_and_diagnose)(player_ids, act_rngs)
        # Sum over players, then zero out everything if this env is already done.
        alive_f = alive.astype(jnp.float32)
        stats = {k: jnp.sum(v) * alive_f for k, v in per_player.items()}

        # Pad the real player slots out to MAX_AGENTS with all-no-op blocks
        # (from_id sentinel -1) so step_game sees its expected fixed shape.
        pad = jnp.zeros((MAX_AGENTS - NUM_AGENTS_PER_GAME,) + blocks.shape[1:])
        pad = pad.at[..., 0].set(-1.0)
        action_blocks = jnp.concatenate([blocks, pad], axis=0)

        next_state, _, engine_terminated, _ = step_game(state, action_blocks, step_rng)
        done = (
            engine_terminated
            | is_elimination_terminal(next_state, num_agents)
            | (next_state.step >= next_state.episode_steps)
        )
        return next_state, alive & ~done, rng, stats

    return jax.jit(jax.vmap(step_and_diagnose, in_axes=(None, 0, 0, 0)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None,
                    help="path to a checkpoint .pkl (default: latest in checkpoints/)")
    ap.add_argument("--envs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=EPISODE_STEPS)
    ap.add_argument("--greedy", action="store_true",
                    help="argmax actions (eval/replay behavior) instead of sampling "
                         "(training behavior, the default)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = jax.random.PRNGKey(args.seed)
    rng, model_rng, env_rng = jax.random.split(rng, 3)
    model, params = build_model_and_params(model_rng)

    ckpt = args.checkpoint
    if ckpt is None:
        ckpt_dir = "checkpoints"
        if os.path.isdir(ckpt_dir):
            files = sorted(f for f in os.listdir(ckpt_dir)
                           if f.startswith("checkpoint_") and f.endswith(".pkl"))
            ckpt = os.path.join(ckpt_dir, files[-1]) if files else None
    if ckpt is None:
        print("[WARN] no checkpoint found -- diagnosing a RANDOMLY INITIALIZED policy.")
        print("       Structural stats (reachability) are still meaningful; the")
        print("       behavioral pile-up stats are not.")
    else:
        import pickle
        with open(ckpt, "rb") as f:
            params = jax.device_put(pickle.load(f)["params"])
        print(f"Loaded checkpoint: {ckpt}")

    print(f"envs={args.envs}  steps={args.steps}  "
          f"mode={'greedy' if args.greedy else 'stochastic'}")

    states = jax.vmap(reset_one_env)(jax.random.split(env_rng, args.envs))
    alive = jnp.ones((args.envs,), dtype=bool)
    step_rngs = jax.random.split(rng, args.envs)
    step_fn = make_step_and_diagnose(model, args.greedy)

    bucket_size = max(1, args.steps // NUM_PHASE_BUCKETS)
    buckets = [dict() for _ in range(NUM_PHASE_BUCKETS)]
    alive_per_bucket = [0.0] * NUM_PHASE_BUCKETS

    for step in range(args.steps):
        states, alive, step_rngs, stats = step_fn(params, states, alive, step_rngs)
        b = min(step // bucket_size, NUM_PHASE_BUCKETS - 1)
        alive_per_bucket[b] += float(jnp.sum(alive.astype(jnp.float32)))
        for k, v in stats.items():
            buckets[b][k] = buckets[b].get(k, 0.0) + float(jnp.sum(v))
        if (step + 1) % 50 == 0:
            print(f"  ... step {step + 1}/{args.steps}  "
                  f"envs_alive={int(jnp.sum(alive))}")
        if not bool(jnp.any(alive)):
            print(f"  all envs finished at step {step + 1}")
            break

    totals = {}
    for b in buckets:
        for k, v in b.items():
            totals[k] = totals.get(k, 0.0) + v

    def ratio(acc, num, den):
        d = acc.get(den, 0.0)
        return float("nan") if d <= 0.0 else acc.get(num, 0.0) / d

    # The last bucket absorbs any remainder, so its label runs to the real end.
    labels = [
        f"steps {i * bucket_size}-"
        f"{(args.steps - 1) if i == NUM_PHASE_BUCKETS - 1 else (i + 1) * bucket_size - 1}"
        for i in range(NUM_PHASE_BUCKETS)
    ]

    print("\n" + "=" * 78)
    print("ACTION-SPACE REACHABILITY BY GAME PHASE")
    print("=" * 78)
    header = "  ".join(f"{l:>16}" for l in labels)
    print(f"{'metric':<26}{header}{'':>4}{'OVERALL':>10}")
    print("-" * 78)
    for name, num, den in RATIO_STATS:
        cells = "  ".join(f"{ratio(b, num, den):>16.3f}" for b in buckets)
        print(f"{name:<26}{cells}    {ratio(totals, num, den):>10.3f}")
    print("-" * 78)
    print(f"{'env-steps observed':<26}"
          + "  ".join(f"{a:>16.0f}" for a in alive_per_bucket)
          + f"    {sum(alive_per_bucket):>10.0f}")

    print("\n" + "=" * 78)
    print("VERDICT")
    print("=" * 78)
    no_attack = ratio(totals, "n_no_attack_planets", "n_active_planets")
    enemy_unreach = ratio(totals, "n_enemy_unreachable", "n_enemy_planets")
    multi_solo = ratio(totals, "n_multi_solo_targets", "n_nonowned_planets")
    pileup = ratio(totals, "n_capture_launches", "n_contested_targets")

    print(f"  {no_attack:.1%} of active planets have NO legal capture at all.")
    print(f"  {enemy_unreach:.1%} of live enemy planets cannot be solo-captured by")
    print( "    ANY single owned planet -> a joint assault is required, and the")
    print( "    action mask makes that illegal.")
    print(f"  {multi_solo:.1%} of non-owned planets are solo-capturable by 2+ owned")
    print( "    planets -> any two picking it overkill by construction.")
    print(f"  Mean simultaneous CAPTURE launches per contested target: {pileup:.2f}")
    print( "    (each sends the FULL solo requirement, so this IS the overkill multiple).")
    print("")
    if enemy_unreach > 0.25 or no_attack > 0.25:
        print("  [CONFIRMED] The action space, not credit assignment, is the binding")
        print("              constraint. Coordinated multi-planet assault is illegal.")
    else:
        print("  [NOT CONFIRMED] Attacks are mostly legal; the action mask is not the")
        print("                  bottleneck. Re-examine the credit signal instead.")
    print("=" * 78)


if __name__ == "__main__":
    main()
