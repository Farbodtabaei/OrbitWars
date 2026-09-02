"""
Pure, wandb-free diagnostic metrics for the training loop, factored out so
they can be unit-tested without importing train.py (which imports wandb at
module load). All functions are deterministic and jit/vmap-safe.

Two signals here target the two design questions on the cooperation upgrade:

  * DOUBLE-TARGETING (compute_double_targeting): the fraction of launched
    fleets that redundantly pile onto a target a sibling planet of the SAME
    player already launched at this step. This is exactly the non-cooperative
    behavior the COMA per-planet credit term is meant to suppress -> a hard
    metric to replace eyeballing replays.

  * EARLY-WIN calibration (compute_termination_stats): whether EARLY_WIN_COEF
    is pulling wins earlier (games ending by ELIMINATION vs dragging to
    timeout) and how much clock remains at the wipe. Read alongside win-rate
    vs a fixed opponent to tell "closes out decisively" from "reckless -EV
    rushes".
"""
import jax
import jax.numpy as jnp


def compute_double_targeting(sampled_target_idx, can_launch):
    """
    sampled_target_idx: (MAX_AGENTS, MAX_PLANETS) int  — the target planet index
        each source planet chose (only meaningful where can_launch is True).
    can_launch:         (MAX_AGENTS, MAX_PLANETS) bool — planets that actually
        launched a fleet this step.

    Returns two scalars summed over ALL player slots:
      extra_launches  — number of WASTED duplicate launches: for each target a
                        player launches at with `c` fleets, that is `c - 1`
                        (one launch is "the real one", the rest are redundant).
                        Computed as sum over launching planets of (1 - 1/c_i),
                        which sums to (c - 1) per shared target without needing
                        a scatter.
      total_launches  — total fleets launched (denominator).

    double_target_frac = extra_launches / total_launches is the fraction of
    launches that are redundant duplicates. Dead player slots contribute
    nothing (their can_launch row is all-False -> c_i = 0 -> no contribution).
    """
    def per_player(targets, launch):
        # same[i,j] True iff planets i and j (of THIS player) both launched at
        # the same target. Diagonal is True for launching planets, so c_i (the
        # row sum) counts planet i itself -> c_i >= 1 for launchers, 0 otherwise.
        same = (targets[:, None] == targets[None, :]) & launch[:, None] & launch[None, :]
        c = jnp.sum(same.astype(jnp.float32), axis=1)
        contrib = jnp.where(launch & (c > 0.0), 1.0 - 1.0 / jnp.maximum(c, 1.0), 0.0)
        return jnp.sum(contrib), jnp.sum(launch.astype(jnp.float32))

    extra, total = jax.vmap(per_player)(sampled_target_idx, can_launch)
    return jnp.sum(extra), jnp.sum(total)


def compute_termination_stats(terminated, elimination, step, episode_steps):
    """
    Per-env, per-step scalars for the early-win calibration signal.

    terminated / elimination: bool scalars for one env this step.
    step / episode_steps:      scalars of the POST-step (terminal) state.

    Returns (terminated_f, elim_f, elim_frac_left):
      terminated_f   — 1.0 if the episode ended this step (any reason).
      elim_f         — 1.0 if it ended by ELIMINATION (a wipe), else 0.0.
      elim_frac_left — fraction of the clock still remaining at an elimination
                       (0.0 when not an elimination) -> "how early" the win came.

    Aggregate over a rollout as:
      early_win_rate  = sum(elim_f)        / max(sum(terminated_f), 1)
      elim_earliness  = sum(elim_frac_left)/ max(sum(elim_f), 1)
    """
    terminated_f = terminated.astype(jnp.float32)
    elim_f = (terminated & elimination).astype(jnp.float32)
    frac_left = jnp.maximum(
        episode_steps.astype(jnp.float32) - step.astype(jnp.float32), 0.0
    ) / jnp.maximum(episode_steps.astype(jnp.float32), 1.0)
    return terminated_f, elim_f, elim_f * frac_left
