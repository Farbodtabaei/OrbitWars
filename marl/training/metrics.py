"""
Pure, wandb-free diagnostic metrics for the training loop, factored out so
they can be unit-tested without importing train.py (which imports wandb at
module load). All functions are deterministic and jit/vmap-safe.

Two signals here target the two design questions on the cooperation upgrade:

  * DOUBLE-TARGETING (compute_double_targeting): the fraction of launched
    fleets that redundantly pile onto a target already covered by a sibling
    planet of the SAME player — counted WITHIN a step (restricted to fleets
    that actually CO-ARRIVE, since the ledger deliberately permits sequenced
    launches at one target) and ACROSS steps against fleets already in flight.
    This is exactly the non-cooperative behavior the claim ledger and COMA
    per-planet credit are meant to suppress -> a hard metric to replace
    eyeballing replays. Co-arrival is reported both the way the ledger sees it
    (bucketed) and exactly, so the ledger's boundary blind spot is measured
    rather than assumed small.

  * EARLY-WIN calibration (compute_termination_stats): whether EARLY_WIN_COEF
    is pulling wins earlier (games ending by ELIMINATION vs dragging to
    timeout) and how much clock remains at the wipe. Read alongside win-rate
    vs a fixed opponent to tell "closes out decisively" from "reckless -EV
    rushes".
"""
import jax
import jax.numpy as jnp

from physics.physics_masking_jax import ARRIVAL_WINDOW_HALF


def compute_double_targeting(sampled_target_idx, sampled_bucket, sampled_eta,
                              can_launch, redundant_inbound):
    """
    sampled_target_idx: (MAX_AGENTS, MAX_PLANETS) int  — the target planet index
        each source planet chose (only meaningful where can_launch is True).
    sampled_bucket:     (MAX_AGENTS, MAX_PLANETS) int  — arrival-time bucket that
        launch would land in (physics.physics_masking_jax.claim_bucket).
    sampled_eta:        (MAX_AGENTS, MAX_PLANETS) float — raw ETA of that launch.
    can_launch:         (MAX_AGENTS, MAX_PLANETS) bool — planets that actually
        launched a fleet this step.
    redundant_inbound:  (MAX_AGENTS, MAX_PLANETS) bool — launches whose target
        already had enough friendly ships inbound, from EARLIER steps, landing in
        the same arrival window to flip it without this fleet.

    Returns five scalars summed over ALL player slots:
      same_target_extra — duplicate launches WITHIN this step at the same target,
                          REGARDLESS of arrival time: for each target a player
                          launches at with `c` fleets, that is `c - 1`. Computed
                          as sum over launching planets of (1 - 1/c_i), which sums
                          to (c - 1) per shared target without needing a scatter.
      same_window_bucketed — the subset landing in the same claim BUCKET. This is
                          what the ledger can see, so it is the counter the ledger
                          is accountable for.
      same_window_exact — the subset within +-ARRIVAL_WINDOW_HALF of each other by
                          raw ETA. This is the honest measure of co-arrival waste,
                          and the headline term of double_target_frac.
      cross_step_extra  — launches redundant with fleets already in flight.
      total_launches    — total fleets launched (denominator).

    Why the same-target count is split three ways. Counting only same-step
    duplicates (the original behaviour) badly under-reports real piling: the
    dominant pattern in replays is planet A launching at step t and planet B
    launching at the SAME target at t+3, invisible to a within-step comparison —
    cross_step_extra closes that. But since the ledger became arrival-bucketed,
    same-target-same-step is no longer synonymous with waste: two planets at
    different ranges may deliberately launch at one target in one step and land in
    different windows, which the ledger permits. Reporting only the undivided
    count would show that intended behaviour as a regression.

    The bucketed and exact window counters then differ by exactly the ledger's
    known blind spot. The ledger must bucket (an exact pairwise ETA test would
    need every claim's ETA in the scan carry); this metric already does a (P, P)
    compare, so it can afford the exact form for free. same-bucket implies
    |eta_i - eta_j| <= CLAIM_BUCKET_WIDTH-1 <= ARRIVAL_WINDOW_HALF, so the
    bucketed pair mask is a SUBSET of the exact one and `extra` is monotone in the
    mask: exact >= bucketed always, and the gap is boundary leakage — overkill the
    ledger structurally cannot suppress. Watch it rather than assuming it small; a
    policy that learns to straddle bucket edges shows up there first.

    CAVEAT on the exact counter. |eta_i - eta_j| <= h is NOT transitive, unlike
    target equality and bucket equality. Etas 0, 8, 16 give pairs (0,8) and (8,16)
    but not (0,16), so the relation is a chain, not a clique, and sum(1 - 1/c_i)
    no longer telescopes to (c-1): it yields 1.667 there, not 2. Read
    same_window_exact as a soft overlap score, NOT as an integer count of
    redundant fleets — only same_target_extra and same_window_bucketed are exact
    counts. The subset/monotonicity argument above is unaffected.

    double_target_frac = (same_window_exact + cross_step_extra) / total_launches.
    Dead player slots contribute nothing (can_launch row all-False -> c_i = 0).
    """
    def per_player(targets, buckets, etas, launch, redundant):
        # same_target[i,j] True iff planets i and j (of THIS player) both launched
        # at the same target. Diagonal is True for launching planets, so c_i (the
        # row sum) counts planet i itself -> c_i >= 1 for launchers, 0 otherwise.
        same_target = (targets[:, None] == targets[None, :]) & launch[:, None] & launch[None, :]
        same_bucket = same_target & (buckets[:, None] == buckets[None, :])
        co_arriving = same_target & (
            jnp.abs(etas[:, None] - etas[None, :]) <= ARRIVAL_WINDOW_HALF
        )

        def extra(pair_mask):
            c = jnp.sum(pair_mask.astype(jnp.float32), axis=1)
            return jnp.sum(jnp.where(launch & (c > 0.0), 1.0 - 1.0 / jnp.maximum(c, 1.0), 0.0))

        cross = jnp.sum((launch & redundant).astype(jnp.float32))
        return (extra(same_target), extra(same_bucket), extra(co_arriving), cross,
                jnp.sum(launch.astype(jnp.float32)))

    extra_t, extra_b, extra_x, cross, total = jax.vmap(per_player)(
        sampled_target_idx, sampled_bucket, sampled_eta, can_launch, redundant_inbound
    )
    return (jnp.sum(extra_t), jnp.sum(extra_b), jnp.sum(extra_x),
            jnp.sum(cross), jnp.sum(total))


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
