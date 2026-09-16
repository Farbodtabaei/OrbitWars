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
    This is exactly the non-cooperative behavior the claim ledger and per-planet
    reward attribution are meant to suppress -> a hard metric to replace
    eyeballing replays. Co-arrival is reported both the way the ledger sees it
    (bucketed) and exactly, so the ledger's boundary blind spot is measured
    rather than assumed small. Co-arriving fleets are then split by JOINT
    SUFFICIENCY into massing / overkill / jointly-insufficient, because
    co-arrival alone cannot separate the cooperation this upgrade is FOR from
    the piling it is against — only whether the group's ships were NECESSARY
    can do that.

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
                              can_launch, redundant_inbound, ships_launched,
                              chosen_required_gross):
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
    ships_launched:     (MAX_AGENTS, MAX_PLANETS) float — ships in that fleet.
    chosen_required_gross: (MAX_AGENTS, MAX_PLANETS) float — ships that must LAND
        to flip the chosen target, as the SOURCE computed it (garrison + growth over
        its own ETA + enemy arrivals in its own window, +1). Per-source rather than
        per-target on purpose: two sources at different ranges legitimately disagree,
        and "was my fleet necessary given who else is landing with me" is a question
        about the sender's own estimate.

    Returns nine scalars summed over ALL player slots:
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

    ...plus the JOINT-SUFFICIENCY split of the co-arriving launches, which is what
    turns same_window_exact from an ambiguous overlap score into a verdict. Co-arrival
    alone does not distinguish the behaviour the upgrade is FOR (two planets massing
    because neither can take the target alone) from the behaviour it is against
    (piling onto a target one fleet already covers). The only thing that separates
    them is whether the group's combined ships were NECESSARY, and the (P, P)
    co-arrival mask above already has everything needed to ask:
      co_arriving_launches — launches co-arriving with at least one sibling (c > 1).
                          The denominator for the three below, which PARTITION it.
      co_overkill        — a co-arriving sibling group ALREADY landing >= required_gross
                          without this fleet, so this fleet was waste. Leave-one-out,
                          the same predicate family as redundant_inbound (which is its
                          across-step counterpart), so both count "was I necessary".
      co_massing         — others insufficient but the group together >= required_gross:
                          genuine cooperative massing. THE Phase-1/Phase-2 success
                          criterion. Should rise while co_overkill falls; both rising
                          together is just more launching, not more cooperation.
      co_insufficient    — even the whole co-arriving group < required_gross: jointly
                          hopeless, ships thrown into a target nobody can flip.

    Unlike same_window_exact these are EXACT fleet counts (each launch lands in exactly
    one of the three), because they are per-launch predicates rather than a
    (1 - 1/c) share over a non-transitive relation. They are also the metrics to read
    when same_window_exact rises: a rise concentrated in co_massing is the ledger and
    per-planet credit working, a rise in co_overkill is the failure the ledger stops.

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
    def per_player(targets, buckets, etas, launch, redundant, ships, req_gross):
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

        # Joint sufficiency over the co-arriving group. co_arriving[i, j] already
        # requires launch[j], so the matmul only ever sums real fleets; the diagonal
        # is True for launchers, so group_ships INCLUDES planet i and `others` is the
        # leave-one-out sum. Reuses the exact mask same_window_exact is built from, so
        # the split is over precisely that population and not an approximation of it.
        co_f = co_arriving.astype(jnp.float32)
        group_ships = co_f @ ships
        others_ships = group_ships - ships
        grouped = launch & (jnp.sum(co_f, axis=1) > 1.0)
        # Disjoint and exhaustive over `grouped`, evaluated in this order.
        overkill = grouped & (others_ships >= req_gross)
        massing = grouped & (~overkill) & (group_ships >= req_gross)
        insufficient = grouped & (group_ships < req_gross)

        f = lambda m: jnp.sum(m.astype(jnp.float32))
        return (extra(same_target), extra(same_bucket), extra(co_arriving), cross,
                jnp.sum(launch.astype(jnp.float32)),
                f(grouped), f(overkill), f(massing), f(insufficient))

    (extra_t, extra_b, extra_x, cross, total,
     grouped, overkill, massing, insufficient) = jax.vmap(per_player)(
        sampled_target_idx, sampled_bucket, sampled_eta, can_launch, redundant_inbound,
        ships_launched, chosen_required_gross,
    )
    return (jnp.sum(extra_t), jnp.sum(extra_b), jnp.sum(extra_x),
            jnp.sum(cross), jnp.sum(total),
            jnp.sum(grouped), jnp.sum(overkill), jnp.sum(massing), jnp.sum(insufficient))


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
