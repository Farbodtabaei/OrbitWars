"""
Multi-player extension of act_for_player: runs the policy for all MAX_AGENTS
player slots in one vmapped call (parameter-shared across players), merges
into a single actions array for process_fleet_launches.

Design note: player slots beyond the real num_agents (e.g. slots 2,3 in a
2-player game) are NOT masked out explicitly. They don't need to be — no
planet is ever owned by player id 2 or 3 in a 2-player game (owners are only
0, 1, or -1/neutral), so is_mine is False everywhere for those slots,
is_active_agent is False everywhere, and act_for_player naturally emits an
all-no-op (from_id=-1) action block for them. This keeps every shape fixed
at MAX_AGENTS for jit/vmap without any conditional logic.

Coordination model
------------------
A player's source planets no longer choose targets independently. The network
still scores every (source, candidate) pair in ONE forward pass, but the actual
sampling runs as a sequential scan over source planets ordered by garrison size,
carrying a per-target ledger of ships already committed THIS step. A non-owned
target leaves a planet's candidate set only once the ledger reaches the ships
required to flip it — so a deliberate multi-planet assault still forms, while
piling on after the job is done becomes impossible.

That makes the joint policy autoregressive, pi(a_1..a_n | s) = prod_i
pi(a_i | s, claims_<i), rather than a product of independent marginals. The
realized per-planet mask is stored on the Transition so PPO replays the exact
same conditioning at update time.
"""
import jax
import jax.numpy as jnp

from training.mappo import (
    Transition, compute_ship_action_mask, apply_ship_action_mask,
)

from training.config import (
    MAX_PLANETS, MAX_VISIBLE_TARGETS, MAX_ACTIONS_PER_PLAYER, MAX_AGENTS,
    SHIP_ACTION_HALF, SHIP_ACTION_ALL, SHIP_ACTION_WAIT, SHIP_ACTION_CAPTURE,
    MIN_SOURCE_SHIPS, MAX_FLEET_SPEED, COVERED_MARGIN,
)
from physics.lead_angle import compute_lead_angle
from physics.physics_masking_jax import (
    predict_all_fleet_arrival_timelines, arrival_cumulative, window_bounds,
    claim_bucket, NUM_CLAIM_BUCKETS,
)
from features.pairwise_features import compute_pairwise_features
from features.vision import select_visible_targets_all_sources, gather_visible_features
from models.policy_network import build_pooled_summary, mask_target_score

from models.main import agent as heuristic_agent


def act_for_all_players_vs_heuristic(model, params, state, num_agents, rng,
                                       forecast_instability, forecast_fleet_loss_risk,
                                       trained_player_id: int = 0):
    """Player `trained_player_id` uses the trained policy; all other active
    player slots use the heuristic agent instead. Only the trained player's
    transitions should be used for PPO updates — caller must mask others out."""
    player_ids = jnp.arange(MAX_AGENTS)

    def act_one(pid):
        is_trained = pid == trained_player_id
        trained_block, trained_data = act_for_player(
            model, params, state, pid, num_agents, rng, forecast_instability, forecast_fleet_loss_risk
        )
        # heuristic path — build the obs dict it expects from state
        obs_for_heuristic = {
            "planets": jnp.stack([
                state.planets[:, 0], state.planets[:, 1], state.planets[:, 2], state.planets[:, 3],
                state.planets[:, 4], state.planets[:, 5], state.planets[:, 6],
                state.planet_mask.astype(jnp.float32),
            ], axis=-1),
            "planet_mask": state.planet_mask,
            "player": pid,
        }
        heuristic_moves, _ = heuristic_agent(obs_for_heuristic)
        # pad heuristic_moves [planet_id, angle, ships] to MAX_ACTIONS_PER_PLAYER, from_id sentinel -1 for unused
        heuristic_block = jnp.zeros((MAX_ACTIONS_PER_PLAYER, 3)).at[:heuristic_moves.shape[0]].set(heuristic_moves)

        action_block = jnp.where(is_trained, trained_block, heuristic_block)
        return action_block, trained_data, is_trained

    action_blocks, transition_data, is_trained_mask = jax.vmap(act_one)(player_ids)
    return action_blocks, transition_data, is_trained_mask


def estimate_eta_steps(state, candidate_indices) -> jnp.ndarray:
    """
    (MAX_PLANETS, MAX_VISIBLE_TARGETS) straight-line travel-time estimate for a
    fleet sent from each source to each of its candidates.

    Speed comes from a HALF-garrison send — the modal fleet size — rather than
    the old CONSERVATIVE_MIN_SPEED=1.0 assumption, which overstated travel time
    by up to 6x and therefore wildly overstated how much a target would grow
    before arrival. Used only to decide which arrival steps count as landing
    alongside us; real aiming still goes through compute_lead_angle.
    """
    src_x = state.planets[:, 2][:, None]
    src_y = state.planets[:, 3][:, None]
    tgt_x = state.planets[candidate_indices, 2]
    tgt_y = state.planets[candidate_indices, 3]
    dist = jnp.hypot(tgt_x - src_x, tgt_y - src_y)

    ref_ships = jnp.maximum(jnp.floor(state.planets[:, 5] * 0.5), 1.0)[:, None]
    speed = 1.0 + (MAX_FLEET_SPEED - 1.0) * (jnp.log(ref_ships) / jnp.log(1000.0)) ** 1.5
    speed = jnp.clip(speed, 1.0, MAX_FLEET_SPEED)
    return dist / speed


def compute_required_to_take(state, candidate_indices, friendly_cum, enemy_cum, eta):
    """
    Ships that must LAND to flip each candidate target.

    Returns (required, required_gross, friendly_in_window), each
    (MAX_PLANETS, MAX_VISIBLE_TARGETS):
      required_gross      — garrison + growth during our flight + enemy ships
                            landing in OUR arrival window, +1 to take it.
      required            — required_gross minus friendly ships already in
                            flight that land in the same window (they fight
                            alongside us), floored at 1.
      friendly_in_window  — that friendly credit, kept for diagnostics.

    Only arrivals near our own ETA are counted. The previous version summed both
    sides over the entire 100-step horizon, which produced two opposite failure
    modes simultaneously: a friendly fleet due 80 steps later cancelled the whole
    requirement (-> send exactly 1 ship, the size-1 trickle), while a busy lane
    inflated the requirement past the garrison (-> dump the entire garrison).
    """
    tgt_ships = state.planets[candidate_indices, 5]
    tgt_prod = state.planets[candidate_indices, 6]
    tgt_is_neutral = state.planets[candidate_indices, 1] < -0.5

    # Only OWNED planets grow during flight — the engine applies production to
    # owned planets only. Projecting growth for a neutral phantom-inflates the
    # send and dumps a garrison to take a planet that stays empty.
    growth = jnp.where(tgt_is_neutral, 0.0, tgt_prod * eta)

    lo, hi = window_bounds(eta)
    friendly_win = friendly_cum[candidate_indices, hi] - friendly_cum[candidate_indices, lo]
    enemy_win = enemy_cum[candidate_indices, hi] - enemy_cum[candidate_indices, lo]

    required_gross = jnp.floor(tgt_ships + growth + enemy_win) + 1.0
    required = jnp.maximum(required_gross - friendly_win, 1.0)
    return required, required_gross, friendly_win


def compute_send_sizes(src, gap):
    """(3,) float — what HALF / ALL / CAPTURE would each actually send.

    The SINGLE definition of send size, shared by the legality mask, the realized
    launch and the size diagnostic. Keeping one definition is the point: the
    aliasing bug this replaces existed precisely because the mask and the size were
    decided in two different places, so an action could be legal and then be
    resized into a duplicate of another one.

    There is deliberately no floor and no round-up here. The floor is enforced
    upstream as LEGALITY, by `compute_ship_action_mask`, which refuses a foreign
    action whose size lands below MIN_SOURCE_SHIPS instead of inflating it.

    CAPTURE means "send exactly the ships still missing", so successive planets top
    the pile up toward `required` instead of each re-sending the full amount — the
    cooperative primitive, and the only ship action that reads the requirement at
    all.
    """
    return jnp.stack([jnp.floor(src * 0.5), src, jnp.minimum(gap, src)])


def compute_capture_legal_mask(state, self_player, candidate_indices, candidate_mask):
    """
    "Could this source flip this target on its OWN, right now?"

    This is now purely an INPUT FEATURE for the ship-action head, not a legality
    gate. Gating attacks on it made a lone planet out-shipping the target the
    only way to attack at all, which is exactly what put multi-planet assault
    outside the action space.
    """
    planets = state.planets
    owner = planets[:, 1]
    ships = planets[:, 5]
    is_mine = (owner == self_player.astype(jnp.float32)) & state.planet_mask

    def per_source(src_idx, cand_idx, cand_mask):
        src_ships = ships[src_idx]
        tgt_ships = ships[cand_idx]
        tgt_is_mine = is_mine[cand_idx]
        needed_now = jnp.floor(tgt_ships + 1.0)
        return (~tgt_is_mine) & (src_ships >= needed_now) & cand_mask

    return jax.vmap(per_source)(jnp.arange(MAX_PLANETS), candidate_indices, candidate_mask)


def act_for_player(model, params, state, self_player, num_agents, rng,
                    forecast_instability, forecast_fleet_loss_risk, greedy: bool = False):
    """
    greedy: if True, selects the argmax action at both stages (target, then
    ship action) instead of sampling from the categorical distribution.
    Use greedy=True for evaluation (deterministic, "best" behavior);
    greedy=False (default) matches training-time stochastic rollout behavior.
    """
    features_full, valid_mask = compute_pairwise_features(
        state, self_player, num_agents, forecast_instability, forecast_fleet_loss_risk
    )
    candidate_indices, candidate_mask = select_visible_targets_all_sources(state)
    candidate_features = gather_visible_features(features_full, candidate_indices, candidate_mask)
    capture_legal_mask = compute_capture_legal_mask(state, self_player, candidate_indices, candidate_mask)

    friendly_timeline, enemy_timeline = predict_all_fleet_arrival_timelines(
        state, self_player.astype(jnp.float32)
    )
    friendly_cum = arrival_cumulative(friendly_timeline)
    enemy_cum = arrival_cumulative(enemy_timeline)

    eta = estimate_eta_steps(state, candidate_indices)
    required, required_gross, friendly_in_window = compute_required_to_take(
        state, candidate_indices, friendly_cum, enemy_cum, eta
    )
    # Which arrival-time bucket each (source, candidate) launch would land in.
    # `required` was already time-resolved per source via eta; this is what makes
    # the sibling-commitment LEDGER time-resolved to match.
    eta_bucket = claim_bucket(eta)              # (P, T) int32

    planets = state.planets
    is_mine = (planets[:, 1] == self_player.astype(jnp.float32)) & state.planet_mask
    is_active_agent = is_mine & jnp.any(candidate_mask, axis=1)

    pooled_summary = build_pooled_summary(features_full, valid_mask)

    raw_target_score, embeddings, state_value = model.apply(
        params, candidate_features, candidate_mask, capture_legal_mask, pooled_summary,
        is_active_agent,
    )

    # Ship logits for EVERY (source, candidate) pair up front, so the sequential
    # claim scan below contains no network calls — only cheap array ops. This is
    # what keeps an autoregressive policy affordable: one forward pass, then a
    # 40-step scan of pure arithmetic.
    ship_logits_all = model.apply(
        params, embeddings, capture_legal_mask, method=model.ship_action_logits
    )  # (MAX_PLANETS, MAX_VISIBLE_TARGETS, NUM_SHIP_ACTIONS)

    cand_is_mine = is_mine[candidate_indices]      # (P, T)
    src_ships_floor = jnp.floor(planets[:, 5])      # (P,)

    # Biggest garrison commits first (it can afford the decisive share), and
    # inactive slots sort last so they never consume a target.
    order = jnp.argsort(jnp.where(is_active_agent, -planets[:, 5], jnp.inf))

    def claim_step(carry, k):
        committed, key = carry
        i = order[k]

        cand_row = candidate_indices[i]
        req_row = required[i]
        bucket_row = eta_bucket[i]
        # Only ships that would land in the SAME arrival window as this planet's
        # own fleet count against it. A sibling whose fleet is due 50 steps later
        # is not helping take the planet now, so it must not make the target look
        # covered — that reading is what turned the ledger into a reason to skip
        # targets and sit still.
        already = committed[cand_row, bucket_row]        # (T,)
        row_is_mine = cand_is_mine[i]

        # A non-owned target drops out of this planet's candidate set only once
        # siblings have committed enough CO-ARRIVING ships to flip it. Below that
        # threshold it stays available, so a deliberate multi-planet assault still
        # forms: this suppresses OVERKILL without forbidding MASSING. Own planets
        # never saturate — stacking reinforcements onto a staging base is fine.
        #
        # `covered` extends that from THIS step's siblings to fleets ALREADY IN
        # FLIGHT, which is where most of the measured redundancy lives (12.0% of
        # launches vs 7.1% same-step). It was previously unreachable from here only
        # because of a clamp: `required = max(required_gross - friendly_win, 1.0)`
        # never returns 0, so at a fully-covered target `already >= req_row` is
        # False for the FIRST source (already = 0 < 1.0) and the target stays
        # available. Reading the un-clamped pair directly fixes that. Measured: the
        # clamp fires in 100% of covered-target launches.
        #
        # This gates at the target-SELECTION level, which is why it catches the
        # majority case: 95% of covered-target launches were HALF or ALL, garrison
        # fractions that never read `required` and so cannot be reined in by any
        # size rule (mean 20.06 ships at an already-covered target).
        #
        # COVERED_MARGIN > 1 because an in-flight friendly is not a certainty — it
        # can be intercepted before arrival — so "covered" is required to be covered
        # with room to spare. Measured coverage ratios are heavily over-covered
        # (p50 1.80), so the conservative end already removes most of it.
        covered = friendly_in_window[i] >= required_gross[i] * COVERED_MARGIN
        saturated = (~row_is_mine) & ((already >= req_row) | covered)
        free = candidate_mask[i] & (~saturated)
        has_free = jnp.any(free)
        # When nothing is free, fall back to the plain candidate mask purely to
        # keep the categorical well-defined. compute_ship_action_mask forces WAIT
        # in that case, so the sampled target is never acted on.
        eff_mask = jnp.where(has_free, free, candidate_mask[i])

        score = mask_target_score(raw_target_score[i], eff_mask)
        key, target_key, ship_key = jax.random.split(key, 3)
        if greedy:
            slot = jnp.argmax(score)
        else:
            slot = jax.random.categorical(target_key, score)
        target_lp = jax.nn.log_softmax(score)[slot]

        # Sizes are decided BEFORE legality, because legality is a property OF the
        # size. A source that cannot put MIN_SOURCE_SHIPS behind any single action
        # therefore has only WAIT against a foreign target, and its garrison
        # accumulates instead of dribbling. Measured justification for the floor
        # itself: at the median launch distance (28u) and ~2 ships/step production, a
        # 3-ship fleet needs 21.1 steps to arrive, while WAITING to 10 and then
        # launching arrives at 17.7 — EARLIER, with 3.3x the ships. The speed curve
        # (1 + 5*(log n / log 1000)^1.5) is steep enough at the low end that
        # accumulating is not a delay at all, so this does not slow expansion; it is
        # the trickle that was slowing it. Own-planet transfers are exempt: those
        # ships are consolidated rather than fed to attrition.
        #
        # This SUBSUMES the previous `can_contribute` gate (a source-level
        # "src >= FLOOR or own target" predicate folded into has_free) and is more
        # precise than it: the gate let a 15-ship source pick HALF and then rounded
        # the resulting 7 up to 10, whereas here that HALF is simply illegal.
        src = src_ships_floor[i]
        gap = jnp.maximum(req_row[slot] - already[slot], 0.0)
        send_sizes = compute_send_sizes(src, gap)

        ship_mask = compute_ship_action_mask(row_is_mine[slot], has_free, send_sizes)
        ship_logits = apply_ship_action_mask(ship_logits_all[i, slot], ship_mask)
        if greedy:
            ship_action = jnp.argmax(ship_logits)
        else:
            ship_action = jax.random.categorical(ship_key, ship_logits)
        ship_lp = jax.nn.log_softmax(ship_logits)[ship_action]

        # No post-hoc resizing: the sampled action's size IS what flies. Every legal
        # action already clears the floor, so nothing needs rounding, and a 3-ship
        # intention can no longer be inflated into a 10-ship fleet.
        ships = jnp.where(
            ship_action == SHIP_ACTION_WAIT,
            0.0,
            send_sizes[jnp.minimum(ship_action, SHIP_ACTION_CAPTURE)],
        )
        ships = jnp.where(is_active_agent[i], ships, 0.0)

        # Aiming is solved HERE, inside the scan, rather than by a post-scan vmap
        # over all MAX_PLANETS sources. Two independent reasons:
        #   1. Correctness — a launch with no valid intercept never reaches the
        #      engine, so booking its ships in the ledger told the following
        #      siblings a target was already covered when nothing was flying at
        #      it. They then under-sent (or skipped it), which is the same
        #      pathology the ledger exists to prevent, inverted.
        #   2. Memory — compute_lead_angle internally builds a
        #      (CANDIDATE_HORIZON*SUBSTEPS, MAX_PLANETS) obstruction grid. Under
        #      the old vmap that grid was stacked MAX_PLANETS-wide; in the scan
        #      only one source's grid is live at a time.
        tgt_idx = cand_row[slot]
        angle, shot_found = compute_lead_angle(
            state, planets[i], planets[tgt_idx], ships, state.angular_velocity
        )
        ships = jnp.where(shot_found, ships, 0.0)

        committed = committed.at[tgt_idx, bucket_row[slot]].add(ships)

        # ------------------------------------------------------------------
        # DIAGNOSTIC ONLY — nothing below feeds the action, the ledger or PPO.
        # Emitted as one stacked vector and summed post-scan (see PROBE_* below),
        # so it costs 12 floats per player-step rather than 12 x MAX_PLANETS.
        # ------------------------------------------------------------------
        tgt_is_mine = row_is_mine[slot]

        # (a) SIZE DEGENERACY — now a REGRESSION GUARD rather than a bug hunt. How
        # many DISTINCT send sizes the legal non-WAIT actions produce. When the floor
        # was applied after the fact it mapped several actions onto one size (at
        # src == FLOOR all three sent FLOOR; HALF and CAPTURE aliased across the
        # whole 10-20 band whenever the gap was under the floor), so the modal
        # decision was a 4-way head with 2-3 outcomes: the entropy bonus pushed
        # toward uniform over duplicates and COMA split credit across identical
        # consequences, making that share of the ship gradient noise. Baseline before
        # the repair: mean_distinct_sizes 1.606 of 2.243 legal, 76.5% of foreign
        # decisions containing a duplicate.
        #
        # The floor as legality took this from 0.765 to 0.562 on foreign decisions. The
        # residual was a different kind of duplicate — coincidences of the REQUIREMENT
        # rather than sizes manufactured by a round-up: ALL == CAPTURE when gap >= src
        # ("the gap exceeds everything I have"), and HALF == CAPTURE when
        # gap == floor(src/2). Both are now gone too, because CAPTURE is illegal
        # whenever its size duplicates a legal action's, so this should reach single
        # digits. HALF == ALL is impossible (floor(src/2) == src only at src == 0), so
        # there is no further pair left to remove — a residual above a few percent
        # means the size definition grew a case this reasoning does not cover.
        #
        # PAIR IT WITH mean_distinct_sizes, which must NOT move: every action the
        # distinctness rule removes is by construction a duplicate of a legal one, and
        # CAPTURE is last in the stack so it is never the FIRST occurrence of a size.
        # A drop there means the rule caught a real option.
        #
        # Counted over LEGALITY, not realized launches, so it is available whenever
        # such a decision exists rather than only when sampling cooperates.
        # Own-target decisions are split out because they are exempt from the floor.
        cand_sizes = send_sizes
        legal3 = ship_mask[:3]
        # A size counts once, at its FIRST legal occurrence: tril(-1) keeps only
        # earlier-indexed matches, so duplicates past the first are not counted.
        dup_of_earlier = jnp.any(
            jnp.tril((cand_sizes[:, None] == cand_sizes[None, :])
                     & legal3[:, None] & legal3[None, :], -1),
            axis=-1,
        )
        n_legal = jnp.sum(legal3.astype(jnp.float32))
        n_distinct = jnp.sum((legal3 & ~dup_of_earlier).astype(jnp.float32))
        # Forced-WAIT planets (n_legal == 0) are excluded so "the head is
        # degenerate" is never confused with "the gate is binding".
        probe = is_active_agent[i] & (n_legal > 0.0)
        probe_f = probe.astype(jnp.float32)
        aliased_f = (probe & (n_distinct < n_legal)).astype(jnp.float32)
        foreign_probe_f = (probe & ~tgt_is_mine).astype(jnp.float32)

        # ship_action_alias_frac is a ratio over the LEGAL set, so deleting actions
        # improves it mechanically. The honest companion is the legal COUNT on the
        # same population: if it collapsed toward 1, the head became less aliased AND
        # less expressive, and the alias figure overstates the gain. Foreign-only,
        # because that is where legality changed. Pre-repair the foreign count was
        # exactly 3.0 by construction (the old mask made HALF/ALL/CAPTURE all legal
        # whenever any target was free), so this needs no before-run to compare
        # against; foreign mean_distinct is the pair to read it with, since removing a
        # DUPLICATE costs no expressiveness while removing a distinct size does.
        foreign_legal_f = n_legal * foreign_probe_f
        foreign_distinct_f = n_distinct * foreign_probe_f

        # MEASURED once by a within-run counterfactual of the old sizing scheme on the
        # same decisions (16 env x 120 step, untrained), then removed: per foreign
        # decision the repair deleted 0.887 legal actions, of which 0.577 carried a
        # DISTINCT size and 0.310 were duplicates. So the alias fraction's fall is
        # majority-denominator, and the distinct size lost is the constant
        # min(FLOOR, src) the round-up manufactured — never requirement-shaped. On
        # own targets, which are floor-exempt, distinct sizes ROSE (pooled 1.606 ->
        # 1.872), so foreign is the only population where expressiveness fell.

        # (b) SIZE QUALITY, over REALIZED launches. Pre-repair reference lines, same
        # untrained setup: CAPTURE share of foreign launches 0.413 at gap >= FLOOR vs
        # 0.423 at gap < FLOOR (statistically identical — the round-up never
        # suppressed CAPTURE's SELECTION, it voided its CONSEQUENCE, since the choice
        # then sent the same FLOOR ships as HALF/ALL), sufficient_share_foreign 0.313,
        # overshoot_foreign 2.203. Post-repair, sends should move toward the
        # requirement rather than toward garrison fractions: overshoot_foreign down
        # from 2.203 toward 1.0, sufficient_share_foreign up from 0.313. The CAPTURE
        # shares are only informative once TRAINED — an untrained net has no reason
        # to prefer any action, so near-equal shares either side of the boundary are
        # expected regardless.
        # required_gross (not `required`) is the denominator on purpose: `required`
        # subtracts inbound friendlies and clamps at 1.0, so at a covered target it
        # is identically 1.0 and the ratio would just restate the ship count.
        #
        # The ships/required ratio is split by SUFFICIENCY, because the pooled ratio
        # conflates two opposite errors and lands near 0.5 — under-sending at hard
        # targets swamps over-sending at soft ones, so "toward 1" is not even the
        # right direction for the pooled form. Sufficient launches isolate overkill;
        # the sufficient SHARE isolates the hopeless attacks.
        launched_f = (ships > 0.0).astype(jnp.float32)
        foreign_launch_f = launched_f * (~tgt_is_mine).astype(jnp.float32)
        is_capture_f = (ship_action == SHIP_ACTION_CAPTURE).astype(jnp.float32)
        gap_ge_floor_f = (gap >= MIN_SOURCE_SHIPS).astype(jnp.float32)
        req_gross_here = required_gross[i, slot]
        suff_f = foreign_launch_f * (ships >= req_gross_here).astype(jnp.float32)

        # overshoot_foreign has a FLOOR-INDUCED LOWER BOUND and cannot reach 1.0.
        # Wherever required_gross < MIN_SOURCE_SHIPS the smallest LEGAL foreign send
        # already exceeds the requirement: at a 3-ship neutral required_gross is 4 and
        # the minimum legal send is 10, so the ratio is >= 2.5 no matter what the
        # policy learns. There the metric measures the floor, not the policy. The
        # _measurable variant conditions on required_gross >= MIN_SOURCE_SHIPS, and
        # req_ge_floor_share says how much of the population that leaves — read the
        # share first, because if it is small the unconditioned number is mostly floor
        # arithmetic and the conditioned one is the only one about behaviour.
        req_ge_floor_f = (req_gross_here >= MIN_SOURCE_SHIPS).astype(jnp.float32)
        suff_meas_f = suff_f * req_ge_floor_f

        # `gap >= src` is the band where CAPTURE degenerated to ALL, now illegal.
        # MEASURED, not inferred: sufficiency is only an UPPER BOUND on it. gap is net
        # of both friendly inbound and sibling commitments (gap = max(required -
        # already, 0), required = max(required_gross - friendly_win, 1)), so gap >= src
        # implies required_gross >= src + friendly_win + already, hence insufficiency —
        # the containment runs ONE WAY, with slack exactly friendly_win + already. Both
        # of those are quantities the bucketed ledger and the covered gate made bite
        # harder, so those mechanisms SHRINK the population this rule touches. Reported
        # at decision level (denominator foreign_probe_count, which is what
        # mean_legal_ship_actions_foreign is over) and at launch level (beside
        # foreign_gap_ge_floor).
        gap_ge_src_f = (gap >= src).astype(jnp.float32)

        # DENOMINATOR CONSEQUENCE of the rule: CAPTURE is now legal on a foreign target
        # only when the gap clears the floor AND falls short of the garrison, so
        # capture_share_foreign and capture_share_foreign_gap_ge_floor are measured over
        # populations where CAPTURE is partly illegal by construction and WILL fall
        # mechanically. The 0.372 / 0.469 readings are NOT comparable across this
        # change; this conditioned share is. (The gap == floor(src/2) coincidence is
        # left in the population: it is a measure-zero-ish integer accident, and
        # excluding it would need the size vector, not just the gap.)
        capture_legal_pop_f = foreign_launch_f * gap_ge_floor_f * (1.0 - gap_ge_src_f)

        probe_vec = jnp.stack([
            probe_f,                                    # 0 size_probe_count
            n_distinct * probe_f,                       # 1 distinct_sizes_sum
            n_legal * probe_f,                          # 2 legal_actions_sum
            aliased_f,                                  # 3 aliased_count
            foreign_probe_f,                            # 4 foreign_probe_count
            aliased_f * foreign_probe_f,                # 5 aliased_foreign_count
            foreign_launch_f,                           # 6 foreign_launches
            foreign_launch_f * is_capture_f,            # 7 capture_foreign
            foreign_launch_f * gap_ge_floor_f,          # 8 foreign_gap_ge_floor
            foreign_launch_f * gap_ge_floor_f * is_capture_f,  # 9 capture_foreign_gap_ge_floor
            foreign_launch_f * ships,                   # 10 foreign_ships_sum
            foreign_launch_f * req_gross_here,          # 11 foreign_required_gross_sum
            suff_f,                                     # 12 foreign_sufficient
            suff_f * ships,                             # 13 foreign_suff_ships_sum
            suff_f * req_gross_here,                    # 14 foreign_suff_req_sum
            foreign_legal_f,                            # 15 foreign_legal_sum
            foreign_distinct_f,                         # 16 foreign_distinct_sum
            foreign_launch_f * req_ge_floor_f,          # 17 foreign_req_ge_floor
            suff_meas_f,                                # 18 foreign_suff_meas
            suff_meas_f * ships,                        # 19 foreign_suff_meas_ships_sum
            suff_meas_f * req_gross_here,               # 20 foreign_suff_meas_req_sum
            foreign_probe_f * gap_ge_src_f,             # 21 foreign_dec_gap_ge_src
            foreign_launch_f * gap_ge_src_f,            # 22 foreign_gap_ge_src
            capture_legal_pop_f,                        # 23 foreign_capture_legal_pop
            capture_legal_pop_f * is_capture_f,         # 24 capture_foreign_capture_legal
        ])

        return (committed, key), (slot, ship_action, target_lp, ship_lp, eff_mask,
                                  ship_mask, ships, angle, shot_found, probe_vec)

    rng, scan_rng = jax.random.split(rng)
    # Ledger carry: ships committed to each target, split by arrival bucket. Lives
    # only in the scan carry — nothing bucketed is stored on the Transition and no
    # gradient flows through it, so the (MAX_PLANETS, NUM_CLAIM_BUCKETS) = (40, 13)
    # float32 is discarded at scan exit.
    _, scan_out = jax.lax.scan(
        claim_step,
        (jnp.zeros((MAX_PLANETS, NUM_CLAIM_BUCKETS)), scan_rng),
        jnp.arange(MAX_PLANETS),
    )
    (slots_o, ship_actions_o, target_lp_o, ship_lp_o,
     eff_mask_o, ship_mask_o, ships_o, angles_o, shot_found_o, probe_vec_o) = scan_out

    # Sums are permutation-invariant, so the diagnostic vector needs no unsort. This
    # is why it is reduced HERE rather than carried per-planet through the
    # Transition: 25 floats per player-step instead of 25 x MAX_PLANETS, which
    # matters given how tight the rollout memory budget is. Order must match the
    # jnp.stack in claim_step.
    (size_probe_count, distinct_sizes_sum, legal_actions_sum, aliased_count,
     foreign_probe_count, aliased_foreign_count, foreign_launches,
     capture_foreign, foreign_gap_ge_floor, capture_foreign_gap_ge_floor,
     foreign_ships_sum, foreign_required_gross_sum, foreign_sufficient,
     foreign_suff_ships_sum, foreign_suff_req_sum,
     foreign_legal_sum, foreign_distinct_sum, foreign_req_ge_floor,
     foreign_suff_meas, foreign_suff_meas_ships_sum, foreign_suff_meas_req_sum,
     foreign_dec_gap_ge_src, foreign_gap_ge_src, foreign_capture_legal_pop,
     capture_foreign_capture_legal) = jnp.sum(probe_vec_o, axis=0)

    def unsort(vals, dtype):
        """Scan emits results in `order`; put each planet's result back at its
        own index. `order` is a permutation, so this is a plain scatter."""
        return jnp.zeros((MAX_PLANETS,) + vals.shape[1:], dtype=dtype).at[order].set(vals)

    sampled_cand_slot = unsort(slots_o, jnp.int32)
    ship_action = unsort(ship_actions_o, jnp.int32)
    target_log_prob = unsort(target_lp_o, jnp.float32)
    ship_log_prob = unsort(ship_lp_o, jnp.float32)
    target_mask = unsort(eff_mask_o, bool)
    # The REALIZED ship-action mask, stored because PPO cannot rebuild it: legality
    # depends on the send sizes, hence on the source garrison and on the ledger gap
    # at this planet's position in the garrison ordering, none of which is on the
    # Transition. (MAX_PLANETS, NUM_SHIP_ACTIONS) bool = 160 bytes per player-step,
    # ~2 MB for a 64-env x 128-step rollout; it replaces the 40-byte
    # `has_free_target` it subsumes, so the net cost is ~1.5 MB.
    ship_action_mask = unsort(ship_mask_o, bool)
    ships_to_send = unsort(ships_o, jnp.float32)
    angles = unsort(angles_o, jnp.float32)
    shot_found = unsort(shot_found_o, bool)

    sampled_target_idx = jnp.take_along_axis(
        candidate_indices, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    sampled_capture_legal = jnp.take_along_axis(
        capture_legal_mask, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    sampled_tgt_is_mine = is_mine[sampled_target_idx]

    log_probs = jnp.where(is_active_agent, target_log_prob + ship_log_prob, 0.0)

    # --- COMA counterfactual per-planet advantage (target-choice dimension) ---
    # Q over each planet's candidate target slots, conditioned on the global
    # summary + a leave-one-out encoding of every OTHER planet's chosen action.
    # baseline = E_pi[Q] marginalizes THIS planet's target choice; the advantage
    # Q_chosen - baseline is high only when this planet's specific target beat
    # what it would have done on average given its siblings' actions -> teaches
    # division of labor. Precomputed from behavior-policy params and stored as a
    # fixed advantage, then BLENDED with the temporal GAE advantage in
    # ppo_update_step (it is a refinement, not a replacement — on its own it
    # carries no reward signal at all).
    coma_q = model.apply(
        params, embeddings, pooled_summary, sampled_cand_slot, ship_action,
        is_active_agent, method=model.coma_q,
    )  # (MAX_PLANETS, MAX_VISIBLE_TARGETS)
    # Same effective mask the actor sampled under, so the baseline marginalizes
    # over exactly the distribution that produced the action.
    target_probs = jax.nn.softmax(mask_target_score(raw_target_score, target_mask), axis=-1)
    coma_baseline = jnp.sum(target_probs * coma_q, axis=-1)  # (MAX_PLANETS,)
    coma_q_chosen = jnp.take_along_axis(
        coma_q, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)  # (MAX_PLANETS,)
    coma_adv = jnp.where(is_active_agent, coma_q_chosen - coma_baseline, 0.0)

    # ships_to_send is already zeroed where no intercept exists (see claim_step),
    # so shot_found is folded in twice here — harmless, and keeps the launch
    # predicate readable as the full conjunction it represents.
    can_launch = (
        is_active_agent
        & shot_found
        & (ship_action != SHIP_ACTION_WAIT)
        & (ships_to_send > 0)
    )

    from_ids = jnp.where(can_launch, planets[:, 0], -1.0)
    ships_to_send = jnp.where(can_launch, ships_to_send, 0.0)
    angles = jnp.where(can_launch, angles, 0.0)  # value irrelevant when not launching (from_id=-1)

    # Cross-step redundancy diagnostic: friendly fleets ALREADY in flight that
    # land in the same window were, by themselves, enough to flip the chosen
    # target — so this launch adds nothing. The same-step duplicate counter in
    # training.metrics cannot see this case, which is the one that dominates in
    # replays (A launches at step t, B at the same target at step t+3).
    #
    # RESTRICTED TO FOREIGN TARGETS. Without that term this counted own-target
    # reinforcement too, where the predicate is incoherent: it compares inbound
    # friendlies against the ships needed to CAPTURE a planet you already hold.
    # Measured, that was 153 of 194 flagged launches — 79% — so the headline
    # "cross-step double-attack" number was mostly not double-attacks, and it moved
    # only -20% under a gate that cut genuine foreign redundancy by -78%. It also
    # explains the earlier reading that 95% of "redundant" launches were HALF/ALL:
    # CAPTURE is illegal on own targets, so a population that is 79% own-target is
    # necessarily almost all HALF/ALL. That was a composition artifact, not evidence
    # that the garrison-fraction actions were driving the redundancy.
    chosen_friendly_win = jnp.take_along_axis(
        friendly_in_window, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    chosen_required_gross = jnp.take_along_axis(
        required_gross, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    redundant_inbound = (
        can_launch
        & (~sampled_tgt_is_mine)
        & (chosen_friendly_win >= chosen_required_gross)
    )

    action_block = jnp.stack([from_ids, angles, ships_to_send], axis=-1)[:MAX_ACTIONS_PER_PLAYER]
    if MAX_PLANETS < MAX_ACTIONS_PER_PLAYER:
        pad = jnp.full((MAX_ACTIONS_PER_PLAYER - MAX_PLANETS, 3), -1.0)
        pad = pad.at[:, 1:].set(0.0)
        action_block = jnp.concatenate([action_block, pad], axis=0)

    transition_data = dict(
        candidate_features=candidate_features,
        candidate_mask=candidate_mask,
        capture_legal_mask=capture_legal_mask,
        target_mask=target_mask,
        pooled_summary=pooled_summary,
        sampled_cand_slot=sampled_cand_slot,
        ship_action=ship_action,
        is_active_agent=is_active_agent,
        ship_action_mask=ship_action_mask,
        old_log_prob=log_probs,
        old_value=state_value,
        old_coma_adv=coma_adv,
        sampled_tgt_is_mine=sampled_tgt_is_mine,
        # Diagnostic-only (not consumed by PPO): the concrete target planet each
        # source chose, whether it actually launched, and whether that launch was
        # redundant with fleets already inbound. Extra dict keys are ignored by
        # every make_transition builder.
        sampled_target_idx=sampled_target_idx,
        sampled_bucket=jnp.take_along_axis(
            eta_bucket, sampled_cand_slot[:, None], axis=1
        ).squeeze(-1),
        # Raw ETA as well as its bucket. The ledger can only afford the bucketed
        # form (an exact +-ARRIVAL_WINDOW_HALF test would need every claim's ETA
        # in the scan carry, compared pairwise). The METRIC already does a (P, P)
        # pairwise compare, so it can afford the exact form — which is how the
        # ledger's boundary leakage becomes a measured number instead of an
        # assumed-small one.
        sampled_eta=jnp.take_along_axis(
            eta, sampled_cand_slot[:, None], axis=1
        ).squeeze(-1),
        can_launch=can_launch,
        redundant_inbound=redundant_inbound,
        ships_launched=ships_to_send,
        # Ships that must LAND to flip the CHOSEN target, as this source computed it.
        # Pairs with ships_launched to answer "was my fleet necessary given who else
        # is co-arriving" — the joint-sufficiency split in training.metrics. Already
        # computed above for redundant_inbound, so this costs one dict entry and no
        # arithmetic; it is transient within a step (only Transition fields and the
        # scalar step_metrics are stacked across the rollout scan), so no memory.
        chosen_required_gross=chosen_required_gross,
        # Ship-action size degeneracy + the pre-repair baseline for requirement-
        # shaped sends, pre-reduced to scalars (see the probe_vec in the scan).
        size_probe_count=size_probe_count,
        distinct_sizes_sum=distinct_sizes_sum,
        legal_actions_sum=legal_actions_sum,
        aliased_count=aliased_count,
        foreign_probe_count=foreign_probe_count,
        aliased_foreign_count=aliased_foreign_count,
        foreign_launches=foreign_launches,
        capture_foreign=capture_foreign,
        foreign_gap_ge_floor=foreign_gap_ge_floor,
        capture_foreign_gap_ge_floor=capture_foreign_gap_ge_floor,
        foreign_ships_sum=foreign_ships_sum,
        foreign_required_gross_sum=foreign_required_gross_sum,
        foreign_sufficient=foreign_sufficient,
        foreign_suff_ships_sum=foreign_suff_ships_sum,
        foreign_suff_req_sum=foreign_suff_req_sum,
        # Honest companions: the alias FRACTION is a ratio over the legal set, so
        # deleting illegal actions improves it mechanically. These give the legal and
        # distinct COUNTS on the same foreign population.
        foreign_legal_sum=foreign_legal_sum,
        foreign_distinct_sum=foreign_distinct_sum,
        # overshoot_foreign restricted to the sub-population where it can measure the
        # policy rather than the floor, plus the share that leaves.
        foreign_req_ge_floor=foreign_req_ge_floor,
        foreign_suff_meas=foreign_suff_meas,
        foreign_suff_meas_ships_sum=foreign_suff_meas_ships_sum,
        foreign_suff_meas_req_sum=foreign_suff_meas_req_sum,
        # The band where CAPTURE degenerated to ALL and is now illegal, plus the only
        # population over which the CAPTURE share stays comparable across that change.
        foreign_dec_gap_ge_src=foreign_dec_gap_ge_src,
        foreign_gap_ge_src=foreign_gap_ge_src,
        foreign_capture_legal_pop=foreign_capture_legal_pop,
        capture_foreign_capture_legal=capture_foreign_capture_legal,
    )

    return action_block, transition_data


def act_for_all_players(model, params, state, num_agents, rng,
                         forecast_instability, forecast_fleet_loss_risk):
    """
    Runs act_for_player across all MAX_AGENTS slots via vmap (shared params,
    per-player self_player and rng). num_agents/forecast channels are computed
    once and broadcast (in_axes=None), not vmapped — they don't vary per
    player.

    Returns:
      action_blocks: (MAX_AGENTS, MAX_ACTIONS_PER_PLAYER, 3) — directly usable
        as the `actions` argument to process_fleet_launches / step_game.
      transition_data: dict of arrays, each with a leading MAX_AGENTS axis —
        per-player cached rollout data (candidate_features, masks, etc.)
    """
    player_ids = jnp.arange(MAX_AGENTS)
    rngs = jax.random.split(rng, MAX_AGENTS)

    action_blocks, transition_data = jax.vmap(
        act_for_player,
        in_axes=(None, None, None, 0, None, 0, None, None),
    )(model, params, state, player_ids, num_agents, rngs,
      forecast_instability, forecast_fleet_loss_risk)

    return action_blocks, transition_data
