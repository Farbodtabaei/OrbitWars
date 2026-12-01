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
from typing import NamedTuple

import jax
import jax.numpy as jnp

from training.mappo import (
    Transition, compute_ship_action_mask, apply_ship_action_mask,
)

from training.config import (
    MAX_PLANETS, MAX_VISIBLE_TARGETS, MAX_ACTIONS_PER_PLAYER, MAX_AGENTS,
    SHIP_ACTION_HALF, SHIP_ACTION_ALL, SHIP_ACTION_WAIT, SHIP_ACTION_CAPTURE,
    MIN_SOURCE_SHIPS, COVERED_MARGIN,
)
from physics.lead_angle import (
    compute_lead_angle, arrival_step, min_ships_to_arrive_by, substep_times,
)
from physics.physics_masking_jax import (
    predict_all_fleet_arrival_timelines, arrival_cumulative, claim_bucket,
    NUM_CLAIM_BUCKETS, HORIZON_STEPS,
)
from features.pairwise_features import compute_pairwise_features
from features.vision import select_visible_targets_all_sources, gather_visible_features
from models.policy_network import build_pooled_summary, mask_target_score

from models.heuristic_agent import agent as heuristic_agent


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


def eta_for_size(state, source_indices, target_indices, ships) -> jnp.ndarray:
    """Arrival STEP for a fleet of `ships` flying source -> target.

    Solves the orbital intercept, so this is the time the fleet is ACTUALLY in the
    air — which is what the target grows for, and what decides whose in-flight
    fleets land alongside it. Broadcasts over whatever shape the indices have.

    An integer engine step, not a continuous time, because that is what everything
    downstream keys on: `required_at_eta` reads the target's forecast at one step and
    `claim_bucket` books the claim against one step. `arrival_step` gets that step by
    replaying the engine's own two collision sweeps instead of rounding a continuous
    intercept time up — exact on 630 of 630 real landings against 613 for the rounding.
    """
    steps, _ = arrival_step(
        state.planets[source_indices, 2], state.planets[source_indices, 3],
        state.planets[target_indices, 2], state.planets[target_indices, 3],
        state.planets[target_indices, 4], ships, state.angular_velocity,
        state.planets[source_indices, 4],
    )
    return steps


def estimate_eta_steps(state, candidate_indices) -> jnp.ndarray:
    """(MAX_PLANETS, MAX_VISIBLE_TARGETS) reference ETA, from a half-garrison fleet.

    A reference only, because it has to be computed before any size is chosen: it
    feeds the pre-decision pruning gates (target saturation, `covered`) and seeds
    the capture solve. Every ETA attached to a size we actually launch is solved for
    that size — see `resolve_capture_size` and the claim scan.
    """
    ref_ships = jnp.maximum(jnp.floor(state.planets[:, 5] * 0.5), 1.0)[:, None]
    sources = jnp.broadcast_to(
        jnp.arange(MAX_PLANETS)[:, None], candidate_indices.shape
    )
    return eta_for_size(
        state, sources, candidate_indices,
        jnp.broadcast_to(ref_ships, candidate_indices.shape),
    )


class TargetForecast(NamedTuple):
    """What every planet looks like at every arrival step, given the fleets in flight.

    `ships[p, k]` and `mine[p, k]` describe the planet a fleet landing at step k
    meets: every step before k fully resolved, plus step k's own production, before
    step k's combat. The `_alone` pair is the same replay with our own in-flight
    fleets deleted, so a requirement measured against it takes no credit for help
    already on the way.
    """
    ships: jnp.ndarray
    mine: jnp.ndarray
    ships_alone: jnp.ndarray
    mine_alone: jnp.ndarray


def forecast_targets(state, self_player, friendly_cum, enemy_cum):
    """Replay every planet forward through the fleets already in flight.

    Pooling the earlier arrivals into a net was not merely loose, it was wrong in
    the UNDER-send direction: a neutral holding 15 ships with an ally of 15 and an
    enemy of 30 both landing before us netted to "nothing left, send 1", when what
    actually happens is that the enemy's 30 fight the garrison on their own, 15 of
    them survive and capture it, and we arrive at a producing enemy planet. The
    engine test flew exactly that and the 1-ship fleet bounced.

    Replaying costs less than the thing it replaces: one scan over HORIZON_STEPS
    for all MAX_PLANETS once per decision, where the pooled form was recomputed per
    candidate and per enumerated arrival time inside the capture solve.

    Mirrors `planet_production` then `resolve_combat` (engine): production lands on
    owned planets only, same-step arrivals annihilate 1:1 across the two sides, the
    surplus reinforces its own planet or attacks anyone else's, and a capture needs
    STRICTLY more than the garrison. Sides are collapsed to ours/theirs, which is
    exact for two players and is already how the arrival timelines are split.
    """
    prod = state.planets[:, 6]
    owner = state.planets[:, 1]
    is_mine = (owner == self_player.astype(jnp.float32)) & state.planet_mask
    side0 = jnp.where(is_mine, 1.0, jnp.where(owner < -0.5, 0.0, -1.0))
    ships0 = state.planets[:, 5]

    # Arrivals AT step k, from the strictly-before-k cumulative.
    lo, hi = 0, HORIZON_STEPS + 1
    f_at = friendly_cum[:, lo + 1:hi + 1] - friendly_cum[:, lo:hi]
    e_at = enemy_cum[:, lo + 1:hi + 1] - enemy_cum[:, lo:hi]

    # Step k applies its production tick and then resolves its combat, so a fleet
    # landing at step k meets k ticks -- measured against the engine, the garrison it
    # fought was g0 + k * prod in 12 of 12 owned-target flights. There is no step 0,
    # hence the flag.
    is_step = (jnp.arange(HORIZON_STEPS + 1) >= 1).astype(jnp.float32)

    def replay(f_by_step):
        # Production is carried as a TICK COUNT and multiplied once, never summed a
        # step at a time. Adding prod 100 times in float32 drifts by ~1e-4, and
        # `required` floors the garrison, so a target sitting exactly on an integer
        # (15 ships, production 0.3, ten ticks) came out one ship short of what it
        # needed. The count is exact and the multiply is one operation.
        def one_step(carry, arrivals):
            base, ticks, side = carry
            f, e, tick = arrivals
            ticks = ticks + tick * (side != 0.0)
            ships = base + prod * ticks
            met = (ships, side)

            survivor = jnp.abs(f - e)
            s_side = jnp.sign(f - e)
            acts = survivor > 0.0
            same = acts & (s_side == side)
            hit = acts & (s_side != side)
            left = ships - survivor
            took = hit & (left < 0.0)
            fought = jnp.where(same, ships + survivor,
                               jnp.where(took, -left, jnp.where(hit, left, ships)))
            return (jnp.where(acts, fought, base),
                    jnp.where(acts, 0.0, ticks),
                    jnp.where(took, s_side, side)), met

        zeros = jnp.zeros_like(ships0)
        _, (ships_t, side_t) = jax.lax.scan(
            one_step, (ships0, zeros, side0), (f_by_step.T, e_at.T, is_step)
        )
        return ships_t.T, (side_t > 0.5).T

    ships, mine = replay(f_at)
    ships_alone, mine_alone = replay(jnp.zeros_like(f_at))
    return TargetForecast(ships, mine, ships_alone, mine_alone)


def required_at_eta(forecast, target_indices, friendly_cum, enemy_cum, eta):
    """Ships that must LAND to flip `target_indices`, given OUR arrival time `eta`.

    Shape-polymorphic in (target_indices, eta): the pre-scan call passes the whole
    (P, T) candidate grid, the capture solve passes one scalar target and a vector
    of candidate arrival times.

    Returns (required, required_alone, friendly_inbound):
      required_alone   — what THIS planet must land on its own, against a forecast
                         with none of our in-flight fleets in it.
      required         — the same with that help counted, floored at 1.
      friendly_inbound — friendly ships due to land by our step, for the `covered`
                         gate.

    Time-ORDERED, because the engine resolves combat step by step and the three
    cases are genuinely different:

      * Arrivals in OUR step pool per side and cancel 1:1 before anything touches
        the garrison, so an enemy fleet landing WITH us adds exactly its size to
        what we need and a friendly one subtracts exactly its size. That is the
        only place `garrison + enemy + 1` is the right formula.
      * Arrivals BEFORE us have already fought, and `forecast` has already played
        them out — including a target that changes hands en route, and the
        production it earns from the step it actually fell.
      * Arrivals AFTER us cannot defend against us at all.

    A symmetric +-window got the last two wrong at once, and the engine test caught
    it: a neutral target with 25 ships and an enemy fleet of 12 landing SEVEN STEPS
    AFTER us was sized at 38 (25 + 12 + 1) where 26 sufficed.

    Not monotone in eta — a friendly fleet landing at step 12 helps a fleet of ours
    landing at 12 and does nothing for one landing at 13 — which is why
    `resolve_capture_size` enumerates arrival times instead of searching sizes.
    """
    # Our fleet resolves on the first integer step at which it has reached the
    # surface, which is what the arrival timelines are indexed by.
    step = jnp.clip(jnp.ceil(eta), 0.0, float(HORIZON_STEPS)).astype(jnp.int32)

    f_before = friendly_cum[target_indices, step]
    f_at = friendly_cum[target_indices, step + 1] - f_before
    e_at = enemy_cum[target_indices, step + 1] - enemy_cum[target_indices, step]

    def need(garrison, already_ours):
        # Strictly more than the garrison, and the enemy landing with us cancels
        # 1:1 first. Nothing to flip if it is ours by the time we land.
        return jnp.where(already_ours, 1.0, jnp.floor(garrison + e_at) + 1.0)

    gross = need(forecast.ships[target_indices, step],
                 forecast.mine[target_indices, step])
    required_alone = need(forecast.ships_alone[target_indices, step],
                          forecast.mine_alone[target_indices, step])
    return jnp.maximum(gross - f_at, 1.0), required_alone, f_before + f_at


def compute_required_to_take(state, self_player, candidate_indices,
                             friendly_cum, enemy_cum, eta):
    """`required_at_eta` over the whole (source, candidate) grid at the reference ETA."""
    forecast = forecast_targets(state, self_player, friendly_cum, enemy_cum)
    return required_at_eta(forecast, candidate_indices, friendly_cum, enemy_cum, eta)


def resolve_capture_size(state, source_index, target_index, forecast,
                          friendly_cum, enemy_cum, committed, src):
    """The smallest CAPTURE size that flips one target: (ships, eta, suffices).

    Self-referential, which is the whole difficulty: a fleet's speed depends on its
    size, so its arrival time does, so how much the target grows before it lands
    does, so how many ships are `required` does — and that is the size. Worse,
    `required_at_eta` is not monotone in the arrival time (an in-flight friendly only
    helps a fleet landing in its own step, so one substep later the requirement jumps
    up), so there is no closed form, no sound bisection, and climbing from an estimate
    can walk right past the answer.

    It is still solvable exactly, because arrival times are DISCRETE: the intercept
    search can only return a point of `substep_times()`, and the step a fleet actually
    resolves on is an integer. So enumerate arrival times, not sizes.

      * For each candidate arrival time t, the smallest fleet that can be there by
        then is `min_ships_to_arrive_by` (the speed law inverted), and the smallest
        fleet that suffices if it lands at t is `required(t) - already(t)`. Take the
        max of the two: that is the only size worth considering for time t.
      * A fleet that size may arrive EARLIER than t, where the requirement is a
        different number, so each candidate is re-checked at its OWN `arrival_step`
        and its own ledger bucket. Nothing is trusted at the time it was solved for.
        That re-check is the engine's own collision sweeps, not a rounded intercept
        time, so a candidate that survives it is judged against the step the fleet
        really lands on.
      * Answer = the smallest candidate that survives that check.

    That is the true minimum, not an approximation of it. Let n* be the smallest
    feasible size and E* its arrival time. At t = E* the candidate is
    max(min_ships(E*), required(E*) - already(E*)) <= n*; being <= n* it cannot
    arrive later than E*, and being >= min_ships(E*) it cannot arrive earlier, so it
    arrives exactly at E* — where it is feasible by construction. Minimality of n*
    then forces it to BE n*.

    `suffices` False means no size in [1, src] flips the target, geometry included
    (a target the fleet cannot even reach inside CANDIDATE_HORIZON lands here too).
    The size returned is then `src`, so the size diagnostics still read it as "the
    need exceeded what this planet could send"; the mask makes CAPTURE illegal
    either way.
    """
    times = substep_times()
    reach_ships, reachable = min_ships_to_arrive_by(
        state.planets[source_index, 2], state.planets[source_index, 3],
        state.planets[target_index, 2], state.planets[target_index, 3],
        state.planets[target_index, 4], times, state.angular_velocity,
        state.planets[source_index, 4],
    )
    req_t, _, _ = required_at_eta(
        forecast, target_index, friendly_cum, enemy_cum, times
    )
    need_t = jnp.ceil(req_t - committed[target_index, claim_bucket(times)])
    cand = jnp.maximum(jnp.maximum(reach_ships, need_t), 1.0)

    eta_c = eta_for_size(state, source_index, target_index, cand)
    req_c, _, _ = required_at_eta(
        forecast, target_index, friendly_cum, enemy_cum, eta_c
    )
    already_c = committed[target_index, claim_bucket(eta_c)]

    feasible = reachable & (cand <= src) & ((cand + already_c) >= req_c)
    best = jnp.min(jnp.where(feasible, cand, jnp.inf))
    suffices = jnp.isfinite(best)
    ships = jnp.where(suffices, best, src)
    eta = eta_for_size(state, source_index, target_index, jnp.maximum(ships, 1.0))
    return ships, eta, suffices


def compute_send_sizes(src, capture_ships):
    """(3,) float — ships HALF / ALL / CAPTURE would each send, in that order.

    The single definition of send size, shared by the legality mask, the realized
    launch and the size diagnostic. No MIN_SOURCE_SHIPS floor here: the floor is a
    legality condition in `compute_ship_action_mask`, never a round-up.

    HALF and ALL are exact by construction. `capture_ships` comes from
    `resolve_capture_size`, which already returns it integral and capped; the ceil
    and cap are repeated here because the engine casts the request to int32 and
    rejects an overdraft outright (`step_game`), so a fractional size would fly one
    ship short of a target it had computed exactly and an oversized one would not
    fly at all. Keeping them here makes this total for any caller — the enumeration
    in tests/capture_size_test.py leans on that.
    """
    return jnp.stack([
        jnp.floor(src * 0.5), src, jnp.minimum(jnp.ceil(capture_ships), src),
    ])


def compute_capture_sufficiency(state, self_player, candidate_indices, candidate_mask):
    """"Could this source flip this target on its own, right now?"

    An INPUT FEATURE for the ship-action head, not a legality gate; the gate it
    used to be made a lone planet out-shipping the target the only way to attack,
    which put multi-planet assault outside the action space.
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
    capture_sufficiency = compute_capture_sufficiency(state, self_player, candidate_indices, candidate_mask)

    friendly_timeline, enemy_timeline = predict_all_fleet_arrival_timelines(
        state, self_player.astype(jnp.float32)
    )
    friendly_cum = arrival_cumulative(friendly_timeline)
    enemy_cum = arrival_cumulative(enemy_timeline)

    # One replay of every planet's future, shared by the pre-scan grid and by every
    # arrival time the capture solve enumerates.
    target_forecast = forecast_targets(state, self_player, friendly_cum, enemy_cum)

    eta = estimate_eta_steps(state, candidate_indices)
    required, required_alone, friendly_inbound = required_at_eta(
        target_forecast, candidate_indices, friendly_cum, enemy_cum, eta
    )
    # Which arrival-time bucket each (source, candidate) launch would land in, at
    # the reference ETA. Makes the sibling-commitment LEDGER time-resolved to match
    # `required`. Reads only; a launch is BOOKED at the bucket of its actual size.
    eta_bucket = claim_bucket(eta)              # (P, T) int32

    planets = state.planets
    is_mine = (planets[:, 1] == self_player.astype(jnp.float32)) & state.planet_mask
    is_active_agent = is_mine & jnp.any(candidate_mask, axis=1)

    pooled_summary = build_pooled_summary(features_full, valid_mask)

    # Static check: checkpoints from before the team critic still act.
    with_team = "team_critic" in params["params"]
    model_out = model.apply(
        params, candidate_features, candidate_mask, capture_sufficiency, pooled_summary,
        is_active_agent, with_team_value=with_team,
    )
    raw_target_score, embeddings, planet_value = model_out[:3]
    team_heads = model_out[3] if with_team else planet_value

    # Ship logits for EVERY (source, candidate) pair up front, so the sequential
    # claim scan below contains no network calls — only cheap array ops. This is
    # what keeps an autoregressive policy affordable: one forward pass, then a
    # 40-step scan of pure arithmetic.
    ship_logits_all = model.apply(
        params, embeddings, capture_sufficiency, method=model.ship_action_logits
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
        # Only ships landing in the SAME arrival window count against a target; a
        # sibling due 50 steps later is not helping take it now. At reference ETA
        # here because this feeds the pre-decision gates; the realized launch reads
        # the ledger at its own exact bucket.
        already = committed[cand_row, bucket_row]        # (T,)
        row_is_mine = cand_is_mine[i]

        # A foreign target leaves this planet's candidate set only once enough
        # CO-ARRIVING ships are committed to flip it, so massing still forms while
        # overkill is suppressed. Own planets never saturate.
        #
        # `covered` extends the same idea to fleets already in flight, and compares
        # against `required_alone` on purpose: `required` already nets those fleets
        # out and is floored at 1.0, so testing against it would be circular.
        # COVERED_MARGIN > 1 because an in-flight friendly can still be intercepted.
        covered = friendly_inbound[i] >= required_alone[i] * COVERED_MARGIN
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

        # Sizes are decided BEFORE legality, because legality is a property of the
        # size: a source that cannot put MIN_SOURCE_SHIPS behind any single action has
        # only WAIT against a foreign target, and its garrison accumulates instead of
        # dribbling. Accumulating is not even a delay — the speed curve is steep
        # enough at the low end that waiting to 10 and launching ARRIVES EARLIER than
        # a 3-ship fleet sent now, with 3.3x the ships.
        src = src_ships_floor[i]
        tgt_idx = cand_row[slot]
        capture_ships, _capture_eta, capture_suffices = resolve_capture_size(
            state, i, tgt_idx, target_forecast, friendly_cum, enemy_cum, committed, src,
        )
        send_sizes = compute_send_sizes(src, capture_ships)

        ship_mask = compute_ship_action_mask(
            row_is_mine[slot], has_free, send_sizes, capture_suffices
        )
        ship_logits = apply_ship_action_mask(ship_logits_all[i, slot], ship_mask)
        if greedy:
            ship_action = jnp.argmax(ship_logits)
        else:
            ship_action = jax.random.categorical(ship_key, ship_logits)
        ship_lp = jax.nn.log_softmax(ship_logits)[ship_action]

        # No post-hoc resizing: the sampled action's size IS what flies.
        ships = jnp.where(
            ship_action == SHIP_ACTION_WAIT,
            0.0,
            send_sizes[jnp.minimum(ship_action, SHIP_ACTION_CAPTURE)],
        )
        ships = jnp.where(is_active_agent[i], ships, 0.0)

        # Aiming is solved inside the scan, not by a post-scan vmap, for two
        # reasons. Correctness: a launch with no valid intercept never reaches the
        # engine, so booking its ships would tell later siblings a target was covered
        # when nothing was flying at it. Memory: compute_lead_angle builds a
        # (CANDIDATE_HORIZON*SUBSTEPS, MAX_PLANETS) obstruction grid, and only one
        # source's grid is live at a time here.
        angle, shot_found = compute_lead_angle(
            state, planets[i], planets[tgt_idx], ships, state.angular_velocity
        )
        ships = jnp.where(shot_found, ships, 0.0)

        # Booked at the bucket the LAUNCHED fleet actually lands in, solved for its
        # own size — not at the reference bucket. A 12-ship capture and a 200-ship
        # dump at the same target arrive many steps apart, and telling siblings
        # otherwise is how phantom massing gets counted.
        launch_eta = eta_for_size(state, i, tgt_idx, ships)
        committed = committed.at[tgt_idx, claim_bucket(launch_eta)].add(ships)

        # ------------------------------------------------------------------
        # DIAGNOSTIC ONLY — nothing below feeds the action, the ledger or PPO.
        # Emitted as one stacked vector and summed post-scan (see PROBE_* below),
        # so it costs 12 floats per player-step rather than 12 x MAX_PLANETS.
        # ------------------------------------------------------------------
        tgt_is_mine = row_is_mine[slot]

        # (a) SIZE DEGENERACY, a regression guard: how many DISTINCT send sizes the
        # legal non-WAIT actions produce. Aliasing here means the head is choosing
        # among outcomes it cannot distinguish, so that share of the ship gradient is
        # noise. Should now be near zero — CAPTURE is illegal whenever its size
        # duplicates a legal action's, and HALF == ALL is impossible.
        #
        # PAIR IT WITH mean_distinct_sizes, which must NOT move: every action the
        # distinctness rule removes is a duplicate of a legal one, so a drop there
        # means the rule caught a real option instead.
        #
        # Counted over LEGALITY, not realized launches, so it does not depend on
        # sampling. Own-target decisions are split out — they are floor-exempt.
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

        # alias_frac is a ratio over the LEGAL set, so deleting actions improves it
        # mechanically. Read it with the legal COUNT on the same population: if that
        # collapsed toward 1 the head became less aliased AND less expressive, and the
        # alias figure overstates the gain. Foreign-only, since that is where legality
        # differs; pair with foreign mean_distinct, because removing a duplicate costs
        # no expressiveness while removing a distinct size does.
        foreign_legal_f = n_legal * foreign_probe_f
        foreign_distinct_f = n_distinct * foreign_probe_f

        # (b) SIZE QUALITY, over REALIZED launches. Sends should sit near the
        # requirement rather than at a garrison fraction: overshoot_foreign toward 1.0,
        # sufficient_share_foreign up. CAPTURE shares are only informative once
        # TRAINED — an untrained net has no reason to prefer any action.
        #
        # required_alone, not `required`, is the denominator: `required` subtracts
        # inbound friendlies and clamps at 1.0, so at a covered target it is
        # identically 1.0 and the ratio would just restate the ship count.
        #
        # Split by SUFFICIENCY, because the pooled ratio conflates two opposite errors
        # and lands near 0.5 — under-sending at hard targets swamps over-sending at
        # soft ones, so "toward 1" is not even the right direction for it. Sufficient
        # launches isolate overkill; the sufficient SHARE isolates hopeless attacks.
        launched_f = (ships > 0.0).astype(jnp.float32)
        foreign_launch_f = launched_f * (~tgt_is_mine).astype(jnp.float32)
        is_capture_f = (ship_action == SHIP_ACTION_CAPTURE).astype(jnp.float32)
        # The realized CAPTURE size IS the ledger gap, ceil'd and capped at the
        # garrison, so `gap >= src` below still reads as "the need exceeded what this
        # planet could send" and every band these metrics name is unchanged.
        gap = send_sizes[SHIP_ACTION_CAPTURE]
        gap_ge_floor_f = (gap >= MIN_SOURCE_SHIPS).astype(jnp.float32)
        req_alone_here = required_alone[i, slot]
        suff_f = foreign_launch_f * (ships >= req_alone_here).astype(jnp.float32)

        # overshoot_foreign has a FLOOR-INDUCED LOWER BOUND and cannot reach 1.0:
        # wherever required_alone < MIN_SOURCE_SHIPS the smallest legal foreign send
        # already exceeds it (a 3-ship neutral needs 4, the minimum send is 10), so
        # there the metric measures the floor, not the policy. The _measurable variant
        # conditions on required_alone >= MIN_SOURCE_SHIPS. Read req_ge_floor_share
        # first: if it is small, only the conditioned number is about behaviour.
        req_ge_floor_f = (req_alone_here >= MIN_SOURCE_SHIPS).astype(jnp.float32)
        suff_meas_f = suff_f * req_ge_floor_f

        # `gap >= src` is the band where CAPTURE degenerates to ALL, hence illegal.
        # Measured rather than inferred from sufficiency, which is only an upper bound
        # on it. Reported at decision level (denominator foreign_probe_count) and at
        # launch level (beside foreign_gap_ge_floor).
        gap_ge_src_f = (gap >= src).astype(jnp.float32)

        # THE hoarding metric. wait_frac conflates own-target waits and waits where
        # nothing was takeable (correct: accumulate toward MIN_SOURCE_SHIPS) with the
        # only case that is actually hoarding -- a capture was on the table and was
        # declined. CAPTURE is in ship_mask only when resolve_capture_size says the
        # send flips the target at its own arrival, so this is a WINNABLE attack.
        is_wait_f = (ship_action == SHIP_ACTION_WAIT).astype(jnp.float32)
        winnable_f = (
            foreign_probe_f * ship_mask[SHIP_ACTION_CAPTURE].astype(jnp.float32)
        )

        # DENOMINATOR GUARD: CAPTURE is legal on a foreign target only when the gap
        # clears the floor AND falls short of the garrison, so capture_share_foreign
        # and _gap_ge_floor are measured over populations where CAPTURE is partly
        # illegal by construction and fall mechanically. This conditioned share is the
        # comparable one. (The gap == floor(src/2) tie is left in: excluding it would
        # need the size vector, not just the gap.)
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
            foreign_launch_f * req_alone_here,          # 11 foreign_required_gross_sum
            suff_f,                                     # 12 foreign_sufficient
            suff_f * ships,                             # 13 foreign_suff_ships_sum
            suff_f * req_alone_here,                    # 14 foreign_suff_req_sum
            foreign_legal_f,                            # 15 foreign_legal_sum
            foreign_distinct_f,                         # 16 foreign_distinct_sum
            foreign_launch_f * req_ge_floor_f,          # 17 foreign_req_ge_floor
            suff_meas_f,                                # 18 foreign_suff_meas
            suff_meas_f * ships,                        # 19 foreign_suff_meas_ships_sum
            suff_meas_f * req_alone_here,               # 20 foreign_suff_meas_req_sum
            foreign_probe_f * gap_ge_src_f,             # 21 foreign_dec_gap_ge_src
            foreign_launch_f * gap_ge_src_f,            # 22 foreign_gap_ge_src
            capture_legal_pop_f,                        # 23 foreign_capture_legal_pop
            capture_legal_pop_f * is_capture_f,         # 24 capture_foreign_capture_legal
            winnable_f,                                 # 25 foreign_winnable
            winnable_f * is_wait_f,                     # 26 foreign_winnable_declined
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
     capture_foreign_capture_legal,
     foreign_winnable, foreign_winnable_declined) = jnp.sum(probe_vec_o, axis=0)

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
    sampled_capture_sufficiency = jnp.take_along_axis(
        capture_sufficiency, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    sampled_tgt_is_mine = is_mine[sampled_target_idx]

    log_probs = jnp.where(is_active_agent, target_log_prob + ship_log_prob, 0.0)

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
        friendly_inbound, sampled_cand_slot[:, None], axis=1
    ).squeeze(-1)
    chosen_required_gross = jnp.take_along_axis(
        required_alone, sampled_cand_slot[:, None], axis=1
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
        capture_sufficiency=capture_sufficiency,
        target_mask=target_mask,
        pooled_summary=pooled_summary,
        sampled_cand_slot=sampled_cand_slot,
        ship_action=ship_action,
        is_active_agent=is_active_agent,
        # Every planet we own at the step start has a value trace and accrues
        # attributed reward, even with nothing in vision to act on. Strictly
        # wider than is_active_agent, and the critic's mask rather than the
        # actor's.
        is_agent_alive=is_mine,
        ship_action_mask=ship_action_mask,
        old_log_prob=log_probs,
        old_value=planet_value,
        old_team_heads=team_heads,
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
        foreign_winnable=foreign_winnable,
        foreign_winnable_declined=foreign_winnable_declined,
    )

    return action_block, transition_data


def act_for_all_players_pooled(model, per_player_params, state, num_agents, rng,
                                forecast_instability, forecast_fleet_loss_risk):
    """act_for_all_players, but every player slot carries its OWN params.

    per_player_params: a params pytree whose every leaf has a leading MAX_AGENTS
    axis, so slot i is played by per_player_params[i]. This is what lets the
    learner face a frozen past checkpoint instead of an exact copy of itself --
    against a mirror the expected value of every policy is 0 by symmetry, so no
    reward term can produce a gradient.
    """
    player_ids = jnp.arange(MAX_AGENTS)
    rngs = jax.random.split(rng, MAX_AGENTS)

    return jax.vmap(
        act_for_player,
        in_axes=(None, 0, None, 0, None, 0, None, None),
    )(model, per_player_params, state, player_ids, num_agents, rngs,
      forecast_instability, forecast_fleet_loss_risk)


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
