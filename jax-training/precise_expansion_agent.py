"""
Precise Expansion Agent - JAX port of the rule-based "Stochastic Ghost" agent.

This is a faithful, fully-jittable/vmappable port of the pure-NumPy Kaggle agent in
F:/OrbitWars/submission-simple-agent/main.py (which wins 20/0 vs the network in a
collision-free sweep). It is called INSIDE @jit + vmap by the self-play trainer
(jax_selfplay_trainer.py), so every operation here must be shape-static: no Python
branches on traced values, no variable-length lists, no data-dependent shapes. The
numpy agent's mutable per-turn state (targeted_ids / ships_sent / spent_from) becomes
a lax.scan carry; its sorted candidate lists become argsort + fixed-size slices.

Strategy (mirrors the numpy agent):
  1. ADAPTIVE POSTURE  - read enemy tempo/deficit -> aggression in [0,1] -> shrink home
     reserve, lower source threshold, allow multi-target tempo when out-flooded.
  2. DEFENSE (phase 0) - reinforce owned planets that will fall to an incoming attack,
     pulling ships from nearby allies (multiple donors via the sequential scan carry).
  3. TERRITORIAL EXPANSION (phases 1-3) - lexicographic priority bands that cannot
     cross, with PRODUCTION-primary intra-band value:
        band 5  reinforce a critically-threatened owned planet (donor sends)
        band 4  affordable STATIC neutral in OUR territory   (build the home base)
        band 3  affordable neutral (other)
        band 2  affordable enemy
        band 1  deferred (unaffordable now, or rotating-and-avoided early)
     Rotating planets are avoided early (they orbit into the enemy's half and get
     overrun before the backline exists). Fleets are sized to the MINIMUM capture
     (enemy-captures-first aware), capped at a reserve fraction of the source.

Deliberate simplification vs numpy: the explicit timing-grouped COORDINATED multi-
source pass (combine 2+ sources to take one big target simultaneously) is approximated
by emergent reinforcement across the multi-pass scan. Single-source captures - the bulk
of the agent's behaviour - are ported exactly. See the module note near the scan.

Coordinate note: the engine stores planets/fleets [id, owner, Y, X, ...]; the
interception/detection helpers expect SWAPPED [id, owner, X, Y, ...] (see
swap_coordinates / swap_fleet_coordinates). The angle returned is directly correct
for the engine. This matches submission-simple-agent/main.py exactly.
"""

import jax
import jax.numpy as jnp
from jax import vmap
from jax_policy import calculate_interception_angle, swap_coordinates, swap_fleet_coordinates
from jax_strategic_agent import get_fleet_arrivals_to_planet

MAX_FLEET_SPEED = 6.0
CENTER = 50.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_ACTIONS = 20

# Fixed array sizes (cover all realistic boards: ~20-28 planets, <=14 owned per player).
MAX_SOURCES = 16        # owned source planets considered (sorted strongest-first)
NUM_TARGET_SLOTS = 30   # candidate targets (all non-comet planets; boards have <=28)
TOP_K = 3               # candidate-fallback depth (numpy uses 5; 3 keeps angle calls bounded)
CARRY = MAX_ACTIONS     # per-turn dedup/commit tracking slots
DEF_WIN = 18.0          # defense look-ahead window (steps)


@jax.jit
def generate_actions_precise_expansion(state, player_id):
    """Strategic territorial expansion with defense priority. Returns [MAX_ACTIONS, 3]."""

    planets_engine = state.planets                                  # [NP, 7] engine [id,own,Y,X,r,sh,pr]
    planets_policy = vmap(swap_coordinates)(planets_engine)         # [NP, 7] policy [id,own,X,Y,...]
    initial_planets_policy = vmap(swap_coordinates)(state.initial_planets)
    planet_mask = state.planet_mask
    fleets_policy = vmap(swap_fleet_coordinates)(state.fleets)
    fleet_mask = state.fleet_mask
    angular_velocity = state.angular_velocity
    step = state.step
    NP = planets_engine.shape[0]

    # ---- comets -----------------------------------------------------------------
    comet_ids = state.comet_planet_ids.flatten()
    not_comet_mask = vmap(lambda idx: jnp.where(
        planet_mask[idx], ~jnp.any(comet_ids == planets_engine[idx, 0]), True
    ))(jnp.arange(NP))

    # ---- precompute fleet arrivals to EVERY planet ONCE (max window) -------------
    # numpy calls get_fleet_arrivals_to_planet(...,200) per planet then filters by
    # window. We compute once and filter; this is the dominant cost (matches the
    # network opponent's precompute pattern).
    def compute_arrivals(pidx):
        valid = planet_mask[pidx]
        planet = planets_policy[pidx]
        pid = planet[0]
        init_idx = jnp.argmax(initial_planets_policy[:, 0] == pid)
        init_planet = initial_planets_policy[init_idx]

        def do(_):
            return get_fleet_arrivals_to_planet(
                planet, init_planet, fleets_policy, fleet_mask, player_id,
                angular_velocity, step, max_arrival_time=200.0)

        def zeros(_):
            nf = fleets_policy.shape[0]
            return (jnp.zeros(nf), jnp.zeros(nf), jnp.full(nf, 999.0))

        return jax.lax.cond(valid, do, zeros, operand=None)

    arr_enemy, arr_ally, arr_time = vmap(compute_arrivals)(jnp.arange(NP))  # each [NP, NF]

    def filt(idx, tmax):
        """(enemy_total, ally_total) arriving at planet idx within tmax steps."""
        m = arr_time[idx] <= tmax
        return (jnp.sum(jnp.where(m, arr_enemy[idx], 0.0)),
                jnp.sum(jnp.where(m, arr_ally[idx], 0.0)))

    def first_enemy_eta(idx):
        """Earliest enemy arrival time at planet idx (1e9 if none)."""
        has = arr_enemy[idx] > 0.0
        return jnp.min(jnp.where(has, arr_time[idx], 1e9))

    # ---- adaptive posture (port of _assess_opponents) ---------------------------
    owners = planets_engine[:, 1].astype(jnp.int32)
    pship = planets_engine[:, 5]
    is_mine_p = (owners == player_id) & planet_mask
    is_enemy_p = (owners >= 0) & (owners != player_id) & planet_mask
    fowners = fleets_policy[:, 1].astype(jnp.int32)
    fship = fleets_policy[:, 6]
    my_fleet = jnp.sum(jnp.where((fowners == player_id) & fleet_mask, fship, 0.0))
    en_fleet = jnp.sum(jnp.where((fowners != player_id) & (fowners >= 0) & fleet_mask, fship, 0.0))
    my_planets_n = jnp.sum(is_mine_p)
    en_planets_n = jnp.sum(is_enemy_p)

    tempo_ratio = en_fleet / jnp.maximum(my_fleet, 1.0)
    aggression = jnp.where(en_fleet > 15.0,
                           jnp.clip((tempo_ratio - 1.0) / 1.0, 0.0, 1.0), 0.0)
    aggression = jnp.where(en_planets_n > my_planets_n + 1,
                           jnp.maximum(aggression, 0.5), aggression)

    reserve_frac = 0.95 - 0.20 * aggression   # 0.95 calm -> 0.75 under pressure
    src_threshold = 8.0 - 3.0 * aggression    # 8 calm -> 5 under pressure
    multi_target = aggression >= 0.5

    # ---- territorial signals ----------------------------------------------------
    # centroid of our planets; in policy coords [2]=X,[3]=Y (backwards names below
    # follow the numpy helper convention but only relative distances matter).
    my_count = jnp.maximum(my_planets_n, 1)
    my_cx = jnp.sum(jnp.where(is_mine_p, planets_policy[:, 2], 0.0)) / my_count
    my_cy = jnp.sum(jnp.where(is_mine_p, planets_policy[:, 3], 0.0)) / my_count
    territory_established = jnp.minimum(1.0, my_planets_n / 8.0)

    # ---- per-planet "will be lost" mask (exclude from sources; flags band-5) -----
    def threatened_loss(pidx):
        e18, a18 = filt(pidx, DEF_WIN)
        fe = jnp.minimum(first_enemy_eta(pidx), DEF_WIN)
        defenders = pship[pidx] + planets_engine[pidx, 6] * fe + a18
        lost = (e18 > 0.0) & (e18 > defenders)
        shortfall = e18 - defenders + 1.0
        return is_mine_p[pidx] & lost, shortfall

    thr_lost_mask, thr_shortfall = vmap(threatened_loss)(jnp.arange(NP))

    # ---- source selection: owned, not comet, enough ships, NOT being lost --------
    src_eligible = is_mine_p & not_comet_mask & (pship >= src_threshold) & (~thr_lost_mask)
    src_value = jnp.where(src_eligible, pship, -1.0)
    src_order = jnp.argsort(-src_value)[:MAX_SOURCES]       # strongest-first
    src_slot_valid = src_value[src_order] > 0.0             # [MAX_SOURCES]
    my_indices = src_order                                  # planet indices per slot

    # ---- target slots: all non-comet planets ------------------------------------
    tgt_indices = jnp.where(planet_mask & not_comet_mask,
                            size=NUM_TARGET_SLOTS, fill_value=-1)[0]

    # =============================================================================
    # SCAN over (phase, source_slot). phase 0 = defense (band 5), phases 1-3 =
    # expansion (bands 1-4). Phases 2-3 are gated on multi_target (numpy's
    # num_passes = 3 if multi_target else 1). The carry is the per-turn commit log.
    # =============================================================================
    phase_col = jnp.repeat(jnp.arange(4), MAX_SOURCES)
    src_col = jnp.tile(jnp.arange(MAX_SOURCES), 4)
    scan_xs = jnp.stack([phase_col, src_col], axis=1)       # [4*MAX_SOURCES, 2]

    NOOP = jnp.array([-1.0, -1.0, -1.0], dtype=jnp.float32)

    def step_fn(carry, xs):
        targeted, ships_sent, num_t, spent = carry
        phase = xs[0]
        slot = xs[1]
        is_defense = phase == 0
        phase_active = (phase <= 1) | multi_target
        src_idx = my_indices[slot]

        source_engine = planets_engine[src_idx]
        source_policy = planets_policy[src_idx]
        initial_source_policy = initial_planets_policy[src_idx]
        src_id = source_engine[0]
        my_x, my_y = source_engine[3], source_engine[2]     # X, Y (engine [2]=Y,[3]=X)
        my_ships = source_engine[5] - spent[slot]

        # source under serious attack? (don't launch - hold ships to defend)
        s_e15, _ = filt(src_idx, 15.0)
        source_threat = jnp.minimum(s_e15 / (source_engine[5] + 1.0), 1.0)
        source_threatened = (source_threat > 2.0) | ((source_threat > 0.8) & (my_ships < 20.0))

        source_can_act = (src_slot_valid[slot] & phase_active
                          & (my_ships >= src_threshold) & (~source_threatened))

        # ---- score one target slot ------------------------------------------------
        def score_target(ti):
            tgt_idx = tgt_indices[ti]
            tvalid = tgt_idx >= 0
            te = planets_engine[tgt_idx]
            tid = te[0]
            t_y, t_x = te[2], te[3]
            t_owner = te[1].astype(jnp.int32)
            t_ships = te[5]
            t_prod = te[6]

            dist = jnp.sqrt((t_x - my_x) ** 2 + (t_y - my_y) ** 2)
            travel_time = dist / MAX_FLEET_SPEED
            is_neutral = t_owner == -1
            is_enemy = (t_owner >= 0) & (t_owner != player_id)
            is_owned = t_owner == player_id

            # ally already capturing within our window?
            e25, a25 = filt(tgt_idx, 25.0)
            production_25 = jnp.where(is_neutral, 0.0, t_prod * 25.0)
            future_tgt_25 = t_ships + production_25 + e25 - a25
            cap_win = travel_time + 3.0
            ewin, awin = filt(tgt_idx, cap_win)
            ally_already_captures = awin >= (t_ships + ewin + 1.0)
            will_be_captured = (future_tgt_25 < 0.0) | ally_already_captures

            already_targeted = jnp.any((targeted == tid) & (jnp.arange(CARRY) < num_t))
            too_far = dist > 50.0

            # affordability (capture needs strictly more ships than defender)
            est_prod = jnp.where(is_neutral, 0.0, t_prod * jnp.minimum(travel_time, 10.0))
            ships_needed = t_ships + est_prod + 1.0
            can_capture_now = my_ships * 0.95 >= ships_needed

            # rotating / territory signals
            tgt_is_rotating = (jnp.sqrt((t_x - CENTER) ** 2 + (t_y - CENTER) ** 2)
                               + te[4]) < ROTATION_RADIUS_LIMIT
            dist_from_home = jnp.sqrt((t_x - my_cx) ** 2 + (t_y - my_cy) ** 2)
            in_our_territory = dist_from_home < 35.0
            avoid_rotating_now = tgt_is_rotating & (territory_established < 0.6) & (~in_our_territory)

            neutral_needs = is_neutral & (~will_be_captured) & (~already_targeted) & (~too_far)
            enemy_needs = is_enemy & (~will_be_captured) & (~already_targeted) & (~too_far)

            # --- bands ---
            b4 = neutral_needs & can_capture_now & (~avoid_rotating_now) & (~tgt_is_rotating) & in_our_territory
            b3 = neutral_needs & can_capture_now & (~avoid_rotating_now) & (~b4)
            b2 = enemy_needs & can_capture_now & (~avoid_rotating_now)
            b1 = (neutral_needs | enemy_needs)

            # defense band 5: a critically-threatened owned planet this source can help
            donor_ok = (src_id != tid) & (dist <= 60.0)
            b5 = is_owned & thr_lost_mask[tgt_idx] & donor_ok

            band = jnp.where(
                is_defense,
                jnp.where(b5, 5.0, 0.0),
                jnp.where(b4, 4.0, jnp.where(b3, 3.0, jnp.where(b2, 2.0, jnp.where(b1, 1.0, 0.0)))),
            )

            # intra-band value in [0,1): production primary, ROI + closeness tie-breaks.
            prod_norm = jnp.minimum(t_prod, 5.0) / 5.0
            roi = t_prod / jnp.maximum(ships_needed, 1.0)
            roi_norm = roi / (roi + 1.0)
            close_norm = 1.0 / (1.0 + dist / 25.0)
            intra = jnp.minimum(0.60 * prod_norm + 0.20 * roi_norm + 0.20 * close_norm, 0.999)

            total = band + intra
            return jnp.where(tvalid & (band > 0.0), total, -1e9)

        scores = vmap(score_target)(jnp.arange(NUM_TARGET_SLOTS))
        top = jnp.argsort(-scores)[:TOP_K]

        # ---- size + aim at a single candidate target ------------------------------
        def size_and_aim(ti):
            tgt_idx = tgt_indices[ti]
            te = planets_engine[tgt_idx]
            tp = planets_policy[tgt_idx]
            itp = initial_planets_policy[tgt_idx]
            tid = te[0]
            t_y, t_x = te[2], te[3]
            t_owner = te[1].astype(jnp.int32)
            t_ships = te[5]
            t_prod = te[6]
            is_neutral = t_owner == -1
            is_owned = t_owner == player_id

            dist = jnp.sqrt((t_x - my_x) ** 2 + (t_y - my_y) ** 2)
            travel_time = dist / MAX_FLEET_SPEED

            valid_slot = jnp.arange(CARRY) < num_t
            ships_already = jnp.sum(jnp.where((targeted == tid) & valid_slot, ships_sent, 0.0))

            # ----- NEUTRAL / ENEMY capture sizing (numpy main loop) -----
            cap_win = travel_time + 3.0
            e_tgt, a_tgt = filt(tgt_idx, cap_win)
            e_all, a_all = filt(tgt_idx, 200.0)
            fe_eta = first_enemy_eta(tgt_idx)
            total_friendly = a_tgt + ships_already
            prod_at_arrival = jnp.where(is_neutral, 0.0, t_prod * jnp.minimum(travel_time, 10.0))
            future_tgt = t_ships + prod_at_arrival + e_tgt - total_friendly
            min_needed = jnp.maximum(1.0, future_tgt + 1.0)
            # enemy may capture this neutral first, then produce under enemy control
            enemy_first = is_neutral & (fe_eta < travel_time) & (e_all > t_ships)
            enemy_after = (e_all - t_ships) + t_prod * (travel_time - fe_eta) - total_friendly
            min_needed = jnp.where(enemy_first, jnp.maximum(min_needed, enemy_after + 1.0), min_needed)

            target_needs = t_ships + e_tgt + 1.0
            cover_growth = jnp.where(is_neutral, 0.0, t_prod * jnp.minimum(20.0, jnp.maximum(travel_time, 10.0)))
            ally_covers = (a_all + ships_already) >= (t_ships + cover_growth + e_all + 1.0)
            has_support = a_tgt > 0.0
            insufficient = a_tgt < (target_needs * 0.5)
            already_sufficient = total_friendly >= target_needs
            pile_on = has_support & (~insufficient)
            should_not_send = already_sufficient | pile_on | ally_covers

            max_send = my_ships * reserve_frac
            optimal = jnp.minimum(min_needed, max_send)
            can_capture = optimal >= min_needed
            have_enough = optimal >= 5.0
            ne_ships = jnp.where(have_enough & (~should_not_send) & can_capture, optimal, 0.0)

            min_src_thr = jnp.where(step < 50, 15.0, 25.0) * (1.0 - 0.5 * aggression)
            is_weak = my_ships < min_src_thr
            should_weak = (dist < 30.0) | ((my_ships - optimal) > 5.0)
            ne_ships = jnp.where(is_weak & (~should_weak), 0.0, ne_ships)
            already_chosen = jnp.any((targeted == tid) & valid_slot)
            ne_ships = jnp.where((ne_ships >= 5.0) & (~already_chosen), ne_ships, 0.0)

            # ----- OWNED reinforcement sizing (donor) -----
            e18, a18 = filt(tgt_idx, DEF_WIN)
            fe18 = jnp.minimum(first_enemy_eta(tgt_idx), DEF_WIN)
            defenders = t_ships + t_prod * fe18 + a18
            shortfall = e18 - defenders + 1.0
            remaining = shortfall - ships_already
            spare = my_ships * 0.7                      # donor keeps 30% home
            give = jnp.minimum(spare, jnp.ceil(remaining))
            donor_ok = (src_id != tid) & (dist <= 60.0) & (remaining > 0.0) & (give >= 5.0)
            own_ships = jnp.where(donor_ok, give, 0.0)   # owned targets exempt from dedup

            ships_to_send = jnp.where(is_owned, own_ships, ne_ships)

            angle, angle_valid = calculate_interception_angle(
                source_planet=source_policy, target_planet=tp, initial_target=itp,
                ships=ships_to_send, angular_velocity=angular_velocity, current_step=step,
                initial_source=initial_source_policy,
                initial_planets=initial_planets_policy, planet_mask=planet_mask)

            return ships_to_send, angle, angle_valid, tid

        # try TOP_K candidates in order; take first that yields a valid send
        done = jnp.array(False)
        out_action = NOOP
        out_tid = jnp.float32(-1.0)
        out_ships = jnp.float32(0.0)
        for k in range(TOP_K):
            ci = top[k]
            cand_ok = source_can_act & (scores[ci] > 0.0) & (~done)
            ships_k, angle_k, valid_k, tid_k = size_and_aim(ci)
            can_send = cand_ok & valid_k & (ships_k >= 5.0)
            action_k = jnp.array([src_id, angle_k, ships_k], dtype=jnp.float32)
            out_action = jnp.where(can_send, action_k, out_action)
            out_tid = jnp.where(can_send, tid_k, out_tid)
            out_ships = jnp.where(can_send, ships_k, out_ships)
            done = done | can_send

        # commit to carry (guard the slot index; stop logging past CARRY)
        emit = done & (num_t < CARRY)
        set_idx = jnp.minimum(num_t, CARRY - 1)
        new_targeted = jnp.where(emit, targeted.at[set_idx].set(out_tid), targeted)
        new_ships_sent = jnp.where(emit, ships_sent.at[set_idx].set(out_ships), ships_sent)
        new_num_t = jnp.where(emit, num_t + 1, num_t)
        new_spent = jnp.where(emit, spent.at[slot].add(out_ships), spent)
        result_action = jnp.where(emit, out_action, NOOP)

        return (new_targeted, new_ships_sent, new_num_t, new_spent), result_action

    init_carry = (jnp.full(CARRY, -1.0), jnp.zeros(CARRY), jnp.int32(0),
                  jnp.zeros(MAX_SOURCES))
    _, actions = jax.lax.scan(step_fn, init_carry, scan_xs)   # [4*MAX_SOURCES, 3]

    # Compact valid actions to the front (preserving scan order = defense first),
    # then take the first MAX_ACTIONS. Order is stable via the index trick.
    valid = actions[:, 0] >= 0.0
    n = actions.shape[0]
    order = jnp.argsort(jnp.where(valid, jnp.arange(n), n + jnp.arange(n)))
    return actions[order][:MAX_ACTIONS]
