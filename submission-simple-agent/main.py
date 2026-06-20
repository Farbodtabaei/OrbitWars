"""
Precise Expansion Agent - Kaggle submission (pure NumPy).

Strategy:
1. Defend sources under serious attack (don't send if we'd lose the source)
2. Reinforce critically threatened owned planets (highest priority)
3. Skip targets an ally fleet will already capture
4. Expand to neutrals / attack enemies efficiently, prioritising high production

Kaggle interface: agent(observation, configuration) -> [[planet_id, angle, ships], ...]

Coordinate note: Kaggle observations use [id, owner, X, Y, radius, ships, prod] with
the STANDARD launch convention (x += cos(angle), y += sin(angle)). The ported
interception/detection helpers come from the JAX training stack, which uses a
MIRRORED [id, owner, Y, X, ...] convention. We therefore swap X<->Y on every input
row (_kaggle_to_internal); the angle the helpers return is then directly correct for
Kaggle output. Feeding raw Kaggle rows in caused ~90-deg-off "random" shooting.

This is a faithful NumPy port of jax_training's generate_actions_precise_expansion
(+ jax_policy + jax_strategic_agent), including all interception-physics fixes.
"""
import os
import sys
import math
import numpy as np

# Allow Kaggle's unpacked agent dir to be importable
KAGGLE_AGENT_DIR = '/kaggle_simulations/agent/'
if os.path.exists(KAGGLE_AGENT_DIR) and KAGGLE_AGENT_DIR not in sys.path:
    sys.path.insert(0, KAGGLE_AGENT_DIR)
if '__file__' in globals():
    _HERE = os.path.dirname(os.path.abspath(__file__))
    if _HERE not in sys.path:
        sys.path.insert(0, _HERE)

from geo_numpy import calculate_interception_angle
from fleet_detection_numpy import (
    calculate_threat_level,
    get_fleet_arrivals_to_planet,
    count_fleets_from_arrivals,
)

MAX_FLEET_SPEED = 6.0
MAX_ACTIONS = 20
COMET_ID_THRESHOLD = 100  # planet ids >= 100 are comets
CENTER = 50.0             # board centre / sun position
ROTATION_RADIUS_LIMIT = 50.0  # planet orbits if orbital_radius + radius < this


def _kaggle_to_internal(row):
    """Swap indices [2] and [3] to convert a Kaggle row to the internal "policy" format.

    CRITICAL: the real Kaggle engine stores planets/fleets as [id, owner, X, Y, ...]
    (x at [2], y at [3]) and launches fleets with the STANDARD convention
    x += cos(angle), y += sin(angle). Our interception/detection helpers were ported
    from the JAX training stack, which stores [id, owner, Y, X, ...] (a mirrored
    convention) and uses deliberately "backwards" variable names. Feeding raw Kaggle
    rows to those helpers produced angles reflected across the diagonal (~90 deg off) -
    the "random shooting" bug. Swapping [2]<->[3] on input puts data in the format the
    helpers expect; the angle they return is then directly correct for Kaggle output
    (no output conversion needed). This mirrors submission/main.py's kaggle_to_jax_format.
    """
    return [row[0], row[1], row[3], row[2], row[4], row[5], row[6]]


def _to_array(rows, width=7):
    """Convert Kaggle rows to a float32 [N, width] array in INTERNAL (swapped) format."""
    if rows is None or len(rows) == 0:
        return np.zeros((0, width), dtype=np.float32)
    return np.array([_kaggle_to_internal(r) for r in rows], dtype=np.float32)


def _comet_id_set(observation):
    """Collect comet planet ids from the observation (robust to shape)."""
    ids = set()
    raw = observation.get('comet_planet_ids', None)
    if raw is not None:
        arr = np.array(raw).flatten()
        for v in arr:
            if v >= 0:
                ids.add(int(v))
    return ids


def _assess_opponents(planets, fleets, player_id):
    """Read the opponents' posture from the current board and return a tuning dict.

    The agent is stateless per turn, but the live board reveals how aggressively the
    enemy is playing: ships committed to fleets (tempo), planet count, and how thinly
    they defend their planets (vulnerability). We adapt our aggressiveness to match or
    exploit it:
      - aggression in [0,1]: how hard the enemy is pushing fleets vs us. High -> we must
        expand at least as fast (lower reserves/thresholds, allow multi-target launches).
      - enemy_thin: enemy planets are lightly defended -> attacking them is cheap, lean
        offensive into their weak backline.
    """
    my_fleet = my_planet_sh = 0.0
    en_fleet = 0.0
    en_planet_ships = []
    my_planets = en_planets = 0
    for p in planets:
        owner = int(p[1])
        if owner == player_id:
            my_planet_sh += p[5]; my_planets += 1
        elif owner >= 0:
            en_planet_ships.append(float(p[5])); en_planets += 1
    for f in fleets:
        owner = int(f[1])
        if owner == player_id:
            my_fleet += f[6]
        elif owner >= 0:
            en_fleet += f[6]

    # Tempo: enemy fleet-ships in flight relative to ours. >1 means they're out-flooding
    # us. Map to [0,1] aggression (saturates around 2x).
    tempo_ratio = en_fleet / max(my_fleet, 1.0)
    aggression = max(0.0, min(1.0, (tempo_ratio - 1.0) / 1.0)) if en_fleet > 15 else 0.0
    # Also treat a clear planet-count deficit as pressure to speed up.
    if en_planets > my_planets + 1:
        aggression = max(aggression, 0.5)

    avg_en_def = (sum(en_planet_ships) / len(en_planet_ships)) if en_planet_ships else 1e9
    enemy_thin = avg_en_def < 15.0  # lightly defended backline -> exploitable

    return {'aggression': aggression, 'enemy_thin': enemy_thin}


def _defensive_reinforcements(planets, initial_aligned, planet_mask, fleets, fleet_mask,
                              my_indices, player_id, angular_velocity, step,
                              targeted_ids, ships_sent_to, used_sources):
    """Reinforce owned planets that will fall to an incoming enemy attack.

    For each owned planet, if the enemy ships arriving (within a defense window) exceed
    its defenders + production + already-incoming allies, it will be lost. Pull the
    shortfall (+margin) from the NEAREST safe ally planets that can spare ships, so a
    planet under heavy attack isn't lost while neighbours sit full. Also marks the
    threatened planet so the attack passes won't drain it further.

    Returns actions; records donor sources in used_sources and the threatened planet in
    targeted_ids (so other passes leave it alone).
    """
    actions = []
    owned = [(i, planets[i]) for i in my_indices if int(planets[i, 1]) == player_id]
    # Defense window: how far ahead we look for an incoming wipeout.
    DEF_WIN = 18.0

    # Identify threatened owned planets and their shortfall.
    threatened = []  # (planet_idx, planet_row, shortfall_ships)
    for i, p in owned:
        pid = int(p[0])
        ip = initial_aligned[i]
        arr = get_fleet_arrivals_to_planet(
            planet=p, initial_planet=ip, fleets=fleets, fleet_mask=fleet_mask,
            player_id=player_id, angular_velocity=angular_velocity, current_step=step,
            max_arrival_time=DEF_WIN)
        enemy_in, ally_in = count_fleets_from_arrivals(arr, max_time=DEF_WIN)
        if enemy_in <= 0:
            continue
        # CRITICAL: credit production only up to when the enemy actually ARRIVES, not the
        # full window. The earliest enemy fleet sets the deadline - a 16-ship planet hit
        # by 24 ships in 1-5 steps cannot accumulate 18 steps of production. The old
        # `prod * DEF_WIN` phantom-credited a full window of production and masked
        # imminent losses, so the agent never reinforced and lost planets while pouring
        # ships into attacking. Use the EARLIEST enemy arrival as the production horizon.
        enemy_arr, _ally_arr, time_arr = arr
        enemy_times = [time_arr[j] for j in range(len(time_arr)) if enemy_arr[j] > 0]
        first_enemy = min(enemy_times) if enemy_times else DEF_WIN
        defenders = float(p[5]) + float(p[6]) * first_enemy + ally_in
        # Will it be lost? (enemy strictly exceeds defenders)
        if enemy_in > defenders:
            shortfall = enemy_in - defenders + 1.0
            threatened.append((i, p, shortfall))

    if not threatened:
        return actions

    # Prioritise saving HIGH-PRODUCTION planets first: when donor ships are limited we
    # can't save everything, so a prod-5 planet is worth defending before a prod-1 one.
    # Production is the primary key; among equal production, the most urgent (largest
    # shortfall) goes first. (p[6] = production.)
    threatened.sort(key=lambda x: (x[1][6], x[2]), reverse=True)

    for ti, tp, shortfall in threatened:
        tpid = int(tp[0])
        if tpid in targeted_ids:
            continue
        tx, ty = tp[2], tp[3]
        # Mark it so attack passes don't drain this planet (it stays home to defend):
        # add to targeted_ids (don't re-target it) AND used_sources (don't launch from
        # it - a planet under attack should hold its ships, not send them away).
        targeted_ids.append(tpid)
        ships_sent_to.append(0.0)
        used_sources.add(ti)

        # Find nearest safe donor allies (not themselves under attack, with spare ships).
        donors = []
        threatened_ids = {int(t[1][0]) for t in threatened}
        for i, p in owned:
            if i in used_sources or int(p[0]) == tpid:
                continue
            if int(p[0]) in threatened_ids:
                continue  # don't strip another planet that's also under threat
            spare = float(p[5]) * 0.7  # keep 30% home for the donor's own safety
            if spare < 5.0:
                continue
            d = math.sqrt((tx - p[2]) ** 2 + (ty - p[3]) ** 2)
            if d > 60.0:
                continue
            donors.append((d, i, p, spare))
        donors.sort()

        need = shortfall
        for d, i, p, spare in donors:
            if need <= 0 or len(actions) >= MAX_ACTIONS:
                break
            give = min(spare, math.ceil(need))
            if give < 5.0:
                continue
            ang, valid = calculate_interception_angle(
                source_planet=p, target_planet=tp,
                initial_target=initial_aligned[ti], ships=give,
                angular_velocity=angular_velocity, current_step=step,
                initial_source=initial_aligned[i],
                initial_planets=initial_aligned, planet_mask=planet_mask)
            if not valid:
                continue
            actions.append([int(p[0]), float(ang), int(give)])
            used_sources.add(i)
            need -= give

    return actions


def _coordinated_attacks(planets, initial_aligned, planet_mask, fleets, fleet_mask,
                         my_indices, target_indices, player_id, angular_velocity, step,
                         not_comet, targeted_ids, ships_sent_to, used_sources):
    """Capture targets no single source can take, by combining nearby sources.

    Returns a list of [planet_id, angle, ships] actions and records consumed sources
    in `used_sources` plus committed targets in targeted_ids/ships_sent_to.

    Timing strategy depends on target threat (per user guidance):
      - neutral, no enemy fleets inbound -> cumulative; sum of fleets just needs to
        exceed current ships. Any nearby sources can participate.
      - enemy, or neutral with enemy inbound -> must arrive together; only group
        sources whose travel time clusters, and size against strength at arrival.
    """
    actions = []
    MAXA = MAX_ACTIONS

    # Pre-compute source ships/positions for quick access.
    src_info = [(i, planets[i], float(planets[i, 5])) for i in my_indices]

    for t in target_indices:
        if len(actions) >= MAXA:
            break
        target = planets[t]
        tid = int(target[0])
        if tid in targeted_ids:
            continue
        owner = int(target[1])
        is_neutral = owner == -1
        is_enemy = (owner >= 0) and (owner != player_id)
        if not (is_neutral or is_enemy):
            continue  # owned planets handled by reinforcement, not capture
        tx, ty = target[2], target[3]
        tgt_ships = float(target[5])
        tgt_prod = float(target[6])

        # VALUE GATE: a coordinated attack ties up SEVERAL planets' ships to take one
        # target, so reserve it for planets worth that investment. The thing to avoid is
        # massing fleets on a LOW-PRODUCTION planet (e.g. a 30-ship prod-1 planet - the
        # "unnecessary massive attack on a tiny low-production planet"). Gate on
        # PRODUCTION directly, NOT on production/ships ratio: a high-production planet is
        # worth taking even if it's expensive (big = high prod in this engine; its cost
        # is a one-time buy that pays back forever). Only skip genuinely low-prod
        # neutrals. Enemy planets are exempt (territory denial has value beyond prod).
        if is_neutral and tgt_prod <= 1.0:
            continue

        initial_target = initial_aligned[t]
        arrivals = get_fleet_arrivals_to_planet(
            planet=target, initial_planet=initial_target,
            fleets=fleets, fleet_mask=fleet_mask, player_id=player_id,
            angular_velocity=angular_velocity, current_step=step,
            max_arrival_time=200.0)
        enemy_inc, ally_inc = count_fleets_from_arrivals(arrivals, max_time=200.0)

        # Candidate sources: ours, not already used, within range, with usable ships.
        cands = []
        for i, sp, sh in src_info:
            if i in used_sources or sh < 8.0:
                continue
            d = math.sqrt((tx - sp[2]) ** 2 + (ty - sp[3]) ** 2)
            if d > 50.0:
                continue
            cands.append((d, i, sp, sh))
        if len(cands) < 2:
            continue  # single-source captures are handled by the main loop
        cands.sort()  # nearest first

        # If ANY single candidate can already take it alone, leave it to the main loop.
        # (We only coordinate when no one source suffices.)
        threat_inc = enemy_inc  # enemy ships already heading to this target
        if is_neutral:
            need_single = tgt_ships + threat_inc + 1.0
        else:
            # enemy: account for production over a typical reach
            near_tt = cands[0][0] / MAX_FLEET_SPEED
            need_single = tgt_ships + tgt_prod * min(near_tt, 10.0) + threat_inc + 1.0
        if any(sh * 0.95 >= need_single for _, _, _, sh in cands):
            continue
        if ally_inc >= need_single:
            continue  # already covered by in-flight fleets

        # Decide which sources to group based on timing sensitivity.
        timing_sensitive = is_enemy or (threat_inc > 0.0)
        if timing_sensitive:
            # Only group sources whose travel times cluster within ~2 steps of the
            # nearest, so the combined fleet arrives near-simultaneously.
            base_tt = cands[0][0] / MAX_FLEET_SPEED
            group = [c for c in cands if (c[0] / MAX_FLEET_SPEED) - base_tt <= 2.0]
            # strength at the (clustered) arrival time, incl. enemy production+reinforce
            arrive_tt = max(c[0] for c in group) / MAX_FLEET_SPEED
            growth = 0.0 if is_neutral else tgt_prod * min(arrive_tt, 15.0)
            need_total = tgt_ships + growth + threat_inc + 1.0
        else:
            # neutral, no threat: cumulative whittle-down - timing irrelevant, any
            # nearby sources count, need only exceed current ships.
            group = cands
            need_total = tgt_ships + 1.0

        combined = sum(min(sh * 0.95, sh) for _, _, _, sh in group)
        if combined < need_total:
            continue  # even combined we can't take it - skip

        # Allocate ships across the group, nearest sources first, until need is met.
        # Each source sends a proportional-ish slice (with the +1 margin on the last).
        remaining = need_total
        planned = []  # (src_idx, source_row, ships)
        for d, i, sp, sh in group:
            if remaining <= 0:
                break
            give = min(sh * 0.95, math.ceil(remaining))
            give = max(give, 5.0) if remaining >= 5.0 else remaining
            give = min(give, sh * 0.95)
            if give < 5.0:
                continue
            planned.append((i, sp, give))
            remaining -= give

        if remaining > 0.5 or len(planned) < 2:
            continue  # couldn't fully fund with >=2 sources; let main loop try

        # Emit one fleet per planned source (validate angle each).
        emitted_any = False
        for i, sp, give in planned:
            if len(actions) >= MAXA:
                break
            ang, valid = calculate_interception_angle(
                source_planet=sp, target_planet=target,
                initial_target=initial_target, ships=give,
                angular_velocity=angular_velocity, current_step=step,
                initial_source=initial_aligned[i],
                initial_planets=initial_aligned, planet_mask=planet_mask)
            if not valid:
                continue
            actions.append([int(sp[0]), float(ang), int(give)])
            used_sources.add(i)
            emitted_any = True
        if emitted_any:
            targeted_ids.append(tid)
            ships_sent_to.append(float(sum(g for _, _, g in planned)))

    return actions


def agent(observation, configuration):
    """Kaggle entry point. Returns a list of [planet_id, angle, ships] actions."""
    player_id = int(observation['player'])
    planets_kaggle = observation['planets']
    fleets_kaggle = observation.get('fleets', [])
    step = int(observation.get('step', 0))
    angular_velocity = float(observation.get('angular_velocity', 0.0))
    initial_planets_kaggle = observation.get('initial_planets', planets_kaggle)

    # Convert Kaggle [id,owner,X,Y,...] -> internal [id,owner,Y,X,...] (see
    # _kaggle_to_internal). The helpers expect this swapped format; the angle they
    # return is then directly correct for Kaggle (no output conversion).
    planets = _to_array(planets_kaggle, 7)
    initial_planets = _to_array(initial_planets_kaggle, 7)
    fleets = _to_array(fleets_kaggle, 7)
    n_planets = len(planets)
    if n_planets == 0:
        return []

    # Align initial planets to current planets by id (rotation prediction needs them).
    init_by_id = {int(initial_planets[i, 0]): initial_planets[i]
                  for i in range(len(initial_planets))}
    initial_aligned = np.zeros_like(planets)
    for i in range(n_planets):
        pid = int(planets[i, 0])
        initial_aligned[i] = init_by_id.get(pid, planets[i])

    planet_mask = np.ones(n_planets, dtype=bool)
    fleet_mask = np.ones(len(fleets), dtype=bool)

    comet_ids = _comet_id_set(observation)

    def _is_comet(pid):
        return (int(pid) in comet_ids) or (int(pid) >= COMET_ID_THRESHOLD)

    not_comet = np.array([not _is_comet(planets[i, 0]) for i in range(n_planets)],
                         dtype=bool)

    # ADAPTIVE POSTURE: read how aggressively the enemy is playing and match/exploit it.
    posture = _assess_opponents(planets, fleets, player_id)
    aggression = posture['aggression']      # 0=calm, 1=enemy flooding hard
    # When the enemy out-tempos us we must expand faster: keep a SMALLER home reserve
    # (send more of each planet) and let weaker planets act. When calm, stay efficient.
    reserve_frac = 0.95 - 0.20 * aggression  # 0.95 calm -> 0.75 under heavy pressure
    src_threshold = 8.0 - 3.0 * aggression   # 8 calm -> 5 under pressure (act sooner)
    multi_target = aggression >= 0.5         # flood multiple targets per source

    # ---- TERRITORIAL CONTROL (user strategy) ----
    # Build from a SOLID home base: capture high-production STATIC planets in our own
    # territory first; treat ROTATING planets as risky early (they orbit into the
    # enemy's half before our backline can support them, so we lose them). Encode two
    # signals used by target scoring below:
    #   my_centroid : centre of mass of our planets (proxy for "our territory")
    #   territory_established in [0,1] : how built-up we are (more owned planets / ships
    #       -> safe to start taking rotating/border planets). Low early -> avoid rotators.
    my_pos = [(planets[i, 2], planets[i, 3]) for i in range(n_planets)
              if int(planets[i, 1]) == player_id]
    if my_pos:
        my_cx = sum(p[0] for p in my_pos) / len(my_pos)
        my_cy = sum(p[1] for p in my_pos) / len(my_pos)
    else:
        my_cx = my_cy = CENTER
    n_owned = len(my_pos)
    # "Established" once we hold a handful of planets; ramps 0->1 over the first ~8.
    territory_established = min(1.0, n_owned / 8.0)

    # Source planets: owned, not comet, enough ships. IMPORTANT: do NOT cap to the first N
    # by array index - that ignored our strongest planets late-game. Consider ALL eligible
    # sources, ordered strongest-first so the planets most able to capture act first.
    my_indices = [i for i in range(n_planets)
                  if int(planets[i, 1]) == player_id and not_comet[i]
                  and planets[i, 5] >= src_threshold]
    my_indices.sort(key=lambda i: planets[i, 5], reverse=True)

    # Candidate targets: ALL non-comet planets (filtered by type during scoring). No cap
    # - dropping targets by index could hide a cheap capturable planet from every source.
    target_indices = [i for i in range(n_planets) if not_comet[i]]
    if not my_indices or not target_indices:
        return []

    # Per-turn dedup tracking (mirrors the JAX scan carry).
    targeted_ids = []          # target ids already chosen this turn
    ships_sent_to = []         # ships committed to each chosen target this turn

    actions = []

    # ------------------------------------------------------------------
    # PASS 1: COORDINATED MULTI-SOURCE CAPTURE
    # Capture a target that NO single nearby source can take alone, by combining
    # several nearby sources. Whether arrival timing matters depends on the target
    # (per user guidance):
    #   - NEUTRAL with little/no enemy threat: it neither produces nor gets reinforced,
    #     so staggered fleets whittle it down cumulatively - only the SUM must exceed it,
    #     timing is irrelevant. Coordinate freely.
    #   - ENEMY (or a neutral with enemy fleets inbound): it regrows by production and
    #     may be reinforced between staggered arrivals, so fleets must arrive ~together.
    #     Only coordinate sources whose travel times cluster (near-simultaneous), and
    #     size the combined fleet against the target's strength AT arrival.
    # Sources consumed here are skipped by the main per-source loop below.
    used_sources = set()

    # PASS 0: DEFENSE - reinforce owned planets that will fall to incoming attacks,
    # pulling ships from nearby safe allies. Highest priority (runs first, and marks
    # threatened planets so later passes neither drain nor re-target them).
    defense = _defensive_reinforcements(
        planets, initial_aligned, planet_mask, fleets, fleet_mask,
        my_indices, player_id, angular_velocity, step,
        targeted_ids, ships_sent_to, used_sources)
    actions.extend(defense)

    coord = _coordinated_attacks(
        planets, initial_aligned, planet_mask, fleets, fleet_mask,
        my_indices, target_indices, player_id, angular_velocity, step,
        not_comet, targeted_ids, ships_sent_to, used_sources)
    actions.extend(coord)

    # Ships already committed from each source this turn (for multi-target tempo: a
    # source can launch toward several targets in one turn when the enemy is flooding).
    spent_from = {}
    # One pass normally; extra passes under high aggression so strong planets keep
    # launching at additional targets instead of sitting on a big reserve.
    num_passes = 3 if multi_target else 1
    for _pass in range(num_passes):
      progressed = False
      for src_idx in my_indices:
        if src_idx in used_sources:
            continue
        source = planets[src_idx]                 # policy row
        initial_source = initial_aligned[src_idx]
        my_x, my_y = source[2], source[3]
        my_ships = float(source[5]) - spent_from.get(src_idx, 0.0)
        if my_ships < src_threshold:
            continue

        # Is the SOURCE under serious attack (likely to be lost)?
        source_threat = calculate_threat_level(
            planet=source, initial_planet=initial_source,
            fleets=fleets, fleet_mask=fleet_mask, player_id=player_id,
            angular_velocity=angular_velocity, current_step=step,
        )
        source_threatened = (source_threat > 2.0) or ((source_threat > 0.8) and (my_ships < 20.0))

        # ---- Score every candidate target; keep a ranked shortlist ----
        ranked = []   # (score, target_index) for targets with positive priority
        for t in target_indices:
            target = planets[t]
            tgt_id = int(target[0])
            tgt_owner = int(target[1])
            tgt_ships = float(target[5])
            tgt_prod = float(target[6])

            dist = math.sqrt((target[2] - my_x) ** 2 + (target[3] - my_y) ** 2)
            travel_time = dist / MAX_FLEET_SPEED

            is_neutral = tgt_owner == -1
            is_enemy = (tgt_owner >= 0) and (tgt_owner != player_id)
            is_owned = tgt_owner == player_id

            initial_target = initial_aligned[t]
            arrivals = get_fleet_arrivals_to_planet(
                planet=target, initial_planet=initial_target,
                fleets=fleets, fleet_mask=fleet_mask, player_id=player_id,
                angular_velocity=angular_velocity, current_step=step,
                max_arrival_time=200.0,
            )

            # The main loop is EXPANSION/ATTACK only - owned-planet reinforcement is
            # handled up front by the defense pass (PASS 0). Skip owned targets here.
            # (Previously a far-away owned planet flagged "critical" scored 1,000,000+
            # and was selected by a source, then the reinforcement send was gated out
            # with no fallback, so the source idled instead of capturing an obvious cheap
            # neutral nearby - the "laziness" the agent showed.)
            if is_owned:
                continue

            enemy_by_25, ally_by_25 = count_fleets_from_arrivals(arrivals, max_time=25.0)
            production_25 = 0.0 if is_neutral else tgt_prod * 25.0
            future_tgt_25 = tgt_ships + production_25 + enemy_by_25 - ally_by_25

            # Ally already capturing within our capture window?
            cap_win = travel_time + 3.0
            enemy_win, ally_win = count_fleets_from_arrivals(arrivals, max_time=cap_win)
            ally_already_captures = ally_win >= (tgt_ships + enemy_win + 1.0)
            will_be_captured_by_allies = (future_tgt_25 < 0.0) or ally_already_captures

            # NOTE: we intentionally do NOT skip a neutral just because it has fewer ships
            # than at game start. That stale check (initial_ships - now > 5) wrongly
            # vetoed FREE captures: a neutral whittled from 68->6 ships over 79 steps with
            # NO fleets currently inbound is an easy grab, not "being attacked". Real
            # in-flight contention is already covered by will_be_captured_by_allies (ally
            # inbound) and, in the sizing pass, by enemy_inc/ally_inc within the window.

            already_targeted = tgt_id in targeted_ids
            too_far = dist > 50.0

            neutral_needs_capture = (is_neutral and not will_be_captured_by_allies
                                     and not already_targeted and not too_far)
            enemy_needs_attack = (is_enemy and not will_be_captured_by_allies
                                  and not already_targeted and not too_far)

            # Ships THIS fleet must beat to capture (neutrals don't produce; enemies
            # accrue production over the flight, capped at a 10-step horizon).
            est_prod_horizon = min(travel_time, 10.0)
            est_production = 0.0 if is_neutral else tgt_prod * est_prod_horizon
            ships_needed = tgt_ships + est_production + 1.0
            can_capture_now = my_ships * 0.95 >= ships_needed

            # Is this target a ROTATING planet, and is it on our side of the board?
            tgt_is_rotating = (math.hypot(target[2] - CENTER, target[3] - CENTER)
                               + target[4]) < ROTATION_RADIUS_LIMIT
            # "In our territory" = closer to our centroid than to the board centre-ish;
            # use distance from our centroid relative to the board half-width.
            dist_from_home = math.hypot(target[2] - my_cx, target[3] - my_cy)
            in_our_territory = dist_from_home < 35.0

            # EARLY ROTATING-PLANET AVOIDANCE (user strategy): rotating planets orbit into
            # the enemy's half; captured early - before our backline is built - they get
            # overrun (verified: 100% of early rotating captures were lost in a loss seed).
            # While territory isn't established, treat a rotating planet as NOT worth
            # taking yet (drop it to the fallback band) unless it's right in our home area.
            avoid_rotating_now = (tgt_is_rotating and territory_established < 0.6
                                  and not in_our_territory)

            # ---- LEXICOGRAPHIC SCORE (priority bands that cannot cross) ----
            # Bands (high to low):
            #   4  affordable STATIC neutral in OUR territory  (build the home base first)
            #   3  affordable neutral (other)
            #   2  affordable enemy   (take territory from the opponent)
            #   1  deferred (unaffordable now, or rotating-and-avoided)
            if neutral_needs_capture and can_capture_now and not avoid_rotating_now:
                if (not tgt_is_rotating) and in_our_territory:
                    band = 4
                else:
                    band = 3
            elif enemy_needs_attack and can_capture_now and not avoid_rotating_now:
                band = 2
            elif neutral_needs_capture or enemy_needs_attack:
                band = 1   # deferred (unaffordable now, or rotating-and-avoided)
            else:
                band = 0   # not a valid target for this source

            if band == 0:
                continue

            # Intra-band value in [0,1): PRODUCTION is the primary driver (a high-prod
            # planet pays back forever), then ROI (prod per ship) and closeness as
            # efficiency tie-breakers. All terms squashed so production dominates and
            # nothing escapes its band. MAX_PRODUCTION in this engine is 5.
            prod_norm = min(tgt_prod, 5.0) / 5.0             # -> [0,1], the prize size
            roi = tgt_prod / max(ships_needed, 1.0)
            roi_norm = roi / (roi + 1.0)                     # -> [0,1), capture efficiency
            close_norm = 1.0 / (1.0 + dist / 25.0)           # -> (0,1], ~1 when very close
            intra = 0.60 * prod_norm + 0.20 * roi_norm + 0.20 * close_norm
            intra = min(intra, 0.999)                        # keep strictly < 1

            total_score = band + intra   # band dominates; intra in [0,1) breaks ties
            ranked.append((total_score, t))

        if not ranked:
            continue  # no viable target for this source
        # Top candidates by score; the send phase tries them in order and uses the first
        # one that yields a valid trajectory (fallback for unreachable rotating targets).
        ranked.sort(reverse=True)
        cand_targets = [t for _sc, t in ranked[:5]]

        # ---- Try ranked candidates in order; send to the first that works ----
        # (Falls back past an affordable-but-unreachable target, e.g. a rotating planet
        # this slow fleet can't route to, instead of idling on it.)
        for best_t in cand_targets:
          # ---- Fleet sizing / gating for this candidate target ----
          target = planets[best_t]
          target_id = int(target[0])
          initial_target = initial_aligned[best_t]
          tgt_ships = float(target[5])
          tgt_prod = float(target[6])
          tgt_owner = int(target[1])
          is_neutral = tgt_owner == -1

          dist = math.sqrt((target[2] - my_x) ** 2 + (target[3] - my_y) ** 2)
          travel_time = dist / MAX_FLEET_SPEED

          arrivals = get_fleet_arrivals_to_planet(
              planet=target, initial_planet=initial_target,
              fleets=fleets, fleet_mask=fleet_mask, player_id=player_id,
              angular_velocity=angular_velocity, current_step=step,
              max_arrival_time=200.0,
          )
          capture_window = travel_time + 3.0
          enemy_inc_tgt, ally_inc_tgt = count_fleets_from_arrivals(arrivals, max_time=capture_window)
          # All-time incoming too: for a NEUTRAL/ENEMY target, an ally fleet already en
          # route WILL capture it even if it arrives after our capture window.
          enemy_inc_all, ally_inc_all = count_fleets_from_arrivals(arrivals, max_time=200.0)

          # Ships already committed to this target THIS turn.
          ships_already_going = sum(s for tid, s in zip(targeted_ids, ships_sent_to)
                                    if tid == target_id)
          total_friendly_incoming = ally_inc_tgt + ships_already_going

          # Earliest enemy fleet arrival (deadline before the target may flip to enemy).
          _en_arr, _al_arr, _t_arr = arrivals
          enemy_arrival_times = [_t_arr[j] for j in range(len(_t_arr)) if _en_arr[j] > 0]
          first_enemy_eta = min(enemy_arrival_times) if enemy_arrival_times else 1e9

          prod_horizon = min(travel_time, 10.0)
          production_at_arrival = 0.0 if is_neutral else tgt_prod * prod_horizon
          future_tgt = tgt_ships + production_at_arrival + enemy_inc_tgt - total_friendly_incoming
          min_fleets_needed = max(1.0, future_tgt + 1.0)

          # NEUTRAL the ENEMY may CAPTURE FIRST: if an enemy fleet reaches this neutral
          # before our fleet would (first_enemy_eta < our travel_time) AND the enemy
          # ships exceed the neutral's defenders, the planet flips to the enemy and then
          # PRODUCES under enemy control until our fleet arrives. Our fleet must then beat
          # (enemy survivors + enemy production over that gap), not just the neutral's
          # current ships. Without this we under-size and our fleet bounces off.
          if is_neutral and first_enemy_eta < travel_time and enemy_inc_all > tgt_ships:
              enemy_survivors = enemy_inc_all - tgt_ships          # after taking the neutral
              gap = travel_time - first_enemy_eta                   # steps it produces for us to face
              enemy_after = enemy_survivors + tgt_prod * gap - total_friendly_incoming
              min_fleets_needed = max(min_fleets_needed, enemy_after + 1.0)

          target_needs_for_capture = tgt_ships + enemy_inc_tgt + 1.0

          # Don't pile on a target ally fleets are already capturing (real in-flight
          # counts, all-time, accounting for the target's growth until arrival).
          cover_growth = 0.0 if is_neutral else tgt_prod * min(20.0, max(travel_time, 10.0))
          ally_already_covers = (ally_inc_all + ships_already_going) >= (
              tgt_ships + cover_growth + enemy_inc_all + 1.0)

          has_some_support = ally_inc_tgt > 0
          existing_is_insufficient = ally_inc_tgt < (target_needs_for_capture * 0.5)
          already_sufficient = total_friendly_incoming >= target_needs_for_capture
          shouldnt_pile_on = has_some_support and not existing_is_insufficient
          should_not_send = already_sufficient or shouldnt_pile_on or ally_already_covers

          # Send the minimum to capture, capped at a reserve fraction of the source. The
          # reserve SHRINKS as enemy aggression rises (0.95 calm -> 0.75 under pressure).
          max_ships_to_send = my_ships * reserve_frac
          optimal_ships = min(min_fleets_needed, max_ships_to_send)
          can_probably_capture = optimal_ships >= min_fleets_needed
          have_enough = optimal_ships >= 5.0

          ships_to_send = optimal_ships if (have_enough and not should_not_send
                                            and can_probably_capture) else 0.0

          # Don't expand from weak sources unless it's a close / affordable target.
          min_source_threshold = (15.0 if step < 50 else 25.0) * (1.0 - 0.5 * aggression)
          is_weak_source = my_ships < min_source_threshold
          is_close_target = dist < 30.0
          will_have_ships_left = (my_ships - optimal_ships) > 5.0
          should_expand_from_weak = is_close_target or will_have_ships_left
          if is_weak_source and not should_expand_from_weak:
              ships_to_send = 0.0

          already_chosen = target_id in targeted_ids
          if not (ships_to_send >= 5.0 and not already_chosen):
              # This candidate is blocked (covered/unaffordable/already-taken) - try next.
              continue

          angle, is_valid = calculate_interception_angle(
              source_planet=source, target_planet=target,
              initial_target=initial_target, ships=ships_to_send,
              angular_velocity=angular_velocity, current_step=step,
              initial_source=initial_source,
              initial_planets=initial_aligned, planet_mask=planet_mask,
          )

          if source_threatened or not is_valid or ships_to_send < 5.0:
              # Unreachable (e.g. rotating planet this fleet can't route to) or source
              # under threat - try the next-best candidate instead of idling.
              continue

          actions.append([int(source[0]), float(angle), int(ships_to_send)])
          targeted_ids.append(target_id)
          ships_sent_to.append(ships_to_send)
          spent_from[src_idx] = spent_from.get(src_idx, 0.0) + ships_to_send
          progressed = True
          break  # this source launched; done with it this pass

        if len(actions) >= MAX_ACTIONS:
            break
      # Stop extra passes once nothing new was launched or we hit the action cap.
      if not progressed or len(actions) >= MAX_ACTIONS:
          break

    return actions[:MAX_ACTIONS]
