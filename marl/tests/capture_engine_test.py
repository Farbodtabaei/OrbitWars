"""Does the solved CAPTURE size actually capture? Decided by the real engine.

tests/capture_size_test.py enumerates the SOLVER on a synthetic stand-in board:
that it is self-consistent, integral, within the garrison, and that `suffices`
agrees with brute force. All of that is checked against `required_at_eta` itself,
so it proves the solver correct with respect to the MODEL and proves nothing about
whether the model matches the game -- if the model were wrong about growth or
combat, that test would agree with the bug.

This file closes that gap the only way it can be closed: launch exactly the solved
number of ships on a real board, step the real engine until the fleet resolves, and
look at who owns the planet.

Crucially the scenarios are BUILT rather than found. Most of the requirement is
about ships already in flight, and an idle-opponent board barely exercises any of
it. So each scenario deliberately puts an enemy fleet AND an allied fleet on course
for the same target, timed to land around the same moment, and the non-vacuity
checks assert that both terms were actually non-zero in the population measured.

The requirement is time-ordered: fleets landing in our own step cancel 1:1 against
us, fleets that landed earlier have already fought the planet (reinforcing one the
enemy owns, ATTACKING a neutral one), and fleets landing after us do not count at
all. That last case is what this file caught: a neutral target with an enemy fleet
due seven steps after us was sized as though those enemies were defenders.

Fleets are tracked individually, so "the fleet was destroyed in transit" is separated
from "the fleet landed and was not enough". Only the second is a claim about capture
size; the first belongs to the aiming and obstruction layer.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax
import jax.numpy as jnp
import numpy as np

from engine.orbit_wars_jax import init_game_state_jax, step_game_jit_only
from physics.physics_masking_jax import (
    predict_all_fleet_arrival_timelines, arrival_cumulative, NUM_CLAIM_BUCKETS,
    HORIZON_STEPS,
)
from physics.lead_angle import compute_lead_angle
from training.rollout import (
    resolve_capture_size, required_at_eta, eta_for_size, forecast_targets,
)
from training.config import MAX_ACTIONS_PER_PLAYER, MAX_AGENTS
from models.heuristic_agent import agent as heuristic_agent

PASS, FAIL = "PASS", "FAIL"
_n_fail = 0


def check(name, cond, detail=""):
    global _n_fail
    ok = bool(cond)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


_step = jax.jit(step_game_jit_only)
IDLE = jnp.zeros((MAX_AGENTS, MAX_ACTIONS_PER_PLAYER, 3), dtype=jnp.float32)


def _launch_action(player, planet_id, angle, ships):
    return IDLE.at[player, 0].set(jnp.array([planet_id, angle, jnp.float32(ships)]))


def _aim(st, i, j, ships):
    angle, found = compute_lead_angle(
        st, st.planets[i], st.planets[j], jnp.float32(ships), st.angular_velocity
    )
    return float(angle), bool(found)


def _live_ids(st):
    return set(np.array(st.fleets[np.array(st.fleet_mask), 0]).tolist())


# ---------------------------------------------------------------------------
# Scenario construction
# ---------------------------------------------------------------------------

def _heuristic_actions(state):
    """Both players played by the scripted agent. Used only to reach a realistic
    board; every scenario's own launches are issued explicitly afterwards."""
    blocks = []
    for pid in range(MAX_AGENTS):
        obs = {
            "planets": jnp.stack(
                [state.planets[:, c] for c in range(7)]
                + [state.planet_mask.astype(jnp.float32)], axis=-1),
            "planet_mask": state.planet_mask,
            "player": jnp.int32(pid),
        }
        moves, _ = heuristic_agent(obs)
        blocks.append(
            jnp.zeros((MAX_ACTIONS_PER_PLAYER, 3)).at[:moves.shape[0]].set(moves)
        )
    return jnp.stack(blocks)


_BOARD_CACHE = {}


def _seed_board(seed, warmup=130):
    """A real board with player 0 and player 1 each holding several planets, so a
    scenario has a source, an allied second source and an enemy source to draw on.

    Reached by PLAYING the game -- heuristic vs heuristic for `warmup` steps. A fresh
    board gives each player a single home planet, so there is no second source to
    launch an allied fleet from; expansion has to actually happen. Nothing is
    hand-assigned: ownership, garrisons and the fleets already in flight are whatever
    the engine produced.
    """
    if (seed, warmup) not in _BOARD_CACHE:
        st = init_game_state_jax(jax.random.PRNGKey(seed), 2, 500, 4.0)
        for _ in range(warmup):
            st, _, done, _ = _step(st, _heuristic_actions(st))
            if bool(done):
                break
        _BOARD_CACHE[(seed, warmup)] = st
    st = _BOARD_CACHE[(seed, warmup)]
    owner = np.array(st.planets[:, 1])
    live = np.array(st.planet_mask)
    ships = np.array(st.planets[:, 5])
    mine = np.nonzero((owner == 0) & live)[0]
    theirs = np.nonzero((owner == 1) & live)[0]
    neutral = np.nonzero((owner < -0.5) & live)[0]
    if len(mine) < 2 or len(theirs) < 1 or len(neutral) < 1:
        return None
    # Biggest garrison first, so the attacker is a planet that can actually afford a
    # capture and the ally is the next best -- the same order the claim scan uses.
    return (st, mine[np.argsort(-ships[mine])], theirs[np.argsort(-ships[theirs])],
            neutral)


AIM_PROBE_SHIPS = 12.0


def _build_scenario(seed, tgt_kind, ally_ships, enemy_ships, delay):
    """Put an allied fleet and an enemy fleet in flight toward one target, advance
    `delay` steps, then solve the CAPTURE size for a third planet of mine.

    Returns None when the geometry does not admit the scenario (no intercept, or
    the co-arrivals miss the window entirely) -- a rejected scenario is not a
    failure, it just is not this test's subject.
    """
    seeded = _seed_board(seed)
    if seeded is None:
        return None
    st, mine, theirs, neutral = seeded

    tgt_pool = theirs if tgt_kind == "enemy" else neutral
    for j in tgt_pool:
        for i in mine:
            for a in mine:
                if a == i:
                    continue
                e = theirs[0] if tgt_kind == "neutral" else (
                    theirs[1] if len(theirs) > 1 else theirs[0])
                if e == j:
                    continue
                # Both lanes must be shootable before this (source, target) is
                # accepted, INCLUDING for an arm that sends nothing down one of them.
                # Otherwise dropping a fleet changes which planets the scenario picks,
                # and the directional check ends up comparing two different targets.
                ally_angle, ok_a = _aim(st, a, j, max(ally_ships, AIM_PROBE_SHIPS))
                enemy_angle, ok_e = _aim(st, e, j, max(enemy_ships, AIM_PROBE_SHIPS))
                if not (ok_a and ok_e):
                    continue
                # A size of 0 means "no co-arrival from this side" -- it must not be
                # issued as a launch, or the engine sees a 0-ship fleet.
                acts = IDLE
                if ally_ships > 0:
                    ally_angle, ok_a = _aim(st, a, j, ally_ships)
                    if not ok_a:
                        continue
                    acts = _launch_action(0, st.planets[a, 0], ally_angle, ally_ships)
                if enemy_ships > 0:
                    enemy_angle, ok_e = _aim(st, e, j, enemy_ships)
                    if not ok_e:
                        continue
                    acts = acts.at[1, 0].set(jnp.array(
                        [st.planets[e, 0], enemy_angle, jnp.float32(enemy_ships)]))

                cur = st
                before = _live_ids(st)
                cur, _, done, _ = _step(cur, acts)
                # The board already carries the heuristic's own fleets, so a live-fleet
                # COUNT proves nothing: the two launches have to show up as new ids, or
                # the engine refused one of them (an overdraft, most likely).
                launched = _live_ids(cur) - before
                n_wanted = (ally_ships > 0) + (enemy_ships > 0)
                if bool(done) or len(launched) < n_wanted:
                    continue
                for _ in range(delay):
                    cur, _, done, _ = _step(cur, IDLE)
                    if bool(done):
                        break
                if bool(done) or not launched <= _live_ids(cur):
                    continue          # both fleets must still be in flight
                if float(cur.planets[i, 1]) != 0.0 or float(cur.planets[i, 5]) < 2:
                    continue
                if float(cur.planets[j, 1]) == 0.0:
                    continue          # already ours; nothing left to capture
                return cur, int(i), int(j), int(a), int(e)
    return None


def _solve_on(st, i, j):
    """The requirement and CAPTURE size for i -> j on this exact board, plus the
    two in-flight terms, so the caller can assert the scenario was not vacuous.

    Both terms are counted the way the requirement counts them: everything landing
    up to and including our own arrival step. Fleets landing after us are excluded,
    because they cannot defend the planet against us and the requirement no longer
    pretends they can."""
    ft, et = predict_all_fleet_arrival_timelines(st, jnp.float32(0))
    fc, ec = arrival_cumulative(ft), arrival_cumulative(et)
    ledger = jnp.zeros((st.planets.shape[0], NUM_CLAIM_BUCKETS), dtype=jnp.float32)
    src = jnp.floor(st.planets[i, 5])
    fx = forecast_targets(st, jnp.int32(0), fc, ec)
    ships, eta, suff = resolve_capture_size(
        st, jnp.int32(i), jnp.int32(j), fx, fc, ec, ledger, src
    )
    _, req_alone, friendly_in = required_at_eta(fx, jnp.int32(j), fc, ec, eta)
    step = int(np.clip(np.ceil(float(eta)), 0, HORIZON_STEPS))
    enemy_in = float(ec[j, step + 1])
    return (float(ships), float(eta), bool(suff), float(friendly_in), enemy_in,
            float(req_alone), _probe(st, i, j, fc, ec))


PROBE_SHIPS = 20.0


def _probe(st, i, j, fc, ec):
    """The requirement for i -> j at a FIXED arrival time, for the directional check.

    Comparing two scenarios at each one's own solved ETA is not a well-posed test of
    a sign: the solved size differs between the arms, so the fleets fly at different
    speeds, land at different steps, and meet a target that has grown by different
    amounts. One measured pair moved from 63 ships (insufficient) to 1, which put the
    two readings 30-odd steps apart -- the requirement gap there is mostly flight
    time, not the fleet being compared.

    So both arms are read at the arrival time of the same PROBE_SHIPS fleet. The
    board, the source and the target are identical across an arm pair, so that time
    is identical too, and what is left varying is the in-flight traffic.

    Returns (required, required_alone, friendly_inbound, enemy_inbound, softens,
    friendly_before).
    `softens` marks the one regime where enemy inbound must LOWER our size: a neutral
    target, their fleets all landing before us, and too few of them to take it
    themselves -- so the garrison we meet is the one they shot down to.

    `friendly_before` is our allied ships landing STRICTLY before us, split out from
    `friendly_inbound` because the two halves act on us in opposite ways. An ally
    landing in our own step cancels enemy arrivals 1:1 and can only help. One landing
    earlier fights the planet without us, and there it can cost us -- see the
    directional test for the measured case.
    """
    eta = eta_for_size(st, jnp.int32(i), jnp.int32(j), jnp.float32(PROBE_SHIPS))
    fx = forecast_targets(st, jnp.int32(0), fc, ec)
    req, req_alone, friendly_in = required_at_eta(fx, jnp.int32(j), fc, ec, eta)
    step = int(np.clip(np.ceil(float(eta)), 0, HORIZON_STEPS))
    enemy_before = float(ec[j, step])
    enemy_in = float(ec[j, step + 1])
    softens = (float(st.planets[j, 1]) < -0.5 and enemy_before > 0.0
               and enemy_in == enemy_before
               and enemy_before <= float(st.planets[j, 5]))
    return (float(req), float(req_alone), float(friendly_in), enemy_in, softens,
            float(fc[j, step]))


ARRIVAL_TOLERANCE = 3.0


def _fly(st, i, j, ships, cap=90):
    """Launch `ships` from i at j and step until THAT fleet leaves the board.

    Returns (arrived, owner_after, steps). `arrived` separates a fleet that reached
    the target from one destroyed in transit, by WHERE it was when it vanished: its
    last recorded position against the target's surface.

    Position, not the target's garrison. Inferring arrival from "the owner changed or
    the garrison dropped" has a false negative that hid a real sizing bug: production
    runs before combat, so a fleet that lands and does less damage than one step of
    production leaves the garrison HIGHER than the step before. A 1-ship fleet the
    solver called sufficient landed on a producing planet, failed to take it, and was
    scored as lost in transit -- so the scenario was skipped instead of failing.
    """
    angle, found = _aim(st, i, j, ships)
    if not found:
        return None, None, 0
    fid = float(st.next_fleet_id)
    before = _live_ids(st)
    cur, _, done, _ = _step(st, _launch_action(0, st.planets[i, 0], angle, ships))
    if fid not in _live_ids(cur) or fid in before:
        return None, None, 0            # launch rejected by the engine
    last_pos = None
    for k in range(cap):
        mask = np.array(cur.fleet_mask)
        ids = np.array(cur.fleets[mask, 0])
        seen = np.where(ids == fid)[0]
        if len(seen):
            last_pos = np.array(cur.fleets[mask][seen[0]])[2:4]
        cur, _, done, _ = _step(cur, IDLE)
        if fid not in _live_ids(cur):
            if last_pos is None:
                return False, float(cur.planets[j, 1]), k + 1
            gap = float(np.hypot(last_pos[0] - float(cur.planets[j, 2]),
                                 last_pos[1] - float(cur.planets[j, 3]))
                        - float(cur.planets[j, 4]))
            return gap <= ARRIVAL_TOLERANCE, float(cur.planets[j, 1]), k + 1
        if bool(done):
            break
    return False, float(cur.planets[j, 1]), cap


SCENARIOS = [
    (seed, kind, ally, enemy, delay)
    for seed in (0, 1, 2)
    for kind in ("enemy", "neutral")
    for ally in (0, 15, 40)
    for enemy in (0, 12, 30)
    for delay in (2, 8)
]


def _run_all():
    out = []
    for sc in SCENARIOS:
        built = _build_scenario(*sc)
        if built is None:
            continue
        st, i, j, a, e = built
        solved = _solve_on(st, i, j)
        out.append((sc, st, i, j, a, e) + solved)
    return out


_CACHE = {}


def _trials():
    if "t" not in _CACHE:
        _CACHE["t"] = _run_all()
    return _CACHE["t"]


# ---------------------------------------------------------------------------
# The checks
# ---------------------------------------------------------------------------

def test_scenarios_actually_exercise_the_in_flight_terms():
    """Non-vacuity. Without this, every check below could be passing on boards
    where friendly_in_window and enemy_in_window are both zero and the requirement
    degenerates to `garrison + 1`."""
    print("\n=== The scenarios put real ships in the arrival window ===")
    t = _trials()
    with_friendly = [x for x in t if x[9] > 0.0]
    with_enemy = [x for x in t if x[10] > 0.0]
    with_both = [x for x in t if x[9] > 0.0 and x[10] > 0.0]
    print(f"    {len(t)} scenarios built out of {len(SCENARIOS)} attempted")
    print(f"    friendly ships in the window: {len(with_friendly)}")
    print(f"    enemy ships in the window   : {len(with_enemy)}")
    print(f"    both at once                : {len(with_both)}")
    check("some scenario has allied ships landing in the same window",
          len(with_friendly) > 0)
    check("some scenario has enemy ships landing in the same window",
          len(with_enemy) > 0)
    check("some scenario has BOTH, which is the case the requirement is for",
          len(with_both) > 0)


def test_solved_size_captures_in_the_real_engine():
    print("\n=== A CAPTURE the solver calls sufficient DOES flip the planet ===")
    flipped = bounced = lost = 0
    misses = []
    for (sc, st, i, j, a, e, ships, eta, suff, fw, ew, rg, probe) in _trials():
        if not suff or ships <= 0:
            continue
        arrived, owner, steps = _fly(st, i, j, ships)
        if arrived is None:
            continue
        if not arrived:
            lost += 1
            continue
        if owner == 0.0:
            flipped += 1
        else:
            bounced += 1
            misses.append((sc, i, j, ships, round(eta, 1), fw, ew, rg, owner))
    landed = flipped + bounced
    print(f"    {landed} sufficient captures landed; {lost} destroyed in transit "
          f"(aiming/obstruction, not sizing)")
    print(f"    flipped {flipped} of {landed} "
          f"({100*flipped/max(landed,1):.1f}%)")
    check("the landed population is non-empty", landed > 0, f"landed={landed}")
    check("every fleet that landed and was called sufficient captured its target",
          bounced == 0, f"{bounced} of {landed} bounced, e.g. {misses[:3]}")


def test_one_ship_fewer_does_not_capture():
    """The negative control. Without it "it captured" is also satisfied by wild
    over-sending, and the size would not be shown to be tight."""
    print("\n=== One ship fewer must NOT flip it (the size is tight) ===")
    tight = loose = skipped = 0
    loose_cases = []
    for (sc, st, i, j, a, e, ships, eta, suff, fw, ew, rg, probe) in _trials():
        if not suff or ships < 2:
            continue
        arrived, owner, steps = _fly(st, i, j, ships - 1.0)
        if arrived is None or not arrived:
            skipped += 1
            continue
        if owner == 0.0:
            loose += 1
            loose_cases.append((sc, i, j, ships, fw, ew))
        else:
            tight += 1
    total = tight + loose
    print(f"    {total} controls landed, {skipped} skipped "
          f"(no intercept, or lost in transit)")
    print(f"    tight (one fewer bounced): {tight} of {total} "
          f"({100*tight/max(total,1):.1f}%)")
    check("the control population is non-empty", total > 0, f"total={total}")
    check("the solved size is tight in every landed control",
          loose == 0, f"{loose} flipped with one ship fewer, e.g. {loose_cases[:3]}")


def test_ally_credit_lowers_the_size_and_enemy_raises_it():
    """The two in-flight terms must move the size in the right DIRECTION, which is
    a claim the engine can settle only by comparison: hold the scenario fixed and
    vary the co-arriving fleets.

    The enemy direction is NOT one claim, because the engine does not treat enemy
    fleets uniformly. Against a planet the enemy already owns, their inbound fleets
    reinforce it and can only raise what we need. Against a NEUTRAL one, a fleet of
    theirs landing before us ATTACKS it -- the garrison drops to |g - m| -- so it
    LOWERS what we need, and the old symmetric-window requirement had that sign
    backwards. Both directions are asserted, each on the population where it holds.

    The ally direction is not one claim either, and a measured case says why. Neutral
    target, garrison 25, production 4, an enemy 30 due at step 13 and our own arrival at
    step 18. With no ally the enemy takes it with 5 ships to spare and grows to 25, so we
    need 26. With an ally of 15 landing at step 5 the neutral is softened to 10 first, the
    same enemy 30 takes it with 20 to spare, and it grows to 40 -- we need 41. Our ally
    handed its 15 ships straight to the enemy's surviving stack. Nothing is wrong with the
    forecast; softening a neutral an enemy is about to take really does arm them, and a
    blanket "allies never raise the requirement" is simply false.

    So the ally direction is split into the sign where it holds and a bound where it does
    not, rather than excused. An ally landing in OUR step cancels enemy arrivals 1:1 and
    can only help, so there the sign is asserted outright. An ally landing EARLIER fights
    the planet without us, and each of its ships can move the garrison we meet by one --
    no more, since it either kills a garrison ship, is cancelled by an enemy ship that
    would have, or is absorbed into a captor's surplus. That per-ship bound is asserted
    instead, which pins the mechanism rather than tolerating the violation.
    """
    print("\n=== Allied inbound shrinks the requirement; enemy inbound depends on "
          "whose planet it is ===")
    # Keyed on the SOURCE and TARGET as well as the scenario knobs. _build_scenario
    # searches for an admissible pair, and dropping the enemy fleet changes what is
    # admissible: one measured pair compared planet 15 (garrison 57) against planet 1
    # (garrison 96) and read the 69-ship difference as an effect of the enemy fleet.
    by_key = {}
    for (sc, st, i, j, a, e, ships, eta, suff, fw, ew, rg, probe) in _trials():
        seed, kind, ally, enemy, delay = sc
        by_key[(seed, kind, ally, enemy, delay, i, j)] = probe

    ally_pairs = ally_with_us_pairs = reinforce_pairs = soften_pairs = 0
    ally_bad, ally_with_us_bad, reinforce_bad, soften_bad = [], [], [], []
    ally_tight = 0
    for (seed, kind, ally, enemy, delay, i, j), v in by_key.items():
        req, _, fw, ew, softens, f_before = v
        base = by_key.get((seed, kind, 0, enemy, delay, i, j))
        if base is not None and ally > 0 and fw > base[2]:
            ally_pairs += 1
            # Each allied ship landing before us moves the garrison we meet by at most
            # one, in either direction, so that count bounds the damage.
            head_room = f_before - base[5]
            if req > base[0] + head_room:
                ally_bad.append(((seed, kind, ally, enemy, delay, i, j), v, base,
                                 round(head_room, 1)))
            elif req == base[0] + head_room and head_room > 0:
                ally_tight += 1
            if head_room <= 0.0:
                ally_with_us_pairs += 1
                if req > base[0]:
                    ally_with_us_bad.append(((seed, kind, ally, enemy, delay, i, j), v, base))
        base_e = by_key.get((seed, kind, ally, 0, delay, i, j))
        if base_e is not None and enemy > 0 and ew > base_e[3]:
            if softens:
                soften_pairs += 1
                if v[1] > base_e[1]:
                    soften_bad.append(((seed, kind, ally, enemy, delay, i, j), v, base_e))
            else:
                reinforce_pairs += 1
                if v[1] < base_e[1]:
                    reinforce_bad.append(((seed, kind, ally, enemy, delay, i, j), v, base_e))

    print(f"    comparable pairs: {ally_pairs} ally ({ally_with_us_pairs} landing in our "
          f"own step), {reinforce_pairs} reinforcing, {soften_pairs} softening a neutral")
    print(f"    ally pairs where the rise hits the per-ship bound exactly: {ally_tight}")
    check("there are comparable pairs to test with",
          ally_pairs > 0 and reinforce_pairs + soften_pairs > 0,
          f"ally={ally_pairs} reinforce={reinforce_pairs} soften={soften_pairs}")
    check("an ally landing in OUR step never RAISES the net requirement",
          not ally_with_us_bad, f"{ally_with_us_bad[:2]}")
    check("an ally landing before us never costs more than one ship per ship",
          not ally_bad, f"{ally_bad[:2]}")
    check("enemy inbound that can defend the target never LOWERS the requirement",
          not reinforce_bad, f"{reinforce_bad[:2]}")
    check("enemy inbound that ATTACKS a neutral target never RAISES the requirement",
          not soften_bad, f"{soften_bad[:2]}")


def test_insufficient_verdict_is_honest():
    """Where the solver says CAPTURE cannot flip the target even at the garrison
    cap, the full garrison must indeed fail -- otherwise the mask withholds a
    winning action."""
    print("\n=== Where the solver says 'not enough', the whole garrison fails too ===")
    checked = wrong = 0
    wrong_cases = []
    for (sc, st, i, j, a, e, ships, eta, suff, fw, ew, rg, probe) in _trials():
        if suff:
            continue
        src = float(jnp.floor(st.planets[i, 5]))
        arrived, owner, steps = _fly(st, i, j, src)
        if arrived is None or not arrived:
            continue
        checked += 1
        if owner == 0.0:
            wrong += 1
            wrong_cases.append((sc, i, j, src, rg))
    print(f"    {checked} 'insufficient' verdicts probed with the FULL garrison")
    if checked == 0:
        print("    (none in this population -- the solve found every target takeable)")
    check("no 'insufficient' verdict hid a capture the garrison could have made",
          wrong == 0, f"{wrong} of {checked}, e.g. {wrong_cases[:3]}")


if __name__ == "__main__":
    test_scenarios_actually_exercise_the_in_flight_terms()
    test_solved_size_captures_in_the_real_engine()
    test_one_ship_fewer_does_not_capture()
    test_ally_credit_lowers_the_size_and_enemy_raises_it()
    test_insufficient_verdict_is_honest()
    print("\n" + ("All checks PASSED." if _n_fail == 0 else f"{_n_fail} CHECK(S) FAILED."))
    sys.exit(1 if _n_fail else 0)
