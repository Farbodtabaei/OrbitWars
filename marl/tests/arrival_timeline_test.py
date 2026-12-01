"""Does the in-flight arrival timeline match the real engine, ship for ship?

`predict_all_fleet_arrival_timelines` is the primitive the whole CAPTURE sizing rests
on: it says how many friendly and enemy ships land on each planet at each future step,
and `required_at_eta` sizes a fleet against exactly that. If the timeline is wrong the
solver is provably self-consistent and still sends the wrong number of ships, which is
what tests/capture_size_test.py cannot see -- it checks the solver against the model.

So this file checks the model against the game. It takes a board with real traffic on
it, asks for the timeline, then flies the engine forward with both players idle and
records where every fleet actually died and when. Idle is the point: no new launches,
so every fleet resolved is one the timeline had already predicted, and the two tables
are directly comparable.

Two independent failures were found this way and both are asserted here.

  * MISSED arrivals. The hit test sampled the fleet's position at integer steps and
    asked if that point was inside the planet. A fast fleet crosses a small planet
    between two samples, so the arrival was not mistimed, it was dropped: the
    timeline said nothing was inbound, the sizing believed it, and the engine capture
    test flew a neutral target that an enemy took mid-flight. The engine does not
    sample points -- it sweeps the fleet's whole step against the frozen planet, then
    sweeps the survivor against the planet's own rotation -- and both tests belong in
    the prediction.

  * PHANTOM arrivals. The engine retires a fleet by clearing its `fleet_mask` bit and
    leaves the row's ships and position untouched. The timeline's validity mask never
    looked at `fleet_mask`, so those stale rows kept flying: on seed 2 a dead 21-ship
    row put 21 enemy ships on planet 14's timeline at step 3, and a sizing that
    believes in 21 defenders that do not exist over-sends every time.

Attribution of a real death to a planet is done with the engine's own two sweeps, not
with a proximity guess, and a fleet is only counted as an arrival when it comes within
ATTRIB_TOLERANCE of the planet's surface. Fleets lost to the sun or the board edge are
excluded rather than snapped to a nearby planet -- they are not arrivals, and counting
them would make the totals disagree for a reason that has nothing to do with timing.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from collections import defaultdict

import jax
import jax.numpy as jnp
import numpy as np

from engine.orbit_wars_jax import init_game_state_jax, step_game_jit_only
from physics.physics_masking_jax import (
    predict_all_fleet_arrival_timelines, HORIZON_STEPS, CENTER,
)
from training.config import MAX_ACTIONS_PER_PLAYER, MAX_AGENTS, MAX_PLANETS
from models.heuristic_agent import agent as heuristic_agent

PASS, FAIL = "PASS", "FAIL"
_n_fail = 0

SEEDS = (2, 5, 9)
WARMUP_STEPS = 130          # long enough that the heuristics have real traffic aloft
ATTRIB_TOLERANCE = 2.0      # slack on the surface distance when blaming a planet
SUN_RADIUS = 10.0
BOARD_SIZE = 100.0

_step = jax.jit(step_game_jit_only)
IDLE = jnp.zeros((MAX_AGENTS, MAX_ACTIONS_PER_PLAYER, 3), jnp.float32)


def check(name, cond, detail=""):
    global _n_fail
    ok = bool(cond)
    if not ok:
        _n_fail += 1
    print(f"[{PASS if ok else FAIL}] {name}" + (f" - {detail}" if detail and not ok else ""))
    return ok


def _heuristic_actions(state):
    blocks = []
    for pid in range(MAX_AGENTS):
        obs = {"planets": jnp.stack([state.planets[:, c] for c in range(7)]
                                    + [state.planet_mask.astype(jnp.float32)], axis=-1),
               "planet_mask": state.planet_mask, "player": jnp.int32(pid)}
        moves, _ = heuristic_agent(obs)
        blocks.append(jnp.zeros((MAX_ACTIONS_PER_PLAYER, 3)).at[:moves.shape[0]].set(moves))
    return jnp.stack(blocks)


def _seg_dist(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    len_sq = dx * dx + dy * dy
    t = 0.0 if len_sq <= 0 else min(max(((px - ax) * dx + (py - ay) * dy) / len_sq, 0.0), 1.0)
    return float(np.hypot(px - (ax + t * dx), py - (ay + t * dy)))


def _engine_speed(ships):
    """move_fleets_and_detect_collisions, written out here on purpose: importing the
    engine's own helper would let a change to it pass unnoticed."""
    return float(np.clip(1.0 + 5.0 * (np.log(max(ships, 1.0)) / np.log(1000.0)) ** 1.5,
                         1.0, 6.0))


def _board(seed):
    st = init_game_state_jax(jax.random.PRNGKey(seed), 2, 500, 4.0)
    for _ in range(WARMUP_STEPS):
        st, _, done, _ = _step(st, _heuristic_actions(st))
        if bool(done):
            break
    return st


def _predicted(st):
    """(planet, step) -> ships, from the model under test."""
    friendly, enemy = predict_all_fleet_arrival_timelines(st, jnp.float32(0))
    f, e = np.asarray(friendly), np.asarray(enemy)
    out = defaultdict(float)
    for p in range(MAX_PLANETS):
        for k in range(HORIZON_STEPS + 1):
            v = float(f[p, k]) + float(e[p, k])
            if v > 0:
                out[(p, k)] += v
    return out


def _actual(st):
    """(planet, step) -> ships, from the engine flown forward idle.

    Also returns the fleets that died without reaching a planet, so a mismatch can be
    told apart from a fleet lost to the sun or the edge."""
    arrivals = defaultdict(float)
    lost = []
    cur = st
    for k in range(1, HORIZON_STEPS + 1):
        live = np.asarray(cur.fleet_mask)
        before = {float(r[0]): np.asarray(r) for r in np.asarray(cur.fleets)[live]}
        planets_before = np.asarray(cur.planets)
        nxt, _, done, _ = _step(cur, IDLE)
        after = set(np.asarray(nxt.fleets)[np.asarray(nxt.fleet_mask)][:, 0].tolist())
        planets_after = np.asarray(nxt.planets)

        for fid, row in before.items():
            if fid in after:
                continue
            ships = float(row[6])
            speed = _engine_speed(ships)
            ax, ay = float(row[2]), float(row[3])
            bx = ax + np.cos(float(row[4])) * speed
            by = ay + np.sin(float(row[4])) * speed
            best, best_p = 1e9, None
            for p in range(MAX_PLANETS):
                if not bool(cur.planet_mask[p]):
                    continue
                r = float(planets_before[p, 4])
                # The engine's two removal tests, in its order.
                gap = min(
                    _seg_dist(planets_before[p, 2], planets_before[p, 3], ax, ay, bx, by) - r,
                    _seg_dist(bx, by, planets_before[p, 2], planets_before[p, 3],
                              planets_after[p, 2], planets_after[p, 3]) - r,
                )
                if gap < best:
                    best, best_p = gap, p
            if best_p is not None and best <= ATTRIB_TOLERANCE:
                arrivals[(best_p, k)] += ships
            else:
                out_of_bounds = not (0.0 <= bx <= BOARD_SIZE and 0.0 <= by <= BOARD_SIZE)
                sun = _seg_dist(CENTER, CENTER, ax, ay, bx, by) < SUN_RADIUS
                lost.append((fid, ships, k, round(best, 2), out_of_bounds, sun))
        cur = nxt
        if bool(done):
            break
    return arrivals, lost


def test_timeline_matches_the_engine():
    print("\n=== Every ship the engine lands is on the timeline, at the right step ===")
    rows = []
    tot_pred = tot_act = tot_exact = 0.0
    tot_missed = tot_phantom = 0.0
    worst = []
    for seed in SEEDS:
        st = _board(seed)
        pred, (act, lost) = _predicted(st), _actual(st)
        keys = set(pred) | set(act)
        exact = sum(min(pred[k], act[k]) for k in keys if k in pred and k in act)
        missed = sum(max(act[k] - pred.get(k, 0.0), 0.0) for k in keys)
        phantom = sum(max(pred[k] - act.get(k, 0.0), 0.0) for k in keys)
        for k in sorted(keys):
            if abs(pred.get(k, 0.0) - act.get(k, 0.0)) > 1e-3:
                worst.append((seed, k[0], k[1], pred.get(k, 0.0), act.get(k, 0.0)))
        rows.append((seed, sum(pred.values()), sum(act.values()), exact, missed, phantom,
                     len(lost)))
        tot_pred += sum(pred.values()); tot_act += sum(act.values())
        tot_exact += exact; tot_missed += missed; tot_phantom += phantom

    print("    seed  predicted  actual  exact(planet,step)  missed  phantom  lost_to_sun_or_edge")
    for s in rows:
        print(f"    {s[0]:4d} {s[1]:10.0f} {s[2]:7.0f} {s[3]:19.0f} {s[4]:7.0f} "
              f"{s[5]:8.0f} {s[6]:20d}")
    print(f"    over {len(SEEDS)} boards: {tot_act:.0f} ships actually landed, "
          f"{tot_exact:.0f} on the exact (planet, step) "
          f"({100 * tot_exact / max(tot_act, 1):.1f}%)")

    check("the boards actually have traffic aloft to predict",
          tot_act > 0, f"actual ships landed = {tot_act}")
    # Zero, not a rate. A missed arrival is not a small error in the sizing, it is the
    # sizing solving a different problem: the defenders it sizes against never appear.
    check("no ship the engine landed is absent from the timeline",
          tot_missed == 0.0, f"{tot_missed:.0f} ships missed, e.g. {worst[:3]}")
    check("no ship on the timeline fails to land there",
          tot_phantom == 0.0, f"{tot_phantom:.0f} phantom ships, e.g. {worst[:3]}")
    check("every landed ship is on the exact step, not merely the right planet",
          tot_exact == tot_act, f"{tot_exact:.0f} of {tot_act:.0f} exact, e.g. {worst[:3]}")


def test_dead_fleet_slots_are_not_counted():
    """The phantom bug, pinned directly rather than through the aggregate.

    A board is flown until at least one fleet slot has been retired, and the stale row
    is checked to still carry ships -- if the engine ever starts zeroing retired rows
    this stops being a hazard and the test says so instead of passing vacuously. Then
    the timeline is asked for the arrivals it reports, and compared against a timeline
    computed on a state whose retired rows are blanked by hand. Masking is the only
    difference between the two, so any disagreement is the mask."""
    print("\n=== A retired fleet slot contributes nothing to the timeline ===")
    checked = stale_seen = 0
    disagreements = []
    for seed in SEEDS:
        st = _board(seed)
        live = np.asarray(st.fleet_mask)
        dead_rows = np.asarray(st.fleets)[~live]
        stale = dead_rows[dead_rows[:, 6] > 0]
        stale_seen += len(stale)

        blanked = st._replace(fleets=jnp.where(st.fleet_mask[:, None],
                                               st.fleets, jnp.zeros_like(st.fleets)))
        f_a, e_a = predict_all_fleet_arrival_timelines(st, jnp.float32(0))
        f_b, e_b = predict_all_fleet_arrival_timelines(blanked, jnp.float32(0))
        checked += 1
        gap = float(np.abs(np.asarray(f_a) - np.asarray(f_b)).sum()
                    + np.abs(np.asarray(e_a) - np.asarray(e_b)).sum())
        if gap > 1e-3:
            disagreements.append((seed, len(stale), round(gap, 1)))

    print(f"    {checked} boards, {stale_seen} retired fleet slots still holding ships")
    check("the boards actually contain retired slots with stale ships to be fooled by",
          stale_seen > 0, f"stale rows = {stale_seen}")
    check("blanking every retired row changes the timeline not at all",
          not disagreements, f"{disagreements}")


if __name__ == "__main__":
    test_timeline_matches_the_engine()
    test_dead_fleet_slots_are_not_counted()
    print(f"\n{'ALL CHECKS PASSED.' if _n_fail == 0 else f'{_n_fail} CHECK(S) FAILED.'}")
    sys.exit(1 if _n_fail else 0)
