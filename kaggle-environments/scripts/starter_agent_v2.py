import math
from kaggle_environments.envs.orbit_wars.orbit_wars import Planet

# Constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
COMET_RADIUS = 1.0
COMET_PRODUCTION = 1
PLANET_CLEARANCE = 7
MIN_PLANET_GROUPS = 5
MAX_PLANET_GROUPS = 10
MIN_STATIC_GROUPS = 3
COMET_SPAWN_STEPS = [50, 150, 250, 350, 450]

def starter_agent_v2(obs):
    moves = []
    player = obs.get("player", 0)
    planets = [Planet(*p) for p in obs.get("planets", [])]

    # Find static planets (orbital_radius + planet_radius >= ROTATION_RADIUS_LIMIT)
    static_targets = []
    non_static_targets = []
    for p in planets:
        orbital_r = math.sqrt((p.x - CENTER) ** 2 + (p.y - CENTER) ** 2)
        if p.owner != player:
            if orbital_r + p.radius >= ROTATION_RADIUS_LIMIT:
                static_targets.append(p)
            else:
                non_static_targets.append(p)

    my_planets = [p for p in planets if p.owner == player]
    for mp in my_planets:
        if mp.ships <= 0:
            continue
        # Find closest static planet not owned by us
        closest = None
        min_dist = float("inf")
        for t in static_targets:
            dist = math.sqrt((mp.x - t.x) ** 2 + (mp.y - t.y) ** 2)
            if dist < min_dist:
                min_dist = dist
                closest = t

        # Find closest non-static planet not owned by us (if no static targets)
        if closest is None:
            for t in non_static_targets:
                dist = math.sqrt((mp.x - t.x) ** 2 + (mp.y - t.y) ** 2)
                if dist < min_dist:
                    min_dist = dist
                    closest = t

        if closest:
            angle = math.atan2(closest.y - mp.y, closest.x - mp.x)
            ships = mp.ships // 2
            if ships >= 20:
                moves.append([mp.id, angle, ships])
            elif min_dist < 10 and mp.ships > closest.ships + 10:  # local capture
                moves.append([mp.id, angle, closest.ships + 10])
            # elif min_dist < 20 and closest.owner == player:  # reinforce
            #     moves.append([mp.id, angle, ships])

    return moves