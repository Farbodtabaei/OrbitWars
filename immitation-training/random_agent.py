import geometry
import numpy as np
import random

ROTATING_PLANETS_ID = set()
STATIC_PLANETS_ID = set()

MAX_AGENTS = 4
MAX_PRODUCTION = 5
MAX_STEPS = 500

CENTER = 50.0
BOARD_SIZE = 100.0
SUN_RADIUS = 10.0
ROTATION_RADIUS_LIMIT = 50.0
MAX_FLEET_SPEED = 6.0
MIN_SOURCE_SHIPS = 10.0

def _get_all_rotating_and_static_planets_id(planets):
    """Identify rotating and static planets based on their orbital radius."""
    static_planet_ids = set()
    rotating_planet_ids = set()
    for planet in planets:
        radius = planet[4]
        orbital_radius = geometry._get_planet_orbital_radius(planet)
        if (orbital_radius + radius) >= ROTATION_RADIUS_LIMIT:
            static_planet_ids.add(planet[0])
        else:
            rotating_planet_ids.add(planet[0])
    return rotating_planet_ids, static_planet_ids


def agent(obs):
    """Agent function to process observations and return actions."""
    global ROTATING_PLANETS_ID, STATIC_PLANETS_ID

    current_step = obs.get("step", 0)

    # Wipe the global cache on Step 0 so clean maps can generate properly
    if current_step == 0:
        ROTATING_PLANETS_ID = set()
        STATIC_PLANETS_ID = set()

    planets = obs.get("planets", [])

    print(f"Step {current_step}, Searching for source planet...", flush=True)
    # Finds the planet entry where planet[1] (owner) == 1
    source_planets_ids = [planet[0] for planet in planets if planet[1] == 1]
    source_planet_id = random.choice(source_planets_ids) if source_planets_ids else None

    target_planets_ids = [planet[0] for planet in planets if planet[0] != source_planet_id]
    target_planet_id = random.choice(target_planets_ids) if target_planets_ids else None

    source_planet = planets[source_planet_id]
    target_planet = planets[target_planet_id]

    # 3. USE LOCAL SCRIPT GLOBALS INSTEAD OF MODULE GLOBALS
    if not ROTATING_PLANETS_ID or not STATIC_PLANETS_ID:
        ROTATING_PLANETS_ID, STATIC_PLANETS_ID = _get_all_rotating_and_static_planets_id(planets)
        geometry.ROTATING_PLANETS_ID = ROTATING_PLANETS_ID
        geometry.STATIC_PLANETS_ID = STATIC_PLANETS_ID
        
        print(f"Agent2: Step {current_step}, Identified {len(ROTATING_PLANETS_ID)} rotating planets and {len(STATIC_PLANETS_ID)} static planets.", flush=True)

    angular_velocity = obs.get("angular_velocity", 0.0)

    if source_planet_id is not None:    
        if target_planet_id is not None:
            # Proceed with physical trajectory calculations
            ships = source_planet[5] // 2
            obstacles = geometry._prepare_obstacle_planets(planets, source_planet, target_planet, obs)
            shooting_angle, hit = geometry._calculate_interception_angle(source_planet, target_planet, ships, angular_velocity, obstacles)
  
            if not hit:
                return []
            if ships <= 20:
                return []
            
            return [[source_planet[0], shooting_angle, ships]]

    return []