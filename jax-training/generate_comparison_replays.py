"""Generate comparison replays between JAX and Kaggle implementations.

Creates JSON replay files that can be viewed with the Kaggle visualizer.
"""

import sys
import json
import math
from pathlib import Path

# Import Kaggle implementation
sys.path.insert(0, 'F:/OrbitWars/kaggle-environments')
from kaggle_environments import make

# Import JAX implementation
import orbit_wars_jax as jax_impl
import jax.numpy as jnp
import numpy as np


def save_env_replay(env, filename):
    """Save Kaggle environment to replay JSON using render method."""
    from kaggle_environments import utils
    replay_json = utils.structify(env.toJSON())

    output_path = Path(filename)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(replay_json, f, indent=2)

    return output_path


def jax_states_to_kaggle_json(states, config, seed):
    """Convert JAX game states to Kaggle-compatible JSON format."""
    # Build steps list
    steps = []

    for state in states:
        step_agents = []
        for player_id in range(int(state.num_agents)):
            # Extract planets
            planets = []
            for i in range(jax_impl.MAX_PLANETS):
                if state.planet_mask[i]:
                    p = state.planets[i]
                    planets.append([
                        int(p[0]), int(p[1]), float(p[2]), float(p[3]),
                        float(p[4]), int(p[5]), int(p[6])
                    ])

            # Extract fleets
            fleets = []
            for i in range(jax_impl.MAX_FLEETS):
                if state.fleet_mask[i]:
                    f = state.fleets[i]
                    fleets.append([
                        int(f[0]), int(f[1]), float(f[2]), float(f[3]),
                        float(f[4]), int(f[5]), int(f[6])
                    ])

            agent_data = {
                "action": [],
                "reward": 0,
                "info": {},
                "observation": {
                    "player": player_id,
                    "step": int(state.step),
                    "planets": planets,
                    "fleets": fleets,
                    "angular_velocity": float(state.angular_velocity),
                    "initial_planets": planets,  # Simplified
                    "next_fleet_id": int(state.next_fleet_id),
                    "comets": [],
                    "comet_planet_ids": []
                },
                "status": "ACTIVE"
            }
            step_agents.append(agent_data)

        steps.append(step_agents)

    # Build full replay structure
    replay = {
        "name": "orbit_wars",
        "statuses": ["ACTIVE", "ACTIVE"],
        "rewards": [0, 0],
        "configuration": {
            "episodeSteps": config.episodeSteps,
            "actTimeout": 2000,
            "runTimeout": 1200,
            "agentTimeout": 60,
            "shipSpeed": config.shipSpeed,
            "cometSpeed": config.cometSpeed,
            "seed": seed
        },
        "specification": {
            "action": {"type": "any"},
            "agents": 2,
            "configuration": {},
            "info": {},
            "observation": {"type": "any"},
            "reward": {"type": "number"}
        },
        "steps": steps,
        "info": {"seed": seed}
    }

    return replay


def find_good_planets_for_shooting(planets, num_agents):
    """Find planets owned by each player that can shoot."""
    player_planets = {i: [] for i in range(num_agents)}

    for p in planets:
        owner = p[1]
        if owner >= 0 and owner < num_agents:
            ships = p[5]
            if ships >= 40:  # Need enough ships to send
                player_planets[owner].append(p)

    return player_planets


def generate_shooting_actions(planets, num_agents):
    """Generate actions where each player shoots from their planets."""
    player_planets = find_good_planets_for_shooting(planets, num_agents)

    actions = {player: [] for player in range(num_agents)}

    for player, my_planets in player_planets.items():
        if not my_planets:
            continue

        # Find enemy/neutral planets to target
        enemy_planets = [p for p in planets if p[1] != player and p[1] != -1]
        neutral_planets = [p for p in planets if p[1] == -1]

        targets = enemy_planets + neutral_planets
        if not targets:
            continue

        # Shoot from first planet to first target
        if my_planets and targets:
            source = my_planets[0]
            target = targets[0]

            # Calculate angle (Kaggle format: [id, owner, y, x, ...])
            dy = target[2] - source[2]
            dx = target[3] - source[3]
            angle = math.atan2(dx, dy)  # Kaggle: atan2(delta-X, delta-Y)

            ships = min(source[5] // 2, 50)
            if ships >= 20:
                actions[player].append([int(source[0]), float(angle), int(ships)])
                print(f"     Player {player}: Shoot {ships} ships from planet {int(source[0])} (y={source[2]:.1f}, x={source[3]:.1f})")
                print(f"                    to planet {int(target[0])} (y={target[2]:.1f}, x={target[3]:.1f}) at angle {angle:.3f}")

    return actions


def main():
    SEED = 42
    EPISODE_STEPS = 100
    NUM_AGENTS = 2

    print("="*80)
    print("Generating Comparison Replays")
    print("="*80)
    print(f"\nSeed: {SEED}")
    print(f"Episode Steps: {EPISODE_STEPS}")
    print(f"Agents: {NUM_AGENTS}")

    # ========================================================================
    # Step 1: Plan actions using Kaggle initial state
    # ========================================================================
    print("\n[1/4] Planning shooting actions...")

    env_config = {
        "seed": SEED,
        "episodeSteps": EPISODE_STEPS,
        "shipSpeed": 6.0,
        "cometSpeed": 4.0
    }

    env = make("orbit_wars", configuration=env_config)
    env.reset(num_agents=NUM_AGENTS)

    # Get initial planets
    initial_obs = env.state[0].observation
    print(f"   Initial state: {len(initial_obs.planets)} planets")

    # Create initial shooting actions (from home planets with 10 ships)
    shooting_actions_step0 = {}
    for player in range(NUM_AGENTS):
        my_planets = [p for p in initial_obs.planets if p[1] == player]
        if my_planets:
            source = my_planets[0]
            # Find any target
            targets = [p for p in initial_obs.planets if p[1] != player]
            if targets:
                target = targets[0]
                dy = target[2] - source[2]
                dx = target[3] - source[3]
                angle = math.atan2(dx, dy)
                shooting_actions_step0[player] = [[int(source[0]), float(angle), 5]]
                print(f"     Player {player}: Shoot 5 ships from planet {int(source[0])} at angle {angle:.3f}")

    print(f"   Planned actions: {sum(len(a) for a in shooting_actions_step0.values())} total moves")

    # Actions schedule: shoot immediately at step 0
    actions_schedule = {0: shooting_actions_step0}

    # Create deterministic agent
    def create_agent(schedule):
        def agent(obs, config):
            step = obs.get('step', 0)
            player = obs.get('player', 0)
            if step in schedule:
                return schedule[step].get(player, [])
            return []
        return agent

    # ========================================================================
    # Step 2: Run Kaggle implementation
    # ========================================================================
    print("\n[2/4] Running Kaggle implementation...")

    env = make("orbit_wars", configuration=env_config)
    env.run([create_agent(actions_schedule), create_agent(actions_schedule)])

    print(f"   Completed {len(env.steps)} steps")

    # Save Kaggle replay
    kaggle_path = save_env_replay(env, "F:/OrbitWars/replays/kaggle_replay.json")
    print(f"   Saved: {kaggle_path}")

    # ========================================================================
    # Step 3: Run JAX implementation with SAME actions
    # ========================================================================
    print("\n[3/4] Running JAX implementation with same actions...")

    jax_config = jax_impl.Configuration(
        episodeSteps=EPISODE_STEPS,
        shipSpeed=6.0,
        cometSpeed=4.0,
        num_agents=NUM_AGENTS
    )

    # Initialize JAX game
    jax_state = jax_impl.init_game_state(SEED, jax_config)
    jax_states = [jax_state]

    print(f"   Initial state: {int(jax_state.planet_mask.sum())} planets")

    # Convert actions to JAX format
    def convert_actions_to_jax(actions_dict, num_agents):
        jax_actions = np.full(
            (num_agents, jax_impl.MAX_ACTIONS_PER_PLAYER, 3),
            -1.0,
            dtype=np.float32
        )

        for player, moves in actions_dict.items():
            for i, move in enumerate(moves[:jax_impl.MAX_ACTIONS_PER_PLAYER]):
                jax_actions[player, i] = move

        # Pad to 4 agents
        if num_agents < 4:
            padded = np.full((4, jax_impl.MAX_ACTIONS_PER_PLAYER, 3), -1.0, dtype=np.float32)
            padded[:num_agents] = jax_actions
            jax_actions = padded

        return jnp.array(jax_actions)

    # Run JAX game
    for step in range(EPISODE_STEPS):
        step_actions = actions_schedule.get(step, {})
        jax_actions = convert_actions_to_jax(step_actions, NUM_AGENTS)

        jax_state, terminated, rewards = jax_impl.step_game(
            jax_state, jax_actions, episode_seed=SEED
        )
        jax_states.append(jax_state)

        if terminated:
            print(f"   Game ended at step {step + 1}")
            break

    print(f"   Completed {len(jax_states) - 1} steps")

    # Convert to JSON
    jax_replay = jax_states_to_kaggle_json(jax_states, jax_config, SEED)

    # Save JAX replay
    jax_path = Path("F:/OrbitWars/replays/jax_replay.json")
    jax_path.parent.mkdir(parents=True, exist_ok=True)
    with open(jax_path, 'w') as f:
        json.dump(jax_replay, f, indent=2)
    print(f"   Saved: {jax_path}")

    # ========================================================================
    # Step 4: Verify match
    # ========================================================================
    print("\n[4/4] Verification...")

    # Quick comparison
    kaggle_replay = json.loads(kaggle_path.read_text())
    k_steps = len(kaggle_replay["steps"])
    j_steps = len(jax_replay["steps"])

    print(f"   Kaggle steps: {k_steps}")
    print(f"   JAX steps: {j_steps}")

    if k_steps == j_steps:
        print("   [SUCCESS] Step counts match!")
    else:
        print(f"   [WARN] Step count mismatch ({k_steps} vs {j_steps})")

    print("\n" + "="*80)
    print("Replay Files Generated")
    print("="*80)
    print(f"\nKaggle: {kaggle_path}")
    print(f"JAX:    {jax_path}")

    # Ask if user wants to build standalone viewer
    print("\n" + "-"*80)
    build_standalone = input("Build standalone viewer with these replays? (y/n): ").strip().lower()

    if build_standalone == 'y':
        print("\nBuilding standalone viewer...")
        import subprocess
        result = subprocess.run(
            ["python", "build_standalone_viewer.py"],
            cwd=Path(__file__).parent
        )
        if result.returncode == 0:
            print("\n[SUCCESS] Standalone viewer built with latest replays!")
            print(f"Open: F:\\OrbitWars\\replays\\viewer_standalone\\index.html")
        else:
            print("\n[WARN] Standalone viewer build failed, but replays are saved")

    print("\n" + "="*80)
    print("Viewing Options:")
    print("="*80)
    print("1. Standalone viewer (recommended):")
    print("   Open: F:\\OrbitWars\\replays\\viewer_standalone\\index.html")
    print("\n2. Simple viewer:")
    print("   Open: F:\\OrbitWars\\replays\\viewer.html")
    print("\n3. Dev server:")
    print("   http://localhost:5173 (requires: npx pnpm@9.15.3 run dev)")
    print("="*80)


if __name__ == "__main__":
    main()
