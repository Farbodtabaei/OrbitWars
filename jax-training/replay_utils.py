"""Shared replay generation utilities for JAX Orbit Wars.

Used by:
- generate_policy_replay.py: Standalone replay generation
- train_selfplay.py: Training replay snapshots
"""

import json
from pathlib import Path
import jax.numpy as jnp
import orbit_wars_jax as jax_impl
from jax_policy import generate_actions_from_dual_network


def export_planets_and_fleets(state):
    """Export planets and fleets from game state."""
    # Export planets
    planets = []
    for i in range(jax_impl.MAX_PLANETS):
        if state.planet_mask[i]:
            p = state.planets[i]
            planets.append([
                int(p[0]), int(p[1]), float(p[2]), float(p[3]),
                float(p[4]), int(p[5]), int(p[6])
            ])

    # Export fleets
    fleets = []
    for i in range(jax_impl.MAX_FLEETS):
        if state.fleet_mask[i]:
            f = state.fleets[i]
            fleets.append([
                int(f[0]), int(f[1]), float(f[2]), float(f[3]),
                float(f[4]), int(f[5]), int(f[6])
            ])

    return planets, fleets


def simple_expansion_agent(state, player_id):
    """Fallback simple agent for opponent."""
    actions = jnp.full((jax_impl.MAX_ACTIONS_PER_PLAYER, 3), -1.0, dtype=jnp.float32)

    # Find owned planets with ships
    owned_mask = (state.planets[:, 1] == player_id) & state.planet_mask & (state.planets[:, 5] > 20)
    owned_indices = jnp.where(owned_mask)[0]

    if len(owned_indices) == 0:
        return actions

    # Find target planets (not owned)
    target_mask = (state.planets[:, 1] != player_id) & state.planet_mask
    target_indices = jnp.where(target_mask)[0]

    if len(target_indices) == 0:
        return actions

    # For each owned planet, find closest target
    action_idx = 0
    for owned_idx in owned_indices[:jax_impl.MAX_ACTIONS_PER_PLAYER]:
        if action_idx >= jax_impl.MAX_ACTIONS_PER_PLAYER:
            break

        owned_planet = state.planets[owned_idx]

        # Find closest target
        min_dist = float('inf')
        closest_target = None

        for target_idx in target_indices:
            target_planet = state.planets[target_idx]
            # Planet format: [id, owner, y, x, ...] so [2]=y, [3]=x
            dy = target_planet[2] - owned_planet[2]
            dx = target_planet[3] - owned_planet[3]
            dist = jnp.sqrt(dx*dx + dy*dy)

            if dist < min_dist:
                min_dist = dist
                closest_target = target_planet

        if closest_target is not None:
            # Calculate angle to target (Kaggle convention: atan2(dx, dy))
            dy = closest_target[2] - owned_planet[2]
            dx = closest_target[3] - owned_planet[3]
            angle = jnp.arctan2(dx, dy)

            # Send half ships
            ships = int(owned_planet[5] // 2)
            if ships >= 10:
                actions = actions.at[action_idx, 0].set(owned_planet[0])  # from_id
                actions = actions.at[action_idx, 1].set(angle)  # angle
                actions = actions.at[action_idx, 2].set(ships)  # ships
                action_idx += 1

    return actions


def generate_replay(params, network, seed=42, num_agents=2, max_steps=500,
                   output_file='replay.json', use_policy_for_player=0,
                   metadata=None, opponent_policy=None):
    """Generate a replay file showing policy vs simple agent.

    Args:
        params: Network parameters
        network: Network instance
        seed: Random seed
        num_agents: Number of agents (2 or 4)
        max_steps: Maximum game steps
        output_file: Output replay file path
        use_policy_for_player: Which player uses the neural network policy
        metadata: Optional metadata dict to include in replay info

    Returns:
        replay: The replay dictionary
    """
    config = jax_impl.Configuration(
        episodeSteps=max_steps,
        num_agents=num_agents,
        shipSpeed=6.0,
        cometSpeed=4.0
    )
    state = jax_impl.init_game_state(seed, config)

    # Store all game states
    all_states = [state]
    all_actions = []

    # Run game
    terminated = False
    step_count = 0

    while not terminated and step_count < max_steps:
        step_count += 1

        # Generate actions for all players
        step_actions = []
        for player_id in range(num_agents):
            if player_id == use_policy_for_player:
                # Use neural network policy
                player_actions = generate_actions_from_dual_network(params, network, state, player_id)
            else:
                # Use opponent policy (default to simple agent)
                if opponent_policy is not None:
                    player_actions = opponent_policy(state, player_id)
                else:
                    player_actions = simple_expansion_agent(state, player_id)

            step_actions.append(player_actions)

        # Pad to 4 players for JAX (static shape)
        while len(step_actions) < 4:
            step_actions.append(jnp.full((jax_impl.MAX_ACTIONS_PER_PLAYER, 3), -1.0, dtype=jnp.float32))

        actions = jnp.stack(step_actions)
        all_actions.append(actions)

        # Step game (temporarily without comets to match training)
        # TODO: Training should have comets! But for now, test without to verify this is the issue
        state, terminated, rewards = jax_impl.step_game_jit_only(state, actions)
        all_states.append(state)

    # Convert to Kaggle replay format
    steps = []

    for step_idx, state in enumerate(all_states):
        planets, fleets = export_planets_and_fleets(state)

        # Get actions for this step (empty for initial state)
        if step_idx == 0:
            step_action_lists = [[] for _ in range(num_agents)]
        else:
            actions_array = all_actions[step_idx - 1]
            step_action_lists = []
            for player_id in range(num_agents):
                player_action_list = []
                for i in range(jax_impl.MAX_ACTIONS_PER_PLAYER):
                    from_id = int(actions_array[player_id, i, 0])
                    if from_id >= 0:
                        angle = float(actions_array[player_id, i, 1])
                        ships = int(actions_array[player_id, i, 2])
                        player_action_list.append([from_id, angle, ships])
                step_action_lists.append(player_action_list)

        # Create agent data for each player
        step_agents = []
        for player_id in range(num_agents):
            agent_data = {
                "action": step_action_lists[player_id],
                "reward": 0,
                "info": {},
                "observation": {
                    "player": player_id,
                    "step": step_idx,
                    "planets": planets,
                    "fleets": fleets,
                    "angular_velocity": float(state.angular_velocity),
                    "initial_planets": planets,
                    "next_fleet_id": int(state.next_fleet_id),
                    "comets": [],
                    "comet_planet_ids": []
                },
                "status": "DONE" if terminated and step_idx == len(all_states) - 1 else "ACTIVE"
            }
            step_agents.append(agent_data)

        steps.append(step_agents)

    # Build replay info
    replay_info = {"seed": seed, "policy_player": use_policy_for_player}
    if metadata:
        replay_info.update(metadata)

    # Build full replay structure
    replay = {
        "name": "orbit_wars",
        "statuses": ["ACTIVE"] * num_agents,
        "rewards": [0] * num_agents,
        "configuration": {
            "episodeSteps": max_steps,
            "actTimeout": 2000,
            "runTimeout": 1200,
            "agentTimeout": 60,
            "shipSpeed": 6.0,
            "cometSpeed": 4.0,
            "seed": seed
        },
        "specification": {
            "action": {"type": "any"},
            "agents": num_agents,
            "configuration": {},
            "info": {},
            "observation": {"type": "any"},
            "reward": {"type": "number"}
        },
        "steps": steps,
        "info": replay_info
    }

    # Calculate final scores
    final_state = all_states[-1]
    scores = []
    for player_id in range(num_agents):
        planet_ships = jnp.sum(jnp.where(
            (final_state.planets[:, 1] == player_id) & final_state.planet_mask,
            final_state.planets[:, 5], 0
        ))
        fleet_ships = jnp.sum(jnp.where(
            (final_state.fleets[:, 1] == player_id) & final_state.fleet_mask,
            final_state.fleets[:, 6], 0
        ))
        scores.append(int(planet_ships + fleet_ships))

    # Save replay
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        json.dump(replay, f, indent=2)

    return replay, scores, step_count
