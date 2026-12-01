"""Play one self-play match with a trained checkpoint and save a replay.

    python scripts/play_match.py --checkpoint checkpoints/checkpoint_000399.pkl

The replay JSON uses the kaggle-environments step format, so it can be loaded in
that project's Orbit Wars visualizer.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from engine.orbit_wars_wrapper import JAXAutoResetWrapper
from engine.orbit_wars_jax import Configuration
from models.policy_network import ActorCritic
from training.rollout import act_for_player
from physics.forecast import run_discounted_forecast
from training.train import load_checkpoint


def run_local_match(
    checkpoint_path: str,
    seed: int = 42,
    save_replay: bool = True,
    replay_path: str = "replays/match.json",
    greedy: bool = True,
):
    # DEFINE MATCH CONFIGURATION
    config = Configuration(
        episodeSteps=500,
        cometSpeed=4.0,
        num_agents=2
    )

    print(f"Loading checkpoint from {checkpoint_path}...")
    loaded_params, _, loaded_iteration = load_checkpoint(checkpoint_path)
    params = jax.device_put(loaded_params)
    print(f"  loaded params from iteration {loaded_iteration}")

    model = ActorCritic()  # no .init() needed — params come from the checkpoint,
                             # not fresh initialization; model is just the stateless
                             # architecture definition Flax needs to call .apply()

    print(f"Initializing JAXAutoResetWrapper with seed {seed}...")
    
    # INITIALIZE WRAPPER & JAX PRNG KEY
    env = JAXAutoResetWrapper(config)
    rng = jax.random.PRNGKey(seed)
    rng, reset_rng = jax.random.split(rng)
    
    # RESET ENVIRONMENT
    print("Compiling JAX graphs on first reset (this takes a few seconds)...")
    obs, state = env.reset(reset_rng)

    terminated = False
    step_count = 0
    history = []
    
    # --- RECORD INITIAL STATE (STEP 0) ---
    if save_replay:
        p_mask_init = obs["planets"][:, 7] > 0.5
        f_mask_init = obs["fleets"][:, 7] > 0.5
        
        obs_dict_init = {
            "planets": obs["planets"][p_mask_init][:, :7].tolist(),
            "fleets": obs["fleets"][f_mask_init][:, :7].tolist(),
            "comet_planet_ids": [],
            "comets": [] 
        }
        
        # Kaggle Step 0 usually has empty actions and 0 rewards
        init_record = [
            {"observation": obs_dict_init, "action": [], "reward": 0.0},
            {"observation": obs_dict_init, "action": [], "reward": 0.0}
        ]
        history.append(init_record)

    print("Starting JAX engine simulation loop (trained policy)...")
    start_time = time.time()

    # MAIN GAME LOOP
    while not terminated:
        # Forecast is computed from the CURRENT state, once per step, and fed
        # to both players' act_for_player calls — matches how it was used
        # during training (physics.forecast.run_discounted_forecast).
        forecast_instability, forecast_fleet_loss_risk, _ = run_discounted_forecast(state)

        rng, p0_rng, p1_rng, step_rng = jax.random.split(rng, 4)

        action_block_0, _ = act_for_player(
            model, params, state, jnp.int32(0), jnp.int32(config.num_agents),
            p0_rng, forecast_instability, forecast_fleet_loss_risk, greedy=greedy,
        )
        action_block_1, _ = act_for_player(
            model, params, state, jnp.int32(1), jnp.int32(config.num_agents),
            p1_rng, forecast_instability, forecast_fleet_loss_risk, greedy=greedy,
        )

        actions = jnp.stack([action_block_0, action_block_1], axis=0)

        obs, state, rewards, done, info = env.step(state, actions, step_rng)
        rewards = jnp.ravel(rewards)

        if save_replay:
            is_done_bool = bool(done.item()) if hasattr(done, 'item') else bool(done)
            source_obs = info["terminal_observation"] if is_done_bool else obs

            p_mask = source_obs["planets"][:, 7] > 0.5
            valid_planets = source_obs["planets"][p_mask][:, :7].tolist()
            f_mask = source_obs["fleets"][:, 7] > 0.5
            valid_fleets = source_obs["fleets"][f_mask][:, :7].tolist()

            obs_dict = {
                "planets": valid_planets,
                "fleets": valid_fleets,
                "comet_planet_ids": [],
                "comets": [],
            }

            r_p0, r_p1 = float(rewards[0]), float(rewards[1])
            step_record = [
                {"observation": obs_dict, "action": actions[0].tolist(), "reward": r_p0},
                {"observation": obs_dict, "action": actions[1].tolist(), "reward": r_p1},
            ]
            history.append(step_record)

        terminated = bool(done.item()) if hasattr(done, 'item') else bool(done)
        step_count += 1

        if step_count % 50 == 0:
            r0, r1 = float(rewards[0]), float(rewards[1])
            print(f"  ... Step {step_count}/{config.episodeSteps} | Rewards: P0={r0:.3f}, P1={r1:.3f}")

    end_time = time.time()
    print("\n=== Match Finished ===")
    print(f"Total Steps: {step_count}")
    print(f"Execution Time: {end_time - start_time:.4f} seconds")

    if save_replay and history:
        path = Path(replay_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Saving replay to {path}...", flush=True)
        replay_data = {
            "configuration": {"agents": config.num_agents, "episodeSteps": config.episodeSteps},
            "steps": history,
        }
        with open(path, 'w') as f:
            json.dump(replay_data, f)
        print("Replay saved.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", required=True, help="path to a checkpoint_*.pkl")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--replay", default="replays/match.json", help="where to write the replay JSON")
    parser.add_argument("--no-replay", action="store_true")
    parser.add_argument("--sample", action="store_true",
                        help="sample actions as in training instead of taking the argmax")
    args = parser.parse_args()
    run_local_match(
        checkpoint_path=args.checkpoint, seed=args.seed, save_replay=not args.no_replay,
        replay_path=args.replay, greedy=not args.sample,
    )
