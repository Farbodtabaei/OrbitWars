"""
Neural Network Agent for Orbit Wars

Entry point for using the trained multi-head network in matches.
"""

import os
import math
import torch
from kaggle_environments.envs.orbit_wars.nn_models import StateEncoder, MultiHeadOrbitWarsAgent

# Global model and encoder (loaded once)
_model = None
_encoder = None
_device = None


def load_model(model_path='nn_agent_weights.pth'):
    """Load trained model from file."""
    global _model, _encoder, _device

    if _model is not None:
        return  # Already loaded

    _device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _encoder = StateEncoder()
    _model = MultiHeadOrbitWarsAgent(hidden_dim=128).to(_device)

    # Get the directory of this file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    full_model_path = os.path.join(current_dir, model_path)

    if os.path.exists(full_model_path):
        checkpoint = torch.load(full_model_path, map_location=_device)
        _model.load_state_dict(checkpoint['model_state_dict'])
        _model.eval()
        print(f"Loaded NN agent from {full_model_path}")
    else:
        print(f"Warning: Model file not found at {full_model_path}")
        print("Using randomly initialized model (will perform poorly)")


def nn_agent(obs):
    """
    Neural network agent entry point.

    Args:
        obs: Observation dictionary from kaggle-environments

    Returns:
        List of moves [[from_planet_id, angle, num_ships], ...]
    """
    global _model, _encoder, _device

    # Load model on first call
    if _model is None:
        load_model()

    if _model is None:
        # Fallback: random moves if model failed to load
        return []

    player_id = obs.get("player", 0)

    try:
        # Encode state
        state_dict = _encoder.encode(obs, player_id)

        # Move tensors to device
        for key in state_dict:
            if isinstance(state_dict[key], torch.Tensor):
                state_dict[key] = state_dict[key].to(_device)

        # Forward pass
        with torch.no_grad():
            planet_logits, direction, ship_ratio = _model(state_dict)

        # Decode action
        planet_idx = torch.argmax(planet_logits).item()

        # Validate planet index
        if planet_idx >= len(state_dict['raw_my_planets']):
            return []

        selected_planet = state_dict['raw_my_planets'][planet_idx]

        # Check if planet has enough ships to send
        if selected_planet.ships < 10:
            return []

        # Calculate angle from sin/cos
        # Note: direction is [sin(θ), cos(θ)]
        angle = math.atan2(direction[0].item(), direction[1].item())

        # Calculate number of ships (minimum 10, maximum what planet has)
        ships = int(selected_planet.ships * ship_ratio.item())
        ships = max(10, min(ships, selected_planet.ships))

        return [[selected_planet.id, angle, ships]]

    except Exception as e:
        print(f"Error in nn_agent: {e}")
        return []


def nn_agent_multi_dispatch(obs):
    """
    Enhanced NN agent that can dispatch from multiple planets per turn.

    This version calls the model multiple times to potentially send fleets
    from multiple planets (similar to starter_agent behavior).
    """
    global _model, _encoder, _device

    # Load model on first call
    if _model is None:
        load_model()

    if _model is None:
        return []

    player_id = obs.get("player", 0)
    moves = []

    try:
        # Get all my planets
        from kaggle_environments.envs.orbit_wars.nn_models import Planet
        planets = [Planet(*p) for p in obs.get("planets", [])]
        my_planets = [p for p in planets if p.owner == player_id and p.ships >= 20]

        # For each planet, predict if we should dispatch
        for planet in my_planets:
            # Encode state
            state_dict = _encoder.encode(obs, player_id)

            # Move tensors to device
            for key in state_dict:
                if isinstance(state_dict[key], torch.Tensor):
                    state_dict[key] = state_dict[key].to(_device)

            # Forward pass
            with torch.no_grad():
                planet_logits, direction, ship_ratio = _model(state_dict)

            # Check if this planet is selected
            planet_idx = torch.argmax(planet_logits).item()

            if planet_idx < len(state_dict['raw_my_planets']):
                predicted_planet = state_dict['raw_my_planets'][planet_idx]

                # If this planet is the one we're iterating on, dispatch
                if predicted_planet.id == planet.id:
                    angle = math.atan2(direction[0].item(), direction[1].item())
                    ships = int(planet.ships * ship_ratio.item())
                    ships = max(10, min(ships, planet.ships))

                    moves.append([planet.id, angle, ships])

        return moves

    except Exception as e:
        print(f"Error in nn_agent_multi_dispatch: {e}")
        return []


# Default export
agent = nn_agent
