"""
Neural Network Models for Orbit Wars

Multi-head architecture for decomposed action prediction:
1. Planet Selector: Which planet to dispatch from
2. Direction Predictor: Angle to send fleet
3. Ship Count Predictor: How many ships to send
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from collections import namedtuple

# Constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
ROTATION_RADIUS_LIMIT = 50.0

Planet = namedtuple("Planet", ["id", "owner", "x", "y", "radius", "ships", "production"])
Fleet = namedtuple("Fleet", ["id", "owner", "x", "y", "angle", "from_planet_id", "ships"])


class StateEncoder:
    """Converts raw observation to fixed-size tensor representation."""

    def __init__(self, max_planets=40, max_fleets=100):
        self.max_planets = max_planets
        self.max_fleets = max_fleets

    def encode(self, obs, player_id):
        """
        Encode observation into tensor format.

        Returns:
            dict with keys:
            - my_planets_features: [N, 8] tensor
            - enemy_planets_features: [M, 8] tensor
            - neutral_planets_features: [K, 8] tensor
            - fleets_features: [F, 7] tensor
            - global_features: [10] tensor
            - my_planets_mask: [N] boolean mask
            - my_planets_ids: [N] planet IDs for decoding
        """
        planets = [Planet(*p) for p in obs.get("planets", [])]
        fleets = [Fleet(*f) for f in obs.get("fleets", [])]
        current_step = obs.get("step", 0)

        # Separate planets by ownership
        my_planets = [p for p in planets if p.owner == player_id]
        enemy_planets = [p for p in planets if p.owner != -1 and p.owner != player_id]
        neutral_planets = [p for p in planets if p.owner == -1]

        # Encode planets using helper function
        my_planets_features = self._encode_planets(my_planets, current_step)
        enemy_planets_features = self._encode_planets(enemy_planets, current_step)
        neutral_planets_features = self._encode_planets(neutral_planets, current_step)

        # Extract and pad my planet IDs
        num_my_planets = len(my_planets)
        my_planets_ids = [p.id for p in my_planets[:self.max_planets]]

        # Create mask for valid planets
        my_planets_mask = [True] * min(num_my_planets, self.max_planets) + [False] * max(0, self.max_planets - num_my_planets)

        # Pad IDs if needed
        if len(my_planets_ids) < self.max_planets:
            my_planets_ids += [-1] * (self.max_planets - len(my_planets_ids))

        # Encode fleets
        fleets_features = []
        for f in fleets[:self.max_fleets]:
            is_mine = 1.0 if f.owner == player_id else 0.0
            features = [
                f.x / BOARD_SIZE,
                f.y / BOARD_SIZE,
                math.cos(f.angle),
                math.sin(f.angle),
                math.log(f.ships + 1) / 7.0,
                is_mine,
                f.owner / 3.0  # Normalized owner ID
            ]
            fleets_features.append(features)

        # Pad fleets
        num_fleets = len(fleets_features)
        if num_fleets < self.max_fleets:
            fleets_features += [[0.0] * 7] * (self.max_fleets - num_fleets)

        # Global features
        my_total_ships = sum(p.ships for p in my_planets) + sum(f.ships for f in fleets if f.owner == player_id)
        enemy_total_ships = sum(p.ships for p in enemy_planets) + sum(f.ships for f in fleets if f.owner != player_id and f.owner != -1)
        neutral_total_ships = sum(p.ships for p in neutral_planets)

        my_production = sum(p.production for p in my_planets)
        enemy_production = sum(p.production for p in enemy_planets)

        global_features = [
            current_step / 500.0,
            math.log(my_total_ships + 1) / 10.0,
            math.log(enemy_total_ships + 1) / 10.0,
            math.log(neutral_total_ships + 1) / 10.0,
            len(my_planets) / 40.0,
            len(enemy_planets) / 40.0,
            len(neutral_planets) / 40.0,
            my_production / 100.0,
            enemy_production / 100.0,
            len(fleets) / 100.0
        ]

        return {
            'my_planets_features': my_planets_features,
            'enemy_planets_features': enemy_planets_features,
            'neutral_planets_features': neutral_planets_features,
            'fleets_features': torch.tensor(fleets_features, dtype=torch.float32),
            'global_features': torch.tensor(global_features, dtype=torch.float32),
            'my_planets_mask': torch.tensor(my_planets_mask, dtype=torch.bool),
            'my_planets_ids': my_planets_ids,
            'raw_my_planets': my_planets  # Keep for decoding
        }

    def _encode_planets(self, planets, current_step):
        """Helper to encode a list of planets."""
        features_list = []
        for p in planets[:self.max_planets]:
            orbital_r = math.sqrt((p.x - CENTER) ** 2 + (p.y - CENTER) ** 2)
            is_static = 1.0 if orbital_r + p.radius >= ROTATION_RADIUS_LIMIT else 0.0

            features = [
                p.x / BOARD_SIZE,
                p.y / BOARD_SIZE,
                (p.radius - 1.0) / 1.61,  # Normalized radius to [0, 1] (radius = 1 + ln(prod), max ≈ 2.61)
                math.log(p.ships + 1) / 7.0,
                p.production / 5.0,
                is_static,
                orbital_r / (BOARD_SIZE / 2),
                current_step / 500.0
            ]
            features_list.append(features)

        # Pad to max_planets
        num_planets = len(features_list)
        if num_planets < self.max_planets:
            features_list += [[0.0] * 8] * (self.max_planets - num_planets)

        return torch.tensor(features_list, dtype=torch.float32)


class MultiHeadOrbitWarsAgent(nn.Module):
    """
    Three-head neural network for orbit wars.

    Architecture:
    - Shared encoder processes global state
    - Planet selector: attention over my planets
    - Direction predictor: outputs sin/cos of angle
    - Ship count predictor: outputs ship ratio
    """

    def __init__(self, hidden_dim=128, planet_feat_dim=8, global_feat_dim=10):
        super().__init__()

        self.hidden_dim = hidden_dim

        # Shared encoders
        self.planet_encoder = nn.Sequential(
            nn.Linear(planet_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.global_encoder = nn.Sequential(
            nn.Linear(global_feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Head 1: Planet selector (which planet to dispatch from)
        self.planet_selector = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

        # Head 2: Direction predictor (outputs sin and cos of angle)
        self.direction_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 2)  # [sin(θ), cos(θ)]
        )

        # Head 3: Ship count predictor (outputs ship ratio 0-1)
        self.ship_ratio_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()  # Output in [0, 1]
        )

    def forward(self, state_dict):
        """
        Forward pass.

        Args:
            state_dict: Output from StateEncoder.encode()

        Returns:
            planet_logits: [max_planets] logits for planet selection
            direction: [2] (sin, cos) of predicted angle
            ship_ratio: [1] ship ratio in [0, 1]
        """
        # Encode global state
        global_enc = self.global_encoder(state_dict['global_features'])  # [hidden_dim]

        # Encode all my planets
        my_planets_enc = self.planet_encoder(state_dict['my_planets_features'])  # [max_planets, hidden_dim]

        # Planet selection: score each planet
        # Expand global encoding to match each planet
        batch_size = my_planets_enc.shape[0]
        global_expanded = global_enc.unsqueeze(0).expand(batch_size, -1)  # [max_planets, hidden_dim]

        planet_combined = torch.cat([my_planets_enc, global_expanded], dim=1)  # [max_planets, hidden_dim*2]
        planet_logits = self.planet_selector(planet_combined).squeeze(-1)  # [max_planets]

        # Apply mask (set invalid planets to -inf)
        planet_logits = planet_logits.masked_fill(~state_dict['my_planets_mask'], float('-inf'))

        # Select planet (use softmax to get probabilities, then weighted average of features)
        planet_probs = F.softmax(planet_logits, dim=0)  # [max_planets]
        selected_planet_enc = (planet_probs.unsqueeze(-1) * my_planets_enc).sum(dim=0)  # [hidden_dim]

        # Direction prediction (conditioned on selected planet)
        direction_input = torch.cat([selected_planet_enc, global_enc], dim=0)  # [hidden_dim*2]
        direction = self.direction_head(direction_input)  # [2]
        direction = F.normalize(direction, p=2, dim=0)  # Normalize to unit vector

        # Ship ratio prediction (conditioned on selected planet)
        ship_ratio_input = torch.cat([selected_planet_enc, global_enc], dim=0)  # [hidden_dim*2]
        ship_ratio = self.ship_ratio_head(ship_ratio_input)  # [1]

        return planet_logits, direction, ship_ratio
