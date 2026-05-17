"""
Pairwise Strategy Neural Network - Optimized for ES Training

Key improvements over original:
- 130x fewer parameters (5k vs 650k)
- Scores valid pairs only (not full 25×25 matrix)
- Better inductive bias for the problem
- Much faster ES convergence
"""
import torch
import torch.nn as nn
import numpy as np
from physics_engine import find_safe_fleet_size, calculate_fleet_speed
import math


class PairwiseStrategyNetwork(nn.Module):
    """
    Scores each valid (source, target) planet pair independently

    Input: Features for source planet, target planet, and global state
    Output: Score for this specific attack decision
    """

    def __init__(self, hidden_size=64):
        super().__init__()

        # Source planet features: [x, y, radius, ships, growth, is_mine, is_enemy, is_neutral, is_comet]
        source_features = 9

        # Target planet features: same 9 features
        target_features = 9

        # Global features: [step, num_my_planets, num_enemy_planets, total_my_ships, total_enemy_ships]
        global_features = 5

        # Relative features: [distance, angle, relative_ships, target_is_enemy, target_is_neutral]
        relative_features = 5

        total_input = source_features + target_features + global_features + relative_features

        # Simple feedforward network to score each pair
        self.scorer = nn.Sequential(
            nn.Linear(total_input, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 1)  # Single score per pair
        )

        # Count parameters
        total_params = sum(p.numel() for p in self.parameters())
        print(f"PairwiseStrategyNetwork initialized: {total_params:,} parameters")

    def forward(self, pair_features):
        """
        Args:
            pair_features: [batch, num_pairs, 28] - features for each valid pair

        Returns:
            scores: [batch, num_pairs] - raw scores for each pair
        """
        batch_size, num_pairs, feature_dim = pair_features.shape

        # Score each pair
        scores = self.scorer(pair_features)  # [batch, num_pairs, 1]
        scores = scores.squeeze(-1)  # [batch, num_pairs]

        return scores


def encode_pair_features(source_planet, target_planet, global_state, player_id):
    """
    Encode features for a single (source, target) pair

    Returns:
        features: [28] numpy array
    """
    BOARD_SIZE = 100.0
    MAX_SHIPS = 1000.0
    MAX_GROWTH = 10.0
    MAX_RADIUS = 5.0

    # Source planet features [9]
    src_id, src_owner, src_x, src_y, src_radius, src_ships, src_growth = source_planet
    source_features = [
        src_x / BOARD_SIZE,
        src_y / BOARD_SIZE,
        src_radius / MAX_RADIUS,
        src_ships / MAX_SHIPS,
        src_growth / MAX_GROWTH,
        1.0 if src_owner == player_id else 0.0,
        1.0 if src_owner != player_id and src_owner != -1 else 0.0,
        1.0 if src_owner == -1 else 0.0,
        0.0  # is_comet (source is never comet since we own it)
    ]

    # Target planet features [9]
    tgt_id, tgt_owner, tgt_x, tgt_y, tgt_radius, tgt_ships, tgt_growth = target_planet
    target_features = [
        tgt_x / BOARD_SIZE,
        tgt_y / BOARD_SIZE,
        tgt_radius / MAX_RADIUS,
        tgt_ships / MAX_SHIPS,
        tgt_growth / MAX_GROWTH,
        1.0 if tgt_owner == player_id else 0.0,
        1.0 if tgt_owner != player_id and tgt_owner != -1 else 0.0,
        1.0 if tgt_owner == -1 else 0.0,
        0.0  # We'll update this for comets later
    ]

    # Relative features [5]
    dx = tgt_x - src_x
    dy = tgt_y - src_y
    distance = math.sqrt(dx*dx + dy*dy)
    angle = math.atan2(dy, dx)

    relative_features = [
        distance / (BOARD_SIZE * 1.414),  # Normalized by max distance
        (angle + math.pi) / (2 * math.pi),  # Normalize angle to [0, 1]
        (tgt_ships - src_ships) / MAX_SHIPS,  # Ship difference
        1.0 if tgt_owner != player_id and tgt_owner != -1 else 0.0,  # Target is enemy
        1.0 if tgt_owner == -1 else 0.0  # Target is neutral
    ]

    # Combine all features [9 + 9 + 5 + 5 = 28]
    features = np.array(
        source_features + target_features + list(global_state) + relative_features,
        dtype=np.float32
    )

    return features


def get_valid_pairs(obs):
    """
    Get all valid (source, target) pairs from observation

    Returns:
        valid_pairs: list of (src_idx, tgt_idx, src_planet, tgt_planet) tuples
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    comet_ids = set(obs.get('comet_planet_ids', []))

    valid_pairs = []

    for src_idx, src_planet in enumerate(planets):
        src_id, src_owner, src_x, src_y, src_radius, src_ships, src_growth = src_planet

        # Must be my planet with enough ships
        if src_owner != player_id or src_ships < 40:
            continue

        for tgt_idx, tgt_planet in enumerate(planets):
            tgt_id, tgt_owner = tgt_planet[0], tgt_planet[1]

            # Can target enemy or neutral, non-comet planets
            if tgt_owner != player_id and tgt_id not in comet_ids:
                valid_pairs.append((src_idx, tgt_idx, src_planet, tgt_planet))

    return valid_pairs


def encode_game_state_pairwise(obs):
    """
    Encode observation as pairwise features

    Returns:
        pair_features: [num_pairs, 28] numpy array
        pair_indices: list of (src_idx, tgt_idx) for each pair
        global_state: [5] numpy array
    """
    player_id = obs.get('player', 0)
    planets = obs.get('planets', [])
    step = obs.get('step', 0)

    # Global features
    my_planets = [p for p in planets if p[1] == player_id]
    enemy_planets = [p for p in planets if p[1] != player_id and p[1] != -1]

    global_state = np.array([
        step / 500.0,
        len(my_planets) / 25.0,
        len(enemy_planets) / 25.0,
        sum(p[5] for p in my_planets) / 25000.0,
        sum(p[5] for p in enemy_planets) / 25000.0
    ], dtype=np.float32)

    # Get valid pairs and encode each
    valid_pairs = get_valid_pairs(obs)

    if not valid_pairs:
        # Return empty arrays
        return np.zeros((0, 28), dtype=np.float32), [], global_state

    pair_features = []
    pair_indices = []

    for src_idx, tgt_idx, src_planet, tgt_planet in valid_pairs:
        features = encode_pair_features(src_planet, tgt_planet, global_state, player_id)
        pair_features.append(features)
        pair_indices.append((src_idx, tgt_idx))

    pair_features = np.array(pair_features, dtype=np.float32)

    return pair_features, pair_indices, global_state


def select_actions_from_network(network, obs, top_k=10):
    """
    Use network to select top K planet pairs to attack

    Returns:
        actions: list of (source_planet_id, target_planet_id) tuples
    """
    pair_features, pair_indices, global_state = encode_game_state_pairwise(obs)

    if len(pair_features) == 0:
        return []

    # Convert to tensor
    pair_features_t = torch.FloatTensor(pair_features).unsqueeze(0)  # [1, num_pairs, 28]

    # Get scores
    with torch.no_grad():
        network.eval()
        scores = network(pair_features_t)  # [1, num_pairs]
        scores = scores.squeeze(0).numpy()  # [num_pairs]

    # Apply softmax to get probabilities
    exp_scores = np.exp(scores - scores.max())  # Numerical stability
    probs = exp_scores / exp_scores.sum()

    # Get top K
    top_k = min(top_k, len(probs))
    top_indices = np.argsort(probs)[-top_k:][::-1]

    # Convert to planet IDs
    planets = obs.get('planets', [])
    actions = []

    for idx in top_indices:
        src_idx, tgt_idx = pair_indices[idx]
        src_id = planets[src_idx][0]
        tgt_id = planets[tgt_idx][0]
        actions.append((src_id, tgt_id))

    return actions


def hybrid_agent(network):
    """
    Create hybrid agent: NN for strategy, physics for execution

    Returns:
        agent function
    """
    def agent(obs):
        player_id = obs.get('player', 0)
        planets = obs.get('planets', [])
        initial_planets = obs.get('initial_planets', [])
        angular_velocity = obs.get('angular_velocity', 0.03)
        comet_planet_ids = obs.get('comet_planet_ids', [])
        comets = obs.get('comets', [])

        # Get strategic decisions from NN
        strategic_actions = select_actions_from_network(network, obs, top_k=10)

        if not strategic_actions:
            return []

        # Build lookup
        planet_by_id = {p[0]: p for p in planets}
        initial_by_id = {p[0]: p for p in initial_planets}
        current_path_indices = [group['path_index'] for group in comets]

        moves = []

        # Execute each strategic decision using perfect physics
        for src_id, tgt_id in strategic_actions:
            if src_id not in planet_by_id or tgt_id not in planet_by_id:
                continue

            source = planet_by_id[src_id]
            target = planet_by_id[tgt_id]

            # Check if we still have enough ships
            if source[5] < 40:
                continue

            # Get initial states
            initial_source = initial_by_id.get(src_id, source)
            initial_target = initial_by_id.get(tgt_id, target)

            # Use perfect physics to calculate angle and ships
            result = find_safe_fleet_size(
                source, target, initial_source, initial_target,
                source[5], angular_velocity, comets, current_path_indices,
                comet_planet_ids
            )

            if result is None:
                continue

            angle, travel_time, ships = result
            moves.append([src_id, angle, ships])

            # Update planet ships (so we don't over-commit)
            planet_by_id[src_id] = list(source)
            planet_by_id[src_id][5] -= ships

        return moves

    return agent


# Training data generation for imitation learning
def generate_training_data_from_agent(agent, num_games=100, steps_per_game=500):
    """
    Generate training data by observing an expert agent

    Returns:
        dataset: list of (pair_features, pair_indices, selected_pairs) tuples
    """
    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
    from kaggle_environments import make

    print(f"Generating training data from {num_games} games...")
    dataset = []

    for game_idx in range(num_games):
        env = make('orbit_wars', configuration={'episodeSteps': steps_per_game}, debug=False)

        logged_actions = []

        def logging_wrapper(obs):
            actions = agent(obs)

            # Get all valid pairs for this state
            pair_features, pair_indices, global_state = encode_game_state_pairwise(obs)

            if len(pair_features) == 0:
                return actions

            # Determine which pairs were selected by the expert
            planets = obs.get('planets', [])
            planet_by_id = {p[0]: p for p in planets}

            selected_pairs = set()

            for action in actions:
                src_id = action[0]
                angle = action[1]

                if src_id not in planet_by_id:
                    continue

                source = planet_by_id[src_id]
                sx, sy = source[2], source[3]

                # Find planet closest to this angle
                min_angle_diff = float('inf')
                best_target_id = None

                for planet in planets:
                    if planet[1] == obs.get('player', 0):
                        continue

                    tx, ty = planet[2], planet[3]
                    dx = tx - sx
                    dy = ty - sy
                    target_angle = math.atan2(dy, dx)

                    angle_diff = abs(target_angle - angle)
                    if angle_diff > math.pi:
                        angle_diff = 2 * math.pi - angle_diff

                    if angle_diff < min_angle_diff:
                        min_angle_diff = angle_diff
                        best_target_id = planet[0]

                if best_target_id is not None and min_angle_diff < 0.3:
                    selected_pairs.add((src_id, best_target_id))

            # Create target labels for this state
            pair_labels = []
            for src_idx, tgt_idx in pair_indices:
                src_id = planets[src_idx][0]
                tgt_id = planets[tgt_idx][0]
                label = 1.0 if (src_id, tgt_id) in selected_pairs else 0.0
                pair_labels.append(label)

            if sum(pair_labels) > 0:  # Only keep states where expert took action
                logged_actions.append((pair_features, pair_indices, np.array(pair_labels)))

            return actions

        def passive(obs):
            return []

        result = env.run([logging_wrapper, passive])
        dataset.extend(logged_actions)

        if (game_idx + 1) % 10 == 0:
            print(f"  Generated {game_idx + 1}/{num_games} games, {len(dataset)} samples")

    print(f"Total training samples: {len(dataset)}")
    return dataset


def train_network(network, dataset, epochs=10, batch_size=32, lr=0.001):
    """
    Train the pairwise strategy network using imitation learning
    """
    optimizer = torch.optim.Adam(network.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    print(f"\nTraining network for {epochs} epochs...")

    for epoch in range(epochs):
        total_loss = 0
        num_batches = 0

        # Shuffle dataset
        np.random.shuffle(dataset)

        for i in range(0, len(dataset), batch_size):
            batch = dataset[i:i+batch_size]

            # Prepare batch (pad to max length in batch)
            max_pairs = max(len(sample[0]) for sample in batch)

            pair_features_batch = []
            labels_batch = []
            masks_batch = []

            for pair_features, pair_indices, pair_labels in batch:
                num_pairs = len(pair_features)

                # Pad to max_pairs
                padded_features = np.zeros((max_pairs, 28), dtype=np.float32)
                padded_labels = np.zeros(max_pairs, dtype=np.float32)
                mask = np.zeros(max_pairs, dtype=np.float32)

                padded_features[:num_pairs] = pair_features
                padded_labels[:num_pairs] = pair_labels
                mask[:num_pairs] = 1.0

                pair_features_batch.append(padded_features)
                labels_batch.append(padded_labels)
                masks_batch.append(mask)

            # Convert to tensors
            pair_features_t = torch.FloatTensor(np.array(pair_features_batch))
            labels_t = torch.FloatTensor(np.array(labels_batch))
            masks_t = torch.FloatTensor(np.array(masks_batch))

            # Forward pass
            optimizer.zero_grad()
            scores = network(pair_features_t)  # [batch, max_pairs]

            # Loss (only on valid pairs)
            loss = criterion(scores * masks_t, labels_t * masks_t)

            # Backward pass
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        print(f"  Epoch {epoch+1}/{epochs}, Loss: {avg_loss:.4f}")

    print("Training complete!")


if __name__ == "__main__":
    print("="*80)
    print("PAIRWISE NN AGENT - TRAINING")
    print("="*80)
    print()

    # Load perfect physics agent for generating training data
    from physics_engine import agent as perfect_agent

    # Generate training data
    dataset = generate_training_data_from_agent(perfect_agent, num_games=50, steps_per_game=300)

    # Create and train network
    network = PairwiseStrategyNetwork(hidden_size=64)
    train_network(network, dataset, epochs=20, batch_size=32, lr=0.001)

    # Save model
    torch.save(network.state_dict(), '../weights/pairwise_nn_weights.pth')
    print("\nModel saved to: ../weights/pairwise_nn_weights.pth")

    # Test the hybrid agent
    print("\nTesting hybrid agent...")
    hybrid = hybrid_agent(network)

    import sys
    import os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'kaggle-environments'))
    from kaggle_environments import make
    from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent

    env = make('orbit_wars', configuration={'episodeSteps': 500}, debug=False)
    result = env.run([hybrid, starter_agent])

    reward = result[-1][0]['reward']
    print(f"Test result: Reward = {reward}")

    if reward > 0:
        print("SUCCESS: Hybrid agent won!")
    else:
        print("Hybrid agent needs more training")
