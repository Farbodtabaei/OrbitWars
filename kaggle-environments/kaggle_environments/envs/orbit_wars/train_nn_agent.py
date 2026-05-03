"""
Training script for Neural Network Orbit Wars Agent

Collects demonstrations from starter_agent and trains multi-head network.
"""

import os
import sys
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import argparse
from tqdm import tqdm
import json
import pickle

# Add parent directory to path for imports
repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../..'))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from kaggle_environments import make
from kaggle_environments.envs.orbit_wars.orbit_wars import starter_agent, random_agent, Planet
from kaggle_environments.envs.orbit_wars.nn_models import StateEncoder, MultiHeadOrbitWarsAgent


def rule_based_agent(obs):
    """
    Improved rule-based agent (better than starter_agent).

    Targets planets based on value (production/distance ratio).
    Sends variable ship counts based on target distance and value.
    """
    moves = []
    player = obs.get("player", 0)
    planets = [Planet(*p) for p in obs.get("planets", [])]
    current_step = obs.get("step", 0)

    my_planets = [p for p in planets if p.owner == player]
    target_planets = [p for p in planets if p.owner != player]

    for my_planet in my_planets:
        if my_planet.ships < 15:
            continue

        # Evaluate all targets
        best_target = None
        best_score = -float('inf')

        for target in target_planets:
            dist = math.sqrt((my_planet.x - target.x) ** 2 + (my_planet.y - target.y) ** 2)

            if dist < 5:  # Too close
                continue

            # Value = production / distance
            value = (target.production * 10.0) / (dist + 1.0)

            # Bonus for neutral planets (easier to capture)
            if target.owner == -1:
                value *= 1.5

            # Penalty for high ship count (harder to capture)
            value -= target.ships * 0.1

            if value > best_score:
                best_score = value
                best_target = target

        if best_target:
            angle = math.atan2(best_target.y - my_planet.y, best_target.x - my_planet.x)

            # Ship allocation based on value
            if best_score > 15:  # High value
                ships = int(my_planet.ships * 0.7)
            elif best_score > 5:
                ships = int(my_planet.ships * 0.5)
            else:
                ships = int(my_planet.ships * 0.3)

            ships = max(10, min(ships, my_planet.ships))

            if ships >= 10:
                moves.append([my_planet.id, angle, ships])

    return moves

# Constants
BOARD_SIZE = 100.0
CENTER = BOARD_SIZE / 2.0
ROTATION_RADIUS_LIMIT = 50.0


def augment_demonstration(demo):
    """
    Create augmented versions of a demonstration by rotating/mirroring.

    Returns:
        List of augmented demonstrations (including original)
    """
    augmented = [demo]  # Include original

    obs = demo['obs']
    action = demo['action']  # [from_planet_id, angle, num_ships]

    # Helper to transform coordinates
    def mirror_x(x, y):
        return (BOARD_SIZE - x, y)

    def mirror_y(x, y):
        return (x, BOARD_SIZE - y)

    def rotate_180(x, y):
        return (BOARD_SIZE - x, BOARD_SIZE - y)

    def transform_angle(angle, transform_type):
        if transform_type == 'mirror_x':
            return math.pi - angle if angle > 0 else -math.pi - angle
        elif transform_type == 'mirror_y':
            return -angle
        elif transform_type == 'rotate_180':
            return angle + math.pi if angle <= 0 else angle - math.pi
        return angle

    # Apply transformations
    for transform_type, coord_transform in [
        ('mirror_x', mirror_x),
        ('mirror_y', mirror_y),
        ('rotate_180', rotate_180)
    ]:
        # Transform observation
        new_obs = {
            'player': obs['player'],
            'step': obs['step'],
            'angular_velocity': obs['angular_velocity'],
            'planets': [],
            'fleets': [],
            'initial_planets': [],
            'comets': obs.get('comets', []),
            'comet_planet_ids': obs.get('comet_planet_ids', []),
            'remainingOverageTime': obs.get('remainingOverageTime', 60.0)
        }

        # Transform planets
        for p in obs['planets']:
            px, py = coord_transform(p[2], p[3])
            new_obs['planets'].append([p[0], p[1], px, py, p[4], p[5], p[6]])

        # Transform fleets
        for f in obs['fleets']:
            fx, fy = coord_transform(f[2], f[3])
            new_angle = transform_angle(f[4], transform_type)
            new_obs['fleets'].append([f[0], f[1], fx, fy, new_angle, f[5], f[6]])

        # Transform initial_planets
        for p in obs.get('initial_planets', []):
            px, py = coord_transform(p[2], p[3])
            new_obs['initial_planets'].append([p[0], p[1], px, py, p[4], p[5], p[6]])

        # Transform action angle
        new_angle = transform_angle(action[1], transform_type)
        new_action = [action[0], new_angle, action[2]]

        augmented.append({
            'obs': new_obs,
            'action': new_action
        })

    return augmented


def collect_demonstrations(num_games=1000, verbose=True, use_rule_based=True):
    """
    Collect demonstrations from rule_based_agent or starter_agent playing against random_agent.

    Args:
        num_games: Number of games to collect
        verbose: Print progress
        use_rule_based: Use rule_based_agent (True) or starter_agent (False)

    Returns:
        List of (obs, action) tuples where:
        - obs: raw observation dict
        - action: [from_planet_id, angle, num_ships]
    """
    demonstrations = []

    teacher_agent = rule_based_agent if use_rule_based else starter_agent
    teacher_name = "rule_based_agent" if use_rule_based else "starter_agent"

    if verbose:
        print(f"Collecting demonstrations from {teacher_name} over {num_games} games...")
        games_iter = tqdm(range(num_games))
    else:
        games_iter = range(num_games)

    for game_idx in games_iter:
        try:
            env = make('orbit_wars', configuration={'episodeSteps': 500, 'seed': game_idx}, debug=False)
            steps = env.run([teacher_agent, random_agent])

            # Collect from player 0 (teacher_agent)
            for step_data in steps:
                obs = step_data[0].observation
                action = step_data[0].action

                if action and len(action) > 0:
                    # Teacher may send multiple fleets per turn
                    for move in action:
                        if len(move) == 3:
                            demonstrations.append({
                                'obs': obs,
                                'action': move  # [from_planet_id, angle, num_ships]
                            })

        except Exception as e:
            if verbose:
                print(f"\nError in game {game_idx}: {e}")
            continue

    if verbose:
        print(f"Collected {len(demonstrations)} demonstrations from {num_games} games")

    return demonstrations


class OrbitWarsDataset(Dataset):
    """PyTorch dataset for orbit wars demonstrations."""

    def __init__(self, demonstrations, encoder):
        self.demonstrations = demonstrations
        self.encoder = encoder

    def __len__(self):
        return len(self.demonstrations)

    def __getitem__(self, idx):
        demo = self.demonstrations[idx]
        obs = demo['obs']
        action = demo['action']  # [from_planet_id, angle, num_ships]

        player_id = 0  # Demonstrations are from player 0
        state_dict = self.encoder.encode(obs, player_id)

        # Extract action components
        from_planet_id = action[0]
        angle = action[1]
        num_ships = action[2]

        # Find planet index in my_planets
        planet_idx = -1
        for i, pid in enumerate(state_dict['my_planets_ids']):
            if pid == from_planet_id:
                planet_idx = i
                break

        # If planet not found (shouldn't happen), skip
        if planet_idx == -1 or planet_idx >= len(state_dict['raw_my_planets']):
            return None

        # Get ship ratio
        selected_planet = state_dict['raw_my_planets'][planet_idx]
        ship_ratio = num_ships / max(selected_planet.ships, 1)
        ship_ratio = min(ship_ratio, 1.0)  # Clamp to [0, 1]

        # Direction as sin/cos
        direction_sin = math.sin(angle)
        direction_cos = math.cos(angle)

        return {
            'state_dict': state_dict,
            'planet_idx': planet_idx,
            'direction': torch.tensor([direction_sin, direction_cos], dtype=torch.float32),
            'ship_ratio': torch.tensor([ship_ratio], dtype=torch.float32)
        }


def collate_fn(batch):
    """Custom collate function to handle None items."""
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    return batch


def train_epoch(model, dataloader, optimizer, device):
    """Train for one epoch. If optimizer is None, runs in eval mode (validation)."""
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0
    total_planet_loss = 0
    total_direction_loss = 0
    total_ship_loss = 0
    num_batches = 0

    planet_correct = 0
    planet_total = 0

    # Add progress bar for batches
    mode = "Training" if is_training else "Validation"
    dataloader_iter = tqdm(dataloader, desc=f"{mode}", leave=False)

    for batch in dataloader_iter:
        if batch is None:
            continue

        if is_training:
            optimizer.zero_grad()

        batch_loss = 0

        for item in batch:
            state_dict = item['state_dict']
            # Move tensors to device
            for key in state_dict:
                if isinstance(state_dict[key], torch.Tensor):
                    state_dict[key] = state_dict[key].to(device)

            # Forward pass
            planet_logits, pred_direction, pred_ship_ratio = model(state_dict)

            # Ground truth
            target_planet_idx = item['planet_idx']
            target_direction = item['direction'].to(device)
            target_ship_ratio = item['ship_ratio'].to(device)

            # Loss 1: Planet selection (cross-entropy)
            planet_loss = F.cross_entropy(
                planet_logits.unsqueeze(0),
                torch.tensor([target_planet_idx], dtype=torch.long, device=device)
            )

            # Loss 2: Direction (MSE on sin/cos)
            direction_loss = F.mse_loss(pred_direction, target_direction)

            # Loss 3: Ship ratio (MSE)
            ship_loss = F.mse_loss(pred_ship_ratio, target_ship_ratio)

            # Total loss (weighted)
            loss = planet_loss + direction_loss + ship_loss
            batch_loss += loss

            # Track accuracy
            pred_planet_idx = torch.argmax(planet_logits).item()
            if pred_planet_idx == target_planet_idx:
                planet_correct += 1
            planet_total += 1

            # Track losses
            total_planet_loss += planet_loss.item()
            total_direction_loss += direction_loss.item()
            total_ship_loss += ship_loss.item()

        if batch_loss > 0:
            batch_loss = batch_loss / len(batch)

            if is_training:
                batch_loss.backward()
                optimizer.step()

            total_loss += batch_loss.item()
            num_batches += 1

    planet_accuracy = planet_correct / max(planet_total, 1)

    return {
        'total_loss': total_loss / max(num_batches, 1),
        'planet_loss': total_planet_loss / max(planet_total, 1),
        'direction_loss': total_direction_loss / max(planet_total, 1),
        'ship_loss': total_ship_loss / max(planet_total, 1),
        'planet_accuracy': planet_accuracy
    }


def evaluate_agent(agent_func, opponent_func, num_games=10, verbose=False):
    """
    Evaluate agent against opponent.

    Returns:
        win_rate: Fraction of games won
    """
    wins = 0
    draws = 0

    if verbose:
        print(f"Evaluating over {num_games} games...")
        games_iter = tqdm(range(num_games))
    else:
        games_iter = range(num_games)

    for seed in games_iter:
        try:
            env = make('orbit_wars', configuration={'episodeSteps': 500, 'seed': seed}, debug=False)
            steps = env.run([agent_func, opponent_func])

            # Calculate final scores
            final_obs = steps[-1][0].observation
            my_score = sum(p[5] for p in final_obs['planets'] if p[1] == 0)
            my_score += sum(f[6] for f in final_obs['fleets'] if f[1] == 0)

            enemy_score = sum(p[5] for p in final_obs['planets'] if p[1] == 1)
            enemy_score += sum(f[6] for f in final_obs['fleets'] if f[1] == 1)

            if my_score > enemy_score:
                wins += 1
            elif my_score == enemy_score:
                draws += 1

        except Exception as e:
            if verbose:
                print(f"\nError in game {seed}: {e}")
            continue

    win_rate = wins / num_games
    if verbose:
        print(f"Results: {wins} wins, {draws} draws, {num_games - wins - draws} losses")
        print(f"Win rate: {win_rate:.2%}")

    return win_rate


def main():
    parser = argparse.ArgumentParser(description='Train Orbit Wars NN Agent')
    parser.add_argument('--num_games', type=int, default=1000, help='Number of games for demonstrations')
    parser.add_argument('--epochs', type=int, default=50, help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--hidden_dim', type=int, default=128, help='Hidden dimension')
    parser.add_argument('--eval_games', type=int, default=10, help='Number of games for evaluation')
    parser.add_argument('--save_path', type=str, default='/kaggle/working/nn_agent_weights.pth', help='Path to save model (./ or /kaggle/working/)')
    parser.add_argument('--use_rule_based', action='store_true', help='Use rule_based_agent instead of starter_agent')
    parser.add_argument('--augment', action='store_true', help='Use data augmentation (4x more data)')
    parser.add_argument('--patience', type=int, default=10, help='Early stopping patience')
    parser.add_argument('--demo_path', type=str, default='/kaggle/working/demonstrations.pkl', help='Path to save/load demonstrations (./ or /kaggle/working/)')
    parser.add_argument('--load_demos', action='store_true', help='Load demonstrations from file instead of collecting')

    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Teacher: {'rule_based_agent' if args.use_rule_based else 'starter_agent'}")
    print(f"Data augmentation: {'enabled' if args.augment else 'disabled'}")

    # Load or collect demonstrations
    if args.load_demos and os.path.exists(args.demo_path):
        print(f"Loading demonstrations from {args.demo_path}...")
        with open(args.demo_path, 'rb') as f:
            demonstrations = pickle.load(f)
        print(f"Loaded {len(demonstrations)} demonstrations")
    else:
        # Collect demonstrations
        demonstrations = collect_demonstrations(args.num_games, verbose=True, use_rule_based=args.use_rule_based)

        if len(demonstrations) == 0:
            print("No demonstrations collected. Exiting.")
            return

        # Save demonstrations for future use
        demo_dir = os.path.dirname(args.demo_path)
        if demo_dir:
            os.makedirs(demo_dir, exist_ok=True)
        print(f"Saving demonstrations to {args.demo_path}...")
        with open(args.demo_path, 'wb') as f:
            pickle.dump(demonstrations, f)
        print(f"Saved {len(demonstrations)} demonstrations")

    # Apply data augmentation if enabled
    if args.augment:
        print(f"Applying data augmentation...")
        augmented_demos = []
        for demo in tqdm(demonstrations):
            augmented_demos.extend(augment_demonstration(demo))
        demonstrations = augmented_demos
        print(f"After augmentation: {len(demonstrations)} demonstrations")

    # Split into train/validation
    train_size = int(0.9 * len(demonstrations))
    train_demos = demonstrations[:train_size]
    val_demos = demonstrations[train_size:]
    print(f"Train: {len(train_demos)}, Validation: {len(val_demos)}")

    # Create datasets
    encoder = StateEncoder()
    train_dataset = OrbitWarsDataset(train_demos, encoder)
    val_dataset = OrbitWarsDataset(val_demos, encoder)
    train_dataloader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)
    val_dataloader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Create model
    model = MultiHeadOrbitWarsAgent(hidden_dim=args.hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    print(f"\nModel architecture:\n{model}")
    print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters())}")

    # Training loop with validation
    print(f"\nTraining for {args.epochs} epochs...")
    best_val_accuracy = 0
    patience_counter = 0

    for epoch in range(args.epochs):
        # Train
        train_metrics = train_epoch(model, train_dataloader, optimizer, device)

        # Validate
        val_metrics = train_epoch(model, val_dataloader, None, device)  # None optimizer = eval mode

        print(f"Epoch {epoch + 1}/{args.epochs} - "
              f"Train Acc: {train_metrics['planet_accuracy']:.2%}, "
              f"Val Acc: {val_metrics['planet_accuracy']:.2%}, "
              f"Train Loss: {train_metrics['total_loss']:.4f}, "
              f"Val Loss: {val_metrics['total_loss']:.4f}")

        # Save best model based on validation accuracy
        if val_metrics['planet_accuracy'] > best_val_accuracy:
            best_val_accuracy = val_metrics['planet_accuracy']
            patience_counter = 0
            # Ensure save directory exists
            save_dir = os.path.dirname(args.save_path)
            if save_dir:
                os.makedirs(save_dir, exist_ok=True)

            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'epoch': epoch,
                'train_metrics': train_metrics,
                'val_metrics': val_metrics,
                'args': vars(args)
            }, args.save_path)
            print(f"  >> Saved best model (val accuracy: {best_val_accuracy:.2%})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"\nEarly stopping after {epoch + 1} epochs (patience={args.patience})")
                break

    print(f"\nTraining complete! Best validation accuracy: {best_val_accuracy:.2%}")

    # Evaluation
    print(f"\nEvaluating trained agent...")

    # Load best model
    checkpoint = torch.load(args.save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Create agent function that uses the trained model
    def trained_nn_agent(obs):
        player_id = obs.get("player", 0)
        state_dict = encoder.encode(obs, player_id)

        # Move to device
        for key in state_dict:
            if isinstance(state_dict[key], torch.Tensor):
                state_dict[key] = state_dict[key].to(device)

        with torch.no_grad():
            planet_logits, direction, ship_ratio = model(state_dict)

        # Decode action
        planet_idx = torch.argmax(planet_logits).item()

        # Check if valid
        if planet_idx >= len(state_dict['raw_my_planets']):
            return []

        selected_planet = state_dict['raw_my_planets'][planet_idx]
        if selected_planet.ships < 10:
            return []

        # Calculate angle from sin/cos
        angle = math.atan2(direction[0].item(), direction[1].item())

        # Calculate number of ships
        ships = int(selected_planet.ships * ship_ratio.item())
        ships = max(10, min(ships, selected_planet.ships))

        return [[selected_planet.id, angle, ships]]

    print("\nVs random_agent:")
    win_rate_vs_random = evaluate_agent(trained_nn_agent, random_agent, args.eval_games, verbose=True)

    print("\nVs starter_agent:")
    win_rate_vs_starter = evaluate_agent(trained_nn_agent, starter_agent, args.eval_games, verbose=True)

    # Save evaluation results
    results = {
        'best_val_accuracy': best_val_accuracy,
        'win_rate_vs_random': win_rate_vs_random,
        'win_rate_vs_starter': win_rate_vs_starter,
        'num_demonstrations': len(train_demos) + len(val_demos),
        'teacher': 'rule_based_agent' if args.use_rule_based else 'starter_agent',
        'augmentation': args.augment
    }
    # Default results path should be in /kaggle/working/ to persist in Kaggle output
    results_path = '/kaggle/working/training_results.json'
    results_dir = os.path.dirname(results_path)
    if results_dir:
        os.makedirs(results_dir, exist_ok=True)

    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()
