"""
List of planets: [id, owner, x, y, radius, ships, production]
List of active fleets: [id, owner, x, y, angle, from_planet_id, ships]
List of moves to make. Each move is [from_planet_id, direction_angle, num_ships]

Player ID (0, 1, 2, or 3) is the owner of the planet. If owner == -1, it's neutral.

1. Find the player id of Isaiah in the replay data. 
for id, agent in zip(range(len(data["info"]["Agents"])), data["info"]["Agents"]):
    if agent["Name"] == "Isaiah @ Tufa Labs":
        Isaiah_id = id
"""
import os
import json
from pathlib import Path
from geometry import _prepare_obstacle_planets, _calculate_interception_angle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import numpy as np
from collections import deque

folder = r"F:\\OrbitWars\\Replays\\Isaiah"

def build_imitation_dataset(folder_path):
    """
    Parses all JSON replays, matches expert angles to targets, 
    and builds X (features) and Y (labels) matrices.
    """
    from utils import batch_extract_all_possible_pairs
    X_features = []
    Y_labels = []   # Format: [is_action_taken (0 or 1), ships_sent]

    for file in Path(folder_path).glob("*.json"):
        with open(file, "r") as f:
            data = json.load(f)
            
        agents_list = data.get("info", {}).get("Agents", [])
        isaiah_id = next((i for i, a in enumerate(agents_list) if a.get("Name") == "Isaiah @ Tufa Labs"), None)
        if isaiah_id is None:
            continue

        # ---> ADD HISTORY TRACKER HERE (Resets for every new game) <---
        history = deque(maxlen=3)

        for step in data.get("steps", []):
            obs = step[isaiah_id]["observation"]
            # ---> PRIME AND UPDATE HISTORY <---
            if len(history) == 0:
                # If it's the first step, duplicate the frame 3 times to pad it
                history.extend([obs, obs, obs])
            else:
                # Otherwise, just add the new frame (drops the oldest automatically)
                history.append(obs)

            angular_velocity = obs.get("angular_velocity", 0.0)
            planets = obs.get("planets", [])
            comets = obs.get("comets", [])
            
            # Ground truth expert actions for this step: [source_id, angle, ships]
            expert_actions = step[isaiah_id].get("action", [])
            
            # Extract board state features using your optimized function
            all_pairs_features = batch_extract_all_possible_pairs(history, angular_velocity)

            if not all_pairs_features:
                continue

            my_sources = [p for p in planets if p[1] == isaiah_id]

            # If there are no comets, all planets are valid targets
            if len(comets) == 0:
                valid_targets = planets.copy() # or just planets, if you don't need a shallow copy
            else:
                comet_ids = comets[0].get("planet_ids", [])
                valid_targets = [p for p in planets if p[0] not in comet_ids]



            # 1. Reverse-engineer expert intended targets from angles
            expert_intent = {} # Maps (source_id, target_id) -> ships
            
            for exp_action in expert_actions:
                exp_src, exp_angle, exp_ships = exp_action
                src_planet = next((p for p in planets if p[0] == exp_src), None)
                if not src_planet:
                    continue
                
                best_target_id = None
                min_angle_diff = float('inf')
                
                # Find the target that perfectly matches the expert's shooting angle
                for tgt in valid_targets:
                    if tgt[0] == exp_src:
                        continue
                    
                    obstacles = _prepare_obstacle_planets(planets, src_planet, tgt, obs)
                    t_angle, t_hit = _calculate_interception_angle(src_planet, tgt, exp_ships, angular_velocity, obstacles)
                    
                    if t_hit:
                        diff = abs(t_angle - exp_angle)
                        if diff < min_angle_diff:
                            min_angle_diff = diff
                            best_target_id = tgt[0]
                
                if best_target_id is not None:
                    src_planet_ships = src_planet[5]
                    if src_planet_ships > 0:
                        ship_percent = exp_ships / src_planet_ships
                    else:
                        ship_percent = 0.0

                    ship_percent = min(ship_percent, 1.0)
                    expert_intent[(exp_src, best_target_id)] = ship_percent

            # 2. Build the Training Matrix
            for src in my_sources:
                for tgt in valid_targets:
                    if src[0] == tgt[0]:
                        continue
                        
                    pair_key = (src[0], tgt[0])
                    if pair_key not in all_pairs_features:
                        continue

                    # Feature vector (24)
                    features = all_pairs_features[pair_key]
                    
                    # Labels
                    if pair_key in expert_intent:
                        action_taken = 1.0
                        ships = float(expert_intent[pair_key])
                    else:
                        action_taken = 0.0
                        ships = 0.0

                    X_features.append(features)
                    Y_labels.append([action_taken, ships])

    # Convert to PyTorch Tensors
    X_tensor = torch.tensor(np.array(X_features), dtype=torch.float32)
    Y_tensor = torch.tensor(np.array(Y_labels), dtype=torch.float32)
    
    return X_tensor, Y_tensor

class ReplayDataset(Dataset):
    def __init__(self, X, Y):
        self.X = X
        self.Y = Y
        
    def __len__(self):
        return len(self.X)
        
    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

class FleetCommanderNet(nn.Module):
    def __init__(self):
        super().__init__()
        # Assuming 72 input features based on our earlier history stacking
        self.shared_layers = nn.Sequential(
            nn.Linear(75, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),  # Turns off 30% of neurons randomly during training
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),  # Forces the network to distribute its learning
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.value_head = nn.Linear(64, 1)
        self.ships_head = nn.Linear(64, 1)
        
    def forward(self, x):
        features = self.shared_layers(x)
        return self.value_head(features), self.ships_head(features)


"""==========================================
            Training Loop 
==========================================="""
def train_model(data_folder, epochs=70, batch_size=256, lr=0.001):
    cache_file = "dataset_cache.pt"
    
    # 1. Check if we already have the extracted tensors saved
    if os.path.exists(cache_file):
        print(f"Found cached dataset! Loading {cache_file} (this is fast)...")
        # weights_only=True is safe and removes the PyTorch security warning
        X, Y = torch.load(cache_file, weights_only=True) 
    else:
        print("Extracting dataset from JSONs (This may take a minute)...")
        X, Y = build_imitation_dataset(data_folder)
        
        # Save the extracted tensors so we never have to parse these JSONs again
        print(f"Saving extracted tensors to {cache_file}...")
        torch.save((X, Y), cache_file)
    
    # 2. Split Dataset into Train (90%) and Validation (10%)
    dataset = ReplayDataset(X, Y)
    val_size = int(len(dataset) * 0.1)
    train_size = len(dataset) - val_size
    train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FleetCommanderNet().to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    
    # Calculate the ratio of negative to positive samples using the whole dataset
    num_positives = (Y[:, 0] == 1.0).sum().item()
    num_negatives = (Y[:, 0] == 0.0).sum().item()
    weight_ratio = num_negatives / max(num_positives, 1.0)
    pos_weight = torch.tensor([weight_ratio], device=device)
    
    # Apply the weight to the loss function
    aggression_multiplier = 10.0
    criterion_value = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([aggression_multiplier]).to(device))
    criterion_ships = nn.SmoothL1Loss()

    print(f"Starting training on {train_size} train / {val_size} val samples across {device}...")
    
    # 3. Setup Tracking for Best Model and Early Stopping
    best_val_loss = float('inf')
    patience = 10
    patience_counter = 0
    
    for epoch in range(epochs):
        # --- TRAINING LOOP ---
        model.train()
        total_train_loss = 0.0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            
            true_value = batch_y[:, 0].unsqueeze(1)  # shape (batch, 1)
            true_ships = batch_y[:, 1].unsqueeze(1)  # shape (batch, 1)
            
            optimizer.zero_grad()
            pred_value_logits, pred_ships = model(batch_x)
            
            # Loss for decision
            loss_value = criterion_value(pred_value_logits, true_value)
            
            # Masked Loss for ship counts
            active_mask = (true_value == 1.0).float()
            if active_mask.sum() > 0:
                pred_percent = torch.sigmoid(pred_ships)
                loss_percent = criterion_ships(pred_percent * active_mask, true_ships * active_mask)
                loss_percent = loss_percent * (batch_size / active_mask.sum())
            else:
                loss_percent = torch.tensor(0.0, device=device)
                
            # Combine and step
            SHIP_LOSS_WEIGHT = 10.0
            loss = loss_value + (loss_percent * SHIP_LOSS_WEIGHT)
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()
            
        avg_train_loss = total_train_loss / len(train_loader)
        
        # --- VALIDATION LOOP ---
        model.eval()
        total_val_loss = 0.0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                
                true_value = batch_y[:, 0].unsqueeze(1)
                true_ships = batch_y[:, 1].unsqueeze(1)
                
                pred_value_logits, pred_ships = model(batch_x)
                
                loss_value = criterion_value(pred_value_logits, true_value)
                
                active_mask = (true_value == 1.0).float()
                if active_mask.sum() > 0:
                    pred_percent = torch.sigmoid(pred_ships)
                    loss_percent = criterion_ships(pred_percent * active_mask, true_ships * active_mask)
                    loss_percent = loss_percent * (batch_size / active_mask.sum())
                else:
                    loss_percent = torch.tensor(0.0, device=device)
                    
                val_loss = loss_value + loss_percent
                total_val_loss += val_loss.item()
                
        avg_val_loss = total_val_loss / len(val_loader)

        # NEW: Step the scheduler using the validation loss
        scheduler.step(avg_val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # --- METRICS & EARLY STOPPING ---
        print(f"Epoch [{epoch+1}/{epochs}] | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | LR: {current_lr:.6f}")
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_fleet_commander_weights.pth")
            print(f"  --> Saved new best model! (Val Loss: {best_val_loss:.4f})")
            patience_counter = 0 
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f"\nEarly stopping triggered at Epoch {epoch+1}!")
            break

    # 4. Final Polish: Load the best weights before returning
    print("Training complete. Loading the best weights into the model...")
    model.load_state_dict(torch.load("best_fleet_commander_weights.pth", weights_only=True))
    
    return model

# Usage:
# train_model(folder)

