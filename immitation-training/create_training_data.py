import json
from pathlib import Path

folder = r"F:\\OrbitWars\\Replays\\Isaiah"
output_dir = Path(r"F:\OrbitWars\Replays\Training-Data")
output_dir.mkdir(parents=True, exist_ok=True)

# Define JAX static dimensions
MAX_AGENTS = 4
MAX_FLEETS = 250
FEATURE_DIM = 3 # fleet[5], fleet[4], fleet[6] are the features we want to extract

total_files_processed = 0

actions = []

for file in Path(folder).glob("*.json"):
    with open(file, "r", encoding="utf-8") as f:
        replay_data = json.load(f)
    
    steps = replay_data.get("steps", [])
    agents_list = replay_data.get("info", {}).get("Agents", [])
    n_agents = min(len(agents_list), MAX_AGENTS)  # Cap at max agents
    
    # Find Isaiah's ID securely
    Isaiah_id = next((id for id, agent in enumerate(agents_list) if agent.get("Name") == "Isaiah @ Tufa Labs"), None)

    # Isolated tracking for THIS specific file
    file_actions = []
    file_masks = []

    for step in steps:
        # Create empty, fixed-size matrices for this specific step
        # Shape: [4, 250, 3] for actions, [4, 250] for masks
        step_matrix = [[ [-1.0, -1.0, -1.0] for _ in range(MAX_FLEETS) ] for _ in range(MAX_AGENTS)]
        mask_matrix = [[ 0 for _ in range(MAX_FLEETS) ] for _ in range(MAX_AGENTS)]
        
        for agent_id in range(n_agents):

            # Safely navigate to the fleets list
            agent_data = step[agent_id]["observation"]
            fleets = agent_data.get("fleets", [])

            # Ensure fleets list is not empty
            agent_actions = []
            if len(fleets) > 0:
                for fleet_idx, fleet in enumerate(fleets[:MAX_FLEETS]):
                    # Extract fleet[5], fleet[4], fleet[6] safely
                    step_matrix[agent_id][fleet_idx] = [
                        float(fleet[5]), 
                        float(fleet[4]), 
                        float(fleet[6])
                    ]
                    # Mark this fleet slot as valid real data
                    mask_matrix[agent_id][fleet_idx] = 1

        file_actions.append(step_matrix)
        file_masks.append(mask_matrix)

    # Pack both matrices together into a structured dictionary (JAX PyTree style)
    jax_dataset = {
        "actions": file_actions,
        "masks": file_masks
    }

    # Save individual file named after seed and Isaiah_id
    seed = replay_data.get("info", {}).get("seed", "unknown")
    output_file = output_dir / f"{seed}_{Isaiah_id}.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(jax_dataset, f, ensure_ascii=False, indent=4)
    
    total_files_processed += 1

print(f"Successfully processed and created {total_files_processed} files.")