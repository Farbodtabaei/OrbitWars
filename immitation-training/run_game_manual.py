import json
from pathlib import Path
from kaggle_environments import make
from main import agent

# 1. LOAD THE DOWNLOADED LEADERBOARD REPLAY
replay_file = r"F:\OrbitWars\Replays\Isaiah\82033963.json"
with open(replay_file, "r") as f:
    replay_json = json.load(f)

# 2. EXTRACT THE ABSOLUTE INITIAL PLANETS STATE FROM STEP 0
# Kaggle replays store the step states under the 'steps' array key
step_0_observations = replay_json["steps"][0][0]["observation"]
leaderboard_planets = step_0_observations["planets"]
leaderboard_angular_velocity = step_0_observations.get("angular_velocity", 0.035)

# 3. INITIALIZE YOUR LOCAL MATCH
env = make("orbit_wars", configuration={"episodeSteps": 500}, debug=True)

# 4. FORCE REPLAY OVERRIDE ON RESET
# This injects the exact coordinates, sizes, and ship counts from the server
state = env.reset()
env.state[0].observation.planets = [p.copy() for p in leaderboard_planets]
env.state[0].observation.initial_planets = [p.copy() for p in leaderboard_planets]
env.state[0].observation.angular_velocity = leaderboard_angular_velocity

# 5. STEP THROUGH MANUALLY WITH THE TRAPPED MAP DATA
while not env.done:
    action_p0 = agent(env.state[0].observation)
    action_p1 = agent(env.state[0].observation) # Or substitute with your test bot
    env.step([action_p0, action_p1])

print("Local match simulated using exact leaderboard positions successfully!", flush=True)

# Save replay
replay_string = r"F:\OrbitWars\Replays\IMMITATION_TEST.json"
replay_path = Path(replay_string)

# This will now create the directory synchronously without any warnings
replay_path.parent.mkdir(parents=True, exist_ok=True)

print(f"Saving replay to {replay_path}...", flush=True)

# Dump JSON data
replay_data = env.toJSON()
with open(replay_path, 'w') as f:
    json.dump(replay_data, f, indent=2)
