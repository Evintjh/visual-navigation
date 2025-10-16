import os
import pickle
import numpy as np

# path to one of your trajectories inside x30_custom_processed
traj_path = "/home/evintjh/Documents/VLA/x30_custom_processed_old/5gb_1_2024-01-02-16-36-24_1/traj_data.pkl"

with open(traj_path, "rb") as f:
    traj_data = pickle.load(f)

print("Keys in traj_data:", traj_data.keys())

# check what position looks like
print("Position shape:", traj_data["position"].shape)
print("First 5 positions:\n", traj_data["position"][:100])

# compute average step distance
positions = traj_data["position"]
diffs = np.linalg.norm(np.diff(positions, axis=0), axis=1)
print("Mean step spacing (meters):", np.mean(diffs))
