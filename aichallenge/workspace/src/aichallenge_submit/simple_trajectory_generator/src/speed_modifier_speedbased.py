import pandas as pd
import numpy as np
import shutil
import os
import glob


def new_speed(speed):
    speed_thresh = 27
    fast_gain = 1.4
    slow_gain = 1.1
    for i in range(len(speed)):
        if speed[i] >= speed_thresh:
            speed[i] = speed[i] * fast_gain
        elif speed[i] < speed_thresh:
            speed[i] = speed[i] * slow_gain
    return speed

# === MAIN ===

# ====== Making a backup of current CSV =========
original_file = "raceline_awsim_30km_from_garage.csv"
base_name = os.path.splitext(original_file)[0]

## Finding existing backups
existing = glob.glob(f"{base_name}_*.csv")

## Extracting the version numbers that exist
numbers = []
for f in existing:
    suffix = os.path.splitext(f)[0].replace(base_name + "_", "")
    if suffix.isdigit():
        numbers.append(int(suffix))

## Determining next avail number
next_num = max(numbers, default=0) + 1
backup_file = f"{base_name}_{next_num:03d}.csv"

shutil.copy(original_file, backup_file)
print(f"Backup created in: {backup_file}")

# ====== Reading original CSV =========

df = pd.read_csv(original_file)

new_speed = new_speed(df["speed"])

df["speed"] = new_speed

print(df[["x", "y", "speed"]].head())

df.to_csv("raceline_awsim_30km_from_garage.csv", index=False)
