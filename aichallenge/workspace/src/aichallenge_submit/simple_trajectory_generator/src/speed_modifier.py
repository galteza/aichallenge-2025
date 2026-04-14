import pandas as pd
import numpy as np
import shutil
import os
import glob

# === CONFIG ===
straight_gain = 1.2   # multiplier for straights
curve_gain = 1.0      # multiplier for sharp curves
use_spectrum = True   # if True, scale gain smoothly with curvature

# === CURVATURE CALC ===
def compute_curvature(x, y):
    """
    Compute discrete curvature κ at each point using 3-point circle formula.
    Returns an array of curvature values.
    """
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)

    kappa = np.zeros(n)

    for i in range(1, n-1):
        x1, y1 = x[i-1], y[i-1]
        x2, y2 = x[i], y[i]
        x3, y3 = x[i+1], y[i+1]

        # side lengths
        a = np.hypot(x2-x1, y2-y1)
        b = np.hypot(x3-x2, y3-y2)
        c = np.hypot(x1-x3, y1-y3)

        # area of triangle
        s = (a+b+c)/2
        area = max(s*(s-a)*(s-b)*(s-c), 0.0)
        area = np.sqrt(area)

        if area > 0:
            kappa[i] = 4*area/(a*b*c)  # curvature formula
        else:
            kappa[i] = 0.0

    return kappa

# === APPLY GAIN BASED ON CURVATURE ===
def apply_gain(speed, curvature):
    if use_spectrum:
        # Normalize curvature to [0,1]
        curv_norm = curvature / (curvature.max() + 1e-9)        # Expressed as ratio
        # Higher curvature → more reduction
        gain = straight_gain - (straight_gain - curve_gain) * curv_norm
    else:
        # Threshold approach: curve vs straight
        threshold = np.percentile(curvature, 93)  # top 7% = curves
        gain = np.where(curvature > threshold, curve_gain, straight_gain)

    return speed * gain, gain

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

curvature = compute_curvature(df["x"], df["y"])

new_speed, gain = apply_gain(df["speed"], curvature)

df["speed"] = new_speed

print(df[["x", "y", "speed"]].head())

df.to_csv("raceline_awsim_30km_from_garage.csv", index=False)
