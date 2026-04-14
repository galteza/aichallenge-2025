import pandas as pd
import numpy as np

out = pd.read_csv("../data/raceline_awsim_30km_from_garage.csv")
out["speed"] = np.zeros(len(out["speed"]))
                   
out.to_csv("raceline_awsim_30km_from_garage_zeros.csv", index=False)
print("Wrote raceline_adaptive.csv with", len(out), "waypoints")