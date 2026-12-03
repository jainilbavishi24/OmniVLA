
import pickle
import numpy as np
import os

path = "/scratch2/autodp/recon/jackal_2019-08-02-16-23-30_0_r00/traj_data.pkl"
print(f"Loading {path}...")

try:
    with open(path, "rb") as f:
        data = pickle.load(f)
        
    print(f"Data Type: {type(data)}")
    
    if isinstance(data, dict):
        print(f"Keys: {list(data.keys())}")
        for k in list(data.keys())[:3]:
            print(f"Key: {k}, Type: {type(data[k])}")
            if hasattr(data[k], 'shape'):
                print(f"Shape: {data[k].shape}")
    elif isinstance(data, list):
         print(f"Length: {len(data)}")
         if len(data) > 0:
             print(f"First item: {data[0]}")

except Exception as e:
    print(f"FAIL: {e}")
