
import pickle
import pickle
# import numpy as np

path = "/scratch2/autodp/recon/jackal_2019-08-02-16-23-30_0_r00/traj_data.pkl"
try:
    with open(path, "rb") as f:
        data = pickle.load(f)
        
    print(f"Type: {type(data)}")
    if isinstance(data, list):
        print(f"Length: {len(data)}")
        if len(data) > 0:
            print(f"First Item Type: {type(data[0])}")
            print(f"First Item Keys/Content: {data[0]}")
    elif isinstance(data, dict):
        print(f"Keys: {data.keys()}")
        first_key = list(data.keys())[0]
        print(f"Sample Item ({first_key}): {data[first_key]}")
    else:
        print(f"Content: {data}")

except Exception as e:
    print(f"Error loading pickle: {e}")
