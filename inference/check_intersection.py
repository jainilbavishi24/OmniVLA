
import os
import glob
import json

def check_intersection():
    img_dir = "/scratch2/autodp/jainil.bavishi/bdd/10k/val"
    info_dir_val = "/scratch2/autodp/jainil.bavishi/bdd/100k/val"
    info_dir_train = "/scratch2/autodp/jainil.bavishi/bdd/100k/train"

    print("Listing Images...")
    img_files = glob.glob(os.path.join(img_dir, "*.jpg"))
    img_bases = {os.path.splitext(os.path.basename(f))[0] for f in img_files}
    print(f"Found {len(img_bases)} images.")
    img_list = sorted(list(img_bases))
    if img_list:
        print(f"Images Range: {img_list[0]} ... {img_list[-1]}")
        print(f"Images Sample: {img_list[:3]}")

    print("Listing Val Info files...")
    info_files_val = glob.glob(os.path.join(info_dir_val, "*.json"))
    info_bases_val = {os.path.splitext(os.path.basename(f))[0] for f in info_files_val}
    print(f"Found {len(info_bases_val)} val info files.")
    
    intersection = img_bases.intersection(info_bases_val)
    print(f"Intersection (Val): {len(intersection)} files.")

    if not intersection:
        print("Checking Train Info files...")
        info_files_train = glob.glob(os.path.join(info_dir_train, "*.json"))
        info_bases_train = {os.path.splitext(os.path.basename(f))[0] for f in info_files_train}
        print(f"Found {len(info_bases_train)} train info files.")
        
        info_list = sorted(list(info_bases_train))
        if info_list:
            print(f"Train Info Range: {info_list[0]} ... {info_list[-1]}")
            
        intersection = img_bases.intersection(info_bases_train)
        print(f"Intersection (Train): {len(intersection)} files.")
        info_dir = info_dir_train # Use train for subsequent check
    else:
        info_dir = info_dir_val

    if intersection:
        sample_id = list(intersection)[0]
        print(f"\nScanning Sample: {sample_id}")
        
        json_path = os.path.join(info_dir, f"{sample_id}.json")
        with open(json_path, 'r') as f:
            data = json.load(f)
            print("Keys:", data.keys())
            if "locations" in data:
                print(f"Locations Count: {len(data['locations'])}")
                print("First Location:", data['locations'][0])
            if "gps" in data:
                 print(f"GPS Count: {len(data['gps'])}")
                 print("First GPS:", data['gps'][0])

if __name__ == "__main__":
    check_intersection()
