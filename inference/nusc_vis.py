import os
import re
import math
from nuscenes.nuscenes import NuScenes
import matplotlib.pyplot as plt
import pickle
import numpy as np


# ---------------------------------------------------------
# Utility functions
# ---------------------------------------------------------

def sort_nuscenes_images(nusc_path, camera="CAM_FRONT"):
    folder = os.path.join(nusc_path, f"samples/{camera}")
    all_samples = os.listdir(folder)

    def extract_timestamp(filename):
        match = re.search(r"(\d+)(?=\.(jpg|png)$)", filename)
        return int(match.group(1)) if match else -1

    sorted_files = sorted(all_samples, key=extract_timestamp)
    return [os.path.join(folder, f) for f in sorted_files]


def get_next_images(sorted_list, target_filename, N=7):
    base_names = [os.path.basename(p) for p in sorted_list]

    if target_filename not in base_names:
        raise ValueError(f"{target_filename} not found!")

    idx = base_names.index(target_filename)
    return sorted_list[idx : idx + N + 1]


def quaternion_to_yaw(qw, qx, qy, qz):
    siny = 2 * (qw * qz + qx * qy)
    cosy = 1 - 2 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def get_egopose(nusc, image_filename, camera="CAM_FRONT"):
    for sd in nusc.sample_data:
        if sd["channel"] == camera and sd["filename"].endswith(image_filename):
            sample_data = sd
            break
    else:
        raise ValueError(f"{image_filename} not found in sample_data!")

    ego_pose = nusc.get("ego_pose", sample_data["ego_pose_token"])
    x, y = ego_pose["translation"][:2]
    yaw = quaternion_to_yaw(*ego_pose["rotation"])
    return [x, y], yaw


def to_egocentric(translations_xy, yaw_list):
    egocentric = []
    ref_x, ref_y = translations_xy[0]
    ref_yaw = yaw_list[0]

    for (x, y), _yaw in zip(translations_xy, yaw_list):
        dx = x - ref_x
        dy = y - ref_y

        cos_yaw = math.cos(-ref_yaw)
        sin_yaw = math.sin(-ref_yaw)

        ego_x = dx * cos_yaw - dy * sin_yaw
        ego_y = dx * sin_yaw + dy * cos_yaw

        egocentric.append([ego_x, ego_y])

    return egocentric


# ---------------------------------------------------------
# MAIN FUNCTION (You will call only this)
# ---------------------------------------------------------

def get_egocentric_xy(nusc_path, camera, target_filename, N=7):
    """
    Input:
        nusc_path: dataset root
        camera: camera channel
        target_filename: one selected image
        N: number of future frames (default 7)

    Output:
        xs, ys → egocentric trajectory (swapped axes ready)
    """

    # Load NuScenes object
    nusc = NuScenes(version="v1.0-trainval", dataroot=nusc_path, verbose=False)

    # Sort camera images
    sorted_imgs = sort_nuscenes_images(nusc_path, camera)

    # Get target + next frames
    seq_imgs = get_next_images(sorted_imgs, target_filename, N)

    translations_xy = []
    yaw_list = []

    for img_path in seq_imgs:
        img_name = os.path.basename(img_path)
        xy, yaw = get_egopose(nusc, img_name, camera)
        translations_xy.append(xy)
        yaw_list.append(yaw)

    # Convert to ego coords
    ego_xy = to_egocentric(translations_xy, yaw_list)

    # Convert into xs, ys with swapped axes
    xs = [coord[0] for coord in ego_xy]       # vertical axis
    ys = [-coord[1] for coord in ego_xy]      # horizontal axis (inverted for forward motion)
    # breakpoint()

    return xs, ys, yaw_list, seq_imgs


def get_egocentric_recons(path_to_recon_pkl):
    

    with open(path_to_recon_pkl, 'rb') as f:
        data = pickle.load(f)

    a1 = to_egocentric(data['position'], data['yaw'])
    
    return np.array(a1)
    
    


    
    #return xs, ys
    

if __name__ == "__main__":
    nusc_path = "/scratch2/autodp/nuscenes"
    target_img = "n008-2018-05-21-11-06-59-0400__CAM_FRONT__1526915647512465.jpg"

    xs, ys = get_egocentric_xy(nusc_path, "CAM_FRONT", target_img, N=7)
    
    # path = "/scratch2/autodp/recon/jackal_2020-01-05-15-19-34_5_r00"
    # a1 = get_egocentric_recons(f"{path}/traj_data.pkl")
    #breakpoint()
    # xs = a1[:,0]
    # ys = -a1[:,1]
    #breakpoint()
    print(xs)
    print(ys)
    
    plt.figure(figsize=(6,6))
    plt.plot(xs, ys, linewidth=2, marker='o')
    plt.scatter(xs, ys, s=0.2)

    plt.xlabel("Y (meters)")
    plt.ylabel("X (meters)")
    plt.axis("equal")
    plt.grid(True)
    plt.savefig("nuscenes_egocentric_trajectory.png")
    plt.show()

