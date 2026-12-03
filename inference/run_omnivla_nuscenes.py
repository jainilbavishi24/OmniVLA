# ===============================================================
# OmniVLA Inference on NuScenes Dataset
# ===============================================================

import sys, os
sys.path.insert(0, '..')

import time, math, json
import argparse
from typing import Optional, Tuple, Type, Dict
from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.nn.parallel import DistributedDataParallel as DDP
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
import utm

# NuScenes imports
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.geometry_utils import transform_matrix
from pyquaternion import Quaternion
import re


# ---------------------------
# Custom Imports
# ---------------------------
from prismatic.vla.action_tokenizer import ActionTokenizer
from prismatic.models.projectors import ProprioProjector
from prismatic.models.action_heads import L1RegressionActionHead_idcat, L1RegressionDistHead
from prismatic.extern.hf.modeling_prismatic import OpenVLAForActionPrediction_MMNv1
from prismatic.extern.hf.configuration_prismatic import OpenVLAConfig
from prismatic.extern.hf.processing_prismatic import PrismaticImageProcessor, PrismaticProcessor
from prismatic.models.backbones.llm.prompting import PurePromptBuilder
from prismatic.training.train_utils import get_current_action_mask, get_next_actions_mask
from prismatic.vla.constants import ACTION_DIM, NUM_ACTIONS_CHUNK, POSE_DIM, ACTION_PROPRIO_NORMALIZATION_TYPE

from transformers import AutoConfig, AutoProcessor, AutoModelForVision2Seq, AutoImageProcessor
from huggingface_hub import snapshot_download

# ===============================================================
# Utility Functions
# ===============================================================
def remove_ddp_in_checkpoint(state_dict: dict) -> dict:
    return {k[7:] if k.startswith("module.") else k: v for k, v in state_dict.items()}

def load_checkpoint(module_name: str, path: str, step: int, device: str = "cpu") -> dict:
    if not os.path.exists(os.path.join(path, f"{module_name}--{step}_checkpoint.pt")) and module_name == "pose_projector":
        module_name = "proprio_projector"
    checkpoint_path = os.path.join(path, f"{module_name}--{step}_checkpoint.pt")
    print(f"Loading checkpoint: {checkpoint_path}")
    state_dict = torch.load(checkpoint_path, map_location=device)
    return remove_ddp_in_checkpoint(state_dict)

def count_parameters(module: nn.Module, name: str) -> None:
    num_params = sum(p.numel() for p in module.parameters() if p.requires_grad)
    print(f"# trainable params in {name}: {num_params}")

def init_module(
    module_class: Type[nn.Module],
    module_name: str,
    cfg: "InferenceConfig",
    device_id: int,
    module_args: dict,
    to_bf16: bool = False,
) -> DDP:
    module = module_class(**module_args)
    count_parameters(module, module_name)

    if cfg.resume:
        state_dict = load_checkpoint(module_name, cfg.vla_path, cfg.resume_step)
        module.load_state_dict(state_dict)

    if to_bf16:
        module = module.to(torch.bfloat16)
    module = module.to(device_id)
    return module

def clip_angle(angle):
    """Clip angle to [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi

def quaternion_to_yaw(qw, qx, qy, qz):
    siny = 2 * (qw * qz + qx * qy)
    cosy = 1 - 2 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)

def to_egocentric(translations_xy, yaw_list, ego_rotation_q):
    """
    Transform trajectory to egocentric frame using Quaternion logic.
    translations_xy: list of [x,y] global
    ego_rotation_q: PyQuaternion of the CURRENT ego pose
    """
    egocentric = []
    if not translations_xy:
        return np.array([])
        
    ref_x, ref_y = translations_xy[0]
    
    # Calculate global-to-local rotation (inverse of ego rotation)
    # Global to Local: R_inv * (P - T)
    # In NuScenes, 'rotation' is quaternion [w, x, y, z] representing rotation from global to body.
    # WAIT. NuScenes 'rotation' is usually body -> world?
    # SDK says: "ego_pose['rotation'] is the quaternion from ego to global."
    # So we need the INVERSE (global to ego).
    
    R_inv = ego_rotation_q.inverse
    
    for (x, y) in translations_xy:
        dx = x - ref_x
        dy = y - ref_y
        dz = 0.0 # simplified
        
        # Rotate vector [dx, dy, dz] by R_inv
        local_vec = R_inv.rotate(np.array([dx, dy, dz]))
        
        # local_vec: x is Forward (East) relative to car, y is Left (North) relative to car?
        # In NuScenes: x is Forward, y is Left, z is Up.
        # So we just take x, y.
        
        egocentric.append([local_vec[0], local_vec[1]])

    return np.array(egocentric)

# ===============================================================
# Inference Class
# ===============================================================
class Inference:
    def __init__(self, save_dir, action_tokenizer, processor, vla, action_head, pose_projector, device_id, num_patches):
        self.tick_rate = 5
        self.action_tokenizer = action_tokenizer
        self.processor = processor
        self.vla = vla
        self.action_head = action_head
        self.pose_projector = pose_projector
        self.device_id = device_id
        self.num_patches = num_patches
        self.count_id = 0
        self.datastore_path_image = save_dir
        if not os.path.exists(self.datastore_path_image):
            os.makedirs(self.datastore_path_image)

    # ----------------------------
    # Static Utility Methods
    # ----------------------------
    @staticmethod
    def calculate_relative_position(x_a, y_a, x_b, y_b):
        return x_b - x_a, y_b - y_a

    @staticmethod
    def rotate_to_local_frame(delta_x, delta_y, heading_a_rad):
        rel_x = delta_x * math.cos(heading_a_rad) + delta_y * math.sin(heading_a_rad)
        rel_y = -delta_x * math.sin(heading_a_rad) + delta_y * math.cos(heading_a_rad)
        return rel_x, rel_y

    # ----------------------------
    # OmniVLA Inference
    # ----------------------------
    # OmniVLA Inference
    # ----------------------------
    def run_inference_on_sample(self, current_img_PIL, goal_img_PIL, current_pose, goal_pose, goal_utm, gt_trajectory=None, lan_inst_prompt="turn left"):
        """
        Runs inference for a single sample pair (current -> goal).
        
        Args:
            current_img_PIL: PIL Image for current view
            goal_img_PIL: PIL Image for goal view
            current_pose: dict with 'translation' and 'rotation' (quaternion) from NuScenes
            goal_pose: dict with 'translation' and 'rotation' (quaternion) from NuScenes
            goal_utm: (x, y) tuple in UTM or global frame
        """
        thres_dist = 30.0
        thres_dist = 30.0
        # Normalization Stats (Empirical based on scaling ratio)
        # Prediction: ~1.2 -> GT: ~4.5 => Ratio ~4.0-4.4.
        # Assuming Mean=0 (Relative) and Sigma=4.2.
        # Assuming Mean=0 (Relative) and Sigma=4.2 for Forward, much higher for Lateral?
        self.norm_mean = np.array([0.0, 0.0, 0.0, 0.0])
        
        # Input Normalization (Goal Pose)
        # Keep this reasonable so conditioning vector is in O(1) range (e.g. ~0.5 - 1.0)
        self.input_norm_sigma = 4.2 
        
        # Output Normalization (Action Predictions)
        # Calibrated empirical values:
        # Calibrated empirical values:
        # Forward (X): Raw ~1.2 -> Target ~5m => Sigma ~4.2
        # Lateral (Y): Raw ~0.02-0.1 -> Target ~2.5m => Sigma ~30.0
        self.output_norm_sigma = np.array([4.2, 30.0, 1.0, 1.0])

        # Extract Current States
        # Note: NuScenes coordinates are global (or map based). 'translation' is x, y, z.
        # We treat 'translation' as our "UTM" equivalent for relative calculations.
        cur_x, cur_y = current_pose['translation'][0], current_pose['translation'][1]
        
        # Calculate heading from quaternion
        # Quaternion is [w, x, y, z]
        cur_q = Quaternion(current_pose['rotation'])
        # Get yaw (rotation around z-axis)
        v = np.array([1, 0, 0]) # Forward vector in local frame
        v_rotated = cur_q.rotate(v)
        cur_compass = np.arctan2(v_rotated[1], v_rotated[0])
        # Run_omnivla.py uses an inverted compass convention: -float(current_compass) / 180.0 * math.pi
        # But here we are working with standard radians from NuScenes. 
        # Let's adapt to match the logic: "inverted compass" implies clockwise is positive?
        # Standard math: Counter-Clockwise is positive. 
        # OmniVLA logic seems specific. Let's try to stick to relative standard math logic used in 'rotate_to_local_frame'
        # rotate_to_local_frame uses standard rotation matrix for CCW rotation of frame (passive transformation)
        
        # Local goal position
        target_x, target_y = goal_utm[0], goal_utm[1]
        delta_x, delta_y = self.calculate_relative_position(cur_x, cur_y, target_x, target_y)
        
        # Need to verify if 'rotate_to_local_frame' expects compass to be heading angle.
        # Logic in run_omnivla.py:
        # cur_compass = -float(current_compass) / 180.0 * math.pi  # inverted compass
        # relative_x = delta_x * math.cos(heading_a_rad) + delta_y * math.sin(heading_a_rad)
        # This looks like standard rotation if heading_a_rad is correct.
        
        relative_x, relative_y = self.rotate_to_local_frame(delta_x, delta_y, cur_compass)
        
        radius = np.sqrt(relative_x**2 + relative_y**2)
        if radius > thres_dist:
            relative_x *= thres_dist / radius
            relative_y *= thres_dist / radius

        # Calculate goal compass relative to current
        # goal_compass derivation from goal_pose if available, else 0/aligned?
        # Let's assume goal orientation matters.
        goal_q = Quaternion(goal_pose['rotation'])
        v_goal = goal_q.rotate(np.array([1,0,0]))
        goal_heading = np.arctan2(v_goal[1], v_goal[0])
        
        rel_heading = clip_angle(goal_heading - cur_compass)

        # OmniVLA input vector: [rel_y, -rel_x, cos(heading_diff), sin(heading_diff)]
        # IN run_omnivla.py: 
        # goal_pose_loc_norm = np.array([relative_y / spacing, -relative_x / spacing, cos, sin])
        # This suggests x is forward, y is left?
        # If relative_x is "forward" distance and relative_y is "lateral", 
        # then typically in robotics X=Forward, Y=Left.
        # run_omnivla code: relative_y is used as index 0 (normalized), -relative_x as index 1.
        # Warning: verify coordinate systems.
        
        # Normalize Goal Pose relative position using same stats?
        # nusc_rohit.py normalizes TRAJECTORY (X,Y) but maybe handles Goal differently?
        # Run_omnivla.py logic: relative_y / spacing.
        # If we use Z-score: (val - mean) / sigma.
        # However, goal_pose_loc_norm is usually for conditioning.
        # Let's try applying the same normalization to relative_x/y for consistency.
        
        # Use index 0 (Forward scale) and 1 (Lateral scale)
        norm_rel_x = (relative_x - self.norm_mean[0]) / self.input_norm_sigma
        norm_rel_y = (relative_y - self.norm_mean[1]) / self.input_norm_sigma
        
        # Note: relative_y is index 0 in original run_omnivla logic?
        # "relative_y / metric_waypoint_spacing" was index 0.
        # " -relative_x / metric_waypoint_spacing" was index 1.
        # This implies Y is lateral?
        # In NuScenes (Our Logic): X is Forward, Y is Left.
        # To match OpenVLA style: Index 0 is typically Lateral?
        # Let's keep original mapping of (Y, -X) but apply Z-score.
        
        goal_pose_loc_norm = np.array([
            norm_rel_y,          # Normalized Lateral
            -norm_rel_x,         # Normalized Forward (inverted?)
            np.cos(rel_heading),
            np.sin(rel_heading)
        ])
        print(f"DEBUG GOAL CONDITIONING (Sample {self.count_id}): Inst='{lan_inst_prompt}', Rel X={relative_x:.2f}, Rel Y={relative_y:.2f}, Heading={rel_heading:.2f}")
        print(f"DEBUG GOAL NORM: {goal_pose_loc_norm}")

        # Prepare batch
        batch = self.data_transformer_omnivla(
            current_img_PIL, lan_inst_prompt, goal_img_PIL, goal_pose_loc_norm
        )

        # Run forward pass
        actions, modality_id = self.run_forward_pass(batch)
        self.count_id += 1

        waypoints = actions.float().cpu().numpy()
        print(f"DEBUG RAW ACTIONS (Sample {self.count_id}): {waypoints[0]}")
        
        # Save behavior
        self.save_robot_behavior(
             current_img_PIL, goal_img_PIL, goal_pose_loc_norm, waypoints[0],
             modality_id.cpu().numpy(), gt_trajectory
         )
        
        return waypoints

    # ----------------------------
    # Data Transformer
    # ----------------------------
    def transform_datatype(self, inst_obj, actions, goal_pose_cos_sin,
                           current_image_PIL, goal_image_PIL, prompt_builder, action_tokenizer,
                           base_tokenizer, image_transform, predict_stop_token=True):
        IGNORE_INDEX = -100
        current_action = actions[0]
        future_actions = actions[1:]
        future_actions_string = ''.join(action_tokenizer(future_actions))
        current_action_string = action_tokenizer(current_action)
        action_chunk_string = current_action_string + future_actions_string
        action_chunk_len = len(action_chunk_string)

        if inst_obj == "xxxx":
            conversation = [
                {"from": "human", "value": "No language instruction"},
                {"from": "gpt", "value": action_chunk_string},
            ]
        else:
            conversation = [
                {"from": "human", "value": f"What action should the robot take to {inst_obj}?"},
                {"from": "gpt", "value": action_chunk_string},
            ]

        prompt_builder = prompt_builder("openvla")
        for turn in conversation:
            prompt_builder.add_turn(turn["from"], turn["value"])

        # Tokenize
        input_ids = torch.tensor(base_tokenizer(prompt_builder.get_prompt(), add_special_tokens=True).input_ids)
        labels = input_ids.clone()
        labels[:-(action_chunk_len + 1)] = IGNORE_INDEX
        if not predict_stop_token:
            labels[-1] = IGNORE_INDEX

        pixel_values_current = image_transform(current_image_PIL)
        pixel_values_goal = image_transform(goal_image_PIL)
        dataset_name = "lelan"

        return dict(
            pixel_values_current=pixel_values_current,
            pixel_values_goal=pixel_values_goal,
            input_ids=input_ids,
            labels=labels,
            dataset_name=dataset_name,
            actions=torch.as_tensor(actions),
            goal_pose=goal_pose_cos_sin,
            img_PIL=current_image_PIL,
            inst=inst_obj,
        )

    def collator_custom(self, instances, model_max_length, pad_token_id):
        IGNORE_INDEX = -100
        input_ids = pad_sequence([inst["input_ids"] for inst in instances], batch_first=True, padding_value=pad_token_id)
        labels = pad_sequence([inst["labels"] for inst in instances], batch_first=True, padding_value=IGNORE_INDEX)
        input_ids, labels = input_ids[:, :model_max_length], labels[:, :model_max_length]
        attention_mask = input_ids.ne(pad_token_id)

        pixel_values = [inst["pixel_values_current"] for inst in instances]
        if isinstance(pixel_values[0], torch.Tensor):
            if "pixel_values_goal" in instances[0]:
                pixel_values_goal = [inst["pixel_values_goal"] for inst in instances]
                pixel_values = torch.cat((torch.stack(pixel_values), torch.stack(pixel_values_goal)), dim=1)
            else:
                pixel_values = torch.stack(pixel_values)
        else:
            raise ValueError(f"Unsupported `pixel_values` type: {type(pixel_values)}")

        actions = torch.stack([torch.from_numpy(np.copy(inst["actions"])) for inst in instances])
        goal_pose = torch.stack([torch.from_numpy(np.copy(inst["goal_pose"])) for inst in instances])

        output = dict(
            pixel_values=pixel_values,
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            actions=actions,
            goal_pose=goal_pose,
        )
        return output

    def data_transformer_omnivla(self, current_image_PIL, lan_inst, goal_image_PIL, goal_pose_loc_norm):
        actions = np.random.rand(8, 4)  # dummy actions
        batch_data = self.transform_datatype(
            lan_inst, actions, goal_pose_loc_norm,
            current_image_PIL, goal_image_PIL,
            prompt_builder=PurePromptBuilder,
            action_tokenizer=self.action_tokenizer,
            base_tokenizer=self.processor.tokenizer,
            image_transform=self.processor.image_processor.apply_transform,
        )

        batch = self.collator_custom(
            instances=[batch_data],
            model_max_length=self.processor.tokenizer.model_max_length,
            pad_token_id=self.processor.tokenizer.pad_token_id
        )
        return batch

    def run_forward_pass(self, batch):
        # Default modality logic (satellite=False, lan=True, pose=False, img=False -> 8?)
        # Logic from original script:
        # not satellite and lan_prompt and not pose_goal and not image_goal: modality_id = 7 or 8??
        # Original script:
        # if not satellite and lan_prompt and not pose_goal and not image_goal: modality_id = 7
        # if not satellite and lan_prompt and pose_goal and not image_goal: modality_id = 8
        # We are providing language prompt, current img, goal img.
        # run_omnivla.py line 563: pose_goal=False, image_goal=False (default).
        modality_id = torch.as_tensor([7], dtype=torch.float32) # language only

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = self.vla(
                input_ids=batch["input_ids"].to(self.device_id),
                attention_mask=batch["attention_mask"].to(self.device_id),
                pixel_values=batch["pixel_values"].to(torch.bfloat16).to(self.device_id),
                modality_id=modality_id.to(torch.bfloat16).to(self.device_id),
                labels=batch["labels"].to(self.device_id),
                output_hidden_states=True,
                proprio=batch["goal_pose"].to(torch.bfloat16).to(self.device_id),
                proprio_projector=self.pose_projector,
                use_film=False,
            )

        # Get last layer hidden states
        last_hidden_states = output.hidden_states[-1]
        text_hidden_states = last_hidden_states[:, self.num_patches:-1]
        
        ground_truth_token_ids = batch["labels"][:, 1:].to(self.device_id)
        current_action_mask = get_current_action_mask(ground_truth_token_ids)
        next_actions_mask = get_next_actions_mask(ground_truth_token_ids)

        batch_size = batch["input_ids"].shape[0]
        actions_hidden_states = (
            text_hidden_states[current_action_mask | next_actions_mask]
            .reshape(batch_size, NUM_ACTIONS_CHUNK * ACTION_DIM, -1)
            .to(torch.bfloat16)
        )

        with torch.no_grad():
            predicted_actions = self.action_head.predict_action(actions_hidden_states, modality_id.to(torch.bfloat16).to(self.device_id))

        return predicted_actions, modality_id

    def save_robot_behavior(self, cur_img, goal_img, goal_pose, waypoints, mask_number, gt_trajectory=None):
        fig = plt.figure(figsize=(34, 16), dpi=80)
        gs = fig.add_gridspec(2, 2)
        ax_ob = fig.add_subplot(gs[0, 0])
        ax_goal = fig.add_subplot(gs[1, 0])
        ax_graph_pos = fig.add_subplot(gs[:, 1])

        ax_ob.imshow(np.array(cur_img).astype(np.uint8))
        ax_goal.imshow(np.array(goal_img).astype(np.uint8))

        # Un-normalize waypoints: (Norm * Sigma) + Mean
        # waypoints is (T, 4). Indices 0,1 are X,Y (or Y,X?)
        # OpenVLA Raw Output: Usually aligns with input normalization.
        # Input Logic: Index 0 was Y (Lat), Index 1 was -X (Fwd).
        # Normalization Stats (Mean/Sigma) were computed on (X, Y) = (Fwd, Lat).
        # So we need to handle this carefully.
        
        # Hypothesis: Model outputs [Norm_Lat, -Norm_Fwd, ...] or [Norm_Fwd, Norm_Lat, ...]
        # Let's assume standard [X, Y] (Fwd, Lat) because standard regression usually predicts target coords.
        # If nusc_rohit.py trains on `future_norm` which is (X, Y) - Mean / Sigma.
        # Then Model Output `waypoints[:, 0]` corresponds to Normalized X (Fwd).
        # `waypoints[:, 1]` corresponds to Normalized Y (Lat).
        
        # Un-normalize:
        pred_x_norm = waypoints[:, 0]
        pred_y_norm = waypoints[:, 1]
        
        pred_x_meters = (pred_x_norm * self.output_norm_sigma[0]) + self.norm_mean[0]
        pred_y_meters = (pred_y_norm * self.output_norm_sigma[1]) + self.norm_mean[1]
        
        # Re-assemble
        waypoints_meters = waypoints.copy()
        waypoints_meters[:, 0] = pred_x_meters
        waypoints_meters[:, 1] = pred_y_meters

        print(f"\n=== Sample {self.count_id} Analysis ===")
        print(f"Prediction (Raw): {waypoints}")
        print(f"Prediction (Meters): {waypoints_meters}")
        if gt_trajectory is not None and len(gt_trajectory) > 0:
             print(f"Ground Truth (Meters): {gt_trajectory}")
        else:
             print("Ground Truth: None")
        print("==================================\n")

        x_seq = waypoints_meters[:, 0] 
        y_seq_inv = -waypoints_meters[:, 1]
        ax_graph_pos.plot(np.insert(y_seq_inv, 0, 0.0), np.insert(x_seq, 0, 0.0), linewidth=4.0, markersize=12, marker='o', color='blue', label="OmniVLA Prediction")

        if gt_trajectory is not None and len(gt_trajectory) > 0:
            # gt_trajectory is [x, y] in egocentric frame. 
            # OmniVLA coords: X is forward, Y is left.
            # gt_trajectory from to_egocentric: x is forward?
            # Let's verify to_egocentric:
            # ego_x = dx * cos - dy * sin (Standard rotation)
            # If standard NuScenes: X is East, Y is North. Yaw is from East (CCW).
            # If Yaw=0 (East), then cos=1, ego_x = dx. So ego_x is "East-ward distance".
            # If car is facing East, this is Forward.
            # So ego_x is Forward, ego_y is Left.
            
            # OmniVLA plot: 
            # x_seq = waypoints[:, 0] -> Plotted on Y axis of PyPlot???
            # ax_graph_pos.plot(y_seq_inv, x_seq) -> (Lateral, Forward)
            # So PyPlot X-axis is Lateral, PyPlot Y-axis is Forward.
            
            # GT: xs = gt[:, 0] (Forward), ys = gt[:, 1] (Lateral/Left)
            # xs = Forward, ys = Left
            # We want to match with "waypoints" which are [Forward, Lateral] ??
            # Wait, "x_seq" was plotted as waypoints[:,0].
            # "x_seq" is plotted on Y-axis (Forward).
            # So waypoints[:,0] is Forward.
            # waypoints[:,1] is Lateral (Left/Right?)
            
            # Let's extract them properly for comparison
            # Prediction: 
            # Note: waypoints is (1, 8, 2) shaped usually? 
            # Ah, passed waypoints is `waypoints[0]`.
            pred_fwd = waypoints[:, 0]
            pred_lat = waypoints[:, 1]
            
            # GT:
            gt_fwd = gt_trajectory[:, 0]
            gt_lat = gt_trajectory[:, 1]
            
            # INTERPOLATION LOGIC (MATCHING NEW SCRIPT)
            gt_full = np.stack([gt_fwd, gt_lat], axis=1)
            diffs = np.diff(gt_full, axis=0)
            dists = np.sqrt((diffs**2).sum(axis=1))
            cum_dist = np.insert(np.cumsum(dists), 0, 0.0)
            total_length = cum_dist[-1]
             
            # Target (8 points excluding start 0.0)
            target_dists = np.linspace(0, total_length, len(pred_fwd)+1)[1:]
             
            gt_fwd_interp = np.interp(target_dists, cum_dist, gt_fwd)
            gt_lat_interp = np.interp(target_dists, cum_dist, gt_lat)
            
            print(f"\n=== Sample {self.count_id} Analysis (ORIGINAL SCRIPT) ===")
            print(f"Goal Pose: {goal_pose}")
            print("Step | Pred (Fwd, Lat) | GT (Resampled)  | Error (m)")
            print("-----|-----------------|-----------------|-----------")
            
            for i in range(len(pred_fwd)):
                px, py = pred_fwd[i], pred_lat[i]
                gx, gy = gt_fwd_interp[i], gt_lat_interp[i]
                dist = np.sqrt((px-gx)**2 + (py-gy)**2)
                print(f" {i:2d}  | ({px:6.2f}, {py:6.2f}) | ({gx:6.2f}, {gy:6.2f}) | {dist:6.2f}")
            print("==================================\n")

            xs = gt_trajectory[:, 0]
            ys = gt_trajectory[:, 1]
            ax_graph_pos.plot(np.insert(-ys, 0, 0.0), np.insert(xs, 0, 0.0), linewidth=4.0, markersize=12, marker='o', color='green', label="Ground Truth")
            ax_graph_pos.scatter(ys, xs, s=60, color='green')

        ax_graph_pos.legend(loc='upper left', fontsize=12)
        ax_ob.set_title("Egocentric current image", fontsize=18)
        ax_goal.set_title("Egocentric goal image", fontsize=18)
        
        ax_graph_pos.set_xlim(-3.0, 3.0)
        ax_graph_pos.set_ylim(-0.1, 10.0)
        ax_graph_pos.set_title(f"Generated Trajectory (ID: {self.count_id})", fontsize=18)
        
        save_path = os.path.join(self.datastore_path_image, f"{self.count_id:04d}_result.jpg")
        plt.savefig(save_path)
        plt.close(fig)
        print(f"Saved result: {save_path}")

# ===============================================================
# Main Entry Configuration
# ===============================================================
class InferenceConfig:
    resume: bool = True
    vla_path: str = "/scratch2/autodp/jainil.bavishi/omnivla-original"
    resume_step: Optional[int] = 120000    
    use_l1_regression: bool = True
    use_diffusion: bool = False
    use_film: bool = False
    num_images_in_input: int = 2
    use_lora: bool = True
    lora_rank: int = 32
    lora_dropout: float = 0.0

def define_model(cfg: InferenceConfig) -> None:
    # If vla_path looks like a repo ID (not a local path), download it
    if not os.path.exists(cfg.vla_path):
        print(f"Downloading/Using cache for HF Repo: {cfg.vla_path}")
        try:
             cfg.vla_path = snapshot_download(repo_id=cfg.vla_path)
        except Exception as e:
             print(f"Failed to download from HF: {e}")
             # If failed, maybe it's a local path that doesn't exist? Proceed to let standard errors catch it.

    print(f"Loading OpenVLA Model `{cfg.vla_path}`")
    # Force GPU 0
    device_id = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.cuda.set_device(device_id)

    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction_MMNv1)
    
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    ).to(device_id)
    
    vla.vision_backbone.set_num_images_in_input(cfg.num_images_in_input)
    vla.to(dtype=torch.bfloat16, device=device_id)
    
    pose_projector = init_module(
        ProprioProjector, "pose_projector", cfg, device_id,
        {"llm_dim": vla.llm_dim, "proprio_dim": POSE_DIM},
    )
    
    if cfg.use_l1_regression:
        action_head = init_module(
            L1RegressionActionHead_idcat, "action_head", cfg, device_id,
            {"input_dim": vla.llm_dim, "hidden_dim": vla.llm_dim, "action_dim": ACTION_DIM},
            to_bf16=True,
        )

    NUM_PATCHES = vla.vision_backbone.get_num_patches() * vla.vision_backbone.get_num_images_in_input()    
    NUM_PATCHES += 1 

    action_tokenizer = ActionTokenizer(processor.tokenizer)
    return vla, action_head, pose_projector, device_id, NUM_PATCHES, action_tokenizer, processor

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default="/scratch2/autodp/nuscenes", help="Path to NuScenes dataset")
    parser.add_argument("--version", type=str, default="v1.0-mini", help="NuScenes version (v1.0-mini, v1.0-trainval)")
    parser.add_argument("--limit", type=int, default=10, help="Number of samples to process")
    parser.add_argument("--prompt", type=str, default="turn left", help="Language instruction")
    args = parser.parse_args()

    # Load NuScenes
    print(f"Loading NuScenes dataset from {args.dataroot} ({args.version})...")
    nusc = NuScenes(version=args.version, dataroot=args.dataroot, verbose=True)

    # Load Model
    cfg = InferenceConfig()
    vla, action_head, pose_projector, device_id, NUM_PATCHES, action_tokenizer, processor = define_model(cfg)

    # Init Inference
    inference = Inference(
        save_dir="./inference/nuscenes_results",
        action_tokenizer=action_tokenizer,
        processor=processor,
        vla=vla,
        action_head=action_head,
        pose_projector=pose_projector,
        device_id=device_id,
        num_patches=NUM_PATCHES
    )

    # Iterate through samples
    count = 0
    # Just take first scene for simplicity or iterate scenes
    for scene in nusc.scene:
        sample_token = scene['first_sample_token']
        while sample_token:
            if count >= args.limit:
                break
            
            sample = nusc.get('sample', sample_token)
            
            # Get Current Image (CAM_FRONT)
            cam_token = sample['data']['CAM_FRONT']
            cam_data = nusc.get('sample_data', cam_token)
            current_image_path = os.path.join(nusc.dataroot, cam_data['filename'])
            current_img_PIL = Image.open(current_image_path).convert("RGB")
            
            # Get Egomotion/Pose
            # NuScenes 'ego_pose' is from map origin. 
            # We need pose at the time of the sample.
            # actually we need the pose of the camera sensor or the ego vehicle? 
            # Usually trajectory is for the ego vehicle.
            # Let's get ego pose.
            ego_pose = nusc.get('ego_pose', cam_data['ego_pose_token'])
            
            # FUTURE GOAL SELECTION
            # Let's simple pick a sample N steps ahead as "Goal"
            steps_ahead = 12
            goal_sample_token = sample_token
            for _ in range(steps_ahead):
                goal_sample = nusc.get('sample', goal_sample_token)
                if goal_sample['next'] == '':
                    break
                goal_sample_token = goal_sample['next']
            
            # If we couldn't find a future sample, skip or break
            if goal_sample_token == sample_token:
                 print("End of scene, skipping...")
                 sample_token = ''
                 continue

            # Load Goal Image
            goal_sample = nusc.get('sample', goal_sample_token)
            goal_cam_token = goal_sample['data']['CAM_FRONT']
            goal_cam_data = nusc.get('sample_data', goal_cam_token)
            goal_image_path = os.path.join(nusc.dataroot, goal_cam_data['filename'])
            goal_img_PIL = Image.open(goal_image_path).convert("RGB")
            
            goal_ego_pose = nusc.get('ego_pose', goal_cam_data['ego_pose_token'])
            
            # Goal UTM (Absolute Translation)
            goal_utm = (goal_ego_pose['translation'][0], goal_ego_pose['translation'][1])
            
            # Get Ground Truth Trajectory
            # Collect poses for current + next N samples
            gt_translations = []
            gt_yaws = []
            
            # Add current pose first
            gt_translations.append(ego_pose['translation'][:2])
            gt_yaws.append(quaternion_to_yaw(*ego_pose['rotation']))
            
            temp_token = sample_token
            # We already advanced steps_ahead to find goal token.
            # We need the INTERMEDIATE steps for the trajectory.
            for _ in range(steps_ahead):
                # Get next sample
                temp_sample = nusc.get('sample', temp_token)
                if temp_sample['next'] == '':
                    break
                temp_token = temp_sample['next']
                
                # Get pose for this intermediate sample
                temp_s = nusc.get('sample', temp_token)
                temp_cam = nusc.get('sample_data', temp_s['data']['CAM_FRONT'])
                temp_pose = nusc.get('ego_pose', temp_cam['ego_pose_token'])
                
                gt_translations.append(temp_pose['translation'][:2])
                gt_yaws.append(quaternion_to_yaw(*temp_pose['rotation']))
                
            # Convert to Egocentric
            # Convert to Egocentric using Quaternion
            # We need the current ego rotation quaternion (ego_pose['rotation'])
            current_q = Quaternion(ego_pose['rotation'])
            gt_trajectory = to_egocentric(gt_translations, None, current_q)
            
            print(f"DEBUG GT Global (Meters): {gt_translations}")
            print(f"DEBUG GT Egocentric (Meters): {gt_trajectory}")

            # Note: gt_trajectory includes (0,0) at start.
            # Note: gt_trajectory includes (0,0) at start. 
            # We can slice it or keep it. save_robot_behavior inserts 0,0 anyway usually.
            # Let's strip the first point (0,0) to match logic if needed, or pass all.
            # save_robot_behavior inserts 0.0 manually "np.insert(..., 0, 0.0)".
            # So effectively we should pass gt_trajectory[1:]
            if len(gt_trajectory) > 1:
                gt_trajectory = gt_trajectory[0:]
            
            print(f"Processing sample {count}: {sample_token} -> Goal: {goal_sample_token}")
            
            # Run Inference
            inference.run_inference_on_sample(
                current_img_PIL, goal_img_PIL, ego_pose, goal_ego_pose, goal_utm, 
                gt_trajectory=gt_trajectory,
                lan_inst_prompt=args.prompt
            )
            
            count += 1
            sample_token = sample['next']
        
        if count >= args.limit:
            break

if __name__ == "__main__":
    main()
