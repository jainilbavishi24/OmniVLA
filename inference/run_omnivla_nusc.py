
# ===============================================================
# OmniVLA Inference (NuScenes Version)
# ===============================================================
# 
# Adapted from run_omnivla.py by Antigravity
# - Loads NuScenes dataset instead of hardcoded images.
# - Applies Decoupled Normalization (Sigma 3.0 / 30.0).
#
# ---------------------------
# Paths and System Setup
# ---------------------------
import sys, os
sys.path.insert(0, '..')

import time, math, json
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

# NuScenes Imports
from nuscenes.nuscenes import NuScenes
from pyquaternion import Quaternion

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

# ===============================================================
# Inference Class
# ===============================================================
class Inference:
    def __init__(self, save_dir, action_tokenizer, processor, nusc_version='v1.0-mini'):
        self.tick_rate = 3
        self.action_tokenizer = action_tokenizer
        self.processor = processor
        self.count_id = 0
        self.datastore_path_image = save_dir
        os.makedirs(self.datastore_path_image, exist_ok=True)
        
        # NuScenes Init
        print("Initializing NuScenes...")
        self.nusc = NuScenes(version=nusc_version, dataroot='/scratch2/autodp/nuscenes', verbose=True)
        
        # Normalization Config (Decoupled Logic)
        self.input_norm_sigma = 3.5
        self.output_norm_sigma = np.array([3.5, 2.5, 1.0, 1.0]) # [Forward, Lateral, Yaw, ...]
        self.norm_mean = np.array([0.0, 0.0, 0.0, 0.0])

    # ----------------------------
    # Static Utility Methods
    # ----------------------------
    @staticmethod
    def calculate_relative_position(x_a, y_a, x_b, y_b):
        return x_b - x_a, y_b - y_a

    @staticmethod
    def rotate_to_local_frame(delta_x, delta_y, heading_a_rad):
        # Angle is counter-clockwise from East.
        # Robot X is Forward, Y is Left.
        # But this math assumes standard Cartesian rotation.
        # Let's verify against logic:
        # If heading is North (pi/2), dx=0, dy=1 (point North).
        # cos(pi/2)=0, sin(pi/2)=1.
        # rel_x = 0*0 + 1*1 = 1 (Forward). Correct.
        rel_x = delta_x * math.cos(heading_a_rad) + delta_y * math.sin(heading_a_rad)
        rel_y = -delta_x * math.sin(heading_a_rad) + delta_y * math.cos(heading_a_rad)
        return rel_x, rel_y

    def _get_ego_pose(self, sample_token):
        sample = self.nusc.get('sample', sample_token)
        lidar_token = sample['data']['LIDAR_TOP']
        lidar_data = self.nusc.get('sample_data', lidar_token)
        ego_pose = self.nusc.get('ego_pose', lidar_data['ego_pose_token'])
        return np.array(ego_pose['translation']), Quaternion(ego_pose['rotation'])

    def _global_to_ego(self, target_translation, ego_translation, ego_rotation):
            trans = np.array(target_translation) - np.array(ego_translation)
            return ego_rotation.inverse.rotate(trans)

    # ----------------------------
    # Main Loop (Iterates NuScenes Scenes)
    # ----------------------------
    def run(self, limit=20, prompt="move forward"):
        # Iterate through scenes
        processed_count = 0
        for scene in self.nusc.scene:
            if processed_count >= limit: break
            
            first_sample_token = scene['first_sample_token']
            sample = self.nusc.get('sample', first_sample_token)
            
            # Simple simulation: Iterate through samples in scene
            while sample['next'] != '':
                if processed_count >= limit: break
                
                # Get relevant data
                cam_token = sample['data']['CAM_FRONT']
                cam_data = self.nusc.get('sample_data', cam_token)
                cam_path = os.path.join(self.nusc.dataroot, cam_data['filename'])
                
                # Create Goal (5 steps ahead) AND extract GT Trajectory
                steps_ahead = 5
                curr_ptr = sample
                future_valid = True
                gt_poses = [] # List of (trans, rot)
                
                # Add current pose
                curr_pose = self._get_ego_pose(curr_ptr['token'])
                gt_poses.append(curr_pose)
                
                for _ in range(steps_ahead):
                    if curr_ptr['next'] == '':
                        future_valid = False
                        break
                    curr_ptr = self.nusc.get('sample', curr_ptr['next'])
                    gt_poses.append(self._get_ego_pose(curr_ptr['token']))
                
                if not future_valid:
                    sample = self.nusc.get('sample', sample['next']) 
                    continue 

                # Process
                start_time = time.time()
                # Pass GT poses for plotting
                self.run_omnivla_step(sample, curr_ptr, cam_path, prompt, gt_poses)
                print(f"[{processed_count}] Processed Sample. Time: {time.time() - start_time:.2f}s")
                
                processed_count += 1
                sample = self.nusc.get('sample', sample['next']) # move to next
                self.count_id += 1
            
            if processed_count >= limit: break


    # ----------------------------
    # OmniVLA Inference Step
    # ----------------------------
    def run_omnivla_step(self, sample, goal_sample, image_path, prompt, gt_poses=None):
        # Get Poses
        curr_trans, curr_rot = self._get_ego_pose(sample['token'])
        goal_trans, _ = self._get_ego_pose(goal_sample['token'])
        
        # Calculate Relative Goal (Metric)
        # Using quaternion math directly as it is more robust
        rel_goal = self._global_to_ego(goal_trans, curr_trans, curr_rot)
        relative_x = rel_goal[0] # Forward
        relative_y = rel_goal[1] # Left

        # Normalize Input (Goal Conditioning)
        # Using Input Sigma (3.5)
        norm_rel_x = (relative_x - self.norm_mean[0]) / self.input_norm_sigma
        norm_rel_y = (relative_y - self.norm_mean[1]) / self.input_norm_sigma
        
        # Construct Goal Pose Vector [y, -x, cos, sin] to match working script
        # Note: The working script uses [relative_y / spacing, -relative_x / spacing, ...]
        # This implies standard ordering: 0=Lateral, 1=Forward? 
        # But we are using Decoupled Norm (Sigma).
        # Let's match the working script EXACTLY:
        # Working: goal_pose_loc_norm = [norm_rel_y, -norm_rel_x, cos(heading), sin(heading)]
        
        # Calculate Heading Diff
        # Simple heading diff: Goal Rot - Ego Rot
        # We need the relative yarn.
        # Let's calculate it properly using quaternions
        # (This avoids 0.0 sin/1.0 cos assumption which might be wrong for turns)
        
        goal_q = Quaternion(goal_sample['rotation']) if 'rotation' in goal_sample else Quaternion(axis=[0,0,1], angle=0) # Fallback
        # But wait, run_omnivla_step receives `goal_sample` which is a sample dict
        # We need to get ego pose from it again or passed in?
        # In run_omnivla_step, we did: goal_trans, _ = self._get_ego_pose(goal_sample['token'])
        # The _get_ego_pose returns (trans, rot). Let's use that.
        
        curr_trans, curr_rot = self._get_ego_pose(sample['token'])
        goal_trans, goal_rot = self._get_ego_pose(goal_sample['token'])
        
        # Relative Heading
        # R_rel = R_ego_inv * R_goal
        rel_rot = curr_rot.inverse * goal_rot
        # Get Yaw from Quaternion (approx)
        v_fwd = np.array([1, 0, 0])
        # Calculate Goal Direction Vector (Unit Vector)
        # LeLaN_Dataset uses [X/Dist, Y/Dist] for cos/sin.
        # This represents the Bearing to the Goal Point, not the Goal Orientation.
        goal_dist = np.hypot(norm_rel_x, norm_rel_y)
        goal_cos = norm_rel_x / (goal_dist + 1e-6)
        goal_sin = norm_rel_y / (goal_dist + 1e-6)

        goal_pose_cos_sin = np.array([
            norm_rel_x,          # Index 0: X (Forward)
            norm_rel_y,          # Index 1: Y (Lateral)
            goal_cos,            # Index 2: Cos(Heading) -> Unit Vector X
            goal_sin             # Index 3: Sin(Heading) -> Unit Vector Y
        ])
        
        # Images
        current_image_PIL = Image.open(image_path).convert("RGB")
        goal_cam_token = goal_sample['data']['CAM_FRONT']
        goal_path = os.path.join(self.nusc.dataroot, self.nusc.get('sample_data', goal_cam_token)['filename'])
        goal_image_PIL = Image.open(goal_path).convert("RGB") # Use actual goal image

        # Prepare batch
        batch = self.data_transformer_omnivla(
            current_image_PIL, prompt, goal_image_PIL, goal_pose_cos_sin, # Using real goal pose
            prompt_builder=PurePromptBuilder,
            action_tokenizer=self.action_tokenizer,
            processor=self.processor
        )

        output_device = next(vla.parameters()).device
        
        # Run forward pass
        actions, modality_id = self.run_forward_pass(
            vla=vla, # Already eval mode
            action_head=action_head,
            noisy_action_projector=None,
            pose_projector=pose_projector,
            batch=batch,
            action_tokenizer=self.action_tokenizer,
            device_id=output_device, 
            use_l1_regression=True,
            use_diffusion=False,
            use_film=False,
            num_patches=NUM_PATCHES,
            compute_diffusion_l1=False,
            num_diffusion_steps_train=None,
            mode="vali", # vali mode
            idrun=self.count_id,
        )

        waypoints = actions.float().cpu().numpy() # [1, 8, 4]

        # ----------------------------------------
        # Decoupled Un-Normalization (The Fix)
        # ----------------------------------------
        pred_x_norm = waypoints[0][:, 0]
        pred_y_norm = waypoints[0][:, 1]
        
        # Apply output sigmas
        pred_x_meters = (pred_x_norm * self.output_norm_sigma[0]) + self.norm_mean[0]
        pred_y_meters = (pred_y_norm * self.output_norm_sigma[1]) + self.norm_mean[1]
        
        # Re-assemble
        waypoints_meters = waypoints[0].copy()
        waypoints_meters[:, 0] = pred_x_meters
        waypoints_meters[:, 1] = pred_y_meters

        if gt_poses is not None:
             # Convert GT Poses to Ego Frame
             # curr_trans, curr_rot = gt_poses[0]
             # We need to convert all subsequent poses to this first pose's frame.
             gt_trajectory = []
             base_trans, base_rot = gt_poses[0]
             inverse_rot = base_rot.inverse
             
             for (trans, _) in gt_poses:
                 # Global to Ego Translation
                 rel_trans = np.array(trans) - np.array(base_trans)
                 # Rotate to Ego
                 ego_trans = inverse_rot.rotate(rel_trans)
                 gt_trajectory.append(ego_trans[:2]) # X, Y
             
             gt_trajectory = np.array(gt_trajectory)
        else:
             gt_trajectory = None

        # Detailed Comparison Log
        print(f"\n=== Sample {self.count_id} Analysis ===")
        print(f"Goal: ({relative_x:.2f}, {relative_y:.2f})")
        print("Step | Pred (Fwd, Lat) | GT (Fwd, Lat) | Error (m)")
        print("-----|-----------------|---------------|-----------")
        
        # Determine strict comparison length (min of pred/gt)
        comp_len = min(len(waypoints_meters), len(gt_trajectory)-1) if gt_trajectory is not None else len(waypoints_meters)
        
        for i in range(comp_len):
            px, py = waypoints_meters[i, 0], waypoints_meters[i, 1]
            if gt_trajectory is not None:
                # gt_trajectory includes (0,0) at index 0. Pred index 0 is first step.
                # So we compare Pred[i] with GT[i+1].
                gx, gy = gt_trajectory[i+1][0], gt_trajectory[i+1][1] if i+1 < len(gt_trajectory) else (0,0)
                dist = np.sqrt((px-gx)**2 + (py-gy)**2)
                print(f" {i:2d}  | ({px:6.2f}, {py:6.2f}) | ({gx:6.2f}, {gy:6.2f}) | {dist:6.2f}")
            else:
                print(f" {i:2d}  | ({px:6.2f}, {py:6.2f}) | ( ---- , ---- ) | ------")
        print("==================================\n")

        # Save behavior
        self.save_robot_behavior(
            current_image_PIL, goal_image_PIL, 
            np.array([relative_x, relative_y]), 
            waypoints_meters, 
            0.0, 0.0, 1.0, modality_id.cpu().numpy(),
            gt_trajectory=gt_trajectory
        )

    # ----------------------------
    # Save Robot Behavior Visualization
    # ----------------------------
    def save_robot_behavior(self, cur_img, goal_img, goal_pose, waypoints,
                            linear_vel, angular_vel, metric_waypoint_spacing, mask_number, gt_trajectory=None):
        fig = plt.figure(figsize=(34, 16), dpi=80)
        gs = fig.add_gridspec(2, 2)
        ax_ob = fig.add_subplot(gs[0, 0])
        ax_goal = fig.add_subplot(gs[1, 0])
        ax_graph_pos = fig.add_subplot(gs[:, 1])

        ax_ob.imshow(np.array(cur_img).astype(np.uint8))
        ax_goal.imshow(np.array(goal_img).astype(np.uint8))

        # Plot Predicted Trajectory
        x_seq = waypoints[:, 0]
        y_seq = waypoints[:, 1] 
        
        # Insert (0,0) Start Point to anchor trajectory to ego vehicle
        x_seq = np.insert(x_seq, 0, 0.0)
        y_seq = np.insert(y_seq, 0, 0.0)

        # Plot Trajectory (Blue)
        # NuScenes/Robot Frame: X is forward (Up), Y is Left.
        # Matplotlib: X is Right, Y is Up.
        # Plot (Y, X) -> (-Lateral, Forward)
        # If Y is Left, then -Y is Right. 
        # Wait, if we want X-axis to be Lateral (Left/Right) and Y-axis to be Forward.
        # Standard Plot: X=Lateral, Y=Forward.
        # If Robot Y is Left. Then +Y should be on Left side of plot (Negative X-axis).
        # So we plot (-y_seq, x_seq).
        ax_graph_pos.plot(-y_seq, x_seq, linewidth=4.0, markersize=12, marker='o', color='blue', label='Predicted')
        
        # Plot Goal (Red Star)
        goal_x = goal_pose[0]
        goal_y = goal_pose[1]
        ax_graph_pos.plot(-goal_y, goal_x, marker='*', color='red', markersize=20, label='Goal')

        ax_ob.set_title("Egocentric current image", fontsize=18)
        ax_goal.set_title("Egocentric goal image", fontsize=18)
        
        ax_graph_pos.set_xlim(-10.0, 10.0) # Meters
        ax_graph_pos.set_ylim(-1.0, 35.0)  # Meters (Increased to 35m to show full GT)
        ax_graph_pos.grid(True)
        # Plot GT (Green)
        if gt_trajectory is not None:
            gt_x = gt_trajectory[:, 0]
            gt_y = gt_trajectory[:, 1]
            # Plot (Lateral, Forward) -> (-Y, X) match
            ax_graph_pos.plot(-gt_y, gt_x, linewidth=4.0, markersize=12, marker='o', color='green', label='Ground Truth')
            
        ax_graph_pos.legend()
                        
        ax_graph_pos.set_title(f"Decoupled Norm (In:3.5, Out:[3.5, 2.5])", fontsize=18)
        
        save_path = os.path.join(self.datastore_path_image, f"{self.count_id}_nusc.jpg")
        plt.savefig(save_path)
        plt.close(fig)

    # ----------------------------
    # Data Transformer for OmniVLA
    # ----------------------------
    def data_transformer_omnivla(self, current_image_PIL, lan_inst, goal_image_PIL, goal_pose_loc_norm,
                                 prompt_builder, action_tokenizer, processor):
        actions = np.random.rand(8, 4)  # dummy actions
        goal_pose_cos_sin = goal_pose_loc_norm

        batch_data = self.transform_datatype(
            lan_inst, actions, goal_pose_cos_sin,
            current_image_PIL, goal_image_PIL,
            prompt_builder=PurePromptBuilder,
            action_tokenizer=action_tokenizer,
            base_tokenizer=processor.tokenizer,
            image_transform=processor.image_processor.apply_transform,
        )

        batch = self.collator_custom(
            instances=[batch_data],
            model_max_length=processor.tokenizer.model_max_length,
            pad_token_id=processor.tokenizer.pad_token_id,
            padding_side="right"
        )
        return batch

    # ----------------------------
    # Custom Collator & Transform (Copied from original)
    # ----------------------------
    def collator_custom(self, instances, model_max_length, pad_token_id, padding_side="right", pixel_values_dtype=torch.float32):
        IGNORE_INDEX = -100
        input_ids = pad_sequence([inst["input_ids"] for inst in instances], batch_first=True, padding_value=pad_token_id)
        labels = pad_sequence([inst["labels"] for inst in instances], batch_first=True, padding_value=IGNORE_INDEX)
        input_ids, labels = input_ids[:, :model_max_length], labels[:, :model_max_length]
        attention_mask = input_ids.ne(pad_token_id)

        pixel_values = [inst["pixel_values_current"] for inst in instances]
        if "dataset_name" in instances[0]:
            dataset_names = [inst["dataset_name"] for inst in instances]
        else:
            dataset_names = None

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
            pixel_values=pixel_values, # removed .to() to keep device neutral here
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            actions=actions,
            goal_pose=goal_pose,
        )
        if dataset_names is not None:
            output["dataset_names"] = dataset_names
        return output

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

        # Tokenize (CPU)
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
            goal_pose=torch.as_tensor(goal_pose_cos_sin),
            img_PIL=current_image_PIL,
            inst=inst_obj,
        )

    # ----------------------------
    # Run Forward Pass
    # ----------------------------
    def run_forward_pass(self, vla, action_head, noisy_action_projector, pose_projector,
                         batch, action_tokenizer, device_id, use_l1_regression, use_diffusion,
                         use_film, num_patches, compute_diffusion_l1=False,
                         num_diffusion_steps_train=None, mode="vali", idrun=0) -> Tuple[torch.Tensor, Dict[str, float]]:

        # Determine modality
        # ID 6: Image Goal Only (Used previously, likely ignored vector)
        # ID 8: Language + Pose Goal (Used in LeLaN dataset). Forces usage of vector.
        # ID 5: Pose + Image (Less common in LeLaN code, but exists).
        
        # Using ID 8 to enforce vector conditioning with Language prompt.
        modality_id = torch.as_tensor([8], dtype=torch.float32) 

        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            output = vla(
                input_ids=batch["input_ids"].to(device_id),
                attention_mask=batch["attention_mask"].to(device_id),
                pixel_values=batch["pixel_values"].to(torch.bfloat16).to(device_id),
                modality_id=modality_id.to(torch.bfloat16).to(device_id),
                labels=batch["labels"].to(device_id),
                output_hidden_states=True,
                proprio=batch["goal_pose"].to(torch.bfloat16).to(device_id).unsqueeze(0), # Add batch dim?
                proprio_projector=pose_projector,
                noisy_actions=None,
                noisy_action_projector=None,
                diffusion_timestep_embeddings=None,
                use_film=use_film,
            )

        # Extract Actions
        last_hidden_states = output.hidden_states[-1]
        text_hidden_states = last_hidden_states[:, num_patches:-1]
        
        # We need to find the action tokens in the prompt.
        # Simplified: We know the last N tokens are actions.
        # Batch size 1
        actions_hidden_states = text_hidden_states[:, -NUM_ACTIONS_CHUNK * ACTION_DIM:]
        actions_hidden_states = actions_hidden_states.reshape(1, NUM_ACTIONS_CHUNK * ACTION_DIM, -1)

        with torch.no_grad():
            predicted_actions = action_head.predict_action(actions_hidden_states, modality_id.to(torch.bfloat16).to(device_id))                                 

        return predicted_actions, modality_id

                
# ===============================================================
# Inference Configuration
# ===============================================================
class InferenceConfig:
    resume: bool = True
    vla_path: str = "/scratch2/autodp/jainil.bavishi/omnivla-original" # CORRECT PATH
    resume_step: Optional[int] = 120000    
    use_l1_regression: bool = True
    use_diffusion: bool = False
    use_film: bool = False
    num_images_in_input: int = 2
    use_lora: bool = True
    lora_rank: int = 32
    lora_dropout: float = 0.0

def define_model(cfg: InferenceConfig) -> None:
    print(f"Loading OpenVLA Model `{cfg.vla_path}`")

    # GPU setup
    device_id = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") # CUDA 0
    torch.cuda.set_device(device_id)
    torch.cuda.empty_cache()

    # Register OpenVLA model to HF Auto Classes
    AutoConfig.register("openvla", OpenVLAConfig)
    AutoImageProcessor.register(OpenVLAConfig, PrismaticImageProcessor)
    AutoProcessor.register(OpenVLAConfig, PrismaticProcessor)
    AutoModelForVision2Seq.register(OpenVLAConfig, OpenVLAForActionPrediction_MMNv1)
    
    # Load processor and VLA
    processor = AutoProcessor.from_pretrained(cfg.vla_path, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        cfg.vla_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_safetensors=True 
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
 
    # Get number of vision patches
    NUM_PATCHES = vla.vision_backbone.get_num_patches() * vla.vision_backbone.get_num_images_in_input()    
    NUM_PATCHES += 1 #for goal pose

    # Create Action Tokenizer
    action_tokenizer = ActionTokenizer(processor.tokenizer)

    return vla, action_head, pose_projector, device_id, NUM_PATCHES, action_tokenizer, processor

# ===============================================================
# Main Entry
# ===============================================================
if __name__ == "__main__":
    # Settings
    PROMPT = "turn left"
    LIMIT = 25
    NUSC_VERSION = "v1.0-mini"
    
    print(f"Running OmniVLA Inference (NuScenes)")
    print(f"Prompt: {PROMPT}, Limit: {LIMIT}")

    # Define models
    cfg = InferenceConfig()
    vla, action_head, pose_projector, device_id, NUM_PATCHES, action_tokenizer, processor = define_model(cfg)

    # Run inference
    inference = Inference(
        save_dir="./inference/nusc_results_original_style",
        action_tokenizer=action_tokenizer,
        processor=processor,
        nusc_version=NUSC_VERSION
    )
    inference.run(limit=LIMIT, prompt=PROMPT)
