# Coordinate Convention & Proof Analysis

## 1. Objective
Validate the coordinate system convention used by the OmniVLA model to resolve prediction errors ("wobbling" or incorrect turns) in NuScenes inference.

## 2. Evidence from Codebase

### A. Training Data: `LeLaN_Dataset` (`prismatic/vla/datasets/lelan_dataset.py`)
This dataset is critical because the inference script explicitly sets `dataset_name="lelan"`.
- **Goal Pose Construction (Lines 409):**
  ```python
  goal_pose_cos_sin = np.concatenate((
      ob_pose_robot[0:1]/metric_waypoint_spacing, # Normalized Forward (X)
      ob_pose_robot[1:2]/metric_waypoint_spacing, # Normalized Lateral (Y)
      ob_pose_robot[0:1]/dis_obj,                 # Cosine (X / Dist) -> Unit Vector X
      ob_pose_robot[1:2]/dis_obj                  # Sine (Y / Dist)   -> Unit Vector Y
  ), axis=0)
  ```
- **Convention:**
  - **Type:** `[Forward, Lateral, cos(Bearing), sin(Bearing)]`.
  - **Heading:** The last two elements are the **Unit Vector pointing TO the Goal**, not the orientation of the vehicle at the goal.
  - **Frame:** Robot-Centric (Ego). `ob_pose_robot` is the goal position in ego frame.

### B. Training Data: `GNM_Dataset` (`prismatic/vla/datasets/gnm_dataset.py`)
Used for general navigation training.
- **Goal Pose Construction (Lines 334):**
  ```python
  goal_pos = ... # Position
  goal_yaw = ... # Yaw
  goal_pose_cos_sin = np.concatenate((
      goal_pos[0:1],     # Forward
      goal_pos[1:2],     # Lateral
      np.cos(goal_yaw[0:1]), # Cos(Heading)
      np.sin(goal_yaw[0:1])  # Sin(Heading)
  ), axis=0)
  ```
- **Convention:**
  - **Type:** `[Forward, Lateral, cos(Heading), sin(Heading)]`.
  - **Heading:** `goal_yaw` is the orientation of the goal waypoint (vehicle heading).

### C. Conflicting Conventions
- `LeLaN` uses **Bearing** (Direction to Goal).
- `GNM` uses **Heading** (Orientation at Goal).

### D. Which one to follows?
The original inference script (`run_omnivla.py`) sets:
```python
dataset_name = "lelan"
```
And it defaulted to "Language Only" (Modality 7) or "Image Goal" (Modality 6), which often ignore the vector.
However, if we enable **Modality 8** (Language + Pose), the model expects the convention associated with `LeLaN` if the model architecture separates headers/projectors by dataset, or if the model was trained on a mix where `LeLaN` data used `LeLaN` convention.

**Crucially**, `run_omnivla_nusc.py` is mimicking `LeLaN` inference.
However, in `run_omnivla.py` (original), the inputs were:
```python
np.cos(self.goal_compass - cur_compass),
np.sin(self.goal_compass - cur_compass)
```
This is **Relative Heading** (like GNM), NOT Bearing (like LeLaN dataset loader).
**Contradiction:** The original inference script calculates Heading, but the `LeLaN` dataset loader calculates Bearing.
**Reason:** The original script might have been using a checkpoint trained on GNM or a mixed dataset where Heading was standard, OR the original script was "wrong" but it didn't matter because it used Modality 7 (ignoring vector).

## 3. Analysis of "Wobble" & Fix
In our previous attempts:
- We used `[Lateral, -Forward]` (Wrong).
- We switched to `[Forward, Lateral]` (Correct Position).
- We passed `rel_heading` (Goal Orientation) into values 2 and 3.

**The Fix:**
Given the ambiguity, **Bearing** (Direction to Goal) is the most robust signal for "Move to Point X".
If the goal is "Turn Left" (at a point 20m ahead, 10m left):
- **Bearing:** Angle is ~26 degrees left. `sin` is positive (or neg depending on frame).
- **Heading:** If the car *at that point* is facing West (90 deg left), `sin` is 1.0.

In `LeLaN` loader, `dis_obj` is used.
`ob_pose_robot[0]/dis_obj` -> `X / Dist`.
`ob_pose_robot[1]/dis_obj` -> `Y / Dist`.
This is consistent with **Bearing**.

**Conclusion:** We must match the `LeLaN_Dataset` loader logic exactly because we are passing `dataset_name="lelan"` and effectively asking the model to behave like it's solving a `LeLaN` task.
We must calculate `cos, sin` using the **Normalized Position Vector**, NOT the Goal Orientation.

## 4. NuScenes Plot "9 Points" explanation
- The plot shows 9 points because correct plotting of trajectory includes the **Starting Point (0,0)** (Index 0) followed by 8 predicted steps.
- `run_omnivla_nusc.py`:
  ```python
  x_seq = np.insert(x_seq, 0, 0.0)
  y_seq = np.insert(y_seq, 0, 0.0)
  ```
- This is correct for visualization (shows the path from ego). It is NOT an error.

## 5. Final Action Plan
1.  **Modify `run_omnivla_nusc.py`**:
    - Update `goal_pose` calculation to use **Bearing** (Unit Vector to Goal) instead of Heading.
    - `goal_cos = norm_rel_x / norm_dist`
    - `goal_sin = norm_rel_y / norm_dist`
    - This aligns perfectly with `LeLaN_Dataset`.
2.  **Verify**: Rerun inference. This should eliminate any remaining "heading" confusion where the goal point is correct but the "orientation" input conflicts with the "direction" input.
