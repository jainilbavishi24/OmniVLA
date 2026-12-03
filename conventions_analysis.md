
### Coordinate System & Convention Analysis

After analyzing `prismatic/vla/datasets/lelan_dataset.py` (the training data loader) and comparing it with `inference/run_omnivla.py`, I have identified the following:

#### 1. Training Convention (`lelan_dataset.py`)
The model was trained with the `LeLaN` dataset (among others). The dataset loader explicitly constructs the `goal_pose` vector and actions as follows:
*   **Frame:** Robot-Centric, Ego-Frame.
*   **Axes:**
    *   **Index 0:** Forward (X).
    *   **Index 1:** Lateral (Y). Verified by `random_flip` logic which negates Index 1 (`nomad_traj_norm[:,1] = -nomad_traj_norm[:,1]`).
*   **Goal Pose Input:** `[X_norm, Y_norm, cos(theta), sin(theta)]`.
    *   `X_norm` = Forward Distance / Scale
    *   `Y_norm` = Lateral Distance / Scale
    *   `cos` = X / Dist
    *   `sin` = Y / Dist

#### 2. Discrepancy with `run_omnivla.py`
The original inference script (`run_omnivla.py`) used a transformation `[relative_y, -relative_x, ...]`. However, critically, it defaulted to `modality_id = 7` (Language Only).
*   **Analysis:** In "Language Only" mode, the `goal_pose` vector is likely **ignored** or masked out by the model's fusion layer. Thus, the weird `[y, -x]` convention in the original script may be legacy or irrelevant code for the default execution path.
*   **Implication:** We should NOT copy the `[y, -x]` convention. We should follow the **Training Convention** (`[Forward, Lateral]`).

#### 3. Prediction Wobble Root Cause
The "wobble" (turning right instead of left, or drifting) likely stems from two factors:
1.  **Modality Mismatch:** Using `Modality 6` (Image Goal) or `7` (Language) might rely entirely on Visual Conditioning. If there is a domain gap (NuScenes vs Training Data Camera Intrinsics/Mounting), the visual features might lead to incorrect actions.
2.  **Vector Ignore:** If we corrected the vector but used a Modality that ignores it, the fix was silent.

#### 4. Solution Strategy
To ensure the model respects the geometric Ground Truth (which matches NuScenes features):
1.  **Correct Input Vector:** strict `[Forward, Lateral, cos, sin]` convention matching `LeLaN_Dataset`.
2.  **Force Vector Conditioning:** Use **Modality ID 8** (Language + Pose) or **5** (Image + Pose) to explicitly tell the model to attend to the `goal_pose` vector.
    *   *Note:* `LeLaN` dataset uses ID 7 and 8. ID 8 allows both Language ("move forward") and Pose vector. This is robust.
3.  **Coordinate Alignment:** NuScenes Ego Frame (`CAM_FRONT` or `LIDAR_TOP`) is `X=Forward, Y=Left`. This aligns perfectly with `LeLaN` convention. No swapping/negating needed.

I will now update `run_omnivla_nusc.py` to implement this strictly derived convention.
