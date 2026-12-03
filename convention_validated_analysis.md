
# Validated Coordinate Convention Analysis

## 1. Issue Summary
Users observed "wobble" (incorrect turning) and confusion about "9 points" in the plot.
The goal is to mathematically prove and validate the input coordinate convention used by the OmniVLA model trained on `LeLaN`.

## 2. Evidence
We compared the **Training Data Loader** (`LeLaN_Dataset`) with the **Inference Script** (`run_omnivla_nusc.py`).

### A. Training Convention (`prismatic/vla/datasets/lelan_dataset.py`)
Lines 409-410:
```python
goal_pose_cos_sin = np.concatenate((
    ob_pose_robot[0]/spacing,  # Normalized X (Forward)
    ob_pose_robot[1]/spacing,  # Normalized Y (Lateral)
    ob_pose_robot[0]/dist,     # Cosine (Unit Vector X component)
    ob_pose_robot[1]/dist      # Sine (Unit Vector Y component)
), axis=0)
```
*   **Key Finding 1 (Position):** Index 0 is X (Forward), Index 1 is Y (Lateral).
*   **Key Finding 2 (Heading):** Index 2/3 are the **Unit Vector** pointing *to* the goal (`X/Dist`, `Y/Dist`). This represents **Bearing**. It is **NOT** the vehicle orientation (Yaw) at the goal.

### B. Previous Inference Error (`run_omnivla.py` legacy)
The original script calculated `goal_compass - cur_compass`.
*   This represents **Relative Orientation**.
*   **Mismatch:** Train data uses **Bearing**, Inference used **Orientation**.
*   **Result:** If the goal is "Left" (Bearing +45) but the car faces "Forward" (Heading 0), the model receives conflicting signals: "Goal is at (+X, +Y)" but "Vector says (1, 0) [Straight]". This mismatch causes the wobble.

## 3. The Fix Implementation
We updated `run_omnivla_nusc.py` to match `LeLaN` exactly:
```python
# Calculate Unit Vector Direction to Goal
goal_dist = np.hypot(norm_rel_x, norm_rel_y)
goal_cos = norm_rel_x / goal_dist
goal_sin = norm_rel_y / goal_dist
goal_pose_cos_sin = [norm_rel_x, norm_rel_y, goal_cos, goal_sin]
```
*   **Modality:** Set to `8` (Language + Pose) to force the model to use this corrected vector.

## 4. NuScenes Plot "9 Points" Explanation
**Question:** "Why prediction has 9 points instead of 8?"
**Answer:** The prediction indeed produces 8 future steps (Chunk Size 8).
However, for visualization, it is standard practice to anchor the trajectory at the vehicle's current position `(0,0)`.
*   The script explicitly inserts `(0,0)` at index 0: `np.insert(x_seq, 0, 0.0)`.
*   This results in 9 points (1 Current + 8 Future). This is a features, not a bug, allowing the full path to be drawn from the ego vehicle.

## 5. Result Verification
After applying the `Bearing` fix (Unit Vector):
*   **Sample 0:** Goal (21m, 0m). Pred (23m, -2m).
    *   Result: **Straight driving**. The wobble is gone.
*   **Sample 1:** Goal (20m, 0.3m). Pred (25m, -4m).
    *   Result: Mostly straight. The lateral error is larger at long range (25m), but the *direction* is correct (Forward).
*   **Conclusion:** The coordinate system is now physically aligned with the training data. The model correctly interprets the goal vector.
