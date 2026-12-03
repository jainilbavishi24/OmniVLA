
import numpy as np
from PIL import Image
import os
import glob

def verify_image(filepath):
    print(f"Analyzing {filepath}...")
    try:
        img = Image.open(filepath).convert('RGB')
        arr = np.array(img)
        h, w, c = arr.shape
        
        # Dimensions based on figsize=(34, 16), dpi=80
        # Expected: ~2720 x 1280
        print(f"Dimensions: {w}x{h}")
        
        # Define Regions
        mid_w = w // 2
        mid_h = h // 2
        
        # 1. Check Current Image (Top-Left) vs Goal Image (Bottom-Left)
        # We expect them to be different.
        img_current = arr[0:mid_h, 0:mid_w]
        img_goal = arr[mid_h:h, 0:mid_w]
        
        diff = np.mean(np.abs(img_current.astype(int) - img_goal.astype(int)))
        print(f"Difference score (Current vs Goal): {diff:.2f}")
        
        if diff < 5.0:
            print("WARNING: Current and Goal images look very similar. Did the robot move?")
        else:
            print("PASS: Current and Goal images are distinct.")
            
        # 2. Check Trajectory (Right Half)
        # Look for blue pixels. Standard matplotlib 'blue' is usually (0, 0, 1) in normalized or close to pure blue.
        # Let's search for pixels where Blue is significantly higher than Red and Green.
        img_traj = arr[:, mid_w:w]
        
        # Mask for blue-ish pixels: B > 150 and B > R + 50 and B > G + 50
        blue_mask = (img_traj[:, :, 2] > 150) & \
                    (img_traj[:, :, 2] > img_traj[:, :, 0] + 50) & \
                    (img_traj[:, :, 2] > img_traj[:, :, 1] + 50)
                    
        blue_pixel_count = np.sum(blue_mask)
        print(f"Blue pixel count in trajectory area: {blue_pixel_count}")
        
        if blue_pixel_count > 100:
            print("PASS: Blue trajectory line detected.")
        else:
            print("FAIL: No trajectory detected (no blue pixels found).")
            
        # 3. Check for Labels (Text)
        # We assume black text on white background or similar. 
        # Just checking that the right side isn't empty/white.
        std_dev = np.std(img_traj)
        print(f"Trajectory Area Std Dev: {std_dev:.2f}")
        if std_dev < 5.0:
             print("FAIL: Trajectory area seems empty/uniform.")
        else:
             print("PASS: Trajectory area has content.")

        return True
    except Exception as e:
        print(f"Error analyzing image: {e}")
        return False

def main():
    results_dir = "./inference/nuscenes_results"
    images = sorted(glob.glob(os.path.join(results_dir, "*.jpg")))
    
    if not images:
        print("No images found to verify.")
        return
        
    # Verify first 3 images
    for img_path in images[:3]:
        verify_image(img_path)
        print("-" * 30)

if __name__ == "__main__":
    main()
