import re
import numpy as np
import matplotlib.pyplot as plt
import os

def parse_recon_log(filepath):
    """Parse Recon log with '=== Single Sample Analysis ===' markers"""
    print(f"Parsing Recon log: {filepath}")
    with open(filepath, 'r') as f:
        content = f.read()
    
    preds = []
    gts = []
    
    samples = content.split('=== Single Sample Analysis')
    
    for sample in samples[1:]:
        try:
            pred_match = re.search(r"Predicted Trajectory \(Meters\):\n(\[\[.*?\]\])", sample, re.DOTALL)
            gt_match = re.search(r"Ground Truth Trajectory \(Meters\):\n(\[\[.*?\]\])", sample, re.DOTALL)
            
            if pred_match and gt_match:
                pred_str = pred_match.group(1).replace('[', '').replace(']', '')
                gt_str = gt_match.group(1).replace('[', '').replace(']', '')
                
                pred_arr = np.fromstring(pred_str, sep=' ').reshape(-1, 2)
                gt_arr = np.fromstring(gt_str, sep=' ').reshape(-1, 2)
                
                min_len = min(len(pred_arr), len(gt_arr))
                if min_len > 0:
                    preds.append(pred_arr[:min_len])
                    gts.append(gt_arr[:min_len])
        except Exception as e:
            print(f"Error parsing Recon sample: {e}")
            continue
    
    print(f"Parsed {len(preds)} samples from Recon")
    return preds, gts

def parse_nusc_log(filepath):
    """Parse NuScenes log with '=== Sample N Analysis ===' markers"""
    print(f"Parsing NuScenes log: {filepath}")
    with open(filepath, 'r') as f:
        content = f.read()
    
    preds = []
    gts = []
    
    samples = content.split('=== Sample')
    
    for sample in samples[1:]:
        try:
            # Extract all step data
            step_preds = []
            step_gts = []
            
            lines = sample.split('\n')
            for line in lines:
                # Look for step lines like: "  0  | (  5.28,  -0.10) | (  4.49,  -0.01) |   0.79"
                match = re.match(r'\s+\d+\s+\|\s+\(\s*([-\d.]+),\s*([-\d.]+)\)\s+\|\s+\(\s*([-\d.]+),\s*([-\d.]+)\)', line)
                if match:
                    pred_fwd, pred_lat, gt_fwd, gt_lat = map(float, match.groups())
                    step_preds.append([pred_fwd, pred_lat])
                    step_gts.append([gt_fwd, gt_lat])
            
            if len(step_preds) > 0:
                preds.append(np.array(step_preds))
                gts.append(np.array(step_gts))
        except Exception as e:
            print(f"Error parsing NuScenes sample: {e}")
            continue
    
    print(f"Parsed {len(preds)} samples from NuScenes")
    return preds, gts

def analyze_and_plot(preds, gts, name, color):
    if len(preds) == 0:
        print(f"No data for {name}")
        return None
    
    # Calculate per-waypoint errors
    all_errors = []
    for pred, gt in zip(preds, gts):
        errors = np.linalg.norm(pred - gt, axis=1)
        all_errors.extend(errors)
    
    mae = np.mean(all_errors)
    std = np.std(all_errors)
    print(f"{name} - MAE: {mae:.3f}m, Std: {std:.3f}m, Samples: {len(preds)}")
    
    # Flatten for plotting
    flat_preds = np.vstack(preds)
    flat_gts = np.vstack(gts)
    
    # Create scatter plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Forward distance
    ax1.scatter(flat_gts[:, 0], flat_preds[:, 0], alpha=0.4, s=8, c=color, label=f'{name}')
    max_val = max(flat_gts[:, 0].max(), flat_preds[:, 0].max())
    min_val = min(flat_gts[:, 0].min(), flat_preds[:, 0].min())
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal', alpha=0.7)
    ax1.set_xlabel('Ground Truth Forward (m)', fontsize=12)
    ax1.set_ylabel('Predicted Forward (m)', fontsize=12)
    ax1.set_title('Forward Distance Prediction', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Error distribution
    ax2.hist(all_errors, bins=30, color=color, alpha=0.7, edgecolor='black')
    ax2.axvline(mae, color='red', linestyle='--', linewidth=2, label=f'MAE={mae:.3f}m')
    ax2.set_xlabel('Error (m)', fontsize=12)
    ax2.set_ylabel('Frequency', fontsize=12)
    ax2.set_title('Error Distribution', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3, axis='y')
    
    plt.suptitle(f'{name} Dataset: Trajectory Prediction Analysis (N={len(preds)} trajectories)', 
                fontsize=15, fontweight='bold', y=1.02)
    plt.tight_layout()
    plt.savefig(f'analysis_{name.lower()}_full.png', dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved analysis_{name.lower()}_full.png")
    
    return {'mae': mae, 'std': std, 'n_samples': len(preds)}

# Parse datasets
recon_preds, recon_gts = parse_recon_log('inference/run_new.log')
recon_stats = analyze_and_plot(recon_preds, recon_gts, 'Recon', '#1f77b4')

if os.path.exists('nusc_new_run.log'):
    nusc_preds, nusc_gts = parse_nusc_log('nusc_new_run.log')
    nusc_stats = analyze_and_plot(nusc_preds, nusc_gts, 'NuScenes', '#2ca02c')
else:
    print("Warning: nusc_new_run.log not found")
    nusc_stats = None

# Save stats to file
with open('analysis_stats.txt', 'w') as f:
    if recon_stats:
        f.write(f"Recon: MAE={recon_stats['mae']:.3f}m, Std={recon_stats['std']:.3f}m, N={recon_stats['n_samples']}\n")
    if nusc_stats:
        f.write(f"NuScenes: MAE={nusc_stats['mae']:.3f}m, Std={nusc_stats['std']:.3f}m, N={nusc_stats['n_samples']}\n")

print("\n=== Analysis Complete! ===")
if recon_stats and nusc_stats:
    improvement = ((recon_stats['mae'] - nusc_stats['mae']) / recon_stats['mae']) * 100
    print(f"Cross-dataset comparison:")
    print(f"  Recon (in-domain): {recon_stats['mae']:.3f}m MAE")
    print(f"  NuScenes (out-of-domain): {nusc_stats['mae']:.3f}m MAE")
    if improvement > 0:
        print(f"  Recon performs {improvement:.1f}% better (expected for in-domain)")
    else:
        print(f"  NuScenes performs {abs(improvement):.1f}% better (impressive generalization!)")
