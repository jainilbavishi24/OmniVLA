from PIL import Image
import os

gif_path = "inference/output.gif"
frames_dir = "inference/output_frames"

if not os.path.exists(frames_dir):
    os.makedirs(frames_dir)

im = Image.open(gif_path)
print(f"Opening GIF: {gif_path}")
print(f"Saving frames to: {frames_dir}")

count = 0
for i in range(im.n_frames):
    im.seek(i)
    # Save every 5th frame to reduce size/complexity, or use every frame
    # Every 2nd frame is usually good enough for PDF animation
    if i % 2 == 0:
        im.save(f"{frames_dir}/frame_{count}.png")
        count += 1
        
print(f"Frames extracted: {count}")
