import imageio.v2 as imageio
import os

folder = "."
files = sorted(
    [f for f in os.listdir(folder) if f.endswith("_ex.jpg")],
    key=lambda x: int(x.split("_")[0])
)

frames = [imageio.imread(f) for f in files]
imageio.mimsave("output.gif", frames, duration=0.1)
