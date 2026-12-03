
import os
import subprocess
try:
    import filelock
    print(f"Filelock version: {filelock.__version__}")
except ImportError:
    print("Installing filelock...")
    subprocess.check_call(["pip", "install", "--upgrade", "filelock"])

try:
    import huggingface_hub
except ImportError:
    print("Installing huggingface_hub...")
    subprocess.check_call(["pip", "install", "--upgrade", "huggingface_hub"])

from huggingface_hub import snapshot_download

repo_id = "NHirose/omnivla-original"
local_dir = "/scratch2/autodp/jainil.bhavishi/omnivla-original"

print(f"Downloading {repo_id} to {local_dir}...")
snapshot_download(repo_id=repo_id, local_dir=local_dir, local_dir_use_symlinks=False)
print("Download complete.")
