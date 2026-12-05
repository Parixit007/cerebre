"""Kaggle GPU probe: starts, prints the GPUs, exits (~1 minute). Tells apart 'no free GPU' from other start problems."""
import subprocess

subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv", shell=True, check=False)
print("gpu probe ok", flush=True)
