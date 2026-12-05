"""Kaggle TPU probe: starts, prints the TPU devices, exits (~1 minute)."""
import glob
import subprocess

print("accel devices:", glob.glob("/dev/accel*") + glob.glob("/dev/vfio/*"), flush=True)
subprocess.run("python -c 'import jax; print(jax.devices())' 2>&1 | tail -2", shell=True, check=False)
print("tpu probe ok", flush=True)
