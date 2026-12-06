"""Kaggle TPU probe (~3 min): which machine/image did we get, is PyTorch/XLA there, how fast is a bf16 matmul?"""
import glob
import os
import subprocess
import sys
import time


def sh(cmd):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=False)


print("python", sys.version.split()[0], "| image", os.environ.get("KAGGLE_DOCKER_IMAGE", "?"), flush=True)
print("TPU devices:", glob.glob("/dev/accel*") + glob.glob("/dev/vfio/*"), flush=True)
sh("nproc; free -g | head -2; df -h /tmp /kaggle/working | tail -2")
sh("pip list 2>/dev/null | grep -iE '^(torch|torch.xla|jax|jaxlib|libtpu|tensorflow) ' ")
try:
    import torch
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    print("torch", torch.__version__, "torch_xla", torch_xla.__version__, flush=True)
    print("devices:", xr.global_runtime_device_count(), xm.xla_device(), flush=True)
    dev = xm.xla_device()
    a = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    b = torch.randn(8192, 8192, device=dev, dtype=torch.bfloat16)
    c = a @ b; xm.mark_step(); xm.wait_device_ops()
    t0 = time.time()
    for _ in range(20):
        c = (c @ b) * 1e-3
    xm.mark_step(); xm.wait_device_ops()
    dt = time.time() - t0
    print(f"one chip bf16 matmul: {20 * 2 * 8192**3 / dt / 1e12:.1f} TFLOP/s", flush=True)
except Exception as e:
    print("torch_xla check failed:", repr(e), flush=True)
sh("python -c 'import jax; print(jax.devices())' 2>&1 | tail -2")
print("tpu probe done", flush=True)
