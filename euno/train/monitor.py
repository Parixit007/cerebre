"""System monitoring for long runs on a fanless MacBook: memory, swap, pressure, thermals."""
from __future__ import annotations

import re
import subprocess

import psutil
import torch


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=2).stdout.strip()
    except Exception:
        return ""


def thermal_state() -> dict:
    """`pmset -g therm` reports a CPU speed limit / warning level once macOS starts throttling."""
    try:
        out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return {}
    d = {}
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", out)
    if m:
        d["cpu_speed_limit"] = int(m.group(1))
    m = re.search(r"thermal warning level.*?(\d+)", out, re.I)
    if m:
        d["thermal_warning"] = int(m.group(1))
    return d


def snapshot() -> dict:
    vm, sw = psutil.virtual_memory(), psutil.swap_memory()
    d = {"rss_GB": round(psutil.Process().memory_info().rss / 1e9, 2), "sys_used_pct": vm.percent,
         "swap_used_GB": round(sw.used / 1e9, 2)}
    if torch.cuda.is_available():
        d["cuda_alloc_GB"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        d["cuda_peak_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
        return d
    if torch.backends.mps.is_available():
        d["mps_alloc_GB"] = round(torch.mps.current_allocated_memory() / 1e9, 2)
        d["mps_driver_GB"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        lvl = _sysctl("kern.memorystatus_vm_pressure_level")  # 1 normal, 2 warning, 4 critical
        if lvl.isdigit():
            d["mem_pressure"] = int(lvl)
        d.update(thermal_state())
    return d
