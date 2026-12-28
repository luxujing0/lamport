"""Local safety checks for the Windows capture. No device IDs or user paths."""

from __future__ import annotations

import ctypes
import shutil
import subprocess
import time


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def system():
    # SYSTEM_POWER_STATUS is 12 bytes. MEMORYSTATUSEX begins with two DWORDs
    # followed by seven DWORDLONGs, per the Windows API.
    power = (ctypes.c_ubyte * 12)()
    memory = (ctypes.c_uint64 * 8)()
    memory[0] = ctypes.sizeof(memory)
    lib = ctypes.windll.kernel32
    if not lib.GetSystemPowerStatus(ctypes.byref(power)) or not lib.GlobalMemoryStatusEx(
        ctypes.byref(memory)
    ):
        raise OSError("Power or memory status unavailable")
    return dict(
        ac=int(power[0]),
        total_mb=memory[1] >> 20,
        free_mb=memory[2] >> 20,
        disk_mb=shutil.disk_usage(".").free >> 20,
    )


def snapshot():
    info = system()
    fields = (
        "memory.free",
        "temperature.gpu",
        "clocks.current.graphics",
        "clocks.current.memory",
        "power.draw",
        "utilization.gpu",
        "pcie.link.gen.current",
        "pcie.link.width.current",
    )
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits"],
        text=True,
        timeout=10,
    )
    require(len(text.strip().splitlines()) == 1, "expected one board")
    for name, item in zip(
        ("gpu_free_mb", "deg_c", "core_mhz", "mem_mhz", "watts", "busy", "pcie_gen", "lanes"),
        text.strip().split(","),
        strict=True,
    ):
        try:
            info[name] = float(item)
        except ValueError:
            if name not in ("watts", "busy", "core_mhz", "mem_mhz"):
                raise
            info[name] = None
    return info


def safe(info):
    require(info["ac"] == 1, "AC power unavailable")
    require(info["deg_c"] < 85, "temperature limit")
    require(info["free_mb"] >= 512 and info["disk_mb"] >= 8192, "system headroom")


def start_ready(info):
    safe(info)
    return (
        info["deg_c"] <= 68
        and info["gpu_free_mb"] >= 5600
        and info["free_mb"] >= 4096
        and info["disk_mb"] >= 10240
    )


def cool(timeout=300):
    end = time.monotonic() + timeout
    while True:
        row = snapshot()
        if start_ready(row):
            return row
        if time.monotonic() >= end:
            raise RuntimeError("GPU, memory or thermal headroom unavailable")
        time.sleep(4)
