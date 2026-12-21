"""Hardware telemetry and compute budget scheduler for HoudiniLens v2.0.

Detects host CPU, RAM, GPU (NVIDIA, Apple Silicon, AMD/Intel DRM, and Houdini
OpenCL devices), and installed Houdini binaries so agents can route work across
live GUI, Karma XPU/CPU, OpenCL, and warm headless ``hython`` workers without
oversubscribing the artist's machine.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

_CACHE_LOCK = threading.Lock()
_CACHED_PROFILE: Optional[Dict[str, Any]] = None
_CACHED_AT: float = 0.0
_CACHE_TTL_S: float = 30.0


def _run_probe(cmd: List[str], timeout: float = 5.0) -> Optional[str]:
    """Run a lightweight system probe command; return stdout or None."""
    try:
        kwargs: Dict[str, Any] = {
            "capture_output": True,
            "text": True,
            "timeout": timeout,
        }
        if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        proc = subprocess.run(cmd, **kwargs)
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    return None


def _detect_physical_cores(logical_cores: int) -> int:
    sys_name = platform.system().lower()
    if sys_name == "linux":
        try:
            physical_pairs = set()
            phys_id = None
            core_id = None
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    if not line:
                        if phys_id is not None and core_id is not None:
                            physical_pairs.add((phys_id, core_id))
                        phys_id = None
                        core_id = None
                    elif line.startswith("physical id"):
                        phys_id = line.split(":", 1)[1].strip()
                    elif line.startswith("core id"):
                        core_id = line.split(":", 1)[1].strip()
                if phys_id is not None and core_id is not None:
                    physical_pairs.add((phys_id, core_id))
            if physical_pairs:
                return len(physical_pairs)
        except OSError:
            pass
    elif sys_name == "darwin":
        out = _run_probe(["sysctl", "-n", "hw.physicalcpu"])
        if out and out.strip().isdigit():
            return max(1, int(out.strip()))
    elif sys_name == "windows":
        out = _run_probe(["wmic", "cpu", "get", "NumberOfCores", "/value"])
        if out:
            counts = [int(m) for m in re.findall(r"NumberOfCores=(\d+)", out)]
            if counts:
                return max(1, sum(counts))
    return max(1, logical_cores // 2 if logical_cores >= 4 else logical_cores)


def _detect_cpu() -> Dict[str, Any]:
    logical = os.cpu_count() or 1
    physical = _detect_physical_cores(logical)
    load_avg_1m: Optional[float] = None
    if hasattr(os, "getloadavg"):
        try:
            load_avg_1m = round(float(os.getloadavg()[0]), 2)
        except OSError:
            load_avg_1m = None
    return {
        "logical_cores": int(logical),
        "physical_cores": int(physical),
        "architecture": platform.machine() or "unknown",
        "platform": platform.system() or "unknown",
        "platform_release": platform.release() or "",
        "processor": platform.processor() or platform.machine() or "unknown",
        "load_avg_1m": load_avg_1m,
    }


def _detect_memory() -> Dict[str, Optional[int]]:
    total_mb: Optional[int] = None
    available_mb: Optional[int] = None
    sys_name = platform.system().lower()

    if sys_name == "linux":
        try:
            values: Dict[str, int] = {}
            with open("/proc/meminfo", "r", encoding="utf-8", errors="ignore") as handle:
                for line in handle:
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():
                        values[parts[0].rstrip(":")] = int(parts[1])
            if "MemTotal" in values:
                total_mb = values["MemTotal"] // 1024
            if "MemAvailable" in values:
                available_mb = values["MemAvailable"] // 1024
            elif "MemFree" in values:
                available_mb = (
                    values.get("MemFree", 0)
                    + values.get("Buffers", 0)
                    + values.get("Cached", 0)
                ) // 1024
        except OSError:
            pass
    elif sys_name == "darwin":
        out = _run_probe(["sysctl", "-n", "hw.memsize"])
        if out and out.strip().isdigit():
            total_mb = int(out.strip()) // (1024 * 1024)
        vm_out = _run_probe(["vm_stat"])
        if vm_out:
            page_size_match = re.search(r"page size of (\d+) bytes", vm_out)
            page_size = int(page_size_match.group(1)) if page_size_match else 4096
            free_pages = 0
            for label in ("Pages free", "Pages inactive", "Pages speculative"):
                m = re.search(rf"{label}:\s+(\d+)\.", vm_out)
                if m:
                    free_pages += int(m.group(1))
            if free_pages > 0:
                available_mb = (free_pages * page_size) // (1024 * 1024)
    elif sys_name == "windows":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                total_mb = int(stat.ullTotalPhys // (1024 * 1024))
                available_mb = int(stat.ullAvailPhys // (1024 * 1024))
        except Exception:
            pass

    return {
        "total_ram_mb": total_mb,
        "available_ram_mb": available_mb,
    }


def _parse_int_mb(text: str) -> Optional[int]:
    cleaned = (text or "").strip()
    if not cleaned or cleaned.lower() in {"n/a", "[not supported]", "unknown"}:
        return None
    m = re.search(r"(\d+(?:\.\d+)?)", cleaned)
    if not m:
        return None
    return int(round(float(m.group(1))))


def _detect_nvidia_gpus() -> List[Dict[str, Any]]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run_probe([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return []
    gpus: List[Dict[str, Any]] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        gpus.append({
            "index": int(parts[0]) if parts[0].isdigit() else len(gpus),
            "name": parts[1],
            "vendor": "nvidia",
            "vram_total_mb": _parse_int_mb(parts[2]),
            "vram_free_mb": _parse_int_mb(parts[3]),
            "driver": parts[4],
        })
    return gpus


def _detect_macos_gpus(total_ram_mb: Optional[int]) -> List[Dict[str, Any]]:
    if platform.system().lower() != "darwin":
        return []
    import json

    out = _run_probe(["system_profiler", "SPDisplaysDataType", "-json"], timeout=8.0)
    if not out:
        return []
    try:
        data = json.loads(out)
    except ValueError:
        return []
    gpus: List[Dict[str, Any]] = []
    for idx, entry in enumerate(data.get("SPDisplaysDataType") or []):
        name = str(entry.get("sppci_model") or entry.get("_name") or "Apple GPU")
        vendor_raw = str(entry.get("spdisplays_vendor") or "").lower()
        name_lower = name.lower()
        if "apple" in vendor_raw or "apple" in name_lower:
            vendor = "apple"
        elif "amd" in vendor_raw or "radeon" in name_lower:
            vendor = "amd"
        elif "intel" in vendor_raw or "intel" in name_lower:
            vendor = "intel"
        elif "nvidia" in vendor_raw or "geforce" in name_lower or "rtx" in name_lower:
            vendor = "nvidia"
        else:
            vendor = vendor_raw or "unknown"

        vram_total_mb: Optional[int] = None
        vram_str = str(entry.get("spdisplays_vram") or entry.get("spdisplays_vram_shared") or "")
        if vram_str:
            mb = _parse_int_mb(vram_str)
            if mb is not None and "gb" in vram_str.lower():
                mb *= 1024
            vram_total_mb = mb
        elif vendor == "apple" and total_ram_mb:
            # Apple Silicon uses unified memory.
            vram_total_mb = int(total_ram_mb)

        gpus.append({
            "index": idx,
            "name": name,
            "vendor": vendor,
            "vram_total_mb": vram_total_mb,
            "vram_free_mb": None,
            "driver": str(entry.get("spdisplays_metal") or ""),
            "unified_memory": vendor == "apple",
        })
    return gpus


def _detect_linux_drm_gpus() -> List[Dict[str, Any]]:
    if platform.system().lower() != "linux":
        return []
    drm_root = "/sys/class/drm"
    if not os.path.isdir(drm_root):
        return []
    vendor_map = {
        "0x10de": "nvidia",
        "0x1002": "amd",
        "0x8086": "intel",
    }
    gpus: List[Dict[str, Any]] = []
    for entry in sorted(os.listdir(drm_root)):
        if not re.match(r"^card\d+$", entry):
            continue
        device_dir = os.path.join(drm_root, entry, "device")
        vendor_path = os.path.join(device_dir, "vendor")
        if not os.path.isfile(vendor_path):
            continue
        try:
            with open(vendor_path, "r", encoding="utf-8") as handle:
                vendor_id = handle.read().strip().lower()
        except OSError:
            continue
        vendor = vendor_map.get(vendor_id, vendor_id)
        vram_total_mb: Optional[int] = None
        vram_path = os.path.join(device_dir, "mem_info_vram_total")
        if os.path.isfile(vram_path):
            try:
                with open(vram_path, "r", encoding="utf-8") as handle:
                    raw = handle.read().strip()
                    if raw.isdigit():
                        vram_total_mb = int(raw) // (1024 * 1024)
            except OSError:
                pass
        gpus.append({
            "index": len(gpus),
            "name": f"{vendor.upper()} GPU ({entry})",
            "vendor": vendor,
            "vram_total_mb": vram_total_mb,
            "vram_free_mb": None,
            "driver": "",
        })
    return gpus


def _detect_hou_opencl(hou_module: Any) -> Dict[str, Any]:
    info: Dict[str, Any] = {"available": False, "devices": []}
    if hou_module is None:
        return info
    try:
        ocl = getattr(hou_module, "opencl", None)
        if ocl is not None and callable(getattr(ocl, "deviceInfo", None)):
            raw = ocl.deviceInfo()
            if isinstance(raw, dict):
                info["available"] = True
                info["devices"].append(raw)
        elif callable(getattr(hou_module, "getenv", None)):
            dev = hou_module.getenv("HOUDINI_OCL_DEVICETYPE")
            num = hou_module.getenv("HOUDINI_OCL_DEVICENUMBER")
            if dev:
                info["env_device_type"] = str(dev)
                info["env_device_number"] = str(num or "")
    except Exception:
        pass
    return info


def _find_binary(name: str, hfs: Optional[str]) -> Optional[str]:
    candidates: List[str] = []
    if hfs:
        bin_dir = os.path.join(hfs, "bin")
        candidates.append(os.path.join(bin_dir, name))
        candidates.append(os.path.join(bin_dir, f"{name}.exe"))
    found = shutil.which(name)
    if found:
        candidates.append(found)
    for cand in candidates:
        if cand and os.path.isfile(cand):
            return os.path.abspath(cand)
    return None


def _detect_houdini_binaries(hou_module: Any = None) -> Dict[str, Optional[str]]:
    hfs = os.environ.get("HFS")
    if not hfs and hou_module is not None:
        try:
            if callable(getattr(hou_module, "expandString", None)):
                expanded = hou_module.expandString("$HFS")
                if expanded and expanded != "$HFS":
                    hfs = expanded
        except Exception:
            pass
    if not hfs:
        # Infer HFS from hython location on PATH if available.
        hython_on_path = shutil.which("hython")
        if hython_on_path:
            bin_dir = os.path.dirname(os.path.abspath(hython_on_path))
            if os.path.basename(bin_dir).lower() == "bin":
                hfs = os.path.dirname(bin_dir)

    return {
        "hfs": os.path.abspath(hfs) if hfs and os.path.isdir(hfs) else None,
        "hython": _find_binary("hython", hfs),
        "husk": _find_binary("husk", hfs),
        "hoiiotool": _find_binary("hoiiotool", hfs),
        "hbatch": _find_binary("hbatch", hfs),
    }


def detect_hardware_profile(
    hou_module: Any = None,
    refresh: bool = False,
) -> Dict[str, Any]:
    """Return a cached or freshly probed hardware & Houdini binary profile."""
    global _CACHED_PROFILE, _CACHED_AT
    now = time.monotonic()
    with _CACHE_LOCK:
        if (
            not refresh
            and _CACHED_PROFILE is not None
            and (now - _CACHED_AT) < _CACHE_TTL_S
            and hou_module is None
        ):
            return dict(_CACHED_PROFILE)

    cpu = _detect_cpu()
    mem = _detect_memory()
    gpus = _detect_nvidia_gpus()
    if not gpus:
        gpus = _detect_macos_gpus(mem.get("total_ram_mb"))
    if not gpus:
        gpus = _detect_linux_drm_gpus()
    opencl = _detect_hou_opencl(hou_module)
    binaries = _detect_houdini_binaries(hou_module)

    profile: Dict[str, Any] = {
        "cpu": cpu,
        "memory": mem,
        "gpus": gpus,
        "opencl": opencl,
        "houdini_binaries": binaries,
        "detected_at": time.time(),
    }
    profile["budget_gui_active"] = compute_worker_budget(profile, gui_active=True)
    profile["budget_headless_only"] = compute_worker_budget(profile, gui_active=False)

    if hou_module is None:
        with _CACHE_LOCK:
            _CACHED_PROFILE = dict(profile)
            _CACHED_AT = now
    return profile


def compute_worker_budget(profile: Dict[str, Any], gui_active: bool = True) -> Dict[str, Any]:
    """Calculate conservative worker counts, threads/worker, and renderer defaults.

    Reserves CPU cores and RAM for an interactive Houdini GUI when
    ``gui_active=True`` so background workers accelerate throughput without
    making the viewport sluggish or triggering OOM kills.
    """
    cpu = profile.get("cpu") or {}
    mem = profile.get("memory") or {}
    gpus = profile.get("gpus") or []
    opencl = profile.get("opencl") or {}

    logical_cores = max(1, int(cpu.get("logical_cores") or 1))
    physical_cores = max(1, int(cpu.get("physical_cores") or logical_cores))
    available_ram_mb = mem.get("available_ram_mb")
    total_ram_mb = mem.get("total_ram_mb")
    usable_ram_mb = available_ram_mb if available_ram_mb is not None else total_ram_mb

    # Reserve headroom for interactive Houdini GUI + OS.
    reserved_cores = 2 if (gui_active and logical_cores >= 6) else (1 if (gui_active and logical_cores >= 3) else 0)
    schedulable_cores = max(1, logical_cores - reserved_cores)

    # Target ~4 threads per hython worker on big boxes, scaling cleanly on smaller ones.
    if schedulable_cores <= 2:
        cpu_worker_cap = 1
    elif schedulable_cores <= 6:
        cpu_worker_cap = 2
    elif schedulable_cores <= 12:
        cpu_worker_cap = 3
    else:
        cpu_worker_cap = min(8, max(2, physical_cores // 3))

    # Each headless hython worker typically reserves ~2.5–3 GB RAM once cooking begins.
    per_worker_ram_mb = 3072
    if usable_ram_mb is not None:
        ram_headroom_mb = 4096 if gui_active else 2048
        ram_for_workers = max(0, int(usable_ram_mb) - ram_headroom_mb)
        ram_worker_cap = max(1, ram_for_workers // per_worker_ram_mb) if ram_for_workers >= 1536 else 0
    else:
        ram_worker_cap = cpu_worker_cap

    recommended_workers = min(cpu_worker_cap, ram_worker_cap)
    # Never leave 0 workers recommended purely due to a tight synthetic RAM figure if total >= 8GB.
    if recommended_workers == 0 and (total_ram_mb is None or total_ram_mb >= 8192):
        recommended_workers = 1

    threads_per_worker = (
        max(1, schedulable_cores // max(1, recommended_workers))
        if recommended_workers > 0
        else schedulable_cores
    )

    # Karma XPU recommendation: NVIDIA GPU >= 6 GB VRAM, or Apple Silicon unified >= 16 GB.
    recommended_karma_engine = "cpu"
    xpu_reason = "no_xpu_capable_gpu_detected"
    supports_opencl = bool(opencl.get("available"))
    for gpu in gpus:
        vendor = str(gpu.get("vendor") or "").lower()
        vram = gpu.get("vram_total_mb")
        if vendor == "nvidia":
            supports_opencl = True
            if vram is None or vram >= 6144:
                recommended_karma_engine = "xpu"
                xpu_reason = f"nvidia_gpu:{gpu.get('name')}"
                break
        elif vendor == "apple":
            supports_opencl = True
            ram_check = total_ram_mb if total_ram_mb is not None else vram
            if ram_check is not None and ram_check >= 16384:
                recommended_karma_engine = "xpu"
                xpu_reason = f"apple_silicon_unified:{ram_check}MB"
                break
        elif vendor == "amd" and (vram is not None and vram >= 6144):
            supports_opencl = True

    return {
        "gui_active": bool(gui_active),
        "schedulable_cores": schedulable_cores,
        "reserved_cores": reserved_cores,
        "recommended_hython_workers": int(recommended_workers),
        "recommended_threads_per_worker": int(threads_per_worker),
        "recommended_karma_engine": recommended_karma_engine,
        "karma_engine_reason": xpu_reason,
        "supports_opencl": supports_opencl,
        "usable_ram_mb": int(usable_ram_mb) if usable_ram_mb is not None else None,
        "estimated_per_worker_ram_mb": per_worker_ram_mb,
    }


__all__ = [
    "detect_hardware_profile",
    "compute_worker_budget",
]
