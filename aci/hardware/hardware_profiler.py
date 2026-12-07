from __future__ import annotations

import hashlib
import platform
import shutil
import subprocess
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import psutil


@dataclass
class GPUInfo:
    index: int
    name: str
    memory_total_mb: Optional[int] = None
    memory_used_mb: Optional[int] = None
    memory_free_mb: Optional[int] = None
    utilization_gpu_percent: Optional[int] = None
    compute_capability: Optional[str] = None

    @property
    def pressure(self) -> Optional[float]:
        if not self.memory_total_mb or self.memory_used_mb is None:
            return None
        return round(self.memory_used_mb / max(1, self.memory_total_mb), 4)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["memory_pressure"] = self.pressure
        return data


@dataclass
class HardwareProfile:
    os: str
    cpu: str
    logical_cores: int
    physical_cores: Optional[int]
    ram_total_gb: float
    ram_available_gb: float
    gpus: List[GPUInfo] = field(default_factory=list)
    hardware_class: str = "unknown"
    fingerprint: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "os": self.os,
            "cpu": self.cpu,
            "logical_cores": self.logical_cores,
            "physical_cores": self.physical_cores,
            "ram_total_gb": self.ram_total_gb,
            "ram_available_gb": self.ram_available_gb,
            "gpus": [g.to_dict() for g in self.gpus],
            "hardware_class": self.hardware_class,
            "fingerprint": self.fingerprint,
            "vram_total_mb": [g.memory_total_mb for g in self.gpus],
            "vram_free_mb": [g.memory_free_mb for g in self.gpus],
        }


def read_nvidia_smi() -> List[GPUInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except Exception:
        return []
    if proc.returncode != 0:
        return []

    gpus: List[GPUInfo] = []
    for line in proc.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        try:
            gpus.append(
                GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    memory_total_mb=_int_or_none(parts, 2),
                    memory_used_mb=_int_or_none(parts, 3),
                    memory_free_mb=_int_or_none(parts, 4),
                    utilization_gpu_percent=_int_or_none(parts, 5),
                    compute_capability=parts[6] if len(parts) > 6 and parts[6] else None,
                )
            )
        except ValueError:
            continue
    return gpus


def get_hardware_profile() -> HardwareProfile:
    ram = psutil.virtual_memory()
    gpus = read_nvidia_smi()
    profile = HardwareProfile(
        os=f"{platform.system()} {platform.release()} {platform.version()}",
        cpu=platform.processor() or platform.machine(),
        logical_cores=psutil.cpu_count(logical=True) or 0,
        physical_cores=psutil.cpu_count(logical=False),
        ram_total_gb=round(ram.total / (1024**3), 2),
        ram_available_gb=round(ram.available / (1024**3), 2),
        gpus=gpus,
    )
    profile.hardware_class = classify_hardware(profile)
    profile.fingerprint = hardware_fingerprint(profile)
    return profile


def classify_hardware(profile: HardwareProfile) -> str:
    gpu_count = len(profile.gpus)
    if gpu_count == 0:
        return "cpu_only_high_ram" if profile.ram_total_gb >= 128 else "cpu_only"

    totals = [g.memory_total_mb or 0 for g in profile.gpus]
    min_vram_gb = min(totals) / 1024 if totals else 0
    ram_tag = "high_ram" if profile.ram_total_gb >= 128 else "standard_ram"

    if gpu_count == 1:
        if min_vram_gb >= 48:
            return f"single_gpu_48gb_{ram_tag}"
        if min_vram_gb >= 24:
            return f"single_gpu_24gb_{ram_tag}"
        if min_vram_gb >= 12:
            return f"single_gpu_12gb_{ram_tag}"
        return f"single_gpu_low_vram_{ram_tag}"

    if gpu_count == 2:
        if min_vram_gb >= 48:
            return f"dual_gpu_48gb_{ram_tag}"
        if min_vram_gb >= 24:
            return f"dual_gpu_24gb_{ram_tag}"
        if min_vram_gb >= 12:
            return f"dual_gpu_12gb_{ram_tag}"
        return f"dual_gpu_low_vram_{ram_tag}"

    if min_vram_gb >= 24:
        return f"multi_gpu_24gb_plus_{ram_tag}"
    return f"multi_gpu_mixed_{ram_tag}"


def hardware_fingerprint(profile: HardwareProfile) -> str:
    gpu_part = ";".join(f"{g.name}:{g.memory_total_mb}" for g in profile.gpus)
    raw = f"{profile.os}|{profile.cpu}|{profile.logical_cores}|{profile.ram_total_gb}|{gpu_part}"
    return hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def vram_headroom(profile: HardwareProfile, thresholds: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    free = [g.memory_free_mb for g in profile.gpus if g.memory_free_mb is not None]
    total = [g.memory_total_mb for g in profile.gpus if g.memory_total_mb is not None]
    if not free or not total:
        return {"available": False, "level": "unknown", "min_free_mb": None, "min_free_ratio": None}
    min_free = min(free)
    min_total = min(total)
    ratio = min_free / max(1, min_total)

    # v0.8.0: thresholds are configurable. Keep conservative fallbacks if
    # settings cannot be loaded, so hardware probing remains dependency-light.
    if thresholds is None:
        try:
            from aci.config import load_settings
            ap = load_settings().get("autopilot") or {}
            thresholds = {
                "critical": float(ap.get("critical_vram_free_ratio", 0.08)),
                "low": float(ap.get("low_vram_free_ratio", 0.18)),
                "medium": float(ap.get("medium_vram_free_ratio", 0.35)),
            }
        except Exception:
            thresholds = {"critical": 0.08, "low": 0.18, "medium": 0.35}
    critical = max(0.0, float(thresholds.get("critical", 0.08)))
    low = max(critical, float(thresholds.get("low", 0.18)))
    medium = max(low, float(thresholds.get("medium", 0.35)))
    if ratio < critical:
        level = "critical"
    elif ratio < low:
        level = "low"
    elif ratio < medium:
        level = "medium"
    else:
        level = "good"
    return {"available": True, "level": level, "min_free_mb": min_free, "min_free_ratio": round(ratio, 4), "thresholds": {"critical": critical, "low": low, "medium": medium}}


def _int_or_none(parts: List[str], idx: int) -> Optional[int]:
    if idx >= len(parts) or parts[idx] == "":
        return None
    try:
        return int(float(parts[idx]))
    except ValueError:
        return None
