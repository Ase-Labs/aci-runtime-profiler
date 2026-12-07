from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List, Optional

from aci.benchmark.runtime_health import check_runtime_health
from aci.hardware.hardware_profiler import get_hardware_profile, vram_headroom
from aci.models import RuntimeProfile


@dataclass
class HealthWatchSample:
    timestamp: str
    running: bool
    pid: Optional[int]
    profile_id: Optional[str]
    process_returncode: Optional[int]
    runtime_ready: bool
    tcp_open: Optional[bool]
    elapsed_ms: Optional[float]
    vram_level: str
    min_vram_free_mb: Optional[int]
    min_vram_free_ratio: Optional[float]
    ram_available_gb: Optional[float]
    gpu_memory_used_mb: List[Optional[int]]
    gpu_memory_free_mb: List[Optional[int]]
    gpu_utilization_percent: List[Optional[int]]
    status_level: str
    reason: str
    runtime_health: Optional[Dict[str, Any]] = None
    hardware: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HealthWatch:
    """Small in-process live monitor for the active llama-server runtime.

    It intentionally stores only recent samples in memory. It does not restart or
    change profiles by itself. In ACI terms this is observation first: watch,
    classify, explain. Later adaptive versions may use these samples for policy
    changes.
    """

    def __init__(self, runner: Any, default_interval_s: float = 3.0, max_history: int = 240):
        self.runner = runner
        self.interval_s = max(1.0, float(default_interval_s))
        self.max_history = max(10, int(max_history))
        self._history: Deque[HealthWatchSample] = deque(maxlen=self.max_history)
        self._enabled = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._last_error: Optional[str] = None

    def start(self, interval_s: Optional[float] = None, max_history: Optional[int] = None) -> Dict[str, Any]:
        if interval_s is not None:
            self.interval_s = max(1.0, float(interval_s))
        if max_history is not None:
            self.max_history = max(10, int(max_history))
            with self._lock:
                self._history = deque(list(self._history)[-self.max_history :], maxlen=self.max_history)

        if self._enabled and self._thread and self._thread.is_alive():
            return self.to_dict()

        self._enabled = True
        self._thread = threading.Thread(target=self._run_loop, name="aci-healthwatch", daemon=True)
        self._thread.start()
        return self.to_dict()

    def stop(self) -> Dict[str, Any]:
        self._enabled = False
        return self.to_dict()

    def clear(self) -> Dict[str, Any]:
        with self._lock:
            self._history.clear()
        return self.to_dict()

    def sample_now(self) -> Dict[str, Any]:
        sample = self._sample()
        with self._lock:
            self._history.append(sample)
        return sample.to_dict()

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            if not self._history:
                return None
            return self._history[-1].to_dict()

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            history = [s.to_dict() for s in self._history]
        return {
            "ok": True,
            "enabled": self._enabled,
            "interval_s": self.interval_s,
            "max_history": self.max_history,
            "sample_count": len(history),
            "latest": history[-1] if history else None,
            "history": history,
            "last_error": self._last_error,
            "window_summary": summarize_health_window(history),
        }

    def _run_loop(self) -> None:
        while self._enabled:
            try:
                sample = self._sample()
                with self._lock:
                    self._history.append(sample)
                self._last_error = None
            except Exception as exc:  # defensive: a monitor must not kill the API server
                self._last_error = str(exc)
            time.sleep(self.interval_s)

    def _sample(self) -> HealthWatchSample:
        status = self.runner.status() if hasattr(self.runner, "status") else {}
        active_profile: Optional[RuntimeProfile] = getattr(self.runner, "active_profile", None)
        running = bool(status.get("running", False))
        pid = status.get("pid")
        returncode = status.get("returncode")

        hardware = get_hardware_profile()
        hardware_dict = hardware.to_dict()
        headroom = vram_headroom(hardware)

        health_dict: Optional[Dict[str, Any]] = None
        runtime_ready = False
        tcp_open: Optional[bool] = None
        elapsed_ms: Optional[float] = None
        reason_parts: List[str] = []

        if active_profile and running:
            health = check_runtime_health(active_profile, timeout_s=1.5)
            health_dict = health.to_dict()
            runtime_ready = bool(health.ready)
            tcp_open = bool(health.tcp_open)
            elapsed_ms = health.elapsed_ms
            reason_parts.append(health.reason)
        elif active_profile and not running:
            reason_parts.append("Runner has an active profile but the process is not running")
        else:
            reason_parts.append("No active runtime profile")

        status_level = classify_watch_status(
            running=running,
            runtime_ready=runtime_ready,
            vram_level=str(headroom.get("level", "unknown")),
            returncode=returncode,
        )

        if headroom.get("available"):
            reason_parts.append(f"VRAM headroom: {headroom.get('level')} ({headroom.get('min_free_mb')} MB min free)")
        else:
            reason_parts.append("VRAM headroom unavailable")

        return HealthWatchSample(
            timestamp=datetime.now(timezone.utc).isoformat(),
            running=running,
            pid=pid if isinstance(pid, int) else None,
            profile_id=active_profile.id if active_profile else None,
            process_returncode=returncode if isinstance(returncode, int) else None,
            runtime_ready=runtime_ready,
            tcp_open=tcp_open,
            elapsed_ms=elapsed_ms,
            vram_level=str(headroom.get("level", "unknown")),
            min_vram_free_mb=headroom.get("min_free_mb"),
            min_vram_free_ratio=headroom.get("min_free_ratio"),
            ram_available_gb=hardware.ram_available_gb,
            gpu_memory_used_mb=[g.memory_used_mb for g in hardware.gpus],
            gpu_memory_free_mb=[g.memory_free_mb for g in hardware.gpus],
            gpu_utilization_percent=[g.utilization_gpu_percent for g in hardware.gpus],
            status_level=status_level,
            reason="; ".join(reason_parts),
            runtime_health=health_dict,
            hardware=hardware_dict,
        )


def summarize_health_window(history: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not history:
        return {"sample_count": 0, "healthy_duration_s": 0, "critical_count": 0, "dead_count": 0, "low_vram_count": 0}
    critical_count = sum(1 for s in history if str(s.get("status_level")) == "critical_vram")
    dead_count = sum(1 for s in history if str(s.get("status_level")) == "dead")
    low_count = sum(1 for s in history if str(s.get("status_level")) == "low_vram")
    # Consecutive healthy window ending at latest sample. For stable_10min/stable_1h
    # semantics we require the same active profile and PID; a restart/profile
    # switch resets the window.
    latest_profile = history[-1].get("profile_id")
    latest_pid = history[-1].get("pid")
    healthy_tail = []
    for s in reversed(history):
        if str(s.get("status_level")) != "healthy":
            break
        if s.get("profile_id") != latest_profile or s.get("pid") != latest_pid:
            break
        healthy_tail.append(s)
    healthy_duration_s = 0.0
    if len(healthy_tail) >= 2:
        try:
            latest_ts = datetime.fromisoformat(str(healthy_tail[0].get("timestamp")))
            first_ts = datetime.fromisoformat(str(healthy_tail[-1].get("timestamp")))
            healthy_duration_s = max(0.0, (latest_ts - first_ts).total_seconds())
        except Exception:
            healthy_duration_s = 0.0
    return {
        "sample_count": len(history),
        "healthy_tail_samples": len(healthy_tail),
        "healthy_duration_s": round(healthy_duration_s, 3),
        "critical_count": critical_count,
        "dead_count": dead_count,
        "low_vram_count": low_count,
        "latest_status": history[-1].get("status_level") if history else None,
        "latest_profile_id": latest_profile,
        "latest_pid": latest_pid,
        "stable_10min_ready": healthy_duration_s >= 600,
        "stable_1h_ready": healthy_duration_s >= 3600,
    }


def classify_watch_status(running: bool, runtime_ready: bool, vram_level: str, returncode: Optional[int]) -> str:
    if returncode is not None:
        return "dead"
    if not running:
        return "idle"
    if not runtime_ready:
        return "starting_or_unready"
    if vram_level == "critical":
        return "critical_vram"
    if vram_level == "low":
        return "low_vram"
    return "healthy"
