from __future__ import annotations

from dataclasses import dataclass

from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware
from aci.models import RuntimeProfile
from aci.watch.healthwatch import HealthWatch, classify_watch_status


@dataclass
class FakeHealth:
    ready: bool = True
    tcp_open: bool = True
    elapsed_ms: float = 12.3
    reason: str = "Runtime responded"

    def to_dict(self):
        return {
            "ok": self.ready,
            "ready": self.ready,
            "tcp_open": self.tcp_open,
            "elapsed_ms": self.elapsed_ms,
            "reason": self.reason,
        }


class FakeRunner:
    active_profile = RuntimeProfile(id="p", model_id="m", label="Mock", model_path="mock.gguf", llama_server="mock.exe")

    def status(self):
        return {"running": True, "pid": 1234, "returncode": None}


def fake_hardware():
    hw = HardwareProfile(
        os="Windows",
        cpu="Xeon",
        logical_cores=32,
        physical_cores=16,
        ram_total_gb=256,
        ram_available_gb=180,
        gpus=[
            GPUInfo(0, "RTX", 24576, 12000, 12576, 20),
            GPUInfo(1, "RTX", 24576, 11000, 13576, 30),
        ],
    )
    hw.hardware_class = classify_hardware(hw)
    hw.fingerprint = "fakehw"
    return hw


def test_classify_watch_status():
    assert classify_watch_status(False, False, "unknown", None) == "idle"
    assert classify_watch_status(True, False, "good", None) == "starting_or_unready"
    assert classify_watch_status(True, True, "critical", None) == "critical_vram"
    assert classify_watch_status(True, True, "low", None) == "low_vram"
    assert classify_watch_status(True, True, "good", None) == "healthy"
    assert classify_watch_status(True, True, "good", 1) == "dead"


def test_healthwatch_sample(monkeypatch):
    import aci.watch.healthwatch as hwmod

    monkeypatch.setattr(hwmod, "get_hardware_profile", fake_hardware)
    monkeypatch.setattr(hwmod, "check_runtime_health", lambda profile, timeout_s=1.5: FakeHealth())

    watch = HealthWatch(FakeRunner(), default_interval_s=1.0, max_history=10)
    sample = watch.sample_now()
    assert sample["running"] is True
    assert sample["runtime_ready"] is True
    assert sample["status_level"] == "healthy"
    assert sample["profile_id"] == "p"
    assert sample["min_vram_free_mb"] == 12576
    assert watch.to_dict()["sample_count"] == 1
