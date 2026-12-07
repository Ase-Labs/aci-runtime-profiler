from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from aci.hotcontrol.hot_control import evaluate_hot_control
from aci.hotcontrol.service import HotControlService
from aci.hotcontrol.state import HotControlState
from aci.memory.known_combinations import KnownCombinationMemory
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware
from aci.models import ModelObject, RuntimeProfile


def sample(status: str, i: int = 0):
    return {
        "timestamp": (datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=i)).isoformat(),
        "status_level": status,
        "vram_level": "low" if status == "low_vram" else "good",
        "runtime_ready": status == "healthy",
        "running": status != "idle",
        "profile_id": "p",
        "pid": 123,
    }


class FakeHealthWatch:
    def __init__(self, history):
        self.history = history

    def latest(self):
        return self.history[-1]

    def sample_now(self):
        return self.latest()

    def to_dict(self):
        healthy_tail = 0
        for item in reversed(self.history):
            if item["status_level"] == "healthy":
                healthy_tail += 1
            else:
                break
        return {"history": self.history, "latest": self.latest(), "window_summary": {"healthy_tail_samples": healthy_tail}}


class FakeRunner:
    active_profile = RuntimeProfile(id="p", model_id="m", label="P", model_path="m.gguf", llama_server="llama.exe")


def settings():
    return {"hot_control": {"enabled": True, "release_after_healthy_samples": 3, "state_ttl_s": 120, "low_vram_max_tokens_cap": 192}}


def test_governor_service_keeps_state_until_enough_healthy_samples():
    state = HotControlState()
    hw = FakeHealthWatch([sample("low_vram", 0), sample("low_vram", 1)])
    service = HotControlService(state, hw, FakeRunner(), settings_loader=settings)
    first = service.evaluate_and_apply(max_tokens=512)
    assert first["state"]["active"] is True

    hw.history = [sample("low_vram", 0), sample("healthy", 1), sample("healthy", 2)]
    second = service.evaluate_and_apply(max_tokens=512)
    assert second["applied_result"] == "kept_until_healthy_window"
    assert second["state"]["active"] is True

    hw.history = [sample("low_vram", 0), sample("healthy", 1), sample("healthy", 2), sample("healthy", 3)]
    third = service.evaluate_and_apply(max_tokens=512)
    assert third["applied_result"] == "released_after_healthy_samples"
    assert third["state"]["active"] is False


def test_idle_releases_state_without_calling_it_healthy():
    state = HotControlState()
    hw = FakeHealthWatch([sample("low_vram", 0)])
    service = HotControlService(state, hw, FakeRunner(), settings_loader=settings)
    service.evaluate_and_apply(max_tokens=512)
    assert service.state.to_dict()["active"] is True

    hw.history = [sample("idle", 1)]
    result = service.evaluate_and_apply(max_tokens=512)
    assert result["applied_result"] == "released_idle"
    assert result["state"]["active"] is False
    assert result["plan"]["state"] == "idle"


def test_hot_control_request_defaults_refreshes_stale_state():
    state = HotControlState()
    hw = FakeHealthWatch([sample("low_vram", 0)])
    service = HotControlService(state, hw, FakeRunner(), settings_loader=settings)
    defaults = service.request_defaults(512, refresh=True)
    assert defaults["effective_max_tokens"] == 192
    assert defaults["autotuning_allowed"] is False


def make_hw() -> HardwareProfile:
    h = HardwareProfile(os="Windows", cpu="Xeon", logical_cores=32, physical_cores=16, ram_total_gb=256, ram_available_gb=200, gpus=[GPUInfo(0, "RTX", 24576, 12000, 12576)])
    h.hardware_class = classify_hardware(h)
    h.fingerprint = "hw"
    return h


def make_model(tmp_path: Path) -> ModelObject:
    f = tmp_path / "Qwen-7B-Q4_K_M.gguf"
    f.write_bytes(b"x" * 1024)
    return ModelObject(id="qwen", label=f.name, format="GGUF", quantization="Q4_K_M", directory=str(tmp_path), is_sharded=False, start_shard=str(f))


def test_known_combination_ignores_blocked_golden_and_falls_back(tmp_path):
    model = make_model(tmp_path)
    fp = build_model_fingerprint(model)
    hw = make_hw()
    db = KnownCombinationMemory(tmp_path / "known.json")
    bad = RuntimeProfile(id="bad", model_id=model.id, label="Bad", model_path=model.start_shard, llama_server="llama.exe")
    good = RuntimeProfile(id="good", model_id=model.id, label="Good", model_path=model.start_shard, llama_server="llama.exe")
    db.mark_golden(bad, fp, hw, "auto")
    db.block_profile(bad, fp, hw, "auto")
    db.record_result(good, fp, hw, "auto", "success", grade="canary_passed")
    known = db.get_best_known(fp, hw, "auto", min_grade="canary_passed")
    assert known is not None
    assert known["profile"].id == "good"
