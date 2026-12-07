from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from aci.autopilot.controller import AutopilotController
from aci.autopilot.state import AutopilotActionPlan
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware, vram_headroom
from aci.memory.known_combinations import KnownCombinationMemory
from aci.models import ModelObject, RuntimeProfile


def profile() -> RuntimeProfile:
    return RuntimeProfile(id="p", model_id="m", label="Mock", model_path="mock.gguf", llama_server="mock.exe", ctx=16384, ngl=28, batch=512, ubatch=128)


def sample(status: str):
    return {"status_level": status, "runtime_ready": status == "healthy", "running": status != "idle", "process_returncode": 1 if status == "dead" else None}


class FakeHealthWatch:
    def __init__(self):
        self.history = [sample("healthy")]
        self.started = False
    def start(self, **kwargs):
        self.started = True
        return self.to_dict()
    def to_dict(self):
        return {"history": self.history, "latest": self.history[-1]}
    def sample_now(self):
        return self.history[-1]


class FakeRunner:
    active_profile = profile()
    def status(self):
        return {"running": True, "returncode": None, "active_profile": self.active_profile.to_dict()}
    def stop(self):
        return {"ok": True}
    def start(self, p):
        self.active_profile = p
        return {"ok": True, "profile_id": p.id}


def make_hw(free_mb: int = 15000) -> HardwareProfile:
    h = HardwareProfile(
        os="Windows",
        cpu="Xeon",
        logical_cores=32,
        physical_cores=16,
        ram_total_gb=256,
        ram_available_gb=180,
        gpus=[GPUInfo(0, "RTX", 24576, 24576 - free_mb, free_mb)],
    )
    h.hardware_class = classify_hardware(h)
    h.fingerprint = "hw-sim"
    return h


def make_model(tmp_path: Path, name: str, content: bytes) -> ModelObject:
    f = tmp_path / name
    f.write_bytes(content)
    return ModelObject(
        id=name.replace('.', '_'),
        label=name,
        format="GGUF",
        quantization="Q4_K_M",
        directory=str(tmp_path),
        is_sharded=False,
        start_shard=str(f),
    )


def test_vram_headroom_uses_configurable_thresholds():
    hw = make_hw(free_mb=3000)  # ratio ~0.122
    defaultish = vram_headroom(hw, thresholds={"critical": 0.05, "low": 0.10, "medium": 0.35})
    stricter = vram_headroom(hw, thresholds={"critical": 0.15, "low": 0.25, "medium": 0.35})
    assert defaultish["level"] == "medium"
    assert stricter["level"] == "critical"


def test_action_plan_expires_and_checks_active_profile():
    old = (datetime.now(timezone.utc) - timedelta(seconds=60)).isoformat()
    plan = AutopilotActionPlan(
        state="critical_vram",
        action="switch_to_recovery_profile",
        confidence=0.9,
        severity="critical",
        mode="assist",
        enabled=True,
        requires_restart=True,
        auto_allowed=True,
        can_apply_now=True,
        reason=["test"],
        current_profile={"id": "p"},
        created_at=old,
        plan_ttl_s=5,
    )
    assert plan.is_expired() is True
    assert plan.matches_active_profile("p") is True
    assert plan.matches_active_profile("other") is False


def test_known_combination_similar_match_requires_canary(tmp_path):
    h = make_hw()
    m1 = make_model(tmp_path, "Qwen-72B-Q4_K_M.gguf", b"a" * 1024)
    m2 = make_model(tmp_path, "Qwen-72B-Q4_K_M-copy.gguf", b"b" * 2048)
    fp1 = build_model_fingerprint(m1)
    fp2 = build_model_fingerprint(m2)
    p = RuntimeProfile(id="p72", model_id=m1.id, label="P72", model_path=m1.start_shard, llama_server="llama.exe")
    db = KnownCombinationMemory(tmp_path / "known.json")
    db.record_result(p, fp1, h, "reasoning", "prompt_passed", grade="canary_passed")
    similar = db.get_similar_best(fp2, h, "reasoning", min_grade="canary_passed")
    assert similar is not None
    dirty = db.dirty_check(m2, fp2, h, similar)
    assert dirty.requires_canary is True
    assert dirty.trust_path in {"mini_canary_required", "mini_canary_recommended"}


def test_controller_background_loop_starts_and_stops():
    ctrl = AutopilotController(FakeRunner(), FakeHealthWatch())
    status = ctrl.start("observe")
    assert status["enabled"] is True
    assert status["mode"] == "observe"
    assert status["loop_running"] is True
    stopped = ctrl.stop()
    assert stopped["enabled"] is False
