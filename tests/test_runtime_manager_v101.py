from __future__ import annotations

from pathlib import Path

from aci.adaptive.request_analyzer import analyze_request
from aci.cockpit.timeline import build_runtime_timeline
from aci.doctor.runtime_doctor import build_diagnostic_report
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware
from aci.lab.autotuning_lab import AutotuningLab
from aci.memory.known_combinations import KnownCombinationMemory
from aci.models import ModelObject, RuntimeProfile


def _hw() -> HardwareProfile:
    h = HardwareProfile(
        os="Windows",
        cpu="Xeon",
        logical_cores=32,
        physical_cores=16,
        ram_total_gb=256,
        ram_available_gb=180,
        gpus=[GPUInfo(0, "RTX", 24576, 10000, 14576), GPUInfo(1, "RTX", 24576, 10000, 14576)],
    )
    h.hardware_class = classify_hardware(h)
    h.fingerprint = "hw-v101"
    return h


def _model(tmp_path: Path) -> ModelObject:
    f = tmp_path / "Qwen3.5-122B-A10B-Q4_K_M.gguf"
    f.write_bytes(b"0" * 1024)
    return ModelObject(
        id="qwen",
        label="Qwen3.5-122B-A10B-Q4_K_M",
        format="GGUF",
        quantization="Q4_K_M",
        directory=str(tmp_path),
        is_sharded=False,
        start_shard=str(f),
    )


def _profile(path: str, pid: str = "base") -> RuntimeProfile:
    return RuntimeProfile(id=pid, model_id="qwen", label=pid, model_path=path, llama_server="llama.exe", ngl=28)


class FakeRunner:
    def __init__(self):
        self.active_profile = None
        self.stops = 0
        self.starts = []

    def stop(self):
        self.stops += 1
        self.active_profile = None
        return {"ok": True, "stops": self.stops}

    def start(self, profile):
        self.active_profile = profile
        self.starts.append(profile.id)
        return {"ok": True, "profile_id": profile.id, "pid": 1}

    def status(self):
        return {"running": self.active_profile is not None, "active_profile": self.active_profile.to_dict() if self.active_profile else None}


class FakeHealthWatch:
    def latest(self):
        return None
    def to_dict(self):
        return {"history": [], "latest": None}


class FakeAutoReason:
    def status(self):
        return {"controller": {"last_plan": {"created_at": "2026-01-01T00:00:00+00:00", "action": "warn_only", "state": "low_vram", "severity": "warning", "reason": ["reason field works"]}}}


def test_autotune_respects_max_minutes_and_restores_previous(tmp_path, monkeypatch):
    m = _model(tmp_path)
    fp = build_model_fingerprint(m)
    req = analyze_request("canary", 32, operation_mode="reasoning")
    runner = FakeRunner()
    previous = _profile(m.start_shard, "previous")
    runner.active_profile = previous
    db = KnownCombinationMemory(tmp_path / "known.json")

    def fake_start_and_validate(runner, profile, **kwargs):
        class R:
            def to_dict(self_inner):
                return {"ok": True, "profile_id": profile.id, "health": {"ready": True}, "prompt_test": {"tokens_per_second": 3.0}}
        return R()

    times = iter([0, 999999, 999999, 999999])
    monkeypatch.setattr("aci.lab.autotuning_lab.time.monotonic", lambda: next(times, 999999))
    monkeypatch.setattr("aci.lab.autotuning_lab.start_and_validate", fake_start_and_validate)
    lab = AutotuningLab(runner, db)
    result = lab.run(_profile(m.start_shard), fp, _hw(), req, prompt="ok", max_profiles=3, max_minutes=0.001, confirm=True, after_run="restore_previous")
    data = result.to_dict()
    assert data["time_limit_reached"] is True
    assert data["final_runtime_action"] == "restore_previous"
    assert data["rollback_profile"]["id"] == "previous"
    assert any(t.get("result_status") == "skipped_time_limit" for t in data["tested"])


def test_autotune_after_run_keep_best_records_final_action(tmp_path, monkeypatch):
    m = _model(tmp_path)
    fp = build_model_fingerprint(m)
    req = analyze_request("canary", 32, operation_mode="reasoning")
    runner = FakeRunner()

    def fake_start_and_validate(runner, profile, **kwargs):
        class R:
            def to_dict(self_inner):
                return {"ok": True, "profile_id": profile.id, "health": {"ready": True}, "prompt_test": {"tokens_per_second": 5.0}}
        return R()

    monkeypatch.setattr("aci.lab.autotuning_lab.start_and_validate", fake_start_and_validate)
    lab = AutotuningLab(runner, KnownCombinationMemory(tmp_path / "known.json"))
    result = lab.run(_profile(m.start_shard), fp, _hw(), req, prompt="ok", max_profiles=1, confirm=True, after_run="keep_best")
    assert result.ok is True
    assert result.final_runtime_action == "keep_best"
    assert result.final_runtime_result and result.final_runtime_result.get("ok") is True


def test_timeline_accepts_reason_field_not_only_reasons():
    timeline = build_runtime_timeline(FakeHealthWatch(), FakeAutoReason(), limit=1000)
    auto_events = [e for e in timeline["events"] if e["source"] == "autopilot"]
    assert auto_events
    assert "reason field works" in auto_events[-1]["summary"]


def test_diagnostic_report_share_safe_redacts_paths():
    class Runner:
        active_profile = RuntimeProfile(id="p", model_id="m", label="p", model_path="C:\\Models\\secret.gguf", llama_server="D:\\Tools\\llama-server.exe")
        def status(self):
            return {"running": True, "log_file": "D:\\ACI\\logs\\runtime.log", "active_profile": self.active_profile.to_dict()}
    report = build_diagnostic_report(Runner(), FakeHealthWatch(), include_history=False, share_safe=True)
    text = str(report)
    assert "secret.gguf" not in text
    assert "llama-server.exe" not in text
    assert "[redacted" in text
