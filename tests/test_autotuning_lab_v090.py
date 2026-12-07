from __future__ import annotations

from pathlib import Path

from aci.adaptive.request_analyzer import analyze_request
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware
from aci.lab.autotuning_lab import AutotuningLab, compare_profiles, lab_score
from aci.memory.known_combinations import KnownCombinationMemory
from aci.models import ModelObject, RuntimeProfile


def hw(free: int = 15000) -> HardwareProfile:
    h = HardwareProfile(
        os="Windows",
        cpu="Xeon",
        logical_cores=32,
        physical_cores=16,
        ram_total_gb=256,
        ram_available_gb=180,
        gpus=[GPUInfo(0, "RTX", 24576, 24576 - free, free), GPUInfo(1, "RTX", 24576, 24576 - free, free)],
    )
    h.hardware_class = classify_hardware(h)
    h.fingerprint = "hw-v090"
    return h


def model(tmp_path: Path) -> ModelObject:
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


def base_profile(path: str) -> RuntimeProfile:
    return RuntimeProfile(id="base", model_id="qwen", label="Base", model_path=path, llama_server="llama.exe", ngl=28)


class FakeRunner:
    active_profile = None

    def stop(self):
        return {"ok": True}

    def start(self, profile):
        self.active_profile = profile
        return {"ok": True, "profile_id": profile.id, "pid": 1}

    def status(self):
        return {"running": self.active_profile is not None, "active_profile": self.active_profile.to_dict() if self.active_profile else None}


def test_autotuning_plan_limits_candidates(tmp_path):
    m = model(tmp_path)
    fp = build_model_fingerprint(m)
    req = analyze_request("Schreibe Code", 128, operation_mode="coding")
    lab = AutotuningLab(FakeRunner(), KnownCombinationMemory(tmp_path / "known.json"))
    plan = lab.build_plan(base_profile(m.start_shard), fp, hw(), req, max_profiles=2)
    selected = [c for c in plan.candidates if c.selected_for_test]
    assert len(selected) == 2
    assert plan.canary_max_tokens >= 1


def test_profile_diff_reports_runtime_knob_changes(tmp_path):
    p1 = base_profile(str(tmp_path / "m.gguf"))
    p2 = base_profile(str(tmp_path / "m.gguf"))
    p2.ngl = 32
    p2.tensor_split = "0.9,1.1"
    diff = compare_profiles(p1, p2).to_dict()
    assert "ngl" in diff["changed"]
    assert "tensor_split" in diff["changed"]


def test_lab_score_rewards_ok_benchmark():
    score = lab_score({"score": 50}, {"ok": True, "health": {"ready": True}, "prompt_test": {"tokens_per_second": 5.0}})
    assert score > 90


def test_autotune_run_records_best_profile(tmp_path, monkeypatch):
    m = model(tmp_path)
    fp = build_model_fingerprint(m)
    req = analyze_request("kurzer Canary", 64, operation_mode="reasoning")
    db = KnownCombinationMemory(tmp_path / "known.json")

    def fake_start_and_validate(runner, profile, **kwargs):
        class R:
            def to_dict(self_inner):
                return {
                    "ok": True,
                    "profile_id": profile.id,
                    "reason": "ok",
                    "health": {"ready": True},
                    "prompt_test": {"tokens_per_second": 4.0},
                    "hardware_after": {"gpus": [{"memory_total_mb": 24576, "memory_used_mb": 20000}]},
                }
        return R()

    monkeypatch.setattr("aci.lab.autotuning_lab.start_and_validate", fake_start_and_validate)
    lab = AutotuningLab(FakeRunner(), db)
    result = lab.run(base_profile(m.start_shard), fp, hw(), req, prompt="ok", max_profiles=2, confirm=True)
    assert result.ok is True
    assert result.best_profile is not None
    assert db.to_dict()["combinations"]
