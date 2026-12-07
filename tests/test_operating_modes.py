from __future__ import annotations

from fastapi.testclient import TestClient

from aci.adaptive.profile_ladder import build_profile_ladder
from aci.adaptive.request_analyzer import analyze_request
from aci.adaptive.runtime_policy import decide_runtime_profile
from aci.api.slot_server import app
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware
from aci.models import ModelObject, RuntimeProfile
from aci.modes.operating_modes import get_operating_mode, list_operating_modes


def _hw_low_vram() -> HardwareProfile:
    hw = HardwareProfile(
        os="Windows",
        cpu="LaptopCPU",
        logical_cores=8,
        physical_cores=4,
        ram_total_gb=16,
        ram_available_gb=8,
        gpus=[GPUInfo(0, "Laptop GPU", 8192, 6000, 2192)],
    )
    hw.hardware_class = classify_hardware(hw)
    hw.fingerprint = "laptop"
    return hw


def _model_7b() -> ModelObject:
    return ModelObject(
        id="mistral7b",
        label="Mistral-7B-Instruct-Q4_K_M",
        format="GGUF",
        quantization="Q4_K_M",
        directory="C:/Models",
        is_sharded=False,
        start_shard="C:/Models/Mistral-7B-Instruct-Q4_K_M.gguf",
    )


def test_operating_modes_are_listed():
    ids = [m["id"] for m in list_operating_modes()]
    assert "stable" in ids
    assert "laptop_saver" in ids
    assert "recovery" in ids
    assert get_operating_mode("unknown").id == "auto"


def test_request_profile_stores_operating_mode():
    req = analyze_request("Hallo", target_output_tokens=128, operation_mode="laptop_saver")
    assert req.operation_mode == "laptop_saver"
    assert req.mode == "short_answer"


def test_laptop_mode_creates_low_pressure_profile():
    model = _model_7b()
    fp = build_model_fingerprint(model)
    hw = _hw_low_vram()
    base = RuntimeProfile(id="base", model_id=model.id, label="Base", model_path=model.start_shard, ngl=32, ctx=16384)
    req = analyze_request("Hallo", 128, operation_mode="laptop_saver")
    ladder = build_profile_ladder(base, fp, hw, req)
    mode_profile = next(p for p in ladder if p.risk_level == "mode_laptop_saver")
    assert mode_profile.ctx <= 8192
    assert mode_profile.batch <= 128
    assert mode_profile.ubatch <= 32


def test_recovery_mode_selects_conservative_candidate():
    model = _model_7b()
    fp = build_model_fingerprint(model)
    hw = _hw_low_vram()
    base = RuntimeProfile(id="base", model_id=model.id, label="Base", model_path=model.start_shard, ngl=32, ctx=16384)
    req = analyze_request("Hallo", 128, operation_mode="recovery")
    decision = decide_runtime_profile(base, fp, hw, req)
    assert decision.operation_mode == "recovery"
    assert decision.selected_profile.ngl <= 8
    assert decision.selected_profile.batch <= 128


def test_operating_modes_api():
    client = TestClient(app)
    response = client.get("/api/operating-modes")
    assert response.status_code == 200
    ids = [m["id"] for m in response.json()["modes"]]
    assert "fast" in ids
