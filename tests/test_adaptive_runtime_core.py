from __future__ import annotations

from aci.adaptive.request_analyzer import analyze_request, estimate_tokens
from aci.adaptive.runtime_policy import decide_runtime_profile
from aci.benchmark.prompt_benchmark import _classify_response, _extract_reasoning_text
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware, vram_headroom
from aci.models import ModelObject, RuntimeProfile
from aci.profiles.profile_registry import choose_profile


def test_request_analyzer_detects_modes():
    assert estimate_tokens("Hallo Welt") >= 1
    assert analyze_request('Gib nur dieses JSON zurück: {"status":"ok"}').mode == "json_strict"
    assert analyze_request("Analysiere diesen Fehler gründlich").mode == "reasoning"


def test_hardware_classifier_dual_24gb_high_ram():
    hw = HardwareProfile(
        os="Windows",
        cpu="Xeon",
        logical_cores=32,
        physical_cores=16,
        ram_total_gb=256,
        ram_available_gb=180,
        gpus=[
            GPUInfo(0, "Quadro RTX 6000", 24576, 12000, 12576),
            GPUInfo(1, "Quadro RTX 6000", 24576, 11000, 13576),
        ],
    )
    assert classify_hardware(hw) == "dual_gpu_24gb_high_ram"
    assert vram_headroom(hw)["level"] == "good"


def test_model_fingerprint_qwen_122b():
    model = ModelObject(
        id="qwen",
        label="Qwen3.5-122B-A10B-Uncensored-HauhauCS-Aggressive-Q4_K_M",
        format="GGUF",
        quantization="Q4_K_M",
        directory="C:/Lokal_Modelle",
        is_sharded=False,
        start_shard="C:/Lokal_Modelle/Qwen3.5-122B-A10B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
    )
    fp = build_model_fingerprint(model)
    assert fp.family == "qwen"
    assert fp.parameter_hint_b == 122
    assert fp.size_class == "ultra_large"


def test_qwen_known_profile_uses_validated_ngl28_split():
    model = ModelObject(
        id="qwen",
        label="Qwen3.5-122B-A10B-Uncensored-HauhauCS-Aggressive-Q4_K_M",
        format="GGUF",
        quantization="Q4_K_M",
        directory="C:/Lokal_Modelle",
        is_sharded=False,
        start_shard="C:/Lokal_Modelle/Qwen3.5-122B-A10B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
    )
    profile = choose_profile(model, {"llama_server_path": "llama-server.exe"}, {"gpus": [{}, {}]})
    assert profile.ngl == 28
    assert profile.tensor_split == "0.9,1.1"
    assert profile.main_gpu == 1


def test_adaptive_policy_returns_ladder_and_selection():
    model = ModelObject(
        id="qwen",
        label="Qwen3.5-122B-A10B-Uncensored-HauhauCS-Aggressive-Q4_K_M",
        format="GGUF",
        quantization="Q4_K_M",
        directory="C:/Lokal_Modelle",
        is_sharded=False,
        start_shard="C:/Lokal_Modelle/Qwen3.5-122B-A10B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf",
    )
    fp = build_model_fingerprint(model)
    hw = HardwareProfile(
        os="Windows",
        cpu="Xeon",
        logical_cores=32,
        physical_cores=16,
        ram_total_gb=256,
        ram_available_gb=180,
        gpus=[GPUInfo(0, "RTX", 24576, 12000, 12576), GPUInfo(1, "RTX", 24576, 11000, 13576)],
    )
    hw.hardware_class = classify_hardware(hw)
    hw.fingerprint = "hw"
    base = RuntimeProfile(id="base", model_id="qwen", label="Base", model_path="x.gguf", llama_server="llama-server.exe", ngl=28)
    req = analyze_request("Antworte direkt: Hallo", 256)
    decision = decide_runtime_profile(base, fp, hw, req)
    assert decision.selected_profile.ngl >= 16
    assert len(decision.ladder) >= 3
    assert len(decision.scores) == len(decision.ladder)


def test_reasoning_only_length_is_detected():
    raw = {"choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "Thinking"}}]}
    assert _extract_reasoning_text(raw) == "Thinking"
    assert _classify_response("", "Thinking", "length") == "reasoning_only_length"
