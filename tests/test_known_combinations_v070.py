from __future__ import annotations

from pathlib import Path

from aci.adaptive.request_analyzer import analyze_request
from aci.adaptive.runtime_policy import decide_runtime_profile
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import GPUInfo, HardwareProfile, classify_hardware
from aci.memory.known_combinations import KnownCombinationMemory
from aci.models import ModelObject, RuntimeProfile


def hw() -> HardwareProfile:
    h = HardwareProfile(
        os="Windows",
        cpu="Xeon",
        logical_cores=32,
        physical_cores=16,
        ram_total_gb=256,
        ram_available_gb=180,
        gpus=[GPUInfo(0, "RTX", 24576, 9000, 15576), GPUInfo(1, "RTX", 24576, 9000, 15576)],
    )
    h.hardware_class = classify_hardware(h)
    h.fingerprint = "hw-exact"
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


def profile(path: str) -> RuntimeProfile:
    return RuntimeProfile(
        id="qwen_ngl28",
        model_id="qwen",
        label="Qwen stable",
        model_path=path,
        llama_server="llama-server.exe",
        ngl=28,
        tensor_split="0.9,1.1",
    )


def test_known_combination_records_and_returns_best(tmp_path):
    m = model(tmp_path)
    fp = build_model_fingerprint(m)
    p = profile(m.start_shard)
    db = KnownCombinationMemory(tmp_path / "known.json")
    db.record_result(p, fp, hw(), "reasoning", "prompt_passed", {"prompt_test": {"tokens_per_second": 3.0}})
    db.record_result(p, fp, hw(), "reasoning", "prompt_passed", {"prompt_test": {"tokens_per_second": 4.0}})
    best = db.get_best_known(fp, hw(), "reasoning", min_grade="stable_candidate")
    assert best is not None
    assert best["profile"].ngl == 28
    assert best["profile_record"]["grade"] in {"canary_passed", "stable_10min", "stable_candidate"}


def test_dirty_check_fast_start_for_golden_clean(tmp_path):
    m = model(tmp_path)
    fp = build_model_fingerprint(m)
    h = hw()
    p = profile(m.start_shard)
    db = KnownCombinationMemory(tmp_path / "known.json")
    db.mark_golden(p, fp, h, "reasoning")
    best = db.get_best_known(fp, h, "reasoning")
    dirty = db.dirty_check(m, fp, h, best)
    assert dirty.clean is True
    assert dirty.requires_canary is False
    assert dirty.trust_path == "fast_start_golden"


def test_blocked_profile_is_not_returned(tmp_path):
    m = model(tmp_path)
    fp = build_model_fingerprint(m)
    h = hw()
    p = profile(m.start_shard)
    db = KnownCombinationMemory(tmp_path / "known.json")
    db.block_profile(p, fp, h, "reasoning", reason="OOM")
    assert db.get_best_known(fp, h, "reasoning") is None


def test_adaptive_policy_prefers_trusted_known_combination(tmp_path, monkeypatch):
    m = model(tmp_path)
    fp = build_model_fingerprint(m)
    h = hw()
    base = RuntimeProfile(id="base", model_id="qwen", label="Base", model_path=m.start_shard, llama_server="llama-server.exe", ngl=16)
    known_profile = profile(m.start_shard)
    db = KnownCombinationMemory(tmp_path / "known.json")
    db.mark_golden(known_profile, fp, h, "reasoning")
    monkeypatch.setattr("aci.adaptive.runtime_policy.KnownCombinationMemory", lambda: db)
    decision = decide_runtime_profile(base, fp, h, analyze_request("Denke gründlich", 512, operation_mode="reasoning"))
    assert decision.selected_profile.id == "qwen_ngl28"
    assert decision.memory_hint["used_known_combination"] is True
