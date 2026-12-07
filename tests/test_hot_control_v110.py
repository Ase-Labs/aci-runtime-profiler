from __future__ import annotations

from aci.hotcontrol.hot_control import evaluate_hot_control


def test_hot_control_caps_tokens_on_critical_vram():
    latest = {"status_level": "critical_vram", "vram_level": "critical"}
    plan = evaluate_hot_control(latest, history=[latest], requested_max_tokens=1024, settings={"hot_control": {"critical_vram_max_tokens_cap": 96}}).to_dict()
    assert plan["state"] == "critical_vram"
    assert plan["requires_restart"] is False
    caps = [a for a in plan["actions"] if a["action"] == "cap_max_tokens"]
    assert caps and caps[0]["request_defaults"]["max_tokens"] == 96
    assert any(a["action"] == "pause_autotuning" for a in plan["actions"])


def test_hot_control_low_vram_blocks_fast_without_restart():
    latest = {"status_level": "low_vram", "vram_level": "low"}
    plan = evaluate_hot_control(latest, history=[latest, latest], requested_max_tokens=512, settings={"hot_control": {"low_vram_max_tokens_cap": 192}}).to_dict()
    assert plan["state"] == "low_vram"
    assert plan["requires_restart"] is False
    assert any(a["action"] == "block_fast_mode" for a in plan["actions"])


def test_hot_control_healthy_noop():
    latest = {"status_level": "healthy", "vram_level": "good"}
    plan = evaluate_hot_control(latest, history=[latest], requested_max_tokens=256).to_dict()
    assert plan["state"] == "healthy"
    assert plan["actions"][0]["action"] == "noop"

from aci.watch.healthwatch import summarize_health_window


def test_healthwatch_window_summary_counts_and_duration():
    hist = [
        {"timestamp": "2026-01-01T00:00:00+00:00", "status_level": "low_vram"},
        {"timestamp": "2026-01-01T00:00:10+00:00", "status_level": "healthy"},
        {"timestamp": "2026-01-01T00:00:20+00:00", "status_level": "healthy"},
    ]
    summary = summarize_health_window(hist)
    assert summary["low_vram_count"] == 1
    assert summary["healthy_tail_samples"] == 2
    assert summary["healthy_duration_s"] == 10.0
