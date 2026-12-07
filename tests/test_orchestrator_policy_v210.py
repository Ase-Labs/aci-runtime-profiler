from pathlib import Path

from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator


def test_orchestrator_low_headroom_routes_to_safe_slot(tmp_path: Path):
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    route = orch.route(
        prompt="kurzer schneller chat",
        max_tokens=64,
        operating_mode="fast",
        health_window={"latest_status": "low_vram"},
        hot_control_state={"active": True, "fast_mode_blocked": True},
        top_k=3,
        start_intent=True,
    )
    assert route["ok"] is True
    assert route["selected"]["slot_id"] in {"stable", "recovery"}
    assert route["policy"]["selected_slot_id_after_policy"] in {"stable", "recovery"}
    assert route["policy"]["activation_allowed"] is True


def test_orchestrator_critical_prefers_recovery(tmp_path: Path):
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    route = orch.route(
        prompt="OOM recovery bitte",
        max_tokens=512,
        operating_mode="long_context",
        health_window={"latest_status": "critical_vram"},
        hot_control_state={"active": True, "fast_mode_blocked": True},
        top_k=3,
        start_intent=True,
    )
    assert route["selected"]["slot_id"] == "recovery"
    assert any("Recovery" in r or "recovery" in r for r in route["selected"]["reasons"])


def test_fallback_chain_for_fast_goes_to_stable_recovery(tmp_path: Path):
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    chain = orch.fallback_chain("fast")
    ids = [s["id"] for s in chain["chain"]]
    assert ids[:2] == ["fast", "stable"]
    assert "recovery" in ids


def test_disabled_or_no_start_custom_slot_is_not_selected_for_start(tmp_path: Path):
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    orch.upsert_slot({
        "id": "custom_fast_no_start",
        "label": "Custom Fast No Start",
        "role": "fast",
        "session_id": "fast_chat",
        "priority": 0,
        "allow_start": False,
        "fallback_slot_id": "stable",
    })
    route = orch.route(
        prompt="hi",
        max_tokens=64,
        operating_mode="fast",
        top_k=5,
        start_intent=True,
    )
    assert route["selected"]["slot_id"] != "custom_fast_no_start"
    assert any(r.get("slot_id") == "custom_fast_no_start" and r.get("start_blocked") for r in route["top_routes"])


def test_orchestrator_simulate_returns_policy_report(tmp_path: Path):
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    sim = orch.simulate("low_vram", prompt="kurz", max_tokens=64, operating_mode="fast", start_intent=True)
    assert sim["ok"] is True
    assert sim["route"]["policy"]["enabled"] is True
    assert sim["route"]["selected"]["slot_id"] in {"stable", "recovery"}
