from pathlib import Path

from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator


def test_explicit_fast_slot_is_blocked_under_low_headroom(tmp_path: Path):
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    guard = orch.guard_slot_activation(
        "fast",
        signals={"low_headroom": True, "hot_control_fast_blocked": True},
        start_intent=True,
    )
    assert guard["ok"] is False
    assert any("Hot-Control" in b or "low headroom" in b for b in guard["blockers"])


def test_force_slot_overrides_policy_but_not_allow_start(tmp_path: Path):
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    forced = orch.guard_slot_activation(
        "fast",
        signals={"low_headroom": True, "hot_control_fast_blocked": True},
        start_intent=True,
        force=True,
    )
    assert forced["ok"] is True
    assert forced["warnings"]
    orch.upsert_slot({
        "id": "no_start_slot",
        "label": "No Start Slot",
        "role": "fast",
        "session_id": "fast_chat",
        "allow_start": False,
    })
    blocked = orch.guard_slot_activation("no_start_slot", signals={}, start_intent=True, force=True)
    assert blocked["ok"] is False
    assert "allow_start=false" in " ".join(blocked["blockers"])
