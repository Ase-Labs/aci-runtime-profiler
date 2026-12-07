from __future__ import annotations

from pathlib import Path


def test_orchestrator_routes_recovery_on_bad_runtime(tmp_path):
    from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator

    orch = RuntimeOrchestrator(path=tmp_path / "orch.json")
    route = orch.route(
        prompt="OOM recovery bitte",
        max_tokens=512,
        operating_mode="auto",
        health_window={"latest_status": "dead"},
        hot_control_state={"active": True},
        top_k=3,
    )
    assert route["ok"] is True
    assert route["selected"]["slot_id"] == "recovery"
    assert route["signals"]["recovery"] is True
    assert any(r["slot_id"] == "recovery" for r in route["top_routes"])


def test_orchestrator_custom_slot_can_win_with_session_recommendation(tmp_path, monkeypatch):
    from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator

    orch = RuntimeOrchestrator(path=tmp_path / "orch.json")
    orch.upsert_slot({
        "id": "daily_coding_slot",
        "label": "Daily Coding Slot",
        "role": "reasoning",
        "session_id": "coding",
        "priority": 5,
        "notes": ["coding python debug"],
    })
    route = orch.route(prompt="Bitte debugge diesen Python Code", max_tokens=512, operating_mode="auto", top_k=5)
    assert route["ok"] is True
    assert any(r["slot_id"] == "daily_coding_slot" for r in route["top_routes"])
    selected_ids = [r["slot_id"] for r in route["top_routes"][:2]]
    assert "daily_coding_slot" in selected_ids


def test_orchestrator_state_upsert_activate_delete(tmp_path):
    from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator

    orch = RuntimeOrchestrator(path=tmp_path / "orch.json")
    saved = orch.upsert_slot({"id": "docs_slot", "label": "Docs Slot", "role": "long_context", "session_id": "long_context"})
    assert saved["ok"] is True
    assert saved["slot"]["id"] == "docs_slot"
    active = orch.activate("docs_slot", source="test")
    assert active["active_slot"]["id"] == "docs_slot"
    deleted = orch.delete_slot("docs_slot")
    assert deleted["deleted"] is True
    assert deleted["active_slot_id"] == "stable"


def test_orchestrator_api_endpoints_basic():
    from aci.api import slot_server as api

    status = api.orchestrator_status(_admin=True)
    assert status["ok"] is True
    assert "active_slot" in status
    route = api.orchestrator_route(api.OrchestratorRouteRequest(prompt="Kurzer Chat", max_tokens=64, operating_mode="fast"), _admin=True)
    assert route["ok"] is True
    assert route["route"]["ok"] is True


def test_ui_has_orchestrator_controls():
    html = (Path(__file__).resolve().parents[1] / "ui" / "Slot.html").read_text(encoding="utf-8")
    assert "/api/orchestrator/route" in html
    assert "Runtime Orchestrator" in html
    assert "orchestratorStartHealth" in html
