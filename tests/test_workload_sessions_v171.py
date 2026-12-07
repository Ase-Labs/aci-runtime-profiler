from pathlib import Path


def test_custom_session_validation_normalizes_unknown_mode(monkeypatch, tmp_path):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
    session = ws.upsert_custom_workload_session({
        "id": "typo_mode_session",
        "label": "Typo Mode",
        "operating_mode": "reasnoing",
        "default_max_tokens": 333,
    })
    assert session["operating_mode"] == "auto"
    assert any("Unknown operating_mode" in w for w in session.get("warnings", []))


def test_custom_sessions_can_be_disabled(monkeypatch, tmp_path):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
    monkeypatch.setattr(ws, "load_settings", lambda: {"workload_sessions": {"allow_custom_sessions": False}})
    assert ws.load_custom_workload_sessions() == {}
    try:
        ws.upsert_custom_workload_session({"id": "disabled_session", "label": "Disabled"})
    except ValueError as exc:
        assert "disabled" in str(exc).lower()
    else:
        raise AssertionError("Expected disabled custom session write to fail")


def test_session_autopilot_can_be_disabled(monkeypatch):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "load_settings", lambda: {"workload_sessions": {"session_autopilot_enabled": False}})
    rec = ws.recommend_workload_session(prompt="Bitte schreibe Python Code", operating_mode="auto")
    assert rec["enabled"] is False
    assert rec["recommended_session_id"] is None


def test_workload_state_can_be_memory_only(monkeypatch, tmp_path):
    import aci.sessions.session_state as ss
    monkeypatch.setattr(ss, "load_settings", lambda: {"workload_sessions": {"persist_active_session": False, "default_session": "coding"}})
    path = tmp_path / "workload_session_state.json"
    state = ss.WorkloadSessionState(path=path)
    assert state.active_session_id() == "coding"
    state.set_active("reasoning", source="test")
    assert state.active_session_id() == "reasoning"
    assert not path.exists()


def test_import_replace_repairs_stale_active_session(monkeypatch, tmp_path):
    from aci.api import slot_server as api
    import aci.sessions.workload_sessions as ws
    from aci.sessions.session_state import WorkloadSessionState

    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
    monkeypatch.setattr(api, "custom_sessions_enabled", lambda: True)
    monkeypatch.setattr(api, "is_known_workload_session", ws.is_known_workload_session)
    original_state = api.workload_state
    try:
        api.workload_state = WorkloadSessionState(path=tmp_path / "state.json")
        ws.upsert_custom_workload_session({"id": "old_custom", "label": "Old", "operating_mode": "coding"})
        api.workload_state.set_active("old_custom", source="test")
        req = api.WorkloadImportRequest(sessions=[{"id": "new_custom", "label": "New", "operating_mode": "reasoning"}], replace=True)
        result = api.workload_sessions_import(req, _admin=True)
        assert result["active_session_repaired"] is True
        assert result["state"]["active_session_id"] == "stable_production"
    finally:
        api.workload_state = original_state


def test_ui_contains_custom_session_controls():
    html = Path("ui/Slot.html").read_text(encoding="utf-8")
    assert "populateSessionSelect" in html
    assert "upsertCustomSession" in html
    assert "importSessions" in html
    assert "recommendSession" in html


def test_effective_defaults_omits_preview_when_session_autopilot_disabled(monkeypatch):
    from aci.api import slot_server as api
    monkeypatch.setattr(api, "session_autopilot_enabled", lambda: False)
    defaults = api._effective_request_defaults(session_id="coding", requested_max_tokens=None, apply_session=True)
    assert "session_recommendation" not in defaults
