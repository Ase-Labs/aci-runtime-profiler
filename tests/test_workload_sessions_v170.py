from pathlib import Path


def test_custom_workload_session_roundtrip(monkeypatch, tmp_path):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
    session = ws.upsert_custom_workload_session({
        "id": "my_daily_coding",
        "label": "Mein Coding Alltag",
        "description": "Custom coding defaults.",
        "operating_mode": "coding",
        "default_max_tokens": 512,
        "allow_fast": False,
        "allow_autotune": False,
        "allow_canary": True,
        "notes": ["local custom"],
    })
    assert session["custom"] is True
    loaded = ws.get_workload_session("my_daily_coding")
    assert loaded.default_max_tokens == 512
    assert loaded.source == "custom"
    assert any(s["id"] == "my_daily_coding" for s in ws.list_workload_sessions())
    deleted = ws.delete_custom_workload_session("my_daily_coding")
    assert deleted["deleted"] is True
    assert ws.get_workload_session("my_daily_coding").id == "stable_production"


def test_built_in_sessions_cannot_be_overwritten(monkeypatch, tmp_path):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
    try:
        ws.upsert_custom_workload_session({"id": "reasoning", "label": "Override", "default_max_tokens": 1})
    except ValueError as exc:
        assert "Built-in" in str(exc)
    else:
        raise AssertionError("Expected ValueError")


def test_session_autopilot_recommends_coding_for_code_prompt():
    from aci.sessions.workload_sessions import recommend_workload_session
    rec = recommend_workload_session(prompt="Bitte debugge diesen Python Stacktrace und schreibe Code", operating_mode="auto")
    assert rec["recommended_session_id"] == "coding"
    assert rec["confidence"] >= 0.7


def test_session_autopilot_prefers_saver_under_hot_control():
    from aci.sessions.workload_sessions import recommend_workload_session
    rec = recommend_workload_session(prompt="kurze frage", hot_control_state={"active": True})
    assert rec["recommended_session_id"] == "laptop_saver"


def test_import_export_custom_sessions(monkeypatch, tmp_path):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
    result = ws.import_custom_workload_sessions({"sessions": [{"id": "my_reasoning", "label": "My Reasoning", "operating_mode": "reasoning", "default_max_tokens": 1536}]})
    assert result["imported"] == ["my_reasoning"]
    exported = ws.export_workload_sessions(include_builtins=False, include_custom=True)
    assert exported["sessions"][0]["id"] == "my_reasoning"
