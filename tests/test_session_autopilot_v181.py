from datetime import datetime, timezone


def test_rank_custom_setting_disables_custom_ranking(monkeypatch, tmp_path):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
    monkeypatch.setattr(ws, "workload_session_settings", lambda: {"session_autopilot_enabled": True, "session_autopilot_rank_custom": False})
    ws.upsert_custom_workload_session({
        "id": "my_daily_coding",
        "label": "Mein Daily Coding",
        "description": "Python Code Debugging Alltag",
        "operating_mode": "coding",
        "default_max_tokens": 512,
        "allow_fast": False,
        "allow_autotune": False,
        "allow_canary": True,
        "notes": ["python", "code", "debugging"],
    })
    rec = ws.recommend_workload_session(prompt="Bitte debugge diesen Python Code", operating_mode="auto", top_k=3)
    assert rec["settings"]["rank_custom"] is False
    assert all(item["session"]["custom"] is False for item in rec["top_recommendations"])


def test_session_events_max_from_settings(monkeypatch, tmp_path):
    import aci.sessions.session_state as ss
    monkeypatch.setattr(ss, "session_events_max", lambda: 50)
    state = ss.WorkloadSessionState(path=tmp_path / "state.json")
    for i in range(80):
        state.record_recommendation({"recommended_session_id": "coding", "confidence": 0.8, "top_recommendations": []}, source=f"test_{i}")
    assert len(state.to_dict()["events"]) == 50


def test_analytics_has_activation_ratio(tmp_path):
    from aci.sessions.session_state import WorkloadSessionState
    state = WorkloadSessionState(path=tmp_path / "state.json")
    state.record_recommendation({"recommended_session_id": "coding", "confidence": 0.8, "top_recommendations": []})
    state.set_active("coding", source="session_autopilot")
    analytics = state.analytics()["coding"]
    assert analytics["recommendations"] == 1
    assert analytics["activations"] == 1
    assert analytics["activation_ratio"] == 1.0


def test_session_autopilot_settings_helpers(monkeypatch):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "workload_session_settings", lambda: {
        "session_autopilot_min_confidence_for_activation": 0.82,
        "session_autopilot_auto_switch_cooldown_s": 123,
        "session_autopilot_auto_switch_mode": "auto_switch_safe",
        "session_events_max": 42,
    })
    assert ws.session_autopilot_min_confidence() == 0.82
    assert ws.session_autopilot_switch_cooldown_s() == 123
    assert ws.session_autopilot_switch_mode() == "auto_switch_safe"
    assert ws.session_events_max() == 50  # bounded minimum


def test_unknown_switch_mode_falls_back_to_recommend(monkeypatch):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "workload_session_settings", lambda: {"session_autopilot_auto_switch_mode": "nonsense"})
    assert ws.session_autopilot_switch_mode() == "recommend"


def test_recommendation_exposes_activation_settings(monkeypatch):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "workload_session_settings", lambda: {
        "session_autopilot_enabled": True,
        "session_autopilot_rank_custom": True,
        "session_autopilot_min_confidence_for_activation": 0.81,
        "session_autopilot_auto_switch_cooldown_s": 222,
        "session_autopilot_auto_switch_mode": "auto_switch_all",
    })
    rec = ws.recommend_workload_session(prompt="debug python code", operating_mode="auto", top_k=2)
    assert rec["settings"]["min_confidence_for_activation"] == 0.81
    assert rec["settings"]["auto_switch_cooldown_s"] == 222
    assert rec["settings"]["auto_switch_mode"] == "auto_switch_all"
