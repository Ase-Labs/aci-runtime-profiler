
def test_session_autopilot_ranks_custom_sessions(monkeypatch, tmp_path):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "_custom_path", lambda: tmp_path / "sessions.custom.json")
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
    assert rec["enabled"] is True
    assert rec["recommended_session_id"] == "my_daily_coding"
    assert len(rec["top_recommendations"]) == 3
    assert rec["top_recommendations"][0]["session"]["custom"] is True


def test_session_state_records_recommendation_events(tmp_path):
    from aci.sessions.session_state import WorkloadSessionState
    state = WorkloadSessionState(path=tmp_path / "state.json")
    rec = {
        "recommended_session_id": "coding",
        "confidence": 0.8,
        "top_recommendations": [
            {"session_id": "coding", "score": 0.8, "confidence": 0.8, "reasons": ["code"]}
        ],
    }
    state.record_recommendation(rec, source="test", activated=False)
    data = state.to_dict()
    assert data["events"][-1]["type"] == "workload_session_recommended"
    assert data["analytics"]["coding"]["recommendations"] == 1


def test_timeline_includes_workload_session_events(tmp_path):
    from aci.cockpit.timeline import build_runtime_timeline
    from aci.sessions.session_state import WorkloadSessionState
    state = WorkloadSessionState(path=tmp_path / "state.json")
    state.set_active("coding", source="test")

    class EmptyHealth:
        def to_dict(self):
            return {"history": []}

    timeline = build_runtime_timeline(EmptyHealth(), workload_state=state, limit=20)
    assert any(e["source"] == "workload_session" for e in timeline["events"])


def test_recommendation_returns_top3_for_builtin():
    from aci.sessions.workload_sessions import recommend_workload_session
    rec = recommend_workload_session(prompt="Analysiere diese lange Argumentation Schritt für Schritt", operating_mode="auto", top_k=3)
    assert rec["recommended_session_id"] == "reasoning"
    assert len(rec["top_recommendations"]) == 3
    assert all("score" in item and "reasons" in item for item in rec["top_recommendations"])
