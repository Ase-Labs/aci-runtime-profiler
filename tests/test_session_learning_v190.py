from aci.models import RuntimeProfile


def _profile():
    return RuntimeProfile(
        id="p1",
        model_id="m1",
        label="Profile 1",
        model_path="C:/models/m.gguf",
    )


def test_session_experience_records_and_builds_matrix(tmp_path, monkeypatch):
    import aci.sessions.session_experience as se
    monkeypatch.setattr(se, "load_settings", lambda: {"workload_sessions": {"session_learning": {"enabled": True, "max_events": 100}}})
    db = se.SessionExperienceDB(path=tmp_path / "session_experience.json")
    db.record("coding", "prompt_passed", {"prompt_test": {"tokens_per_second": 11.5}}, model_id="m1", hardware_fingerprint="hw1", profile=_profile())
    out = db.matrix()
    assert out["ok"] is True
    assert any(r["session_id"] == "coding" and r["model_id"] == "m1" for r in out["rows"])
    hint = db.hint_for("coding", "m1", "hw1")
    assert hint["success_count"] == 1
    assert hint["avg_tokens_per_second"] == 11.5


def test_session_learning_influences_ranking(monkeypatch):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "workload_session_settings", lambda: {
        "session_autopilot_enabled": True,
        "session_autopilot_rank_custom": True,
        "session_learning": {"enabled": True, "ranking_weight": 0.30},
    })
    learning_context = {
        "enabled": True,
        "model_id": "m1",
        "hardware_fingerprint": "hw1",
        "aggregates": {
            "coding|m1|hw1": {"sample_count": 5, "success_count": 5, "failure_count": 0, "warning_count": 0, "quality_score": 0.95},
            "reasoning|m1|hw1": {"sample_count": 5, "success_count": 1, "failure_count": 4, "warning_count": 2, "quality_score": 0.10},
        },
        "session_totals": {},
    }
    rec = ws.recommend_workload_session(prompt="Bitte debugge Python Code", operating_mode="auto", learning_context=learning_context, top_k=3)
    assert rec["settings"]["session_learning_enabled"] is True
    coding = next(x for x in rec["top_recommendations"] if x["session_id"] == "coding")
    assert any("Session Learning" in r for r in coding["reasons"])


def test_session_learning_can_be_disabled(monkeypatch):
    import aci.sessions.workload_sessions as ws
    monkeypatch.setattr(ws, "workload_session_settings", lambda: {
        "session_autopilot_enabled": True,
        "session_learning": {"enabled": False, "ranking_weight": 0.30},
    })
    learning_context = {"enabled": False, "aggregates": {"coding|*|*": {"sample_count": 4, "quality_score": 1.0}}, "session_totals": {}}
    rec = ws.recommend_workload_session(prompt="debug python code", operating_mode="auto", learning_context=learning_context, top_k=3)
    assert rec["settings"]["session_learning_enabled"] is False


def test_api_learning_endpoints_expose_context():
    from aci.api import slot_server as api
    out = api.workload_session_learning(model_id="m1", _admin=True)
    assert out["ok"] is True
    assert "learning_context" in out
    matrix = api.workload_session_experience_matrix(_admin=True)
    assert matrix["ok"] is True
