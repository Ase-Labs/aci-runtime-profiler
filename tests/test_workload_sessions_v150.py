
from pathlib import Path

from aci.sessions.session_state import WorkloadSessionState
from aci.sessions.workload_sessions import get_workload_session, session_request_defaults, session_runtime_policy


def test_workload_session_state_persists_active_session(tmp_path):
    path = tmp_path / "workload_session_state.json"
    state = WorkloadSessionState(path=path)
    assert state.active_session_id() == "stable_production"
    state.set_active("coding", source="test")
    reloaded = WorkloadSessionState(path=path)
    assert reloaded.active_session_id() == "coding"
    data = reloaded.to_dict()
    assert data["active_session"]["operating_mode"] == "coding"
    assert data["history"][-1]["active_session_id"] == "coding"


def test_session_defaults_combine_with_hot_control_without_raising_user_cap():
    hot = {
        "active": True,
        "effective_max_tokens": 96,
        "fast_mode_allowed": False,
        "autotuning_allowed": False,
        "canary_allowed": True,
    }
    defaults = session_request_defaults("reasoning", requested_max_tokens=512, hot_defaults=hot)
    assert defaults["effective_max_tokens"] == 96
    assert defaults["operating_mode"] == "reasoning"
    assert defaults["fast_mode_allowed"] is False
    assert defaults["autotuning_allowed"] is False
    assert defaults["canary_allowed"] is True


def test_session_runtime_policy_exposes_gate_status():
    policy = session_runtime_policy("benchmark", {"effective_max_tokens": 128, "fast_mode_allowed": True})
    assert policy["session_id"] == "benchmark"
    assert policy["autotuning_allowed"] is True
    assert policy["canary_allowed"] is True
    assert policy["operating_mode"] == "auto"


def test_unknown_session_falls_back_to_stable():
    session = get_workload_session("does_not_exist")
    assert session.id == "stable_production"
