from aci.sessions.session_state import WorkloadSessionState
from aci.sessions.workload_sessions import session_request_defaults


def test_missing_max_tokens_uses_session_default_and_keeps_user_intent():
    hot = {"effective_max_tokens": 1024, "fast_mode_allowed": True, "autotuning_allowed": True, "canary_allowed": True}
    defaults = session_request_defaults("reasoning", requested_max_tokens=None, hot_defaults=hot)
    assert defaults["requested_max_tokens"] is None
    assert defaults["resolved_requested_max_tokens"] == 1024
    assert defaults["session_default_max_tokens"] == 1024
    assert defaults["user_max_tokens_provided"] is False
    assert defaults["effective_max_tokens"] == 1024


def test_explicit_lower_max_tokens_is_not_raised_by_session_default():
    hot = {"effective_max_tokens": 1024, "fast_mode_allowed": True, "autotuning_allowed": True, "canary_allowed": True}
    defaults = session_request_defaults("reasoning", requested_max_tokens=32, hot_defaults=hot)
    assert defaults["requested_max_tokens"] == 32
    assert defaults["resolved_requested_max_tokens"] == 32
    assert defaults["user_max_tokens_provided"] is True
    assert defaults["effective_max_tokens"] == 32


def test_hot_control_cap_can_only_lower_session_default():
    hot = {"active": True, "effective_max_tokens": 192, "max_tokens_cap": 192, "fast_mode_allowed": False, "autotuning_allowed": False, "canary_allowed": True}
    defaults = session_request_defaults("reasoning", requested_max_tokens=None, hot_defaults=hot)
    assert defaults["resolved_requested_max_tokens"] == 1024
    assert defaults["effective_max_tokens"] == 192
    assert defaults["hot_control_cap"] == 192


def test_workload_state_uses_default_session_from_settings(monkeypatch, tmp_path):
    import aci.sessions.session_state as session_state
    monkeypatch.setattr(session_state, "load_settings", lambda: {"workload_sessions": {"default_session": "coding"}})
    state = WorkloadSessionState(path=tmp_path / "workload_session_state.json")
    assert state.active_session_id() == "coding"
    assert state.active_session()["operating_mode"] == "coding"


def test_effective_defaults_endpoint_combines_session_and_hot_control():
    from aci.api import slot_server as api
    api.hot_control_service.clear()
    defaults = api.runtime_effective_request_defaults(
        max_tokens=None,
        session_id="reasoning",
        refresh=False,
        prompt="",
        operating_mode="auto",
        apply_session=True,
        _admin=True,
    )
    assert defaults["requested_max_tokens"] is None
    assert defaults["resolved_requested_max_tokens"] == 1024
    assert defaults["effective_max_tokens"] == 1024
    assert defaults["effective_operating_mode"] == "reasoning"


def test_session_apply_flag_can_disable_session_defaults(monkeypatch):
    from aci.api import slot_server as api
    monkeypatch.setattr(api, "load_settings", lambda: {"workload_sessions": {"apply_to_benchmark": False}})
    req = api.BenchmarkRequest(model_id="dummy", workload_session_id="reasoning")
    _hot, _hot_defaults, defaults = api._prepare_effective_request(req, "apply_to_benchmark", refresh_hot_control=False)
    assert defaults["session_applied"] is False
    assert defaults["resolved_requested_max_tokens"] == api.DEFAULT_MAX_TOKENS
    assert req.max_tokens == api.DEFAULT_MAX_TOKENS
