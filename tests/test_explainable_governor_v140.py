from aci.hotcontrol.hot_control import HotControlAction, HotControlPlan
from aci.hotcontrol.service import HotControlService
from aci.hotcontrol.state import HotControlState
from aci.policy.simulator import simulate_policy
from aci.sessions.workload_sessions import list_workload_sessions, session_request_defaults


class FakeHealthWatch:
    def __init__(self, level="low_vram"):
        self._history = [{"timestamp": "2026-01-01T00:00:00+00:00", "status_level": level, "vram_level": "low", "runtime_ready": True}]

    def latest(self):
        return self._history[-1]

    def sample_now(self):
        return self.latest()

    def to_dict(self):
        return {"history": list(self._history), "window_summary": {"healthy_tail_samples": 0, "healthy_duration_s": 0}}


class FakeRunner:
    active_profile = None

    def status(self):
        return {"running": True, "returncode": None, "pid": 42}


def plan_with(*actions, state="low_vram"):
    return HotControlPlan(ok=True, state=state, mode="auto", requires_restart=False, actions=list(actions), reasons=["test reason"])


def test_hot_control_service_explain_summarizes_effective_defaults():
    svc = HotControlService(HotControlState(), FakeHealthWatch(), FakeRunner(), settings_loader=lambda: {"hot_control": {"state_ttl_s": 120}})
    svc.apply_plan(plan_with(HotControlAction("cap_max_tokens", request_defaults={"max_tokens": 64})), latest_sample=svc.healthwatch.latest())
    explanation = svc.explain(max_tokens=256)
    assert explanation["request_defaults"]["effective_max_tokens"] == 64
    assert any("max_tokens" in x for x in explanation["explanation"])


def test_policy_simulator_predicts_low_vram_hot_control():
    result = simulate_policy(scenario="low_vram", settings={"hot_control": {"enabled": True}}, max_tokens=256)
    data = result.to_dict()
    assert data["ok"] is True
    assert data["hot_control_plan"]["state"] in {"low_vram", "critical_vram"}
    assert data["request_defaults_preview"]["effective_max_tokens"] <= 256
    assert data["explanation"]


def test_workload_session_defaults_never_raise_hot_control_cap():
    sessions = list_workload_sessions()
    assert any(s["id"] == "coding" for s in sessions)
    defaults = session_request_defaults("coding", 512, {"effective_max_tokens": 96, "fast_mode_allowed": False, "autotuning_allowed": True, "canary_allowed": True, "active": True})
    assert defaults["effective_max_tokens"] == 96
    assert defaults["fast_mode_allowed"] is False
    assert defaults["operating_mode"] == "coding"
