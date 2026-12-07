from aci.hotcontrol.hot_control import HotControlAction, HotControlPlan
from aci.hotcontrol.service import HotControlService
from aci.hotcontrol.state import HotControlState
from aci.cockpit.timeline import build_runtime_timeline


class FakeHealthWatch:
    def __init__(self):
        self._history = []

    def latest(self):
        return self._history[-1] if self._history else None

    def sample_now(self):
        s = {"timestamp": "2026-01-01T00:00:00+00:00", "status_level": "healthy", "runtime_ready": True}
        self._history.append(s)
        return s

    def to_dict(self):
        return {
            "history": list(self._history),
            "window_summary": {"healthy_tail_samples": 3, "healthy_duration_s": 12.0},
        }


class FakeRunner:
    active_profile = None


def plan_with(*actions, state="watch"):
    return HotControlPlan(ok=True, state=state, mode="auto", requires_restart=False, actions=list(actions), reasons=["test"])


def test_warn_long_generation_is_request_advice_not_global_active():
    state = HotControlState()
    result = state.apply_plan(plan_with(HotControlAction("warn_long_generation", "info", "heavy prompt")))
    assert result["active"] is False
    assert result["warn_long_generation"] is True
    assert result["request_advice"][0]["action"] == "warn_long_generation"
    defaults = state.request_defaults(32)
    assert defaults["effective_max_tokens"] == 32
    assert defaults["warn_long_generation"] is True


def test_hot_control_state_exposes_lock_for_thread_safe_updates():
    state = HotControlState()
    assert hasattr(state, "_lock")
    state.apply_plan(plan_with(HotControlAction("cap_max_tokens", request_defaults={"max_tokens": 64}), state="low_vram"))
    assert state.request_defaults(256)["effective_max_tokens"] == 64


def test_hot_control_service_records_events():
    svc = HotControlService(HotControlState(), FakeHealthWatch(), FakeRunner(), settings_loader=lambda: {"hot_control": {"state_ttl_s": 120}})
    svc.apply_plan(plan_with(HotControlAction("cap_max_tokens", request_defaults={"max_tokens": 64}), state="low_vram"), latest_sample={"timestamp": "2026-01-01T00:00:00+00:00", "status_level": "low_vram"})
    status = svc.status()
    assert status["events"]
    assert status["events"][-1]["source"] == "hot_control"


def test_timeline_includes_hot_control_events():
    hw = FakeHealthWatch()
    hw.sample_now()
    svc = HotControlService(HotControlState(), hw, FakeRunner(), settings_loader=lambda: {"hot_control": {"state_ttl_s": 120}})
    svc.apply_plan(plan_with(HotControlAction("cap_max_tokens", request_defaults={"max_tokens": 64}), state="low_vram"), latest_sample=hw.latest())
    timeline = build_runtime_timeline(hw, hot_control_service=svc, limit=20)
    assert any(e["source"] == "hot_control" for e in timeline["events"])
