from __future__ import annotations


def test_reasoning_session_blocks_explicit_fast_mode():
    from aci.api import slot_server as api

    req = api.BenchmarkRequest(model_id="dummy", workload_session_id="reasoning", operating_mode="fast")
    _hot, _hot_defaults, defaults = api._prepare_effective_request(
        req,
        "apply_to_benchmark",
        refresh_hot_control=False,
    )

    assert req.operating_mode == "reasoning"
    assert defaults["effective_operating_mode"] == "reasoning"
    assert defaults["requested_operating_mode"] == "fast"
    assert defaults["mode_guard_applied"] is True
    assert defaults["fast_mode_allowed"] is False


def test_effective_defaults_guard_fast_when_session_disallows_it():
    from aci.api import slot_server as api

    defaults = api._effective_request_defaults(
        session_id="reasoning",
        requested_max_tokens=None,
        operating_mode="fast",
        apply_session=True,
        refresh=False,
    )

    assert defaults["requested_operating_mode"] == "fast"
    assert defaults["effective_operating_mode"] == "reasoning"
    assert defaults["mode_guard_applied"] is True


def test_post_start_sync_uses_fresh_running_healthwatch_sample(monkeypatch):
    from aci.api import slot_server as api

    class FakeHealthWatch:
        def __init__(self):
            self.started = False
            self.history = [{"status_level": "idle", "running": False}]

        def start(self, interval_s=3.0):
            self.started = True
            return {"ok": True}

        def sample_now(self):
            sample = {
                "status_level": "critical_vram",
                "running": True,
                "runtime_ready": True,
                "profile_id": "p1",
                "pid": 123,
            }
            self.history.append(sample)
            return sample

        def to_dict(self):
            return {
                "history": list(self.history),
                "window_summary": {"latest_status": self.history[-1]["status_level"]},
            }

    class FakeHotControlService:
        def __init__(self):
            self.latest_sample = None

        def evaluate_and_apply(self, **kwargs):
            self.latest_sample = kwargs.get("latest_sample")
            return {"ok": True, "applied_result": "applied", "latest_healthwatch": self.latest_sample}

        def request_defaults(self, max_tokens):
            return {"requested_max_tokens": max_tokens, "effective_max_tokens": 96, "max_tokens_cap": 96}

    fake_hw = FakeHealthWatch()
    fake_service = FakeHotControlService()
    monkeypatch.setattr(api, "healthwatch", fake_hw)
    monkeypatch.setattr(api, "hot_control_service", fake_service)

    req = api.BenchmarkRequest(model_id="dummy", workload_session_id="reasoning", operating_mode="reasoning", max_tokens=1024)
    result = api._sync_live_health_after_start(req, effective_max_tokens=1024)

    assert fake_hw.started is True
    assert fake_service.latest_sample["status_level"] == "critical_vram"
    assert result["request_defaults"]["effective_max_tokens"] == 96
