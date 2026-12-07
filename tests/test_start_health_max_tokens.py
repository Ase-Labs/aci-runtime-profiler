from __future__ import annotations

from aci.benchmark.start_benchmark import start_and_validate
from aci.benchmark.runtime_health import RuntimeHealth
from aci.benchmark.prompt_benchmark import PromptBenchmarkResult
from aci.models import RuntimeProfile


class AlreadyRunningRunner:
    def start(self, _profile):
        return {"ok": False, "error_class": "already_running", "pid": 123}


def test_start_and_validate_passes_max_tokens(monkeypatch):
    captured = {}

    def fake_wait(_profile, timeout_s, interval_s):
        return RuntimeHealth(True, "http://127.0.0.1:8080", True, True, 1.0, {}, "ready")

    def fake_prompt(_profile, prompt, max_tokens=96, timeout_s=180.0):
        captured["max_tokens"] = max_tokens
        return PromptBenchmarkResult(True, "/v1/chat/completions", prompt, "ok", 10.0, 512, 100.0, response_status="content_ok")

    monkeypatch.setattr("aci.benchmark.start_benchmark.wait_until_ready", fake_wait)
    monkeypatch.setattr("aci.benchmark.start_benchmark.run_prompt_benchmark", fake_prompt)
    monkeypatch.setattr("aci.benchmark.start_benchmark.get_hardware_profile", lambda: type("H", (), {"to_dict": lambda self: {}})())

    profile = RuntimeProfile(id="p", model_id="m", label="P", model_path="model.gguf")
    result = start_and_validate(AlreadyRunningRunner(), profile, max_tokens=512)
    assert result.ok is True
    assert captured["max_tokens"] == 512
