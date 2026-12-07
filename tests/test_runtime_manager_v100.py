from __future__ import annotations

from aci.cockpit.timeline import build_runtime_timeline, cockpit_snapshot
from aci.doctor.runtime_doctor import diagnose_runtime, render_markdown_report, build_diagnostic_report
from aci.models import RuntimeProfile


def profile():
    return RuntimeProfile(id="p100", model_id="m100", label="Mock", model_path="mock.gguf", llama_server="llama.exe")


class FakeRunner:
    def __init__(self, running=True):
        self.active_profile = profile()
        self.running = running
    def status(self):
        return {"running": self.running, "pid": 123 if self.running else None, "returncode": None if self.running else 1}


class FakeHealthWatch:
    def __init__(self, level="healthy"):
        self.history = [{
            "timestamp": "2026-01-01T00:00:00+00:00",
            "running": True,
            "pid": 123,
            "profile_id": "p100",
            "runtime_ready": level == "healthy",
            "vram_level": "good" if level == "healthy" else "critical",
            "min_vram_free_mb": 4096,
            "ram_available_gb": 32,
            "status_level": level,
            "reason": "fake sample",
        }]
    def latest(self):
        return self.history[-1]
    def to_dict(self):
        return {"history": self.history, "latest": self.history[-1], "sample_count": len(self.history)}


class FakeAuto:
    def status(self):
        return {"controller": {"last_plan": {"created_at": "2026-01-01T00:00:01+00:00", "action": "noop", "state": "healthy", "severity": "ok", "reasons": ["stable"]}}}


def test_runtime_doctor_returns_structured_report(monkeypatch):
    monkeypatch.setattr("aci.doctor.runtime_doctor.check_runtime_health", lambda profile, timeout_s=2.5: type("H", (), {"to_dict": lambda self: {"ready": True, "ok": True, "reason": "Runtime responded"}})())
    monkeypatch.setattr("aci.doctor.runtime_doctor.get_hardware_profile", lambda: type("HW", (), {"to_dict": lambda self: {"hardware_class":"fake", "gpus": []}, "gpus": [], "ram_available_gb": 32})())
    monkeypatch.setattr("aci.doctor.runtime_doctor.vram_headroom", lambda hw: {"available": True, "level": "good", "min_free_mb": 4096, "min_free_ratio": 0.5})
    report = diagnose_runtime(FakeRunner(), FakeHealthWatch())
    data = report.to_dict()
    assert data["status"] in {"ok", "info"}
    assert data["active_profile"]["id"] == "p100"
    assert any(f["code"] == "runtime_ready" for f in data["findings"])


def test_cockpit_timeline_merges_sources():
    timeline = build_runtime_timeline(FakeHealthWatch(), FakeAuto(), limit=20)
    assert timeline["ok"] is True
    assert timeline["count"] >= 2
    assert {e["source"] for e in timeline["events"]} >= {"healthwatch", "autopilot"}
    snap = cockpit_snapshot(FakeRunner(), FakeHealthWatch(), FakeAuto())
    assert snap["live_state"]["status_level"] == "healthy"


def test_diagnostic_markdown_export(monkeypatch):
    monkeypatch.setattr("aci.doctor.runtime_doctor.diagnose_runtime", lambda *a, **k: type("R", (), {"to_dict": lambda self: {"status":"ok", "summary":"Alles stabil", "findings": [], "next_actions": ["Keine Sofortaktion nötig"]}})())
    monkeypatch.setattr("aci.doctor.runtime_doctor.get_hardware_profile", lambda: type("HW", (), {"to_dict": lambda self: {"hardware_class":"fake", "ram_total_gb": 16, "ram_available_gb": 8, "gpus": []}})())
    report = build_diagnostic_report(FakeRunner(), FakeHealthWatch(), FakeAuto(), include_history=False)
    md = render_markdown_report(report)
    assert "ACI Diagnosebericht" in md
    assert "Keine Sofortaktion nötig" in md
