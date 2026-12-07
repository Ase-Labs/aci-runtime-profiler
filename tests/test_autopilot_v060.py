from __future__ import annotations

from aci.autopilot.controller import AutopilotController
from aci.autopilot.policy import make_action_plan
from aci.autopilot.state import AutopilotSettings
from aci.memory.experience_db import ExperienceDB
from aci.memory.profile_memory import ProfileMemory
from aci.models import RuntimeProfile


def profile():
    return RuntimeProfile(id="p", model_id="m", label="Mock", model_path="mock.gguf", llama_server="mock.exe", ctx=16384, ngl=28, batch=512, ubatch=128)


def sample(status: str):
    return {"status_level": status, "runtime_ready": status == "healthy", "running": status != "idle", "process_returncode": 1 if status == "dead" else None}


def test_policy_critical_vram_builds_recovery_plan(tmp_path):
    prof = profile()
    mem = ProfileMemory(tmp_path / "profile_memory.json")
    settings = AutopilotSettings(enabled=True, mode="auto", min_bad_samples=3)
    plan = make_action_plan(
        samples=[sample("critical_vram"), sample("critical_vram"), sample("critical_vram")],
        active_profile=prof,
        runner_status={"running": True, "returncode": None},
        memory=mem,
        settings=settings,
    )
    assert plan.state == "critical_vram"
    assert plan.action == "switch_to_recovery_profile"
    assert plan.requires_restart is True
    assert plan.candidate_profile["ngl"] <= 8
    assert plan.candidate_profile["ctx"] <= 4096
    assert plan.can_apply_now is True


def test_policy_low_vram_records_degradation_without_restart(tmp_path):
    prof = profile()
    settings = AutopilotSettings(enabled=True, mode="observe", min_bad_samples=3)
    plan = make_action_plan(
        samples=[sample("low_vram"), sample("low_vram"), sample("low_vram")],
        active_profile=prof,
        runner_status={"running": True, "returncode": None},
        memory=ProfileMemory(tmp_path / "profile_memory.json"),
        settings=settings,
    )
    assert plan.state == "low_vram"
    assert plan.action == "record_degradation"
    assert plan.requires_restart is False


def test_policy_dead_prefers_last_stable_rollback(tmp_path):
    prof = profile()
    mem = ProfileMemory(tmp_path / "profile_memory.json")
    mem.record_success(prof, metrics={"source": "test"})
    plan = make_action_plan(
        samples=[sample("dead")],
        active_profile=prof,
        runner_status={"running": False, "returncode": 1},
        memory=mem,
        settings=AutopilotSettings(enabled=True, mode="assist"),
    )
    assert plan.state == "dead"
    assert plan.action == "rollback_last_stable"
    assert plan.rollback_profile["id"] == "p"


class FakeHealthWatch:
    def __init__(self):
        self.history = [sample("low_vram"), sample("low_vram"), sample("low_vram")]
    def to_dict(self):
        return {"history": self.history, "latest": self.history[-1]}
    def sample_now(self):
        return self.history[-1]


class FakeRunner:
    active_profile = profile()
    def status(self):
        return {"running": True, "returncode": None, "active_profile": self.active_profile.to_dict()}
    def stop(self):
        return {"ok": True}
    def start(self, p):
        return {"ok": True, "profile_id": p.id}


def test_controller_observe_does_not_apply_runtime_changes(tmp_path, monkeypatch):
    monkeypatch.setattr("aci.autopilot.controller.ProfileMemory", lambda: ProfileMemory(tmp_path / "profile_memory.json"))
    ctrl = AutopilotController(FakeRunner(), FakeHealthWatch())
    ctrl.start("observe")
    eval_result = ctrl.evaluate()
    assert eval_result["plan"]["action"] == "record_degradation"
    applied = ctrl.apply(confirm=True)
    assert applied["ok"] is False
    assert "Observe mode" in applied["reason"]


def test_experience_db_aggregates_success_and_failure(tmp_path):
    prof = profile()
    db = ExperienceDB(tmp_path / "experience.json")
    db.record(prof, "model", "hw", "short:auto", "prompt_passed", {"prompt_test": {"tokens_per_second": 10.0}})
    db.record(prof, "model", "hw", "short:auto", "failure", {})
    key = db.key("model", "hw", "short:auto", prof.id)
    agg = db.to_dict()["aggregates"][key]
    assert agg["success_count"] == 1
    assert agg["failure_count"] == 1
    assert agg["stability_score"] == 0.5
