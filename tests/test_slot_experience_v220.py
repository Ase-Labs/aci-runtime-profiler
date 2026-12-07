from pathlib import Path

from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator
from aci.orchestrator.slot_experience import SlotExperienceDB


def test_slot_experience_records_quality_and_matrix(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    db.record(
        "fast",
        "prompt_passed",
        {"benchmark": {"prompt_test": {"tokens_per_second": 12.0}}},
        model_id="model-a",
        hardware_fingerprint="hw-a",
        session_id="fast_chat",
    )
    db.record(
        "fast",
        "failure",
        {"health_window": {"low_vram_count": 1}},
        model_id="model-a",
        hardware_fingerprint="hw-a",
        session_id="fast_chat",
    )
    hint = db.hint_for("fast", "model-a", "hw-a")
    assert hint is not None
    assert hint["sample_count"] == 2
    assert hint["success_count"] == 1
    assert hint["warning_count"] >= 1
    matrix = db.matrix()
    assert matrix["count"] >= 1
    assert any(r["slot_id"] == "fast" for r in matrix["rows"])


def test_orchestrator_uses_slot_experience_quality_signal(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    for _ in range(4):
        db.record("fast", "prompt_passed", {"tokens_per_second": 20.0}, model_id="model-a", hardware_fingerprint="hw-a")
    ctx = db.learning_context("model-a", "hw-a")
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    route = orch.route(
        prompt="kurzer schneller chat",
        max_tokens=64,
        operating_mode="fast",
        model_id="model-a",
        learning_context=ctx,
        top_k=3,
    )
    fast_route = next(r for r in route["top_routes"] if r["slot_id"] == "fast")
    assert any("Slot experience" in reason for reason in fast_route["reasons"])


def test_slot_experience_events_are_bounded(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    for i in range(3):
        db.record("stable", "prompt_passed", {"tokens_per_second": 5 + i}, model_id="m")
    events = db.events(2)
    assert len(events) == 2
    assert events[-1]["slot_id"] == "stable"


def test_slot_learning_context_exposes_slot_quality(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    db.record("reasoning", "prompt_passed", {"tokens_per_second": 8.0}, model_id="m1", hardware_fingerprint="h1")
    ctx = db.learning_context("m1", "h1")
    assert ctx["enabled"] is True
    assert "reasoning" in ctx["slot_quality"]
    assert ctx["slot_quality"]["reasoning"]["quality_score"] > 0


def test_slot_experience_failure_lowers_quality(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    db.record("long_context", "prompt_passed", {}, model_id="m1", hardware_fingerprint="h1")
    before = db.hint_for("long_context", "m1", "h1")["quality_score"]
    db.record("long_context", "failure", {"health_window": {"low_vram_count": 2}}, model_id="m1", hardware_fingerprint="h1")
    after = db.hint_for("long_context", "m1", "h1")["quality_score"]
    assert after < before
