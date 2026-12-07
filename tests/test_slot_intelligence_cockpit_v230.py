from pathlib import Path

from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator, policy_strictness_modes
from aci.orchestrator.slot_experience import SlotExperienceDB


def test_slot_experience_cards_and_compatibility_matrix(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    db.record("fast", "prompt_passed", {"tokens_per_second": 18.0}, model_id="model-a", hardware_fingerprint="hw-a")
    db.record("stable", "prompt_passed", {"tokens_per_second": 9.0}, model_id="model-a", hardware_fingerprint="hw-a")
    cards = db.slot_cards(limit=5)
    assert cards["ok"] is True
    assert any(c["slot_id"] == "fast" for c in cards["cards"])
    compat = db.compatibility_matrix()
    assert compat["ok"] is True
    assert compat["count"] == 1
    assert compat["models"][0]["model_id"] == "model-a"
    assert "fast" in compat["models"][0]["slots"]


def test_policy_strictness_modes_and_manual_only_simulation(tmp_path: Path):
    modes = policy_strictness_modes()
    assert {"conservative", "balanced", "aggressive", "manual_only"}.issubset(modes.keys())
    orch = RuntimeOrchestrator(tmp_path / "orchestrator.json")
    sim = orch.simulate(
        scenario="healthy",
        prompt="kurzer schneller chat",
        max_tokens=64,
        operating_mode="fast",
        strictness_mode="manual_only",
        start_intent=True,
    )
    assert sim["ok"] is True
    assert sim["route"]["policy"]["strictness_mode"] == "manual_only"
    assert sim["route"]["policy"]["activation_allowed"] is False
    assert any("manual_only" in b for b in sim["route"]["policy"]["activation_blockers"])
