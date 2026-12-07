from pathlib import Path

from aci.orchestrator.slot_experience import SlotExperienceDB


def test_slot_experience_uses_true_tps_average(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    for tps in [1.0, 100.0, 100.0]:
        db.record("fast", "prompt_passed", {"tokens_per_second": tps}, model_id="m", hardware_fingerprint="h")
    hint = db.hint_for("fast", "m", "h")
    assert hint["tps_count"] == 3
    assert round(hint["avg_tokens_per_second"], 2) == 67.0


def test_slot_experience_redacts_paths_tokens_and_authorization(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    event = db.record(
        "stable",
        "prompt_passed",
        {
            "model_path": r"C:\\Lokal_Modelle\\model.gguf",
            "custom_path": r"D:\\Secret\\file.txt",
            "api_token": "secret-token",
            "authorization": "Bearer secret",
            "nested": {"log": r"/mnt/data/private/log.txt"},
        },
        model_id="m",
        hardware_fingerprint="h",
    )
    metrics = event["metrics"]
    assert metrics["model_path"] == "[redacted]"
    assert metrics["custom_path"] == "[redacted]"
    assert metrics["api_token"] == "[redacted]"
    assert metrics["authorization"] == "[redacted]"
    assert "[redacted-path]" in metrics["nested"]["log"]
