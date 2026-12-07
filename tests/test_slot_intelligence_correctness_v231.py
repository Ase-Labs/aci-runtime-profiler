from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

import aci.orchestrator.runtime_orchestrator as runtime_orchestrator
from aci.orchestrator.slot_experience import SlotExperienceDB


def test_slot_quality_decay_marks_stale_and_requires_canary(tmp_path: Path):
    db = SlotExperienceDB(tmp_path / "slot_experience.json")
    db.record("long_context", "prompt_passed", {"tokens_per_second": 10.0}, model_id="m", hardware_fingerprint="h")
    fresh = db.hint_for("long_context", "m", "h")
    old_ts = (datetime.now(timezone.utc) - timedelta(days=95)).isoformat()
    for agg in db.data["aggregates"].values():
        agg["last_event_at"] = old_ts
    for agg in db.data["slot_totals"].values():
        agg["last_event_at"] = old_ts
    stale = db.hint_for("long_context", "m", "h")
    assert stale["quality_stale"] is True
    assert stale["canary_required"] is True
    assert stale["quality_decay_factor"] < 1.0
    assert stale["quality_score"] < fresh["quality_score"]


def test_policy_strictness_uses_preset_unless_overrides(monkeypatch):
    def fake_settings():
        return {
            "orchestrator": {
                "policy": {
                    "strictness_mode": "conservative",
                    # Legacy top-level thresholds should not override the chosen preset.
                    "min_route_score_for_activation": 0.01,
                    "min_route_margin_for_activation": 0.01,
                    "allow_activation_when_low_headroom": True,
                    "overrides": {},
                }
            }
        }

    monkeypatch.setattr(runtime_orchestrator, "load_settings", fake_settings)
    policy = runtime_orchestrator._policy_settings()
    conservative = runtime_orchestrator.policy_strictness_modes()["conservative"]
    assert policy["strictness_mode"] == "conservative"
    assert policy["min_route_score_for_activation"] == conservative["min_route_score_for_activation"]
    assert policy["min_route_margin_for_activation"] == conservative["min_route_margin_for_activation"]
    assert policy["allow_activation_when_low_headroom"] == conservative["allow_activation_when_low_headroom"]


def test_policy_overrides_are_explicit(monkeypatch):
    def fake_settings():
        return {
            "orchestrator": {
                "policy": {
                    "strictness_mode": "conservative",
                    "overrides": {
                        "min_route_score_for_activation": 0.42,
                        "allow_activation_when_low_headroom": True,
                    },
                }
            }
        }

    monkeypatch.setattr(runtime_orchestrator, "load_settings", fake_settings)
    policy = runtime_orchestrator._policy_settings()
    conservative = runtime_orchestrator.policy_strictness_modes()["conservative"]
    assert policy["min_route_score_for_activation"] == 0.42
    assert policy["allow_activation_when_low_headroom"] is True
    # Values not explicitly overridden still come from the preset.
    assert policy["min_route_margin_for_activation"] == conservative["min_route_margin_for_activation"]
