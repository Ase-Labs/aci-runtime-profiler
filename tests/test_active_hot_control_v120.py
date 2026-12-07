from __future__ import annotations

import time

from aci.hotcontrol.hot_control import evaluate_hot_control
from aci.hotcontrol.state import HotControlState


def test_hot_control_state_caps_tokens_and_blocks_fast():
    plan = evaluate_hot_control(
        {"status_level": "critical_vram", "vram_level": "critical"},
        history=[{"status_level": "critical_vram", "vram_level": "critical"}],
        requested_max_tokens=512,
        settings={"hot_control": {"critical_vram_max_tokens_cap": 96}},
    )
    state = HotControlState()
    snap = state.apply_plan(plan, ttl_s=30)
    assert snap["active"] is True
    defaults = state.request_defaults(512)
    assert defaults["effective_max_tokens"] == 96
    assert defaults["autotuning_allowed"] is False
    assert defaults["fast_mode_allowed"] is False


def test_hot_control_cap_never_increases_user_tokens():
    plan = evaluate_hot_control(
        {"status_level": "low_vram", "vram_level": "low"},
        history=[{"status_level": "low_vram", "vram_level": "low"}],
        requested_max_tokens=32,
        settings={"hot_control": {"low_vram_max_tokens_cap": 192}},
    )
    state = HotControlState()
    state.apply_plan(plan)
    assert state.request_defaults(32)["effective_max_tokens"] == 32


def test_hot_control_state_expires():
    plan = evaluate_hot_control(
        {"status_level": "low_vram", "vram_level": "low"},
        history=[{"status_level": "low_vram", "vram_level": "low"}],
        requested_max_tokens=256,
    )
    state = HotControlState()
    state.apply_plan(plan, ttl_s=0.01)
    assert state.to_dict()["active"] is True
    time.sleep(0.02)
    assert state.to_dict()["active"] is False
