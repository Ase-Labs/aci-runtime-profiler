from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional

from aci.autopilot.actions import make_degraded_safe_profile, make_recovery_profile
from aci.autopilot.state import AutopilotActionPlan, AutopilotSettings, COLD_ACTIONS, SAFE_AUTO_ACTIONS
from aci.memory.profile_memory import ProfileMemory
from aci.models import RuntimeProfile


def make_action_plan(
    *,
    samples: Iterable[Dict[str, Any]],
    active_profile: Optional[RuntimeProfile],
    runner_status: Dict[str, Any],
    memory: ProfileMemory,
    settings: AutopilotSettings,
    last_restart_ts: Optional[float] = None,
    restarts_last_hour: int = 0,
) -> AutopilotActionPlan:
    history = list(samples)
    latest = history[-1] if history else None
    current_profile = active_profile.to_dict() if active_profile else None
    source_sample_timestamp = str(latest.get("timestamp")) if isinstance(latest, dict) and latest.get("timestamp") else None
    rollback_profile = memory.get_last_stable(active_profile.model_id) if active_profile else None

    def plan(*args: Any, **kwargs: Any) -> AutopilotActionPlan:
        kwargs.setdefault("source_sample_timestamp", source_sample_timestamp)
        return _plan(*args, **kwargs)

    if not latest:
        return plan("idle", "noop", 0.25, "info", settings, ["No healthwatch samples yet."], current_profile=current_profile, rollback_profile=rollback_profile)

    state = str(latest.get("status_level") or "unknown")
    bad_count = _consecutive_count(history, {"dead", "critical_vram", "low_vram", "starting_or_unready"})
    critical_count = _consecutive_count(history, {"critical_vram"})
    low_count = _consecutive_count(history, {"low_vram", "critical_vram"})
    unready_count = _consecutive_count(history, {"starting_or_unready"})
    good_count = _consecutive_count(history, {"healthy"})
    cooldown = _cooldown_remaining(settings.restart_cooldown_s, last_restart_ts)

    if state == "dead" or runner_status.get("returncode") is not None:
        if rollback_profile:
            action = "rollback_last_stable"
            candidate = rollback_profile
            reasons = ["Runtime process is dead.", "A last stable profile is available."]
        else:
            action = "restart_same_profile" if active_profile else "warn_only"
            candidate = current_profile
            reasons = ["Runtime process is dead.", "No last stable profile was found."]
        return plan(
            "dead", action, 0.95, "critical", settings, reasons,
            bad_samples=max(1, bad_count), good_samples=good_count, cooldown_remaining_s=cooldown,
            current_profile=current_profile, candidate_profile=candidate, rollback_profile=rollback_profile,
            restarts_last_hour=restarts_last_hour,
        )

    if critical_count >= settings.min_bad_samples:
        recovery = make_recovery_profile(active_profile)
        return plan(
            "critical_vram", "switch_to_recovery_profile", 0.90, "critical", settings,
            [f"{critical_count} consecutive critical VRAM samples.", "Recovery profile reduces ctx/ngl/batch/ubatch."],
            bad_samples=critical_count, good_samples=good_count, cooldown_remaining_s=cooldown,
            current_profile=current_profile, candidate_profile=recovery.to_dict() if recovery else None,
            rollback_profile=rollback_profile, restarts_last_hour=restarts_last_hour,
        )

    if low_count >= settings.min_bad_samples:
        safe = make_degraded_safe_profile(active_profile)
        return plan(
            "low_vram", "record_degradation", 0.78, "warning", settings,
            [f"{low_count} consecutive low/critical VRAM samples.", "Do not restart yet; record degradation and recommend safer next profile."],
            bad_samples=low_count, good_samples=good_count, cooldown_remaining_s=cooldown,
            current_profile=current_profile, candidate_profile=safe.to_dict() if safe else None,
            rollback_profile=rollback_profile, restarts_last_hour=restarts_last_hour,
        )

    if unready_count >= settings.min_bad_samples:
        return plan(
            "unready", "warn_only", 0.70, "warning", settings,
            [f"{unready_count} consecutive unready samples.", "Runtime exists but is not ready yet; wait or inspect log."],
            bad_samples=unready_count, good_samples=good_count, cooldown_remaining_s=cooldown,
            current_profile=current_profile, rollback_profile=rollback_profile,
        )

    if good_count >= settings.min_good_samples and active_profile:
        return plan(
            "healthy", "noop", 0.82, "ok", settings,
            [f"{good_count} consecutive healthy samples.", "Keep current profile; no change needed."],
            bad_samples=0, good_samples=good_count, cooldown_remaining_s=cooldown,
            current_profile=current_profile, rollback_profile=rollback_profile,
        )

    if state == "healthy":
        return plan("healthy", "noop", 0.62, "ok", settings, ["Runtime is healthy."], good_samples=good_count, current_profile=current_profile, rollback_profile=rollback_profile)

    return plan("degraded", "warn_only", 0.55, "warning", settings, [f"Current state is {state}. More samples needed before action."], bad_samples=bad_count, good_samples=good_count, current_profile=current_profile, rollback_profile=rollback_profile)


def _plan(
    state: str,
    action: str,
    confidence: float,
    severity: str,
    settings: AutopilotSettings,
    reasons: List[str],
    *,
    bad_samples: int = 0,
    good_samples: int = 0,
    cooldown_remaining_s: float = 0.0,
    current_profile: Optional[Dict[str, Any]] = None,
    candidate_profile: Optional[Dict[str, Any]] = None,
    rollback_profile: Optional[Dict[str, Any]] = None,
    restarts_last_hour: int = 0,
    source_sample_timestamp: Optional[str] = None,
) -> AutopilotActionPlan:
    requires_restart = action in COLD_ACTIONS
    auto_allowed = action in SAFE_AUTO_ACTIONS
    if action == "switch_to_recovery_profile" and not settings.allow_auto_recovery_restart:
        auto_allowed = False
    if action == "rollback_last_stable" and not settings.allow_auto_rollback:
        auto_allowed = False
    if action == "fast_upgrade" and not settings.allow_auto_fast_upgrade:
        auto_allowed = False
    if restarts_last_hour >= settings.max_restarts_per_hour and requires_restart:
        auto_allowed = False
        reasons = list(reasons) + ["Restart limit reached for this hour."]
    if cooldown_remaining_s > 0 and requires_restart:
        auto_allowed = False
        reasons = list(reasons) + [f"Restart cooldown active: {cooldown_remaining_s:.0f}s remaining."]
    can_apply = settings.enabled and (
        action in {"noop", "warn_only", "record_degradation", "pause_benchmarking"}
        or (settings.mode == "assist")
        or (settings.mode == "auto" and auto_allowed)
    )
    if settings.mode == "observe" and requires_restart:
        can_apply = False
    return AutopilotActionPlan(
        state=state,
        action=action,
        confidence=round(float(confidence), 3),
        severity=severity,
        mode=settings.mode,
        enabled=settings.enabled,
        requires_restart=requires_restart,
        auto_allowed=auto_allowed,
        can_apply_now=can_apply,
        reason=reasons,
        bad_samples=bad_samples,
        good_samples=good_samples,
        cooldown_remaining_s=round(float(cooldown_remaining_s), 2),
        current_profile=current_profile,
        candidate_profile=candidate_profile,
        rollback_profile=rollback_profile,
        source_sample_timestamp=source_sample_timestamp,
        plan_ttl_s=settings.plan_ttl_s,
    )


def _consecutive_count(history: List[Dict[str, Any]], states: set[str]) -> int:
    count = 0
    for sample in reversed(history):
        if str(sample.get("status_level")) in states:
            count += 1
        else:
            break
    return count


def _cooldown_remaining(cooldown_s: int, last_restart_ts: Optional[float]) -> float:
    if not cooldown_s or not last_restart_ts:
        return 0.0
    elapsed = datetime.now(timezone.utc).timestamp() - last_restart_ts
    return max(0.0, float(cooldown_s) - elapsed)
