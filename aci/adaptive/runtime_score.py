from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from aci.adaptive.request_analyzer import RequestProfile
from aci.hardware.hardware_profiler import HardwareProfile, vram_headroom
from aci.models import RuntimeProfile
from aci.modes.operating_modes import get_operating_mode


@dataclass
class RuntimeScore:
    profile_id: str
    score: float
    risk_level: str
    reasons: list[str]
    details: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def score_profile(
    profile: RuntimeProfile,
    hardware: HardwareProfile,
    request: RequestProfile,
    experience_hint: Optional[Dict[str, Any]] = None,
) -> RuntimeScore:
    score = 50.0
    reasons: list[str] = []
    headroom = vram_headroom(hardware)

    # Context fit.
    needed_ctx = request.input_tokens_estimate + request.target_output_tokens + 512
    if profile.ctx >= needed_ctx:
        score += 12
        reasons.append("context_fits")
    else:
        score -= 30
        reasons.append("context_too_small")

    # VRAM pressure protection.
    level = headroom.get("level")
    if level == "good":
        score += 12
        reasons.append("vram_headroom_good")
    elif level == "medium":
        score += 4
        reasons.append("vram_headroom_medium")
    elif level == "low":
        score -= 12
        reasons.append("vram_headroom_low")
    elif level == "critical":
        score -= 28
        reasons.append("vram_headroom_critical")

    # Prefer stability over aggressive speed for long/reasoning requests.
    if request.mode in {"long_context", "reasoning"}:
        if profile.risk_level in {"safe", "balanced_candidate", "known_profile", "known_stable_candidate"} or profile.risk_level.startswith("mode_"):
            score += 8
            reasons.append("stable_for_request_mode")
        if profile.risk_level == "fast_candidate":
            score -= 6
            reasons.append("fast_profile_penalty_for_reasoning")

    # User-facing operating mode bias. This makes ACI useful to non-experts:
    # users select a goal, not a flag list. Telemetry still has the final say.
    op_mode = get_operating_mode(getattr(request, "operation_mode", "auto"))
    if op_mode.id != "auto":
        if profile.risk_level == f"mode_{op_mode.id}":
            score += 18
            reasons.append("matches_selected_operating_mode")
        elif op_mode.id == "recovery" and profile.risk_level == "recovery":
            score += 20
            reasons.append("recovery_mode_prefers_recovery")

        if op_mode.id in {"stable", "laptop_saver", "low_memory", "recovery"}:
            if profile.risk_level in {"recovery", "safe"} or profile.risk_level.startswith("mode_"):
                score += 8
                reasons.append("mode_prefers_stability")
            if profile.risk_level == "fast_candidate":
                score -= 14
                reasons.append("mode_penalizes_aggressive_fast")

        if op_mode.id == "fast":
            if level in {"good", "medium"} and profile.risk_level in {"fast_candidate", "mode_fast"}:
                score += 14
                reasons.append("fast_mode_with_headroom")
            elif level in {"low", "critical"}:
                score -= 16
                reasons.append("fast_mode_blocked_by_vram")

        if op_mode.id == "long_context":
            if profile.ctx >= needed_ctx + 2048:
                score += 10
                reasons.append("long_context_mode_context_margin")
            if profile.risk_level == "fast_candidate":
                score -= 8
                reasons.append("long_context_penalizes_fast")

        if op_mode.id == "reasoning":
            if profile.ctx >= needed_ctx + 1024:
                score += 8
                reasons.append("reasoning_mode_context_margin")
            if profile.risk_level == "fast_candidate":
                score -= 6
                reasons.append("reasoning_mode_penalizes_fast")

    # Too little GPU offload is bootable but slow.
    if profile.ngl <= 8 and hardware.gpus:
        score -= 10
        reasons.append("low_gpu_offload_slow")
    elif profile.ngl >= 24 and hardware.gpus:
        score += 6
        reasons.append("useful_gpu_offload")

    # Batch safety.
    if profile.batch and profile.batch > 512 and level in {"low", "critical"}:
        score -= 8
        reasons.append("batch_high_for_headroom")
    if profile.ubatch and profile.ubatch > 128 and level in {"low", "critical"}:
        score -= 8
        reasons.append("ubatch_high_for_headroom")

    # Experience hints can override generic assumptions carefully.
    if experience_hint:
        if experience_hint.get("last_status") in {"success", "stable", "prompt_passed"}:
            score += 15
            reasons.append("experience_success")
        if experience_hint.get("last_status") in {"failure", "oom", "timeout"}:
            score -= 20
            reasons.append("experience_failure")
        tps = experience_hint.get("tokens_per_second")
        if isinstance(tps, (int, float)) and tps > 0:
            score += min(12, float(tps) / 2)
            reasons.append("experience_speed_hint")

    risk = _risk_from_score(score, level, profile.risk_level)
    return RuntimeScore(
        profile_id=profile.id,
        score=round(score, 2),
        risk_level=risk,
        reasons=reasons,
        details={
            "needed_ctx": needed_ctx,
            "profile_ctx": profile.ctx,
            "vram_headroom": headroom,
            "profile_risk_level": profile.risk_level,
            "request_mode": request.mode,
            "operation_mode": getattr(request, "operation_mode", "auto"),
        },
    )


def _risk_from_score(score: float, headroom_level: str | None, profile_risk: str) -> str:
    if headroom_level == "critical" and profile_risk != "recovery":
        return "high_risk"
    if score >= 75:
        return "recommended"
    if score >= 58:
        return "usable_candidate"
    if score >= 40:
        return "caution"
    return "not_recommended"
