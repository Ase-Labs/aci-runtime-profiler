from __future__ import annotations

from dataclasses import dataclass, asdict, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from aci.autopilot.policy import make_action_plan
from aci.autopilot.state import AutopilotSettings
from aci.hotcontrol.hot_control import evaluate_hot_control
from aci.memory.profile_memory import ProfileMemory
from aci.models import RuntimeProfile


@dataclass
class PolicySimulationResult:
    ok: bool
    generated_at: str
    samples: List[Dict[str, Any]]
    hot_control_plan: Dict[str, Any]
    autopilot_plan: Dict[str, Any]
    request_defaults_preview: Dict[str, Any]
    explanation: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def simulate_policy(
    *,
    samples: Optional[List[Dict[str, Any]]] = None,
    scenario: str = "low_vram",
    active_profile: Optional[RuntimeProfile] = None,
    runner_status: Optional[Dict[str, Any]] = None,
    settings: Optional[Dict[str, Any]] = None,
    prompt: str = "",
    max_tokens: int = 256,
    operating_mode: str = "auto",
) -> PolicySimulationResult:
    settings = settings or {}
    samples = list(samples or _scenario_samples(scenario))
    runner_status = runner_status or {"running": bool(samples), "returncode": None, "pid": 123 if samples else None}
    ap_settings = AutopilotSettings.from_dict(settings.get("autopilot") or {})
    hot_plan = evaluate_hot_control(
        samples[-1] if samples else None,
        history=samples,
        active_profile=active_profile,
        requested_max_tokens=max_tokens,
        operating_mode=operating_mode,
        settings=settings,
        prompt=prompt,
    )
    ap_plan = make_action_plan(
        samples=samples,
        active_profile=active_profile,
        runner_status=runner_status,
        memory=ProfileMemory(),
        settings=ap_settings,
    )
    request_defaults = _preview_defaults(hot_plan.to_dict(), max_tokens)
    explanation = _explain(hot_plan.to_dict(), ap_plan.to_dict(), request_defaults)
    return PolicySimulationResult(
        ok=True,
        generated_at=_now(),
        samples=samples,
        hot_control_plan=hot_plan.to_dict(),
        autopilot_plan=ap_plan.to_dict(),
        request_defaults_preview=request_defaults,
        explanation=explanation,
    )


def _scenario_samples(scenario: str) -> List[Dict[str, Any]]:
    scenario = str(scenario or "healthy")
    mapping = {
        "healthy": ["healthy", "healthy", "healthy", "healthy", "healthy"],
        "low_vram": ["healthy", "low_vram", "low_vram", "low_vram"],
        "critical_vram": ["healthy", "critical_vram", "critical_vram", "critical_vram"],
        "dead": ["healthy", "dead"],
        "unready": ["starting_or_unready", "starting_or_unready", "starting_or_unready"],
        "idle": ["idle"],
    }
    levels = mapping.get(scenario, mapping["healthy"])
    base = datetime.now(timezone.utc) - timedelta(seconds=len(levels) * 3)
    out = []
    for idx, level in enumerate(levels):
        out.append({
            "timestamp": (base + timedelta(seconds=idx * 3)).isoformat(),
            "status_level": level,
            "runtime_ready": level == "healthy",
            "vram_level": "critical" if level == "critical_vram" else "low" if level == "low_vram" else "good" if level == "healthy" else "unknown",
            "min_vram_free_mb": 256 if level == "critical_vram" else 1024 if level == "low_vram" else 4096,
            "reason": f"simulated {level}",
            "profile_id": "simulated_profile",
        })
    return out


def _preview_defaults(plan: Dict[str, Any], requested: int) -> Dict[str, Any]:
    active = False
    cap = None
    autotune = True
    canary = True
    fast = True
    warn = False
    for a in plan.get("actions") or []:
        name = str(a.get("action") or "")
        defaults = a.get("request_defaults") or {}
        if name == "cap_max_tokens" and isinstance(defaults.get("max_tokens"), int):
            cap = defaults["max_tokens"] if cap is None else min(cap, defaults["max_tokens"])
            active = True
        elif name == "pause_autotuning":
            autotune = False
            active = True
        elif name == "pause_canary_tests":
            canary = False
            active = True
        elif name == "block_fast_mode":
            fast = False
            active = True
        elif name == "warn_long_generation":
            warn = True
    effective = min(int(requested), int(cap)) if cap else int(requested)
    return {
        "active": active,
        "requested_max_tokens": int(requested),
        "effective_max_tokens": max(1, effective),
        "max_tokens_cap": cap,
        "autotuning_allowed": autotune,
        "canary_allowed": canary,
        "fast_mode_allowed": fast,
        "warn_long_generation": warn,
    }


def _explain(hot: Dict[str, Any], auto: Dict[str, Any], defaults: Dict[str, Any]) -> List[str]:
    reasons: List[str] = []
    if hot.get("reasons"):
        reasons.append("Hot-Control: " + "; ".join(str(r) for r in hot.get("reasons") or []))
    if auto.get("reason"):
        reasons.append("Autopilot: " + "; ".join(str(r) for r in auto.get("reason") or []))
    if defaults.get("active"):
        reasons.append(f"Request-Defaults: max_tokens {defaults.get('requested_max_tokens')} → {defaults.get('effective_max_tokens')}.")
    if not defaults.get("autotuning_allowed"):
        reasons.append("Autotuning würde in diesem Zustand pausieren.")
    if not defaults.get("fast_mode_allowed"):
        reasons.append("Fast-/Heavy-Kandidaten würden in diesem Zustand blockiert.")
    return reasons or ["Keine besondere Policy-Aktion erforderlich."]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
