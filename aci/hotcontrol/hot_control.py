from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from aci.adaptive.request_analyzer import analyze_request


@dataclass
class HotControlAction:
    action: str
    severity: str = "info"
    reason: str = ""
    request_defaults: Dict[str, Any] = field(default_factory=dict)
    reversible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HotControlPlan:
    ok: bool
    state: str
    mode: str
    requires_restart: bool
    actions: List[HotControlAction]
    reasons: List[str]
    generated_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["actions"] = [a.to_dict() for a in self.actions]
        return data


def evaluate_hot_control(
    latest_sample: Optional[Dict[str, Any]],
    history: Optional[List[Dict[str, Any]]] = None,
    active_profile: Any = None,
    requested_max_tokens: int = 256,
    operating_mode: str = "auto",
    settings: Optional[Dict[str, Any]] = None,
    prompt: str = "",
) -> HotControlPlan:
    """Plan soft live-control actions before cold restarts.

    Hot-Control does not change llama.cpp cold knobs such as ctx/ngl/batch.
    It recommends request-side and lab-side throttles that can be applied by the
    caller/UI without restarting the model: cap benchmark tokens, pause canaries,
    block fast tests while VRAM is low, and warn on long-context workloads.
    """
    settings = settings or {}
    hcfg = settings.get("hot_control") or {}
    enabled = bool(hcfg.get("enabled", True))
    if not enabled:
        return HotControlPlan(ok=True, state="disabled", mode=operating_mode, requires_restart=False, actions=[], reasons=["Hot-Control disabled in settings"])

    latest = latest_sample or {}
    samples = history or ([] if not latest_sample else [latest_sample])
    status = str(latest.get("status_level") or "idle")
    vram_level = str(latest.get("vram_level") or "unknown")
    reasons: List[str] = []
    actions: List[HotControlAction] = []

    low_cap = int(hcfg.get("low_vram_max_tokens_cap", 192))
    critical_cap = int(hcfg.get("critical_vram_max_tokens_cap", 96))
    long_context_token_threshold = int(hcfg.get("long_context_token_threshold", 2048))
    pause_autotune_on_low_vram = bool(hcfg.get("pause_autotune_on_low_vram", True))
    block_fast_on_low_vram = bool(hcfg.get("block_fast_on_low_vram", True))
    prefer_hot_control_before_restart = bool(hcfg.get("prefer_hot_control_before_restart", True))

    # Do not mix old dead/unready samples with VRAM pressure. They mean different actions.
    critical_vram_recent = _count_recent(samples, {"critical_vram"}, limit=5)
    low_vram_recent = _count_recent(samples, {"low_vram"}, limit=5)
    operational_bad_recent = _count_recent(samples, {"dead", "starting_or_unready"}, limit=5)

    request_profile = analyze_request(prompt or "", target_output_tokens=requested_max_tokens, operation_mode=operating_mode)
    prompt_is_long = request_profile.input_tokens_estimate >= long_context_token_threshold or request_profile.mode == "long_context"

    def cap_tokens(limit: int) -> int:
        # A cap must never increase a user-provided value.
        return max(1, min(int(requested_max_tokens), int(limit)))

    if status == "idle":
        reasons.append("No active runtime; no Hot-Control needed.")
        actions.append(HotControlAction("noop", "ok", "No active runtime to throttle."))
        return HotControlPlan(ok=True, state="idle", mode=operating_mode, requires_restart=False, actions=actions, reasons=reasons)

    if status in {"dead", "starting_or_unready"} or operational_bad_recent >= 2:
        reasons.append(f"Runtime status is {status}; Hot-Control cannot fix a non-ready runtime.")
        actions.append(HotControlAction("defer_to_cold_control", "warning", "Cold restart/recovery policy should handle non-ready or dead runtime.", reversible=True))
        return HotControlPlan(ok=True, state=status, mode=operating_mode, requires_restart=True, actions=actions, reasons=reasons)

    if status == "critical_vram" or vram_level == "critical" or critical_vram_recent >= 2:
        cap = cap_tokens(critical_cap)
        reasons.append("Critical VRAM pressure detected; prefer soft throttles before another restart.")
        actions.append(HotControlAction("cap_max_tokens", "critical", "Reduce output length for new tests/benchmarks while VRAM is critical.", {"max_tokens": cap}))
        if pause_autotune_on_low_vram:
            actions.append(HotControlAction("pause_autotuning", "critical", "Do not run profile ladder or fast candidates while VRAM is critical."))
        if block_fast_on_low_vram:
            actions.append(HotControlAction("block_fast_mode", "critical", "Fast/long-context upgrades are temporarily blocked until Healthwatch is healthy."))
        if prefer_hot_control_before_restart:
            actions.append(HotControlAction("prefer_recovery_next_cold_change", "warning", "If pressure persists, switch to recovery via cold-control policy."))
        if prompt_is_long:
            actions.append(HotControlAction("warn_long_generation", "warning", "Prompt/context target is large while VRAM is critical.", {"input_tokens_estimate": request_profile.input_tokens_estimate}))
        return HotControlPlan(ok=True, state="critical_vram", mode=operating_mode, requires_restart=False, actions=actions, reasons=reasons)

    if status == "low_vram" or vram_level == "low" or low_vram_recent >= 2:
        cap = cap_tokens(low_cap)
        reasons.append("Low VRAM headroom detected; throttle new requests and avoid canary/fast tests.")
        actions.append(HotControlAction("cap_max_tokens", "warning", "Use a lower max_tokens default until VRAM returns to healthy.", {"max_tokens": cap}))
        if pause_autotune_on_low_vram:
            actions.append(HotControlAction("pause_canary_tests", "warning", "Canary/autotune tests should wait for better headroom."))
            actions.append(HotControlAction("pause_autotuning", "warning", "Autotuning should wait for better headroom."))
        if block_fast_on_low_vram:
            actions.append(HotControlAction("block_fast_mode", "warning", "Fast candidates should be recommendation-only while VRAM is low."))
        if prompt_is_long:
            actions.append(HotControlAction("warn_long_generation", "warning", "Prompt/context target is large while VRAM is low.", {"input_tokens_estimate": request_profile.input_tokens_estimate}))
        return HotControlPlan(ok=True, state="low_vram", mode=operating_mode, requires_restart=False, actions=actions, reasons=reasons)

    # Request-mode aware soft guardrails.
    if prompt_is_long or (operating_mode in {"long_context", "reasoning", "coding"} and int(requested_max_tokens) >= long_context_token_threshold):
        reasons.append("Large prompt/output target in a heavy mode; keep Healthwatch active and avoid parallel lab tests.")
        actions.append(HotControlAction("warn_long_generation", "info", "Large max_tokens in heavy modes can increase latency and memory pressure.", {"max_tokens": int(requested_max_tokens)}))
        return HotControlPlan(ok=True, state="watch", mode=operating_mode, requires_restart=False, actions=actions, reasons=reasons)

    reasons.append("Runtime looks healthy; no soft throttle needed.")
    actions.append(HotControlAction("noop", "ok", "No hot-control action required."))
    return HotControlPlan(ok=True, state="healthy", mode=operating_mode, requires_restart=False, actions=actions, reasons=reasons)


def _count_recent(samples: List[Dict[str, Any]], levels: set[str], limit: int = 5) -> int:
    recent = samples[-max(1, int(limit)) :]
    return sum(1 for s in recent if str(s.get("status_level")) in levels)
