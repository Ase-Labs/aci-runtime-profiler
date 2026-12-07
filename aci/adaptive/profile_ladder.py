from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List

from aci.adaptive.request_analyzer import RequestProfile
from aci.fingerprint.model_fingerprint import ModelFingerprint
from aci.hardware.hardware_profiler import HardwareProfile
from aci.models import RuntimeProfile
from aci.modes.operating_modes import get_operating_mode


def build_profile_ladder(
    base: RuntimeProfile,
    model_fp: ModelFingerprint,
    hardware: HardwareProfile,
    request: RequestProfile,
) -> List[RuntimeProfile]:
    """Create safe/balanced/fast/recovery profile candidates.

    The ladder is intentionally conservative. It does not try every parameter
    combination; it creates a small safe search space that can be validated and
    remembered per model/workstation/request class.
    """
    gpu_count = len(hardware.gpus)
    high_ram = hardware.ram_total_gb >= 128
    ultra = model_fp.size_class == "ultra_large"
    large = model_fp.size_class in {"large", "ultra_large"}

    candidates: List[RuntimeProfile] = []

    recovery = replace(base)
    recovery.id = f"{base.id}_adaptive_recovery"
    recovery.label = "Adaptive Recovery Profile"
    recovery.ctx = min(base.ctx, 4096)
    recovery.ngl = min(base.ngl, 8 if gpu_count else 0)
    recovery.batch = _min_optional(base.batch, 128)
    recovery.ubatch = _min_optional(base.ubatch, 32)
    recovery.risk_level = "recovery"
    recovery.reason = "Lowest-risk recovery profile for failed or memory-critical runs."
    candidates.append(recovery)

    safe = replace(base)
    safe.id = f"{base.id}_adaptive_safe"
    safe.label = "Adaptive Safe Profile"
    safe.ctx = min(base.ctx, 8192 if ultra else base.ctx)
    safe.ngl = min(base.ngl, 16 if ultra else 24 if large else base.ngl)
    safe.batch = _min_optional(base.batch, 256 if ultra else 512)
    safe.ubatch = _min_optional(base.ubatch, 64 if ultra else 128)
    safe.risk_level = "safe"
    safe.reason = "Safe adaptive profile with reduced memory pressure."
    candidates.append(safe)

    balanced = replace(base)
    balanced.id = f"{base.id}_adaptive_balanced"
    balanced.label = "Adaptive Balanced Profile"
    balanced.ctx = _balanced_ctx(base.ctx, request, ultra)
    balanced.ngl = _balanced_ngl(base.ngl, model_fp, hardware)
    balanced.batch = _default_optional(base.batch, 512 if not ultra else 512)
    balanced.ubatch = _default_optional(base.ubatch, 128 if not ultra else 128)
    balanced.risk_level = "balanced_candidate"
    balanced.reason = "Balanced adaptive profile for normal use on this hardware class."
    candidates.append(balanced)

    fast = replace(base)
    fast.id = f"{base.id}_adaptive_fast_candidate"
    fast.label = "Adaptive Fast Candidate"
    fast.ctx = balanced.ctx
    fast.ngl = _fast_ngl(balanced.ngl, model_fp, hardware)
    fast.batch = _default_optional(base.batch, 512)
    fast.ubatch = _default_optional(base.ubatch, 128)
    fast.risk_level = "fast_candidate"
    fast.reason = "Higher-offload candidate. Validate with telemetry before marking stable."
    candidates.append(fast)

    long_ctx = replace(base)
    long_ctx.id = f"{base.id}_adaptive_long_context"
    long_ctx.label = "Adaptive Long Context Profile"
    long_ctx.ctx = max(base.ctx, _round_ctx(request.input_tokens_estimate + request.target_output_tokens + 2048))
    long_ctx.ngl = max(0, min(balanced.ngl, balanced.ngl - (4 if ultra else 2)))
    long_ctx.batch = _min_optional(base.batch, 256)
    long_ctx.ubatch = _min_optional(base.ubatch, 64)
    long_ctx.risk_level = "long_context_candidate"
    long_ctx.reason = "Protects context capacity by lowering pressure-sensitive knobs."
    candidates.append(long_ctx)

    candidates = _apply_operating_mode(candidates, base, model_fp, hardware, request)
    return _dedupe_profiles(candidates)


def profile_summary(profile: RuntimeProfile) -> Dict[str, Any]:
    return {
        "id": profile.id,
        "label": profile.label,
        "ctx": profile.ctx,
        "ngl": profile.ngl,
        "batch": profile.batch,
        "ubatch": profile.ubatch,
        "tensor_split": profile.tensor_split,
        "main_gpu": profile.main_gpu,
        "risk_level": profile.risk_level,
        "reason": profile.reason,
    }



def _apply_operating_mode(
    candidates: List[RuntimeProfile],
    base: RuntimeProfile,
    model_fp: ModelFingerprint,
    hardware: HardwareProfile,
    request: RequestProfile,
) -> List[RuntimeProfile]:
    """Bias the ladder toward the user-facing operating mode.

    The mode does not replace telemetry. It creates a small, explainable profile
    candidate that reflects the user's goal. The policy still scores all
    candidates with current hardware state and experience hints.
    """
    mode = get_operating_mode(request.operation_mode)
    if mode.id in {"auto", "expert"}:
        return candidates

    gpu_count = len(hardware.gpus)
    ultra = model_fp.size_class == "ultra_large"
    large = model_fp.size_class in {"large", "ultra_large"}

    p = replace(base)
    p.id = f"{base.id}_mode_{mode.id}"
    p.label = f"Modus: {mode.label}"
    p.reason = f"Betriebsmodus '{mode.label}': {mode.goal}"
    p.risk_level = f"mode_{mode.id}"
    p.parallel = 1

    if mode.id == "stable":
        p.ctx = min(base.ctx, 8192 if ultra else 16384)
        p.ngl = min(base.ngl, 16 if ultra else 32 if large else base.ngl)
        p.batch = _min_optional(base.batch, 256 if ultra else 512)
        p.ubatch = _min_optional(base.ubatch, 64 if ultra else 128)

    elif mode.id == "fast":
        p.ctx = min(base.ctx, 16384)
        p.ngl = _fast_ngl(_balanced_ngl(base.ngl, model_fp, hardware), model_fp, hardware)
        p.batch = _default_optional(base.batch, 512)
        p.ubatch = _default_optional(base.ubatch, 128)

    elif mode.id == "laptop_saver":
        p.ctx = min(base.ctx, 4096 if ultra else 8192)
        p.ngl = min(base.ngl, 8 if ultra else 16 if gpu_count else 0)
        p.batch = _min_optional(base.batch, 128)
        p.ubatch = _min_optional(base.ubatch, 32)
        p.tensor_split = base.tensor_split

    elif mode.id == "long_context":
        needed = request.input_tokens_estimate + request.target_output_tokens + 4096
        p.ctx = max(base.ctx, _round_ctx(needed))
        p.ngl = max(0, min(_balanced_ngl(base.ngl, model_fp, hardware), base.ngl) - (4 if ultra else 2))
        p.batch = _min_optional(base.batch, 256)
        p.ubatch = _min_optional(base.ubatch, 64)

    elif mode.id == "low_memory":
        p.ctx = min(base.ctx, 4096)
        p.ngl = min(base.ngl, 6 if ultra else 12 if gpu_count else 0)
        p.batch = _min_optional(base.batch, 128)
        p.ubatch = _min_optional(base.ubatch, 32)

    elif mode.id == "reasoning":
        needed = request.input_tokens_estimate + max(request.target_output_tokens, 384) + 2048
        p.ctx = max(min(base.ctx, 16384), _round_ctx(needed))
        p.ngl = _balanced_ngl(base.ngl, model_fp, hardware)
        p.batch = _min_optional(base.batch, 512)
        p.ubatch = _min_optional(base.ubatch, 128)

    elif mode.id == "coding":
        needed = request.input_tokens_estimate + max(request.target_output_tokens, 512) + 2048
        p.ctx = max(min(base.ctx, 16384), _round_ctx(needed))
        p.ngl = _balanced_ngl(base.ngl, model_fp, hardware)
        p.batch = _min_optional(base.batch, 512)
        p.ubatch = _min_optional(base.ubatch, 128)

    elif mode.id == "recovery":
        p.ctx = min(base.ctx, 4096)
        p.ngl = min(base.ngl, 4 if gpu_count else 0)
        p.batch = _min_optional(base.batch, 64)
        p.ubatch = _min_optional(base.ubatch, 16)

    # Put mode candidate right after recovery: conservative enough to inspect,
    # visible enough that policy can select it when scores fit.
    return [candidates[0], p] + candidates[1:]


def _balanced_ctx(base_ctx: int, request: RequestProfile, ultra: bool) -> int:
    needed = request.input_tokens_estimate + request.target_output_tokens + 1024
    if ultra and needed <= 8192:
        return min(base_ctx, 8192)
    return max(min(base_ctx, 16384), _round_ctx(needed))


def _balanced_ngl(base_ngl: int, model_fp: ModelFingerprint, hardware: HardwareProfile) -> int:
    if not hardware.gpus:
        return 0
    if model_fp.family == "qwen" and model_fp.parameter_hint_b and model_fp.parameter_hint_b >= 100:
        # Ahmet-validated neighborhood for dual 24 GB class: 24-28. Final choice is policy-scored.
        return max(base_ngl, 28) if "dual_gpu_24gb" in hardware.hardware_class else max(base_ngl, 20)
    if model_fp.size_class == "large":
        return max(base_ngl, 48)
    if model_fp.size_class == "ultra_large":
        return max(base_ngl, 24)
    return base_ngl


def _fast_ngl(balanced_ngl: int, model_fp: ModelFingerprint, hardware: HardwareProfile) -> int:
    if not hardware.gpus:
        return 0
    step = 4 if model_fp.size_class == "ultra_large" else 8
    return min(999, balanced_ngl + step)


def _round_ctx(value: int) -> int:
    for candidate in [4096, 8192, 16384, 32768, 65536, 131072]:
        if value <= candidate:
            return candidate
    return value


def _min_optional(value: int | None, upper: int) -> int | None:
    if value is None:
        return upper
    return min(value, upper)


def _default_optional(value: int | None, default: int) -> int | None:
    return value if value is not None else default


def _dedupe_profiles(profiles: List[RuntimeProfile]) -> List[RuntimeProfile]:
    seen = set()
    out: List[RuntimeProfile] = []
    for profile in profiles:
        key = (profile.ctx, profile.ngl, profile.batch, profile.ubatch, profile.tensor_split, profile.main_gpu)
        if key in seen:
            continue
        seen.add(key)
        out.append(profile)
    return out
