from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from aci.benchmark.prompt_benchmark import PromptBenchmarkResult, run_prompt_benchmark
from aci.benchmark.runtime_health import RuntimeHealth, wait_until_ready
from aci.hardware.hardware_profiler import get_hardware_profile
from aci.models import RuntimeProfile
from aci.runtime.llama_server_runner import LlamaServerRunner


@dataclass
class StartHealthBenchmark:
    ok: bool
    start_result: Dict[str, Any]
    health: Optional[Dict[str, Any]]
    prompt_test: Optional[Dict[str, Any]]
    hardware_after: Optional[Dict[str, Any]]
    profile_id: str
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def start_and_validate(
    runner: LlamaServerRunner,
    profile: RuntimeProfile,
    wait_timeout_s: float = 180.0,
    run_prompt: bool = True,
    prompt: str = "Erkläre Photosynthese in zwei kurzen Sätzen.",
    max_tokens: int = 96,
) -> StartHealthBenchmark:
    start_result = runner.start(profile)
    already_running = start_result.get("error_class") == "already_running"
    if not start_result.get("ok") and not already_running:
        return StartHealthBenchmark(False, start_result, None, None, get_hardware_profile().to_dict(), profile.id, str(start_result.get("reason", "start failed")))

    health: RuntimeHealth = wait_until_ready(profile, timeout_s=wait_timeout_s, interval_s=2.0)
    prompt_result: Optional[PromptBenchmarkResult] = None
    if health.ready and run_prompt:
        prompt_result = run_prompt_benchmark(profile, prompt=prompt, max_tokens=max_tokens)

    ok = bool(health.ready and (prompt_result.ok if prompt_result else True))
    if ok:
        if prompt_result and prompt_result.response_status == "reasoning_only_length":
            reason = "Runtime ready; reasoning-only output detected before token limit. Treat as bootable_partial, not load failure."
        else:
            reason = "Runtime ready and prompt test passed" if prompt_result else "Runtime ready"
    elif not health.ready:
        reason = health.reason
    else:
        reason = prompt_result.error or "Prompt test failed or returned empty output"

    return StartHealthBenchmark(
        ok=ok,
        start_result=start_result,
        health=health.to_dict(),
        prompt_test=prompt_result.to_dict() if prompt_result else None,
        hardware_after=get_hardware_profile().to_dict(),
        profile_id=profile.id,
        reason=reason,
    )
