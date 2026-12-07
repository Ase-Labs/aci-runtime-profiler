from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import time
from typing import Any, Dict, Iterable, List, Optional

from aci.adaptive.profile_ladder import build_profile_ladder, profile_summary
from aci.adaptive.request_analyzer import RequestProfile
from aci.adaptive.runtime_score import score_profile
from aci.benchmark.start_benchmark import start_and_validate
from aci.config import load_settings
from aci.fingerprint.model_fingerprint import ModelFingerprint
from aci.hardware.hardware_profiler import HardwareProfile, vram_headroom
from aci.memory.known_combinations import KnownCombinationMemory, TRUST_ORDER
from aci.memory.profile_memory import ProfileMemory
from aci.models import RuntimeProfile


@dataclass
class ProfileDiff:
    profile_a: Dict[str, Any]
    profile_b: Dict[str, Any]
    changed: Dict[str, Dict[str, Any]]
    summary: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AutotuneCandidate:
    profile: RuntimeProfile
    static_score: Dict[str, Any]
    order: int
    selected_for_test: bool
    skip_reason: Optional[str] = None
    benchmark: Optional[Dict[str, Any]] = None
    lab_score: Optional[float] = None
    result_status: str = "planned"

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["profile"] = self.profile.to_dict()
        return data


@dataclass
class AutotunePlan:
    ok: bool
    created_at: str
    operating_mode: str
    max_profiles: int
    max_minutes: float
    canary_max_tokens: int
    include_fast: bool
    reason: str
    vram_headroom: Dict[str, Any]
    candidates: List[AutotuneCandidate]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["candidates"] = [c.to_dict() for c in self.candidates]
        return data


@dataclass
class AutotuneRunResult:
    ok: bool
    created_at: str
    operating_mode: str
    tested: List[Dict[str, Any]]
    best_profile: Optional[Dict[str, Any]]
    best_record: Optional[Dict[str, Any]]
    rollback_profile: Optional[Dict[str, Any]]
    reason: str
    plan: Dict[str, Any]
    after_run: str = "restore_previous"
    final_runtime_action: str = "none"
    final_runtime_result: Optional[Dict[str, Any]] = None
    time_limit_reached: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AutotuningLab:
    """Controlled profile-ladder canary lab.

    This module is intentionally conservative: it builds a small candidate list,
    tests with a bounded canary prompt, records stable/blocked outcomes, and
    always leaves fast upgrades as measured candidates rather than blindly
    marking them golden.
    """

    def __init__(
        self,
        runner: Any,
        known_memory: Optional[KnownCombinationMemory] = None,
        profile_memory: Optional[ProfileMemory] = None,
    ):
        self.runner = runner
        self.known_memory = known_memory or KnownCombinationMemory()
        self.profile_memory = profile_memory or ProfileMemory()

    def build_plan(
        self,
        base_profile: RuntimeProfile,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        request: RequestProfile,
        max_profiles: Optional[int] = None,
        max_minutes: Optional[float] = None,
        include_fast: bool = True,
    ) -> AutotunePlan:
        cfg = _lab_settings()
        max_profiles = int(max_profiles or cfg.get("max_profiles", 4))
        max_profiles = max(1, min(max_profiles, int(cfg.get("hard_max_profiles", 6))))
        max_minutes = float(max_minutes or cfg.get("max_minutes", 10.0))
        canary_max_tokens = int(cfg.get("canary_max_tokens", 128))
        head = vram_headroom(hardware)
        level = str(head.get("level", "unknown"))
        allow_fast_when_low = bool(cfg.get("allow_fast_when_vram_low", False))

        ladder = build_profile_ladder(base_profile, model_fp, hardware, request)
        candidates: List[AutotuneCandidate] = []
        seen = set()
        order = 0
        for profile in ladder:
            if profile.id in seen:
                continue
            seen.add(profile.id)
            score = score_profile(profile, hardware, request).to_dict()
            skip_reason = None
            risk = profile.risk_level or ""
            if not include_fast and "fast" in risk:
                skip_reason = "fast_candidate_disabled"
            elif level in {"critical", "low"} and "fast" in risk and not allow_fast_when_low:
                skip_reason = f"fast_candidate_blocked_by_{level}_vram"
            candidates.append(
                AutotuneCandidate(
                    profile=profile,
                    static_score=score,
                    order=order,
                    selected_for_test=skip_reason is None,
                    skip_reason=skip_reason,
                )
            )
            order += 1

        testable = [c for c in candidates if c.selected_for_test]
        testable_sorted = sorted(testable, key=lambda c: (c.static_score.get("score", 0), -c.order), reverse=True)
        allowed_ids = {c.profile.id for c in testable_sorted[:max_profiles]}
        for c in candidates:
            if c.selected_for_test and c.profile.id not in allowed_ids:
                c.selected_for_test = False
                c.skip_reason = "max_profile_limit"

        reason = "Autotuning-Plan erzeugt: Recovery/Safe/Balanced/Fast werden begrenzt per Mini-Canary getestet."
        return AutotunePlan(
            ok=True,
            created_at=_now(),
            operating_mode=request.operation_mode,
            max_profiles=max_profiles,
            max_minutes=max_minutes,
            canary_max_tokens=canary_max_tokens,
            include_fast=include_fast,
            reason=reason,
            vram_headroom=head,
            candidates=candidates,
        )

    def run(
        self,
        base_profile: RuntimeProfile,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        request: RequestProfile,
        prompt: str,
        max_profiles: Optional[int] = None,
        max_minutes: Optional[float] = None,
        include_fast: bool = True,
        confirm: bool = False,
        after_run: str = "restore_previous",
    ) -> AutotuneRunResult:
        if not confirm:
            raise ValueError("Autotuning run requires confirm=true")
        after_run = after_run or "restore_previous"
        if after_run not in {"restore_previous", "keep_best", "stop_runtime"}:
            raise ValueError("after_run must be restore_previous, keep_best, or stop_runtime")
        plan = self.build_plan(base_profile, model_fp, hardware, request, max_profiles=max_profiles, max_minutes=max_minutes, include_fast=include_fast)
        cfg = _lab_settings()
        canary_tokens = min(int(request.target_output_tokens), int(cfg.get("canary_max_tokens", 128)))
        timeout_s = float(cfg.get("canary_timeout_s", 240.0))
        post_start_stop = bool(cfg.get("stop_between_candidates", True))
        tested: List[Dict[str, Any]] = []
        best: Optional[Dict[str, Any]] = None
        best_score = -10_000.0
        rollback_profile = getattr(self.runner, "active_profile", None)
        started_mono = time.monotonic()
        deadline_mono = started_mono + max(0.1, float(plan.max_minutes)) * 60.0
        time_limit_reached = False

        for candidate in [c for c in plan.candidates if c.selected_for_test]:
            remaining_s = deadline_mono - time.monotonic()
            if remaining_s <= 0:
                time_limit_reached = True
                candidate.selected_for_test = False
                candidate.skip_reason = "max_minutes_reached"
                candidate.result_status = "skipped_time_limit"
                tested.append(candidate.to_dict())
                continue
            candidate_timeout_s = max(1.0, min(float(timeout_s), float(remaining_s)))
            if post_start_stop:
                try:
                    self.runner.stop()
                except Exception:
                    pass
            benchmark = start_and_validate(
                self.runner,
                candidate.profile,
                wait_timeout_s=candidate_timeout_s,
                run_prompt=True,
                prompt=prompt,
                max_tokens=canary_tokens,
            ).to_dict()
            candidate.benchmark = benchmark
            if time.monotonic() >= deadline_mono:
                time_limit_reached = True
            status = _status_from_benchmark(benchmark)
            candidate.result_status = status
            candidate.lab_score = lab_score(candidate.static_score, benchmark)
            rec = self.known_memory.record_result(candidate.profile, model_fp, hardware, request.operation_mode, status, benchmark)
            self.profile_memory.record_benchmark(candidate.profile, {"autotune_canary": benchmark, "lab_score": candidate.lab_score})
            if status in {"canary_passed", "prompt_passed", "success"}:
                self.profile_memory.record_success(candidate.profile, metrics={"source": "autotuning_lab", "benchmark": benchmark, "lab_score": candidate.lab_score})
            else:
                self.profile_memory.record_failure(candidate.profile, error_class="autotune_canary_failed", reason=str(benchmark.get("reason", status)))
            item = candidate.to_dict()
            item["known_record"] = rec.get("profile_record")
            tested.append(item)
            if candidate.lab_score is not None and candidate.lab_score > best_score and status in {"canary_passed", "prompt_passed", "success"}:
                best_score = candidate.lab_score
                best = {"profile": candidate.profile.to_dict(), "lab_score": candidate.lab_score, "known_record": rec.get("profile_record")}

        final_runtime_action, final_runtime_result = self._finalize_runtime(after_run, rollback_profile, best, timeout_s)

        if best:
            reason = f"Bestes Canary-Profil gefunden: {best['profile'].get('label')} mit Lab-Score {best_score:.2f}."
            ok = True
        else:
            reason = "Kein Profil hat den Canary-Test bestanden. Recovery/Last-Stable bleibt empfohlen."
            ok = False
        if time_limit_reached:
            reason += " Autotuning wurde durch max_minutes begrenzt."
        return AutotuneRunResult(
            ok=ok,
            created_at=_now(),
            operating_mode=request.operation_mode,
            tested=tested,
            best_profile=best.get("profile") if best else None,
            best_record=best.get("known_record") if best else None,
            rollback_profile=rollback_profile.to_dict() if rollback_profile else None,
            reason=reason,
            plan=plan.to_dict(),
            after_run=after_run,
            final_runtime_action=final_runtime_action,
            final_runtime_result=final_runtime_result,
            time_limit_reached=time_limit_reached,
        )

    def _finalize_runtime(
        self,
        after_run: str,
        rollback_profile: Optional[RuntimeProfile],
        best: Optional[Dict[str, Any]],
        timeout_s: float,
    ) -> tuple[str, Dict[str, Any]]:
        """Make the runtime state explicit after an autotuning run.

        Default behavior is conservative: restore the previous runtime if one
        existed. This prevents a tuning lab run from silently leaving a tested
        candidate active.
        """
        if after_run == "stop_runtime":
            try:
                return "stop_runtime", self.runner.stop()
            except Exception as exc:
                return "stop_runtime_failed", {"ok": False, "error": str(exc)}

        if after_run == "keep_best":
            if not best or not best.get("profile"):
                return "keep_best_no_best", {"ok": False, "reason": "No best profile found"}
            profile = _profile_from_payload(best.get("profile") or {})
            try:
                try:
                    self.runner.stop()
                except Exception:
                    pass
                result = start_and_validate(
                    self.runner,
                    profile,
                    wait_timeout_s=min(float(timeout_s), 120.0),
                    run_prompt=False,
                    prompt="",
                    max_tokens=1,
                ).to_dict()
                return "keep_best", result
            except Exception as exc:
                return "keep_best_failed", {"ok": False, "error": str(exc)}

        # restore_previous
        if rollback_profile:
            try:
                try:
                    self.runner.stop()
                except Exception:
                    pass
                result = start_and_validate(
                    self.runner,
                    rollback_profile,
                    wait_timeout_s=min(float(timeout_s), 120.0),
                    run_prompt=False,
                    prompt="",
                    max_tokens=1,
                ).to_dict()
                return "restore_previous", result
            except Exception as exc:
                return "restore_previous_failed", {"ok": False, "error": str(exc)}
        try:
            return "restore_previous_no_previous_stop", self.runner.stop()
        except Exception as exc:
            return "restore_previous_stop_failed", {"ok": False, "error": str(exc)}



def compare_profiles(profile_a: RuntimeProfile, profile_b: RuntimeProfile) -> ProfileDiff:
    keys = ["ctx", "threads", "ngl", "batch", "ubatch", "tensor_split", "main_gpu", "split_mode", "parallel", "flash_attn", "jinja", "risk_level"]
    changed: Dict[str, Dict[str, Any]] = {}
    summary: List[str] = []
    for key in keys:
        a = getattr(profile_a, key, None)
        b = getattr(profile_b, key, None)
        if a != b:
            changed[key] = {"a": a, "b": b}
            summary.append(f"{key}: {a} → {b}")
    if not summary:
        summary.append("Profile sind in den wichtigsten Runtime-Knobs identisch.")
    return ProfileDiff(profile_a=profile_a.to_dict(), profile_b=profile_b.to_dict(), changed=changed, summary=summary)


def lab_score(static_score: Dict[str, Any], benchmark: Dict[str, Any]) -> float:
    score = float(static_score.get("score", 0.0))
    if benchmark.get("ok"):
        score += 35.0
    else:
        score -= 40.0
    prompt = benchmark.get("prompt_test") or {}
    tps = prompt.get("tokens_per_second")
    if isinstance(tps, (int, float)):
        score += min(25.0, float(tps) * 2.0)
    health = benchmark.get("health") or {}
    if health.get("ready"):
        score += 8.0
    samples = benchmark.get("post_start_samples") or []
    bad = [s for s in samples if str(s.get("status_level")) in {"critical_vram", "dead", "starting_or_unready"}]
    if bad:
        score -= 35.0
    hw = benchmark.get("hardware_after") or {}
    min_free = _min_vram_free(hw)
    if min_free is not None:
        score += min(12.0, max(0.0, min_free / 1000.0))
    return round(score, 2)


def _status_from_benchmark(benchmark: Dict[str, Any]) -> str:
    if benchmark.get("ok"):
        return "canary_passed"
    reason = str(benchmark.get("reason", "")).lower()
    if "oom" in reason or "out of memory" in reason:
        return "oom"
    if "timeout" in reason:
        return "timeout"
    return "failure"


def _min_vram_free(hw: Dict[str, Any]) -> Optional[float]:
    vals: List[float] = []
    for gpu in hw.get("gpus") or []:
        if not isinstance(gpu, dict):
            continue
        free = gpu.get("memory_free_mb")
        total = gpu.get("memory_total_mb")
        used = gpu.get("memory_used_mb")
        if isinstance(free, (int, float)):
            vals.append(float(free))
        elif isinstance(total, (int, float)) and isinstance(used, (int, float)):
            vals.append(float(total) - float(used))
    return min(vals) if vals else None


def _lab_settings() -> Dict[str, Any]:
    settings = load_settings()
    return dict(settings.get("autotuning") or {})


def _profile_from_payload(data: Dict[str, Any]) -> RuntimeProfile:
    fields = RuntimeProfile.__dataclass_fields__.keys()
    clean = {k: v for k, v in dict(data).items() if k in fields}
    return RuntimeProfile(**clean)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
