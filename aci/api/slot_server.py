from __future__ import annotations

from pathlib import Path
import logging
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from aci.adaptive.request_analyzer import analyze_request
from aci.autopilot.controller import AutopilotController
from aci.adaptive.runtime_policy import decide_runtime_profile
from aci.benchmark.prompt_benchmark import run_prompt_benchmark
from aci.benchmark.runtime_health import check_runtime_health
from aci.benchmark.start_benchmark import start_and_validate
from aci.config import ROOT, load_model_dirs, load_settings
from aci.cockpit.timeline import build_runtime_timeline, cockpit_snapshot
from aci.doctor.runtime_doctor import build_diagnostic_report, diagnose_runtime, render_markdown_report
from aci.doctor.model_doctor import diagnose_model, diagnose_models, render_model_doctor_markdown
from aci.doctor.installer_doctor import diagnose_installer, render_installer_doctor_markdown
from aci.environment.dependency_checker import check_dependencies
from aci.fingerprint.model_fingerprint import build_model_fingerprint
from aci.hardware.hardware_profiler import get_hardware_profile
from aci.healing.error_classifier import classify_error
from aci.index.model_index import ModelIndex
from aci.hotcontrol.hot_control import evaluate_hot_control
from aci.hotcontrol.state import HotControlState
from aci.hotcontrol.service import HotControlService
from aci.lab.autotuning_lab import AutotuningLab, compare_profiles
from aci.healing.self_healing_advisor import suggest_for_error
from aci.memory.experience_db import ExperienceDB
from aci.memory.known_combinations import KnownCombinationMemory
from aci.memory.profile_memory import ProfileMemory
from aci.modes.operating_modes import list_operating_modes
from aci.sessions.workload_sessions import (
    list_workload_sessions,
    session_request_defaults,
    get_workload_session,
    upsert_custom_workload_session,
    delete_custom_workload_session,
    export_workload_sessions,
    import_custom_workload_sessions,
    recommend_workload_session,
    workload_session_settings,
    custom_sessions_enabled,
    session_autopilot_enabled,
    session_autopilot_min_confidence,
    session_autopilot_switch_cooldown_s,
    session_autopilot_switch_mode,
    is_known_workload_session,
)
from aci.sessions.session_state import WorkloadSessionState
from aci.sessions.session_experience import SessionExperienceDB
from aci.policy.simulator import simulate_policy
from aci.models import RuntimeProfile
from aci.orchestrator.runtime_orchestrator import RuntimeOrchestrator, policy_strictness_modes
from aci.orchestrator.slot_experience import SlotExperienceDB
from aci.profiles.profile_registry import choose_profile
from aci.rollback.rollback_manager import RollbackManager
from aci.runtime.command_builder import build_llama_command
from aci.runtime.llama_server_runner import LlamaServerRunner
from aci.scanner.gguf_scanner import GGUFScanner
from aci.security import (
    OverrideError,
    apply_safe_profile_override,
    redact_sensitive,
    require_admin,
    security_status,
    docs_request_allowed,
)
from aci.version import NAME, VERSION
from aci.watch.healthwatch import HealthWatch

logger = logging.getLogger("aci.api")
app = FastAPI(title=NAME, version=VERSION)


@app.middleware("http")
async def security_docs_middleware(request: Request, call_next):
    if request.url.path in {"/docs", "/redoc", "/openapi.json"} and not docs_request_allowed(request):
        return PlainTextResponse("API docs disabled by security settings", status_code=404)
    return await call_next(request)

runner = LlamaServerRunner()
healthwatch = HealthWatch(runner)
hot_control_state = HotControlState()
hot_control_service = HotControlService(hot_control_state, healthwatch, runner)
autopilot = AutopilotController(runner, healthwatch, hot_control_service=hot_control_service)
model_index = ModelIndex()
workload_state = WorkloadSessionState()
session_experience = SessionExperienceDB()
orchestrator = RuntimeOrchestrator()
slot_experience = SlotExperienceDB()

ui_dir = ROOT / "ui"
if ui_dir.exists():
    app.mount("/ui", StaticFiles(directory=str(ui_dir)), name="ui")


class ModelRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=240)
    profile_override: Optional[Dict[str, Any]] = None
    confirm: bool = False


class BenchmarkRequest(ModelRequest):
    prompt: str = Field("Erkläre Photosynthese in zwei kurzen Sätzen.", min_length=1, max_length=200000)
    max_tokens: Optional[int] = Field(None, ge=1, le=8192)
    wait_timeout_s: float = Field(180.0, ge=1.0, le=7200.0)
    run_prompt: bool = True
    adaptive: bool = False
    operating_mode: str = Field("auto", min_length=1, max_length=64)
    workload_session_id: Optional[str] = Field(None, max_length=80)


class HealthWatchRequest(BaseModel):
    interval_s: float = Field(3.0, ge=1.0, le=60.0)
    max_history: int = Field(240, ge=1, le=10000)


class AutopilotModeRequest(BaseModel):
    mode: str = Field("observe", pattern="^(observe|assist|auto)$")


class AutopilotApplyRequest(BaseModel):
    confirm: bool = False
    plan_id: Optional[str] = Field(None, max_length=240)


class KnownCombinationRequest(BenchmarkRequest):
    require_trusted: bool = True


class MarkGoldenRequest(ModelRequest):
    operating_mode: str = Field("auto", min_length=1, max_length=64)
    note: str = Field("manual", max_length=500)


class AutotuneRequest(BenchmarkRequest):
    max_profiles: int = Field(4, ge=1, le=6)
    max_minutes: float = Field(10.0, ge=1.0, le=60.0)
    include_fast: bool = True
    after_run: str = Field("restore_previous", pattern="^(restore_previous|keep_best|stop_runtime)$")


class ProfilePayload(BaseModel):
    profile: Dict[str, Any]


class ProfileDiffRequest(BaseModel):
    profile_a: Dict[str, Any]
    profile_b: Dict[str, Any]


class ErrorRequest(BaseModel):
    log_text: str = Field(..., min_length=1, max_length=200000)
    model_id: Optional[str] = Field(None, max_length=240)


class DoctorRequest(BaseModel):
    log_text: str = Field("", max_length=200000)
    include_history: bool = True
    share_safe: bool = True


class ModelDoctorRequest(ModelRequest):
    include_profile: bool = True



class HotControlRequest(BaseModel):
    prompt: str = Field("", max_length=200000)
    max_tokens: Optional[int] = Field(None, ge=1, le=8192)
    operating_mode: str = Field("auto", min_length=1, max_length=64)
    force_sample: bool = False


class TimelineRequest(BaseModel):
    limit: int = Field(200, ge=1, le=1000)

class WorkloadDefaultsRequest(BaseModel):
    session_id: str = Field("stable_production", min_length=1, max_length=80)
    max_tokens: Optional[int] = Field(None, ge=1, le=8192)
    refresh_hot_control: bool = False
    prompt: str = Field("", max_length=200000)


class WorkloadActivateRequest(BaseModel):
    session_id: str = Field("stable_production", min_length=1, max_length=80)
    source: str = Field("ui", max_length=80)


class CustomWorkloadSessionRequest(BaseModel):
    id: str = Field(..., min_length=2, max_length=64)
    label: str = Field(..., min_length=1, max_length=120)
    description: str = Field("Benutzerdefinierte Workload Session.", max_length=1000)
    operating_mode: str = Field("auto", min_length=1, max_length=64)
    default_max_tokens: int = Field(256, ge=1, le=8192)
    allow_fast: bool = True
    allow_autotune: bool = True
    allow_canary: bool = True
    prefer_hot_control: bool = True
    risk_bias: str = Field("custom", max_length=64)
    notes: list[str] = []


class WorkloadDeleteRequest(BaseModel):
    session_id: str = Field(..., min_length=2, max_length=64)


class WorkloadImportRequest(BaseModel):
    sessions: list[Dict[str, Any]] = []
    replace: bool = False


class WorkloadRecommendRequest(BaseModel):
    prompt: str = Field("", max_length=200000)
    model_id: Optional[str] = Field(None, max_length=240)
    max_tokens: Optional[int] = Field(None, ge=1, le=8192)
    operating_mode: str = Field("auto", min_length=1, max_length=64)
    activate: bool = False
    refresh_hot_control: bool = False
    top_k: int = Field(3, ge=1, le=10)


class OrchestratorSlotRequest(BaseModel):
    id: str = Field(..., min_length=2, max_length=64)
    label: str = Field(..., min_length=1, max_length=120)
    role: str = Field("custom", min_length=1, max_length=64)
    session_id: str = Field("stable_production", min_length=1, max_length=80)
    model_id: Optional[str] = Field(None, max_length=240)
    profile_id: Optional[str] = Field(None, max_length=240)
    port: Optional[int] = Field(None, ge=1, le=65535)
    priority: int = Field(50, ge=0, le=100)
    enabled: bool = True
    fallback_slot_id: Optional[str] = Field(None, max_length=64)
    allow_start: bool = True
    allow_autotune: bool = False
    allow_recovery: bool = False
    notes: list[str] = []


class OrchestratorDeleteRequest(BaseModel):
    slot_id: str = Field(..., min_length=2, max_length=64)


class OrchestratorActivateRequest(BaseModel):
    slot_id: str = Field(..., min_length=2, max_length=64)
    source: str = Field("ui", max_length=80)


class OrchestratorRouteRequest(BaseModel):
    prompt: str = Field("", max_length=200000)
    model_id: Optional[str] = Field(None, max_length=240)
    max_tokens: Optional[int] = Field(None, ge=1, le=8192)
    operating_mode: str = Field("auto", min_length=1, max_length=64)
    top_k: int = Field(3, ge=1, le=10)
    refresh_hot_control: bool = False
    activate_slot: bool = False
    start_intent: bool = False


class OrchestratorSimulateRequest(BaseModel):
    scenario: str = Field("low_vram", min_length=1, max_length=64)
    prompt: str = Field("", max_length=200000)
    model_id: Optional[str] = Field(None, max_length=240)
    max_tokens: Optional[int] = Field(None, ge=1, le=8192)
    operating_mode: str = Field("auto", min_length=1, max_length=64)
    top_k: int = Field(3, ge=1, le=10)
    start_intent: bool = True
    strictness_mode: Optional[str] = Field(None, max_length=32)


class OrchestratorStartRequest(BenchmarkRequest):
    slot_id: Optional[str] = Field(None, max_length=64)
    route_first: bool = True
    force_slot: bool = False


class PolicySimulationRequest(BaseModel):
    scenario: str = Field("low_vram", min_length=1, max_length=64)
    samples: Optional[list[Dict[str, Any]]] = None
    prompt: str = Field("", max_length=200000)
    max_tokens: Optional[int] = Field(None, ge=1, le=8192)
    operating_mode: str = Field("auto", min_length=1, max_length=64)



def _models(force: bool = False):
    return model_index.scan(load_model_dirs(), force=force)


def _find_model(model_id: str):
    for model in _models():
        if model.id == model_id:
            return model
    raise HTTPException(status_code=404, detail=f"Model not found: {model_id}")


def _profile_for_request(req: ModelRequest):
    settings = load_settings()
    hardware = get_hardware_profile().to_dict()
    model = _find_model(req.model_id)
    profile = choose_profile(model, settings, hardware)
    try:
        apply_safe_profile_override(profile, req.profile_override)
    except OverrideError as exc:
        raise HTTPException(status_code=400, detail=exc.audit.to_dict())
    return model, profile




def _known_for_request(req: BenchmarkRequest):
    settings = load_settings()
    hardware = get_hardware_profile()
    model = _find_model(req.model_id)
    base = choose_profile(model, settings, hardware.to_dict())
    try:
        apply_safe_profile_override(base, req.profile_override)
    except OverrideError as exc:
        raise HTTPException(status_code=400, detail=exc.audit.to_dict())
    model_fp = build_model_fingerprint(model)
    operation_mode = req.operating_mode or "auto"
    memory = KnownCombinationMemory()
    kcfg = settings.get("known_combinations") or {}
    min_grade = str(kcfg.get("fast_start_min_grade", "canary_passed")) if getattr(req, "require_trusted", True) else "stable_candidate"
    known = memory.get_best_known(model_fp, hardware, operation_mode, min_grade=min_grade)
    if not known and bool(kcfg.get("allow_similar_transfer", True)):
        known = memory.get_similar_best(model_fp, hardware, operation_mode, min_grade=min_grade)
    dirty = memory.dirty_check(model, model_fp, hardware, known) if known else None
    return model, model_fp, hardware, operation_mode, base, known, dirty


def _hot_state_settings() -> Dict[str, Any]:
    hcfg = (load_settings().get("hot_control") or {})
    return hcfg


def _hot_ttl_s() -> float:
    return float(_hot_state_settings().get("state_ttl_s", 120.0))


DEFAULT_MAX_TOKENS = 256


def _int_max_tokens(value: Optional[int], fallback: int = DEFAULT_MAX_TOKENS) -> int:
    try:
        if value is None:
            return int(fallback)
        return max(1, int(value))
    except Exception:
        return int(fallback)


def _refresh_hot_control(prompt: str = "", max_tokens: Optional[int] = None, operating_mode: str = "auto", force_sample: bool = False) -> Dict[str, Any]:
    return hot_control_service.evaluate_and_apply(
        prompt=prompt,
        max_tokens=_int_max_tokens(max_tokens),
        operating_mode=operating_mode,
        force_sample=force_sample,
    )


def _effective_max_tokens(requested: Optional[int]) -> int:
    base = _int_max_tokens(requested)
    return int(hot_control_service.request_defaults(base).get("effective_max_tokens", base))


def _session_apply_enabled(flag: str) -> bool:
    cfg = (load_settings().get("workload_sessions") or {})
    return bool(cfg.get(flag, True))


def _configured_default_session_id() -> str:
    try:
        sid = str((load_settings().get("workload_sessions") or {}).get("default_session") or "stable_production")
        return get_workload_session(sid).id
    except Exception:
        return "stable_production"


def _learning_context_for(model_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        hw = get_hardware_profile()
        return session_experience.learning_context(model_id=str(model_id or "*"), hardware_fingerprint=hw.fingerprint)
    except Exception:
        return session_experience.learning_context(model_id=str(model_id or "*"), hardware_fingerprint="*")


def _slot_learning_context_for(model_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        hw = get_hardware_profile()
        return slot_experience.learning_context(model_id=str(model_id or "*"), hardware_fingerprint=hw.fingerprint)
    except Exception:
        return slot_experience.learning_context(model_id=str(model_id or "*"), hardware_fingerprint="*")


def _orchestrator_learning_context_for(model_id: Optional[str] = None) -> Dict[str, Any]:
    ctx = dict(_learning_context_for(model_id))
    slot_ctx = _slot_learning_context_for(model_id)
    ctx.update(slot_ctx)
    return ctx


def _orchestrator_route_for(req: Any, *, refresh_hot_control: bool = False, top_k: int = 3) -> Dict[str, Any]:
    prompt = str(getattr(req, "prompt", "") or "")
    max_tokens = getattr(req, "max_tokens", None)
    operating_mode = str(getattr(req, "operating_mode", "auto") or "auto")
    if refresh_hot_control:
        try:
            hot_control_service.refresh_if_stale(max_tokens=_int_max_tokens(max_tokens), prompt=prompt, operating_mode=operating_mode)
        except Exception:
            pass
    model_id = getattr(req, "model_id", None)
    return orchestrator.route(
        prompt=prompt,
        max_tokens=max_tokens,
        operating_mode=operating_mode,
        model_id=model_id,
        health_window=healthwatch.to_dict().get("window_summary") or {},
        hot_control_state=hot_control_state.to_dict(),
        learning_context=_orchestrator_learning_context_for(model_id),
        top_k=top_k,
        start_intent=bool(getattr(req, "start_intent", False) or req.__class__.__name__ == "OrchestratorStartRequest"),
    )


def _record_session_experience(
    session_defaults: Dict[str, Any] | None,
    status: str,
    metrics: Dict[str, Any] | None,
    *,
    model: Any | None = None,
    profile: Any | None = None,
    source: str = "api",
) -> Dict[str, Any]:
    session_defaults = session_defaults or {}
    sid = str(session_defaults.get("session_id") or workload_state.active_session_id())
    model_id = str(getattr(model, "id", None) or getattr(profile, "model_id", None) or "*")
    try:
        model_fp = build_model_fingerprint(model).fingerprint if model is not None else "*"
    except Exception:
        model_fp = "*"
    try:
        hw_fp = get_hardware_profile().fingerprint
    except Exception:
        hw_fp = "*"
    payload = dict(metrics or {})
    payload.setdefault("workload_session", session_defaults)
    return session_experience.record(
        sid,
        status,
        payload,
        model_id=model_id,
        model_fingerprint=model_fp,
        hardware_fingerprint=hw_fp,
        profile=profile,
        source=source,
    )


def _record_slot_experience(
    slot_id: str | None,
    status: str,
    metrics: Dict[str, Any] | None,
    *,
    model: Any | None = None,
    profile: Any | None = None,
    session_id: str | None = None,
    source: str = "api",
) -> Dict[str, Any]:
    if not slot_id:
        return {"ok": False, "skipped": True, "reason": "no slot id"}
    model_id = str(getattr(model, "id", None) or getattr(profile, "model_id", None) or "*")
    try:
        hw_fp = get_hardware_profile().fingerprint
    except Exception:
        hw_fp = "*"
    return slot_experience.record(
        str(slot_id),
        status,
        dict(metrics or {}),
        model_id=model_id,
        hardware_fingerprint=hw_fp,
        profile_id=getattr(profile, "id", None),
        session_id=session_id,
        source=source,
    )




def _record_active_slot_experience(
    status: str,
    metrics: Dict[str, Any] | None,
    *,
    model: Any | None = None,
    profile: Any | None = None,
    session_id: str | None = None,
    source: str = "api",
) -> Dict[str, Any]:
    try:
        ocfg = load_settings().get("orchestrator") or {}
        if not bool(ocfg.get("enabled", True)):
            return {"ok": False, "skipped": True, "reason": "orchestrator disabled"}
        scfg = dict((ocfg.get("slot_experience") or {}) or {})
        source_flag = {
            "prompt_benchmark": "record_benchmark_prompt",
            "start_health": "record_start_health",
            "known_combination_fast_start": "record_known_fast_start",
            "autotune_run": "record_autotune_run",
        }.get(str(source or ""))
        if source_flag and not bool(scfg.get(source_flag, True)):
            return {"ok": False, "skipped": True, "reason": f"{source_flag}=false"}
        slot = orchestrator.active_slot()
        payload = dict(metrics or {})
        payload.setdefault("slot_assignment", {
            "method": "active_slot_inferred",
            "active_slot_id": getattr(slot, "id", None),
            "note": "This result came from a raw/non-orchestrator path and is attached to the currently active slot as a weaker learning signal.",
        })
        return _record_slot_experience(
            getattr(slot, "id", None),
            status,
            payload,
            model=model,
            profile=profile,
            session_id=session_id or getattr(slot, "session_id", None),
            source=f"{source}:active_slot_inferred",
        )
    except Exception as exc:
        logger.exception("Failed to record active slot experience from %s", source)
        return {"ok": False, "error": str(exc), "source": source}

def _active_session_id(req: Any = None) -> str:
    sid = getattr(req, "workload_session_id", None) if req is not None else None
    return str(sid or workload_state.active_session_id())


def _is_fast_or_heavy_mode(mode: str | None) -> bool:
    return str(mode or "auto").strip().lower() in {"fast", "long_context"}


def _session_operating_mode(req: BenchmarkRequest) -> str:
    # If the user left operating_mode on auto, the active Workload Session defines
    # the practical mode. Explicit fast/heavy requests are still guarded by the
    # session. This prevents a UI default like "fast" from silently overriding a
    # safer Reasoning/Coding/Laptop session. Raw expert paths remain /api/start
    # and /api/command.
    session = get_workload_session(_active_session_id(req))
    requested = str(req.operating_mode or "auto").strip().lower()
    if requested == "auto":
        return session.operating_mode
    if _is_fast_or_heavy_mode(requested) and not bool(session.allow_fast):
        return session.operating_mode
    return requested


def _tokens_for_request(req: Any, apply_session: bool = True) -> int:
    explicit = getattr(req, "max_tokens", None)
    if explicit is not None:
        return _int_max_tokens(explicit)
    if apply_session:
        return int(get_workload_session(_active_session_id(req)).default_max_tokens)
    return DEFAULT_MAX_TOKENS


def _session_defaults_for(req: BenchmarkRequest, hot_defaults: Dict[str, Any] | None = None, apply_session: bool = True) -> Dict[str, Any]:
    sid = _active_session_id(req)
    base_tokens = _tokens_for_request(req, apply_session=apply_session)
    hot_defaults = hot_defaults or hot_control_service.request_defaults(base_tokens)
    if not apply_session:
        effective = int(hot_defaults.get("effective_max_tokens", base_tokens))
        return {
            "session_applied": False,
            "session": get_workload_session(sid).to_dict(),
            "session_id": sid,
            "requested_max_tokens": getattr(req, "max_tokens", None),
            "resolved_requested_max_tokens": base_tokens,
            "session_default_max_tokens": get_workload_session(sid).default_max_tokens,
            "user_max_tokens_provided": getattr(req, "max_tokens", None) is not None,
            "effective_max_tokens": max(1, effective),
            "operating_mode": str(getattr(req, "operating_mode", "auto") or "auto"),
            "fast_mode_allowed": bool(hot_defaults.get("fast_mode_allowed", True)),
            "autotuning_allowed": bool(hot_defaults.get("autotuning_allowed", True)),
            "canary_allowed": bool(hot_defaults.get("canary_allowed", True)),
            "hot_control": hot_defaults,
            "hot_control_cap": hot_defaults.get("max_tokens_cap"),
            "explain": ["Workload-Session-Defaults sind für diesen API-Pfad per Settings deaktiviert."],
        }
    defaults = session_request_defaults(sid, getattr(req, "max_tokens", None), hot_defaults)
    defaults["session_applied"] = True
    requested_mode = str(getattr(req, "operating_mode", "auto") or "auto").strip().lower()
    session = get_workload_session(sid)
    if requested_mode != "auto":
        if _is_fast_or_heavy_mode(requested_mode) and not bool(session.allow_fast):
            defaults["requested_operating_mode"] = requested_mode
            defaults["operating_mode"] = session.operating_mode
            defaults["mode_guard_applied"] = True
            defaults.setdefault("explain", []).append(
                f"Expliziter operating_mode='{requested_mode}' wurde durch die aktive Session '{session.label}' auf '{session.operating_mode}' begrenzt."
            )
        else:
            defaults["operating_mode"] = requested_mode
            defaults["mode_guard_applied"] = False
            defaults.setdefault("explain", []).append("Expliziter operating_mode überschreibt die aktive Workload Session.")
    return defaults


def _apply_session_defaults(req: BenchmarkRequest, hot_defaults: Dict[str, Any] | None = None, apply_session: bool = True) -> Dict[str, Any]:
    defaults = _session_defaults_for(req, hot_defaults, apply_session=apply_session)
    req.operating_mode = str(defaults.get("operating_mode") or req.operating_mode or "auto")
    try:
        req.max_tokens = int(defaults.get("effective_max_tokens") or _tokens_for_request(req, apply_session=apply_session))
    except Exception:
        req.max_tokens = _tokens_for_request(req, apply_session=apply_session)
    return defaults


def _prepare_effective_request(req: BenchmarkRequest, apply_flag: str, refresh_hot_control: bool = True) -> tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    apply_session = _session_apply_enabled(apply_flag)
    requested_mode = str(req.operating_mode or "auto").strip().lower()
    if apply_session:
        req.operating_mode = _session_operating_mode(req)
    else:
        req.operating_mode = str(req.operating_mode or "auto")
    base_tokens = _tokens_for_request(req, apply_session=apply_session)
    hot = {}
    if refresh_hot_control:
        hot = _refresh_hot_control(prompt=req.prompt, max_tokens=base_tokens, operating_mode=req.operating_mode)
    hot_defaults = hot_control_service.request_defaults(base_tokens)
    session_defaults = _apply_session_defaults(req, hot_defaults, apply_session=apply_session)
    session_defaults["requested_operating_mode"] = requested_mode
    session_defaults["effective_operating_mode"] = req.operating_mode
    if apply_session and requested_mode != "auto" and requested_mode != req.operating_mode:
        session_defaults["mode_guard_applied"] = True
        session_defaults.setdefault("explain", []).append(
            f"Requested operating_mode='{requested_mode}' wurde auf effective_operating_mode='{req.operating_mode}' begrenzt."
        )
    return hot, hot_defaults, session_defaults


def _effective_request_defaults(
    session_id: Optional[str] = None,
    requested_max_tokens: Optional[int] = None,
    prompt: str = "",
    operating_mode: str = "auto",
    refresh: bool = False,
    apply_session: bool = True,
) -> Dict[str, Any]:
    sid = str(session_id or workload_state.active_session_id())
    session = get_workload_session(sid)
    requested_mode = str(operating_mode or "auto").strip().lower()
    if apply_session and (requested_mode == "auto" or (_is_fast_or_heavy_mode(requested_mode) and not bool(session.allow_fast))):
        resolved_mode = session.operating_mode
    else:
        resolved_mode = requested_mode
    base_tokens = _int_max_tokens(requested_max_tokens, session.default_max_tokens if apply_session else DEFAULT_MAX_TOKENS)
    hot = hot_control_service.request_defaults(base_tokens, refresh=refresh, prompt=prompt, operating_mode=resolved_mode)
    defaults = session_request_defaults(sid, requested_max_tokens, hot) if apply_session else {
        "session_applied": False,
        "session": session.to_dict(),
        "session_id": sid,
        "requested_max_tokens": requested_max_tokens,
        "resolved_requested_max_tokens": base_tokens,
        "session_default_max_tokens": session.default_max_tokens,
        "user_max_tokens_provided": requested_max_tokens is not None,
        "effective_max_tokens": int(hot.get("effective_max_tokens", base_tokens)),
        "operating_mode": resolved_mode,
        "fast_mode_allowed": bool(hot.get("fast_mode_allowed", True)),
        "autotuning_allowed": bool(hot.get("autotuning_allowed", True)),
        "canary_allowed": bool(hot.get("canary_allowed", True)),
        "hot_control": hot,
        "hot_control_cap": hot.get("max_tokens_cap"),
        "explain": ["Workload-Session-Defaults wurden nicht angewendet."],
    }
    defaults["session_applied"] = apply_session
    defaults["requested_operating_mode"] = operating_mode
    defaults["effective_operating_mode"] = defaults.get("operating_mode")
    if apply_session and _is_fast_or_heavy_mode(operating_mode) and not bool(session.allow_fast):
        defaults["mode_guard_applied"] = True
        defaults.setdefault("explain", []).append(
            f"Requested operating_mode='{operating_mode}' wurde wegen Session '{session.label}' auf '{defaults.get('operating_mode')}' begrenzt."
        )
    defaults["fast_allowed"] = defaults.get("fast_mode_allowed")
    defaults["autotuning_allowed"] = defaults.get("autotuning_allowed")
    defaults["canary_allowed"] = defaults.get("canary_allowed")
    if session_autopilot_enabled():
        try:
            defaults["session_recommendation"] = recommend_workload_session(
                prompt=prompt,
                max_tokens=int(defaults.get("resolved_requested_max_tokens") or base_tokens),
                operating_mode=resolved_mode,
                health_window=healthwatch.to_dict().get("window_summary") or {},
                hot_control_state=hot_control_state.to_dict(),
                top_k=3,
                learning_context=_learning_context_for(),
            )
        except Exception:
            pass
    return defaults


def _guard_fast_mode(operating_mode: str, profile: Optional[Any] = None) -> None:
    if hot_control_service.fast_mode_allowed():
        return
    risk = str(getattr(profile, "risk_level", "") or "")
    heavy = str(operating_mode) in {"fast", "long_context"} or "fast" in risk or "long_context" in risk
    if heavy:
        raise HTTPException(status_code=409, detail={"reason": "Hot-Control has temporarily blocked fast/heavy mode candidates.", "hot_control": hot_control_state.to_dict()})


def _adaptive_decision_for_request(req: BenchmarkRequest):
    settings = load_settings()
    hardware = get_hardware_profile()
    model = _find_model(req.model_id)
    base = choose_profile(model, settings, hardware.to_dict())
    try:
        apply_safe_profile_override(base, req.profile_override)
    except OverrideError as exc:
        raise HTTPException(status_code=400, detail=exc.audit.to_dict())
    model_fp = build_model_fingerprint(model)
    request_fp = analyze_request(req.prompt, target_output_tokens=_tokens_for_request(req, apply_session=True), operation_mode=req.operating_mode)
    decision = decide_runtime_profile(base, model_fp, hardware, request_fp, ExperienceDB())
    return model, decision


def _sync_live_health_after_start(req: BenchmarkRequest, effective_max_tokens: int, samples: int = 1) -> Dict[str, Any]:
    """Sample the just-started runtime and re-apply Hot-Control.

    Start paths used to evaluate Hot-Control before the process was running. On
    large models that produced an idle/noop state even though the post-start GPU
    state was critical. This sync makes the latest Healthwatch sample and
    Request Defaults reflect the real running process immediately after start.
    """
    samples = max(1, min(int(samples), 10))
    try:
        healthwatch.start(interval_s=3.0)
    except Exception:
        pass
    collected = []
    latest = None
    for _ in range(samples):
        try:
            latest = healthwatch.sample_now()
            collected.append(latest)
        except Exception as exc:
            collected.append({"ok": False, "error": str(exc), "status_level": "sample_failed"})
    if latest is None or not isinstance(latest, dict):
        return {"ok": False, "post_start_samples": collected, "reason": "No valid Healthwatch sample after start."}
    history = healthwatch.to_dict().get("history") or []
    applied = hot_control_service.evaluate_and_apply(
        prompt=req.prompt,
        max_tokens=effective_max_tokens,
        operating_mode=req.operating_mode,
        force_sample=False,
        latest_sample=latest,
        history=history,
    )
    applied["post_start_samples"] = collected
    applied["request_defaults"] = hot_control_service.request_defaults(effective_max_tokens)
    return applied


@app.get("/", response_class=HTMLResponse)
def index():
    headers = {
        "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
        "Pragma": "no-cache",
        "Expires": "0",
    }
    html_path = ROOT / "ui" / "Slot.html"
    if html_path.exists():
        return HTMLResponse(html_path.read_text(encoding="utf-8"), headers=headers)
    return HTMLResponse("<h1>ACI Runtime Profiler</h1><p>UI file missing.</p>", headers=headers)


@app.get("/api/health")
def health():
    return {"ok": True, "name": NAME, "version": VERSION}


@app.get("/api/security")
def security(_admin: bool = Depends(require_admin)):
    return security_status()


@app.get("/api/runtime-log")
def runtime_log(_admin: bool = Depends(require_admin), max_chars: int = Query(12000, ge=0, le=200000)):
    path = ROOT / "logs" / "llama_server_runtime.log"
    if not path.exists():
        return {"ok": True, "exists": False, "log": ""}
    text = path.read_text(encoding="utf-8", errors="replace")
    return {"ok": True, "exists": True, "path": str(path), "log": text[-max_chars:]}


@app.get("/api/settings")
def settings(_admin: bool = Depends(require_admin)):
    data = load_settings()
    safe = redact_sensitive(dict(data))
    return safe


@app.get("/api/hardware")
def hardware(_admin: bool = Depends(require_admin)):
    return get_hardware_profile().to_dict()


@app.get("/api/environment")
def environment(_admin: bool = Depends(require_admin)):
    return check_dependencies(include_optional=True).to_dict()


@app.get("/api/operating-modes")
def operating_modes():
    return {"modes": list_operating_modes()}


@app.get("/api/workload-sessions")
def workload_sessions(_admin: bool = Depends(require_admin)):
    return {"ok": True, "sessions": list_workload_sessions(), "state": workload_state.to_dict(), "settings": workload_session_settings()}


@app.get("/api/workload-sessions/active")
def workload_session_active(_admin: bool = Depends(require_admin)):
    return {"ok": True, "state": workload_state.to_dict()}

@app.get("/api/workload-sessions/events")
def workload_session_events(limit: int = Query(100, ge=1, le=1000), _admin: bool = Depends(require_admin)):
    return {"ok": True, "events": workload_state.events(limit), "count": len(workload_state.events(limit))}


@app.get("/api/workload-sessions/analytics")
def workload_session_analytics(_admin: bool = Depends(require_admin)):
    return {"ok": True, "analytics": workload_state.analytics(), "state": workload_state.to_dict()}



@app.get("/api/workload-sessions/experience")
def workload_session_experience(_admin: bool = Depends(require_admin)):
    return {"ok": True, "experience": session_experience.analytics()}


@app.get("/api/workload-sessions/experience/matrix")
def workload_session_experience_matrix(_admin: bool = Depends(require_admin)):
    return session_experience.matrix()


@app.get("/api/workload-sessions/learning")
def workload_session_learning(model_id: Optional[str] = Query(None, max_length=240), _admin: bool = Depends(require_admin)):
    return {"ok": True, "learning_context": _learning_context_for(model_id), "experience": session_experience.analytics()}


@app.get("/api/workload-sessions/custom")
def workload_sessions_custom(_admin: bool = Depends(require_admin)):
    if not custom_sessions_enabled():
        raise HTTPException(status_code=403, detail="Custom workload sessions are disabled by settings.workload_sessions.allow_custom_sessions.")
    sessions = [s for s in list_workload_sessions() if s.get("custom")]
    return {"ok": True, "sessions": sessions, "count": len(sessions), "custom_sessions_enabled": True}


@app.post("/api/workload-sessions/custom/upsert")
def workload_session_custom_upsert(req: CustomWorkloadSessionRequest, _admin: bool = Depends(require_admin)):
    try:
        session = upsert_custom_workload_session(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "session": session, "sessions": list_workload_sessions()}


@app.post("/api/workload-sessions/custom/delete")
def workload_session_custom_delete(req: WorkloadDeleteRequest, _admin: bool = Depends(require_admin)):
    try:
        result = delete_custom_workload_session(req.session_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    if workload_state.active_session_id() == req.session_id:
        workload_state.set_active("stable_production", source="custom_deleted_fallback")
    return {"ok": True, **result, "sessions": list_workload_sessions(), "state": workload_state.to_dict()}


@app.get("/api/workload-sessions/export")
def workload_sessions_export(include_builtins: bool = Query(True), include_custom: bool = Query(True), _admin: bool = Depends(require_admin)):
    return export_workload_sessions(include_builtins=include_builtins, include_custom=include_custom and custom_sessions_enabled())


@app.post("/api/workload-sessions/import")
def workload_sessions_import(req: WorkloadImportRequest, _admin: bool = Depends(require_admin)):
    try:
        result = import_custom_workload_sessions({"sessions": req.sessions}, replace=req.replace)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    # If replace=true removed the active custom session, fall back to the configured default.
    if req.replace and not is_known_workload_session(workload_state.active_session_id()):
        workload_state.set_active(_configured_default_session_id(), source="import_replace_fallback")
        result["active_session_repaired"] = True
    else:
        result["active_session_repaired"] = False
    return {"ok": True, **result, "sessions": list_workload_sessions(), "state": workload_state.to_dict()}


def _parse_iso_timestamp(value: Any):
    from datetime import datetime
    try:
        text = str(value or "")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text)
    except Exception:
        return None


def _last_session_autopilot_activation_age_s() -> Optional[float]:
    from datetime import datetime, timezone
    events = workload_state.events(1000)
    latest = None
    for event in events:
        if event.get("type") == "workload_session_activated" and "autopilot" in str(event.get("source") or ""):
            ts = _parse_iso_timestamp(event.get("timestamp"))
            if ts and (latest is None or ts > latest):
                latest = ts
    if latest is None:
        return None
    if latest.tzinfo is None:
        latest = latest.replace(tzinfo=timezone.utc)
    return max(0.0, (datetime.now(timezone.utc) - latest).total_seconds())


def _safe_autoswitch_session(session: Dict[str, Any]) -> bool:
    sid = str(session.get("id") or "")
    risk = str(session.get("risk_bias") or "").lower()
    mode = str(session.get("operating_mode") or "").lower()
    return sid in {"stable_production", "laptop_saver", "recovery"} or risk in {"stability", "low_power", "recovery"} or mode in {"stable", "laptop_saver", "recovery"}


def _session_activation_guard(recommendation: Dict[str, Any]) -> Dict[str, Any]:
    mode = session_autopilot_switch_mode()
    min_conf = session_autopilot_min_confidence()
    cooldown_s = session_autopilot_switch_cooldown_s()
    rec_id = str(recommendation.get("recommended_session_id") or "")
    confidence = float(recommendation.get("confidence") or 0.0)
    active = workload_state.active_session_id()
    session = recommendation.get("recommended_session") or {}
    reasons = []
    allowed = True
    if not rec_id:
        allowed = False
        reasons.append("Keine Session-Empfehlung vorhanden.")
    if mode == "off":
        allowed = False
        reasons.append("Auto-/Empfehlungsaktivierung ist per Settings deaktiviert.")
    if confidence < min_conf:
        allowed = False
        reasons.append(f"Confidence {confidence:.2f} liegt unter Mindestwert {min_conf:.2f}.")
    if rec_id == active:
        allowed = False
        reasons.append("Empfohlene Session ist bereits aktiv; kein Switch nötig.")
    age = _last_session_autopilot_activation_age_s()
    if age is not None and age < cooldown_s:
        allowed = False
        reasons.append(f"Auto-Switch-Cooldown aktiv: {int(age)}s/{cooldown_s}s.")
    if mode == "auto_switch_safe" and not _safe_autoswitch_session(session):
        allowed = False
        reasons.append("auto_switch_safe erlaubt nur Stable/Laptop/Recovery-ähnliche Sessions.")
    # In recommend mode we still allow an explicit activate=true from the UI, but
    # confidence and cooldown are enforced. Background callers can set mode=off to block.
    return {
        "allowed": allowed,
        "mode": mode,
        "min_confidence": min_conf,
        "cooldown_s": cooldown_s,
        "last_autopilot_activation_age_s": age,
        "reasons": reasons or ["Activation guard passed."],
    }


@app.post("/api/workload-sessions/recommend")
def workload_session_recommend(req: WorkloadRecommendRequest, _admin: bool = Depends(require_admin)):
    if not session_autopilot_enabled():
        raise HTTPException(status_code=403, detail="Session Autopilot is disabled by settings.workload_sessions.session_autopilot_enabled.")
    if req.refresh_hot_control:
        hot_control_service.refresh_if_stale(max_tokens=_int_max_tokens(req.max_tokens), prompt=req.prompt, operating_mode=req.operating_mode)
    recommendation = recommend_workload_session(
        prompt=req.prompt,
        max_tokens=req.max_tokens,
        operating_mode=req.operating_mode,
        health_window=healthwatch.to_dict().get("window_summary") or {},
        hot_control_state=hot_control_state.to_dict(),
        top_k=req.top_k,
        learning_context=_orchestrator_learning_context_for(req.model_id),
    )
    guard = _session_activation_guard(recommendation)
    recommendation["activation_guard"] = guard
    if req.activate and guard.get("allowed"):
        workload_state.set_active(recommendation["recommended_session_id"], source="session_autopilot")
        recommendation["activated"] = True
        recommendation["activation_blocked"] = False
    else:
        recommendation["activated"] = False
        recommendation["activation_blocked"] = bool(req.activate)
    state = workload_state.record_recommendation(recommendation, source="session_autopilot", activated=bool(recommendation.get("activated")))
    return {"ok": True, "recommendation": recommendation, "state": state, "events": workload_state.events(20), "analytics": workload_state.analytics()}


@app.post("/api/workload-sessions/activate")
def workload_session_activate(req: WorkloadActivateRequest, _admin: bool = Depends(require_admin)):
    if not is_known_workload_session(req.session_id):
        raise HTTPException(status_code=400, detail=f"Unknown workload session: {req.session_id}")
    return {"ok": True, "state": workload_state.set_active(req.session_id, source=req.source)}


@app.post("/api/workload-sessions/defaults")
def workload_session_defaults(req: WorkloadDefaultsRequest, _admin: bool = Depends(require_admin)):
    defaults = _effective_request_defaults(
        session_id=req.session_id,
        requested_max_tokens=req.max_tokens,
        prompt=req.prompt,
        operating_mode="auto",
        refresh=req.refresh_hot_control,
        apply_session=True,
    )
    return {"ok": True, "defaults": defaults, "state": workload_state.to_dict()}


@app.get("/api/orchestrator/status")
def orchestrator_status(_admin: bool = Depends(require_admin)):
    return orchestrator.status()


@app.get("/api/orchestrator/policy")
def orchestrator_policy(_admin: bool = Depends(require_admin)):
    return orchestrator.policy()


@app.get("/api/orchestrator/fallback-chain")
def orchestrator_fallback_chain(slot_id: str = Query("stable", min_length=2, max_length=64), _admin: bool = Depends(require_admin)):
    try:
        return orchestrator.fallback_chain(slot_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/orchestrator/slots")
def orchestrator_slots(_admin: bool = Depends(require_admin)):
    return {"ok": True, "slots": [s.to_dict() for s in orchestrator.slots().values()], "state": orchestrator.status()}


@app.post("/api/orchestrator/slots/upsert")
def orchestrator_slots_upsert(req: OrchestratorSlotRequest, _admin: bool = Depends(require_admin)):
    try:
        return orchestrator.upsert_slot(req.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/orchestrator/slots/delete")
def orchestrator_slots_delete(req: OrchestratorDeleteRequest, _admin: bool = Depends(require_admin)):
    try:
        return orchestrator.delete_slot(req.slot_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/orchestrator/activate")
def orchestrator_activate(req: OrchestratorActivateRequest, _admin: bool = Depends(require_admin)):
    try:
        return orchestrator.activate(req.slot_id, source=req.source)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/orchestrator/events")
def orchestrator_events(limit: int = Query(100, ge=1, le=1000), _admin: bool = Depends(require_admin)):
    events = orchestrator.events(limit)
    return {"ok": True, "events": events, "count": len(events)}


@app.get("/api/orchestrator/experience")
def orchestrator_experience(_admin: bool = Depends(require_admin)):
    return {"ok": True, "experience": slot_experience.analytics(), "learning_context": _slot_learning_context_for()}


@app.get("/api/orchestrator/experience/matrix")
def orchestrator_experience_matrix(_admin: bool = Depends(require_admin)):
    return slot_experience.matrix()


@app.get("/api/orchestrator/experience/cards")
def orchestrator_experience_cards(limit: int = Query(12, ge=1, le=50), _admin: bool = Depends(require_admin)):
    return slot_experience.slot_cards(limit=limit)


@app.get("/api/orchestrator/experience/compatibility")
def orchestrator_experience_compatibility(_admin: bool = Depends(require_admin)):
    return slot_experience.compatibility_matrix()


@app.get("/api/orchestrator/policy/strictness-modes")
def orchestrator_policy_strictness_modes(_admin: bool = Depends(require_admin)):
    return {"ok": True, "modes": policy_strictness_modes(), "current": (orchestrator.policy().get("policy") or {}).get("strictness_mode", "balanced")}


@app.get("/api/orchestrator/learning")
def orchestrator_learning(model_id: Optional[str] = Query(None, max_length=240), _admin: bool = Depends(require_admin)):
    return {"ok": True, "learning_context": _orchestrator_learning_context_for(model_id), "slot_experience": slot_experience.analytics()}


@app.post("/api/orchestrator/route")
def orchestrator_route(req: OrchestratorRouteRequest, _admin: bool = Depends(require_admin)):
    route = _orchestrator_route_for(req, refresh_hot_control=req.refresh_hot_control, top_k=req.top_k)
    activated = None
    activation_blocked = None
    if req.activate_slot and route.get("selected"):
        policy = route.get("policy") or {}
        if not bool(policy.get("activation_allowed", True)):
            activation_blocked = {"ok": False, "reasons": policy.get("activation_blockers") or ["activation blocked by orchestrator policy"]}
        else:
            try:
                activated = orchestrator.activate(route["selected"]["slot_id"], source="route_request")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
    return {"ok": True, "route": route, "activated": activated, "activation_blocked": activation_blocked, "orchestrator": orchestrator.status()}


@app.post("/api/orchestrator/simulate")
def orchestrator_simulate(req: OrchestratorSimulateRequest, _admin: bool = Depends(require_admin)):
    return orchestrator.simulate(
        scenario=req.scenario,
        prompt=req.prompt,
        model_id=req.model_id,
        max_tokens=req.max_tokens,
        operating_mode=req.operating_mode,
        top_k=req.top_k,
        start_intent=req.start_intent,
        learning_context=_orchestrator_learning_context_for(req.model_id),
        strictness_mode=req.strictness_mode,
    )


@app.post("/api/orchestrator/start-health")
def orchestrator_start_health(req: OrchestratorStartRequest, _admin: bool = Depends(require_admin)):
    route = None
    slot_guard = None
    if req.route_first:
        route = _orchestrator_route_for(req, refresh_hot_control=True, top_k=3)
        selected = route.get("selected") or {}
        slot = selected.get("slot") or {}
        if req.slot_id:
            slot_guard = orchestrator.guard_slot_activation(
                req.slot_id,
                signals=route.get("signals") or {},
                start_intent=True,
                force=bool(req.force_slot),
            )
            if not slot_guard.get("ok"):
                raise HTTPException(status_code=400, detail=slot_guard)
            slot = slot_guard.get("slot") or {}
        elif route and not bool((route.get("policy") or {}).get("activation_allowed", True)):
            raise HTTPException(status_code=409, detail={"ok": False, "reason": "orchestrator policy blocked start-health activation", "policy": route.get("policy")})
        if slot:
            req.workload_session_id = slot.get("session_id") or req.workload_session_id
            if slot.get("model_id") and not req.model_id:
                req.model_id = slot.get("model_id")
            try:
                orchestrator.activate(slot.get("id"), source="orchestrator_start_health_force" if req.force_slot else "orchestrator_start_health")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc))
            except Exception as exc:
                logger.exception("Unexpected error while activating orchestrator slot for start-health")
                raise HTTPException(status_code=500, detail=f"Failed to activate orchestrator slot: {exc}")
    result = start_model_with_health(req, _admin=True)
    result["orchestrator_route"] = route
    result["orchestrator_slot_guard"] = slot_guard
    selected_slot_id = None
    selected_session_id = None
    if slot_guard and (slot_guard.get("slot") or {}).get("id"):
        selected_slot_id = (slot_guard.get("slot") or {}).get("id")
        selected_session_id = (slot_guard.get("slot") or {}).get("session_id")
    elif route and (route.get("selected") or {}).get("slot_id"):
        selected_slot_id = (route.get("selected") or {}).get("slot_id")
        selected_session_id = ((route.get("selected") or {}).get("slot") or {}).get("session_id")
    status = "prompt_passed" if ((result.get("benchmark") or {}).get("ok") or result.get("ok")) else "failure"
    try:
        model_obj = None
        profile_obj = None
        if result.get("model"):
            model_obj = type("ModelProxy", (), result.get("model"))()
        if result.get("profile"):
            profile_obj = type("ProfileProxy", (), result.get("profile"))()
        result["slot_experience"] = _record_slot_experience(
            selected_slot_id,
            status,
            {"orchestrator_start_health": result, "route": route, "slot_guard": slot_guard},
            model=model_obj,
            profile=profile_obj,
            session_id=selected_session_id,
            source="orchestrator_start_health",
        )
    except Exception as exc:
        logger.exception("Failed to record slot experience")
        result["slot_experience"] = {"ok": False, "error": str(exc)}
    result["orchestrator"] = orchestrator.status()
    return result


@app.get("/api/models")
def list_models(rescan: bool = Query(False), _admin: bool = Depends(require_admin)):
    return {"models": [m.to_dict() for m in _models(force=rescan)], "index": model_index.status()}


@app.post("/api/models/rescan")
def rescan_models(_admin: bool = Depends(require_admin)):
    model_index.clear()
    return {"models": [m.to_dict() for m in _models(force=True)], "index": model_index.status()}


@app.post("/api/command")
def build_command(req: ModelRequest, _admin: bool = Depends(require_admin)):
    model, profile = _profile_for_request(req)
    built = build_llama_command(profile)
    return {
        "model": model.to_dict(),
        "profile": profile.to_dict(),
        "args": built.args,
        "powershell": built.powershell,
        "mode": "raw_expert_command",
        "note": "Expert/Raw path: does not apply Workload Session or Hot-Control validation. Use /api/start-health for recommended session-aware start.",
    }


@app.post("/api/adaptive/recommend")
def adaptive_recommend(req: BenchmarkRequest, _admin: bool = Depends(require_admin)):
    hot, hot_defaults, session_defaults = _prepare_effective_request(req, "apply_to_adaptive_recommend")
    model, decision = _adaptive_decision_for_request(req)
    _guard_fast_mode(req.operating_mode, decision.selected_profile)
    built = build_llama_command(decision.selected_profile)
    return {
        "model": model.to_dict(),
        "decision": decision.to_dict(),
        "args": built.args,
        "powershell": built.powershell,
        "hot_control": hot,
        "request_defaults": session_defaults,
        "hot_control_defaults": hot_defaults,
        "workload_session": session_defaults,
    }


@app.post("/api/start")
def start_model(req: ModelRequest, _admin: bool = Depends(require_admin)):
    if not req.confirm:
        raise HTTPException(status_code=400, detail="Start requires confirm=true")
    model, profile = _profile_for_request(req)
    result = runner.start(profile)
    if not result.get("ok"):
        ProfileMemory().record_failure(
            profile,
            error_class=str(result.get("error_class", "start_failed")),
            reason=str(result.get("reason", "llama-server start failed")),
        )
    return {
        "model": model.to_dict(),
        "profile": profile.to_dict(),
        "runtime": result,
        "mode": "raw_expert_start",
        "note": "Raw/Expert path: no Workload Session defaults, Hot-Control token caps, canary or health validation are applied. Recommended path: /api/start-health.",
    }


@app.post("/api/start-health")
def start_model_with_health(req: BenchmarkRequest, _admin: bool = Depends(require_admin)):
    if not req.confirm:
        raise HTTPException(status_code=400, detail="Start requires confirm=true")
    hot, hot_defaults, session_defaults = _prepare_effective_request(req, "apply_to_start_health")
    effective_max_tokens = int(session_defaults.get("effective_max_tokens") or _effective_max_tokens(req.max_tokens))
    if req.adaptive:
        model, decision = _adaptive_decision_for_request(req)
        profile = decision.selected_profile
    else:
        model, profile = _profile_for_request(req)
        decision = None
    _guard_fast_mode(req.operating_mode, profile)
    result = start_and_validate(
        runner,
        profile,
        wait_timeout_s=req.wait_timeout_s,
        run_prompt=req.run_prompt,
        prompt=req.prompt,
        max_tokens=effective_max_tokens,
    ).to_dict()
    result["effective_max_tokens"] = effective_max_tokens
    result["hot_control_before_start"] = hot
    post_hot = _sync_live_health_after_start(req, effective_max_tokens, samples=1) if result.get("start_result", {}).get("ok") or result.get("ok") else hot
    result["hot_control"] = post_hot
    result["hot_control_after_start"] = post_hot
    result["health_window"] = healthwatch.to_dict().get("window_summary")
    memory = ProfileMemory()
    memory.record_benchmark(profile, result)
    status = "prompt_passed" if result.get("ok") else "failure"
    if result.get("ok"):
        memory.record_success(profile, metrics={"source": "start_health", "benchmark": result})
    else:
        memory.record_failure(profile, error_class="start_health_failed", reason=str(result.get("reason", "benchmark failed")))
    if decision:
        ExperienceDB().record(
            profile,
            decision.model_fingerprint.fingerprint,
            decision.hardware.fingerprint,
            f"{decision.request.mode}:{decision.request.operation_mode}",
            status,
            result,
        )
        KnownCombinationMemory().record_result(
            profile,
            decision.model_fingerprint,
            decision.hardware,
            decision.request.operation_mode,
            status,
            result,
        )
    else:
        model_fp = build_model_fingerprint(model)
        hw = get_hardware_profile()
        KnownCombinationMemory().record_result(profile, model_fp, hw, getattr(req, "operating_mode", "auto"), status, result)
    session_event = _record_session_experience(session_defaults, status, {"benchmark": result, "health_window": result.get("health_window")}, model=model, profile=profile, source="start_health")
    slot_event = _record_active_slot_experience(status, {"start_health": result, "health_window": result.get("health_window")}, model=model, profile=profile, session_id=session_defaults.get("session_id"), source="start_health")
    payload = {"model": model.to_dict(), "profile": profile.to_dict(), "benchmark": result, "request_defaults": session_defaults, "hot_control_defaults": hot_defaults, "workload_session": session_defaults, "session_experience": session_event, "slot_experience": slot_event}
    if decision:
        payload["adaptive_decision"] = decision.to_dict()
    return payload


@app.post("/api/runtime-health")
def runtime_health(req: ModelRequest, _admin: bool = Depends(require_admin)):
    _model, profile = _profile_for_request(req)
    return {"profile": profile.to_dict(), "health": check_runtime_health(profile).to_dict()}


@app.post("/api/benchmark/prompt")
def prompt_benchmark(req: BenchmarkRequest, _admin: bool = Depends(require_admin)):
    hot, hot_defaults, session_defaults = _prepare_effective_request(req, "apply_to_benchmark")
    effective_max_tokens = int(session_defaults.get("effective_max_tokens") or _effective_max_tokens(req.max_tokens))
    _model, profile = _profile_for_request(req)
    result = run_prompt_benchmark(profile, prompt=req.prompt, max_tokens=effective_max_tokens).to_dict()
    result["effective_max_tokens"] = effective_max_tokens
    result["hot_control"] = hot
    ProfileMemory().record_benchmark(profile, {"prompt_benchmark": result})
    status = "prompt_passed" if result.get("ok") else "failure"
    session_event = _record_session_experience(session_defaults, status, {"prompt_benchmark": result}, model=_model, profile=profile, source="prompt_benchmark")
    slot_event = _record_active_slot_experience(status, {"prompt_benchmark": result}, model=_model, profile=profile, session_id=session_defaults.get("session_id"), source="prompt_benchmark")
    return {"profile": profile.to_dict(), "prompt_benchmark": result, "request_defaults": session_defaults, "hot_control_defaults": hot_defaults, "workload_session": session_defaults, "session_experience": session_event, "slot_experience": slot_event}


@app.post("/api/stop")
def stop_model(_admin: bool = Depends(require_admin)):
    return runner.stop()


@app.post("/api/healthwatch/start")
def healthwatch_start(req: HealthWatchRequest, _admin: bool = Depends(require_admin)):
    return healthwatch.start(interval_s=req.interval_s, max_history=req.max_history)


@app.post("/api/healthwatch/stop")
def healthwatch_stop(_admin: bool = Depends(require_admin)):
    return healthwatch.stop()


@app.post("/api/healthwatch/clear")
def healthwatch_clear(_admin: bool = Depends(require_admin)):
    return healthwatch.clear()


@app.post("/api/healthwatch/sample")
def healthwatch_sample(_admin: bool = Depends(require_admin)):
    return healthwatch.sample_now()


@app.get("/api/healthwatch")
def healthwatch_status(_admin: bool = Depends(require_admin)):
    # If the watch was not started yet, provide one current sample for the UI
    # without enabling the background loop.
    data = healthwatch.to_dict()
    if not data.get("latest"):
        data["latest"] = healthwatch.sample_now()
        data["sample_count"] = 1
    return data




@app.post("/api/autopilot/start")
def autopilot_start(req: AutopilotModeRequest, _admin: bool = Depends(require_admin)):
    return autopilot.start(mode=req.mode)


@app.post("/api/autopilot/stop")
def autopilot_stop(_admin: bool = Depends(require_admin)):
    return autopilot.stop()


@app.get("/api/autopilot/status")
def autopilot_status(_admin: bool = Depends(require_admin)):
    return autopilot.status()


@app.post("/api/hot-control/evaluate")
def hot_control_evaluate(req: HotControlRequest, _admin: bool = Depends(require_admin)):
    result = hot_control_service.evaluate_and_apply(
        prompt=req.prompt,
        max_tokens=_int_max_tokens(req.max_tokens),
        operating_mode=req.operating_mode,
        force_sample=req.force_sample,
    )
    return {
        "ok": True,
        "latest_healthwatch": result.get("latest_healthwatch"),
        "hot_control": result.get("plan"),
        "hot_control_state": result.get("state"),
        "request_defaults": hot_control_service.request_defaults(_int_max_tokens(req.max_tokens)),
        "service": result,
    }


@app.get("/api/hot-control/state")
def hot_control_state_status(_admin: bool = Depends(require_admin)):
    return hot_control_service.status()


@app.post("/api/hot-control/clear")
def hot_control_state_clear(_admin: bool = Depends(require_admin)):
    return {"ok": True, "hot_control_state": hot_control_service.clear()}


@app.get("/api/runtime/request-defaults")
def runtime_request_defaults(
    max_tokens: Optional[int] = Query(None, ge=1, le=8192),
    refresh: bool = Query(False),
    prompt: str = Query("", max_length=200000),
    operating_mode: str = Query("auto", max_length=64),
    _admin: bool = Depends(require_admin),
):
    # Legacy endpoint: Hot-Control-only defaults. Use /api/runtime/effective-request-defaults
    # for the combined Workload Session + Hot-Control truth.
    return hot_control_service.request_defaults(_int_max_tokens(max_tokens), refresh=refresh, prompt=prompt, operating_mode=operating_mode)


@app.get("/api/runtime/effective-request-defaults")
def runtime_effective_request_defaults(
    max_tokens: Optional[int] = Query(None, ge=1, le=8192),
    session_id: Optional[str] = Query(None, max_length=80),
    refresh: bool = Query(False),
    prompt: str = Query("", max_length=200000),
    operating_mode: str = Query("auto", max_length=64),
    apply_session: bool = Query(True),
    _admin: bool = Depends(require_admin),
):
    return _effective_request_defaults(
        session_id=session_id,
        requested_max_tokens=max_tokens,
        prompt=prompt,
        operating_mode=operating_mode,
        refresh=refresh,
        apply_session=apply_session,
    )


@app.get("/api/governor/explain")
def governor_explain(max_tokens: Optional[int] = Query(None, ge=1, le=8192), _admin: bool = Depends(require_admin)):
    return hot_control_service.explain(max_tokens=_int_max_tokens(max_tokens))


@app.post("/api/policy/simulate")
def policy_simulate(req: PolicySimulationRequest, _admin: bool = Depends(require_admin)):
    result = simulate_policy(
        samples=req.samples,
        scenario=req.scenario,
        active_profile=runner.active_profile,
        runner_status=runner.status(),
        settings=load_settings(),
        prompt=req.prompt,
        max_tokens=_int_max_tokens(req.max_tokens),
        operating_mode=req.operating_mode,
    )
    return result.to_dict()


@app.post("/api/autopilot/evaluate-current")
def autopilot_evaluate_current(_admin: bool = Depends(require_admin)):
    return autopilot.evaluate(force_sample=True)


@app.post("/api/autopilot/action-plan")
def autopilot_action_plan(_admin: bool = Depends(require_admin)):
    return autopilot.evaluate(force_sample=False)


@app.post("/api/autopilot/apply-action")
def autopilot_apply_action(req: AutopilotApplyRequest, _admin: bool = Depends(require_admin)):
    return autopilot.apply(confirm=req.confirm, plan_id=req.plan_id)


@app.get("/api/known-combinations")
def known_combinations(_admin: bool = Depends(require_admin)):
    return KnownCombinationMemory().to_dict()


@app.post("/api/known-combinations/recommend")
def known_combination_recommend(req: KnownCombinationRequest, _admin: bool = Depends(require_admin)):
    hot, hot_defaults, session_defaults = _prepare_effective_request(req, "apply_to_known_fast_start")
    model, model_fp, hardware, operation_mode, base, known, dirty = _known_for_request(req)
    if known:
        profile = known["profile"]
        built = build_llama_command(profile)
        return {
            "ok": True,
            "found": True,
            "model": model.to_dict(),
            "model_fingerprint": model_fp.to_dict(),
            "hardware": hardware.to_dict(),
            "operating_mode": operation_mode,
            "known_profile": known["profile_record"],
            "dirty_check": dirty.to_dict() if dirty else None,
            "profile": profile.to_dict(),
            "args": built.args,
            "powershell": built.powershell,
            "recommendation": "fast_start" if dirty and dirty.clean and not dirty.requires_canary else "mini_canary_or_adaptive",
            "hot_control": hot,
            "request_defaults": session_defaults,
            "hot_control_defaults": hot_defaults,
            "workload_session": session_defaults,
        }
    # Fallback: no known trusted combination; return adaptive decision instead of guessing.
    _m, decision = _adaptive_decision_for_request(req)
    built = build_llama_command(decision.selected_profile)
    return {
        "ok": True,
        "found": False,
        "model": model.to_dict(),
        "model_fingerprint": model_fp.to_dict(),
        "hardware": hardware.to_dict(),
        "operating_mode": operation_mode,
        "reason": "Keine bekannte Kombination gefunden. Adaptive Profil-Leiter empfohlen.",
        "adaptive_decision": decision.to_dict(),
        "args": built.args,
        "powershell": built.powershell,
        "recommendation": "adaptive_ladder",
        "hot_control": hot,
        "request_defaults": session_defaults,
        "hot_control_defaults": hot_defaults,
        "workload_session": session_defaults,
    }


@app.post("/api/known-combinations/fast-start")
def known_combination_fast_start(req: KnownCombinationRequest, _admin: bool = Depends(require_admin)):
    if not req.confirm:
        raise HTTPException(status_code=400, detail="Fast start requires confirm=true")
    hot, hot_defaults, session_defaults = _prepare_effective_request(req, "apply_to_known_fast_start")
    model, model_fp, hardware, operation_mode, _base, known, dirty = _known_for_request(req)
    if not known:
        raise HTTPException(status_code=404, detail="No known combination found")
    if not dirty or dirty.trust_path == "do_not_start":
        raise HTTPException(status_code=409, detail=(dirty.to_dict() if dirty else "Known profile is not startable"))
    profile = known["profile"]
    _guard_fast_mode(req.operating_mode, profile)
    # Trusted clean path: start + healthcheck only, no expensive prompt benchmark.
    # If canary is required, run a tiny prompt with the user's token limit capped.
    run_prompt = bool(dirty.requires_canary)
    if run_prompt:
        try:
            hot_control_service.assert_canary_allowed()
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail={"reason": str(exc), "hot_control_state": hot_control_state.to_dict()})
    kcfg = load_settings().get("known_combinations") or {}
    canary_tokens = min(int(session_defaults.get("effective_max_tokens") or _effective_max_tokens(req.max_tokens)), int(kcfg.get("canary_max_tokens", 128)))
    result = start_and_validate(
        runner,
        profile,
        wait_timeout_s=min(req.wait_timeout_s, 240.0),
        run_prompt=run_prompt,
        prompt=req.prompt,
        max_tokens=canary_tokens,
    ).to_dict()
    post_samples = []
    if result.get("ok"):
        try:
            healthwatch.start(interval_s=3.0)
        except Exception:
            pass
        samples_n = max(1, min(int(kcfg.get("post_start_health_samples", 3)), 10))
        for _ in range(samples_n):
            try:
                post_samples.append(healthwatch.sample_now())
            except Exception as exc:
                post_samples.append({"ok": False, "error": str(exc)})
    result["post_start_samples"] = post_samples
    if post_samples:
        try:
            post_hot = hot_control_service.evaluate_and_apply(
                prompt=req.prompt,
                max_tokens=canary_tokens,
                operating_mode=req.operating_mode,
                force_sample=False,
                latest_sample=post_samples[-1],
                history=healthwatch.to_dict().get("history") or [],
            )
        except Exception as exc:
            post_hot = {"ok": False, "error": str(exc)}
        result["hot_control_after_start"] = post_hot
    result["health_window"] = healthwatch.to_dict().get("window_summary")
    bad_post = [s for s in post_samples if str(s.get("status_level")) in {"critical_vram", "dead", "starting_or_unready"}]
    status = "failure" if bad_post else "canary_passed" if result.get("ok") and run_prompt else "success" if result.get("ok") else "failure"
    KnownCombinationMemory().record_result(profile, model_fp, hardware, operation_mode, status, result)
    ProfileMemory().record_benchmark(profile, {"known_combination_fast_start": result, "dirty_check": dirty.to_dict()})
    if result.get("ok"):
        ProfileMemory().record_success(profile, metrics={"source": "known_combination_fast_start", "benchmark": result})
    else:
        ProfileMemory().record_failure(profile, error_class="known_combination_fast_start_failed", reason=str(result.get("reason", "failed")))
    session_event = _record_session_experience(session_defaults, status, {"known_combination_fast_start": result, "dirty_check": dirty.to_dict()}, model=model, profile=profile, source="known_combination_fast_start")
    slot_event = _record_active_slot_experience(status, {"known_combination_fast_start": result, "dirty_check": dirty.to_dict()}, model=model, profile=profile, session_id=session_defaults.get("session_id"), source="known_combination_fast_start")
    return {
        "ok": result.get("ok", False),
        "model": model.to_dict(),
        "profile": profile.to_dict(),
        "dirty_check": dirty.to_dict(),
        "run_prompt_canary": run_prompt,
        "benchmark": result,
        "hot_control": hot,
        "request_defaults": session_defaults,
        "hot_control_defaults": hot_defaults,
        "workload_session": session_defaults,
        "session_experience": session_event,
        "slot_experience": slot_event,
    }


@app.post("/api/known-combinations/mark-golden")
def known_combination_mark_golden(req: MarkGoldenRequest, _admin: bool = Depends(require_admin)):
    model, profile = _profile_for_request(req)
    active = runner.active_profile
    if not active or active.id != profile.id:
        raise HTTPException(status_code=409, detail="Golden requires this exact profile to be the active runtime profile.")
    health = check_runtime_health(profile, timeout_s=2.5).to_dict()
    if not health.get("ready"):
        raise HTTPException(status_code=409, detail={"reason": "Runtime is not ready; cannot mark golden.", "health": health})
    kcfg = load_settings().get("known_combinations") or {}
    samples_n = max(1, min(int(kcfg.get("post_start_health_samples", 3)), 10))
    samples = []
    for _ in range(samples_n):
        try:
            samples.append(healthwatch.sample_now())
        except Exception as exc:
            samples.append({"ok": False, "error": str(exc), "status_level": "sample_failed"})
    unsafe = [s for s in samples if str(s.get("status_level")) != "healthy" or not bool(s.get("runtime_ready", False))]
    if bool(kcfg.get("golden_requires_validation", True)) and unsafe:
        raise HTTPException(status_code=409, detail={"reason": "Golden requires multiple healthy Healthwatch samples for this exact active profile.", "samples_required": samples_n, "samples": samples})
    latest = samples[-1] if samples else (healthwatch.latest() or {})
    model_fp = build_model_fingerprint(model)
    hardware = get_hardware_profile()
    combo = KnownCombinationMemory().mark_golden(profile, model_fp, hardware, req.operating_mode, note=f"verified:{req.note}")
    ProfileMemory().record_success(profile, metrics={"source": "mark_golden_verified", "operating_mode": req.operating_mode, "health": health, "healthwatch_samples": samples})
    return {"ok": True, "verified": True, "model": model.to_dict(), "profile": profile.to_dict(), "health": health, "latest_healthwatch": latest, "healthwatch_samples": samples, "combination": combo}




def _runtime_profile_from_payload(data: Dict[str, Any]) -> RuntimeProfile:
    fields = RuntimeProfile.__dataclass_fields__.keys()
    clean = {k: v for k, v in dict(data).items() if k in fields}
    return RuntimeProfile(**clean)


@app.post("/api/autotune/plan")
def autotune_plan(req: AutotuneRequest, _admin: bool = Depends(require_admin)):
    hot, hot_defaults, session_defaults = _prepare_effective_request(req, "apply_to_autotune")
    defaults = hot_defaults
    if not session_defaults.get("autotuning_allowed", True):
        raise HTTPException(status_code=409, detail={"reason": "Active Workload Session does not allow autotuning.", "workload_session": session_defaults})
    if not defaults.get("autotuning_allowed", True):
        raise HTTPException(status_code=409, detail={"reason": "Hot-Control paused autotuning.", "hot_control_state": hot_control_state.to_dict()})
    model, decision = _adaptive_decision_for_request(req)
    lab = AutotuningLab(runner)
    plan = lab.build_plan(
        decision.selected_profile,
        decision.model_fingerprint,
        decision.hardware,
        decision.request,
        max_profiles=req.max_profiles,
        max_minutes=req.max_minutes,
        include_fast=(req.include_fast and bool(defaults.get("fast_mode_allowed", True))),
    )
    return {"ok": True, "model": model.to_dict(), "adaptive_decision": decision.to_dict(), "autotune_plan": plan.to_dict(), "hot_control": hot, "request_defaults": session_defaults, "hot_control_defaults": defaults, "workload_session": session_defaults}


@app.post("/api/autotune/run")
def autotune_run(req: AutotuneRequest, _admin: bool = Depends(require_admin)):
    if not req.confirm:
        raise HTTPException(status_code=400, detail="Autotuning requires confirm=true")
    hot, hot_defaults, session_defaults = _prepare_effective_request(req, "apply_to_autotune")
    defaults = hot_defaults
    if not session_defaults.get("autotuning_allowed", True):
        raise HTTPException(status_code=409, detail={"reason": "Active Workload Session does not allow autotuning.", "workload_session": session_defaults})
    if not defaults.get("autotuning_allowed", True) or not defaults.get("canary_allowed", True):
        raise HTTPException(status_code=409, detail={"reason": "Hot-Control paused autotuning/canary tests.", "hot_control_state": hot_control_state.to_dict()})
    model, decision = _adaptive_decision_for_request(req)
    # Keep Autotuning Lab canaries aligned with active Hot-Control request defaults.
    try:
        decision.request.target_output_tokens = int(session_defaults.get("effective_max_tokens") or defaults.get("effective_max_tokens") or _tokens_for_request(req))
    except Exception:
        pass
    lab = AutotuningLab(runner)
    try:
        result = lab.run(
            decision.selected_profile,
            decision.model_fingerprint,
            decision.hardware,
            decision.request,
            prompt=req.prompt,
            max_profiles=req.max_profiles,
            max_minutes=req.max_minutes,
            include_fast=(req.include_fast and bool(defaults.get("fast_mode_allowed", True))),
            confirm=req.confirm,
            after_run=req.after_run,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    autotune_status = "success" if result.ok else "failure"
    session_event = _record_session_experience(session_defaults, autotune_status, {"autotune": result.to_dict()}, model=model, profile=decision.selected_profile, source="autotune_run")
    slot_event = _record_active_slot_experience(autotune_status, {"autotune": result.to_dict()}, model=model, profile=decision.selected_profile, session_id=session_defaults.get("session_id"), source="autotune_run")
    return {"ok": result.ok, "model": model.to_dict(), "autotune": result.to_dict(), "hot_control": hot, "request_defaults": session_defaults, "hot_control_defaults": defaults, "workload_session": session_defaults, "session_experience": session_event, "slot_experience": slot_event}




@app.get("/api/cockpit")
def cockpit(
    refresh_hot_control: bool = Query(False),
    max_tokens: Optional[int] = Query(None, ge=1, le=8192),
    prompt: str = Query("", max_length=200000),
    operating_mode: str = Query("auto", max_length=64),
    _admin: bool = Depends(require_admin),
):
    if refresh_hot_control:
        hot_control_service.refresh_if_stale(max_tokens=_int_max_tokens(max_tokens), prompt=prompt, operating_mode=operating_mode)
    snap = cockpit_snapshot(runner, healthwatch, autopilot)
    service_status = hot_control_service.status(max_tokens=_int_max_tokens(max_tokens))
    effective_defaults = _effective_request_defaults(requested_max_tokens=max_tokens, prompt=prompt, operating_mode=operating_mode, refresh=False)
    snap["hot_control"] = service_status.get("last_plan")
    snap["hot_control_state"] = service_status.get("hot_control_state")
    snap["request_defaults"] = effective_defaults
    snap["hot_control_defaults"] = service_status.get("request_defaults")
    snap["hot_control_service"] = service_status
    snap["governor_explain"] = hot_control_service.explain(max_tokens=_int_max_tokens(max_tokens))
    try:
        model_reports = diagnose_models(_models(), hardware=get_hardware_profile())
        snap["model_doctor"] = {k: model_reports.get(k) for k in ["ok", "count", "blocked", "warning", "ready"]}
    except Exception as exc:
        snap["model_doctor"] = {"ok": False, "error": str(exc)}
    snap["workload_session"] = workload_state.to_dict()
    snap["session_learning"] = session_experience.analytics()
    snap["orchestrator"] = orchestrator.status()
    snap["slot_experience"] = slot_experience.analytics()
    snap["slot_experience_cards"] = slot_experience.slot_cards(limit=8)
    snap["slot_compatibility"] = slot_experience.compatibility_matrix()
    try:
        snap["session_autopilot"] = recommend_workload_session(
            prompt=prompt,
            max_tokens=max_tokens,
            operating_mode=operating_mode,
            health_window=healthwatch.to_dict().get("window_summary") or {},
            hot_control_state=hot_control_state.to_dict(),
            top_k=3,
            learning_context=_learning_context_for(),
        )
    except Exception as exc:
        snap["session_autopilot"] = {"error": str(exc)}
    snap.setdefault("cards", []).append({"title": "Workload Session", "value": workload_state.active_session().get("label", "-"), "detail": workload_state.active_session().get("description", "")})
    snap.setdefault("cards", []).append({"title": "Runtime Orchestrator", "value": orchestrator.active_slot().label, "detail": f"slot={orchestrator.active_slot().id} · session={orchestrator.active_slot().session_id}"})
    try:
        active_hint = slot_experience.hint_for(orchestrator.active_slot().id) or {}
        snap.setdefault("cards", []).append({"title": "Slot Experience", "value": f"quality={active_hint.get('quality_score', 0)}", "detail": f"samples={active_hint.get('sample_count', 0)} · success={active_hint.get('success_count', 0)} · warnings={active_hint.get('warning_count', 0)}"})
        best = (slot_experience.analytics().get("best_slots") or [{}])[0]
        if best:
            snap.setdefault("cards", []).append({"title": "Best Slot", "value": str(best.get("slot_id") or "-"), "detail": f"quality={best.get('quality_score', 0)} · avg tok/s={best.get('avg_tokens_per_second') or '-'}"})
    except Exception:
        pass
    if isinstance(snap.get("session_autopilot"), dict) and snap["session_autopilot"].get("recommended_session"):
        snap.setdefault("cards", []).append({"title": "Session Autopilot", "value": snap["session_autopilot"]["recommended_session"].get("label"), "detail": ", ".join(snap["session_autopilot"].get("reasons", [])[:2])})
    return snap


@app.post("/api/cockpit/timeline")
def cockpit_timeline(req: TimelineRequest, _admin: bool = Depends(require_admin)):
    return build_runtime_timeline(healthwatch, autopilot, ProfileMemory(), KnownCombinationMemory(), hot_control_service=hot_control_service, workload_state=workload_state, session_experience=session_experience, orchestrator=orchestrator, slot_experience=slot_experience, limit=req.limit)




@app.post("/api/doctor/model")
def model_doctor(req: ModelDoctorRequest, _admin: bool = Depends(require_admin)):
    model = _find_model(req.model_id)
    profile = None
    if req.include_profile:
        try:
            _m, profile = _profile_for_request(req)
        except Exception:
            profile = None
    return diagnose_model(model, hardware=get_hardware_profile(), profile=profile).to_dict()


@app.get("/api/doctor/model/all")
def model_doctor_all(_admin: bool = Depends(require_admin)):
    settings = load_settings()
    hardware = get_hardware_profile()
    models = _models()
    profiles = {}
    for model in models:
        try:
            profiles[model.id] = choose_profile(model, settings, hardware.to_dict())
        except Exception:
            pass
    return diagnose_models(models, hardware=hardware, profiles=profiles)


@app.post("/api/doctor/model/export", response_class=PlainTextResponse)
def model_doctor_export(req: ModelDoctorRequest, _admin: bool = Depends(require_admin)):
    model = _find_model(req.model_id)
    profile = None
    if req.include_profile:
        try:
            _m, profile = _profile_for_request(req)
        except Exception:
            profile = None
    report = diagnose_model(model, hardware=get_hardware_profile(), profile=profile).to_dict()
    return render_model_doctor_markdown(report)


@app.get("/api/doctor/installer")
def installer_doctor(_admin: bool = Depends(require_admin)):
    return diagnose_installer().to_dict()


@app.get("/api/doctor/installer/export", response_class=PlainTextResponse)
def installer_doctor_export(_admin: bool = Depends(require_admin)):
    return render_installer_doctor_markdown(diagnose_installer().to_dict())


@app.post("/api/doctor/runtime")
def runtime_doctor(req: DoctorRequest, _admin: bool = Depends(require_admin)):
    return diagnose_runtime(runner, healthwatch, KnownCombinationMemory(), ProfileMemory(), log_text=req.log_text).to_dict()


@app.post("/api/doctor/report")
def doctor_report(req: DoctorRequest, _admin: bool = Depends(require_admin)):
    return build_diagnostic_report(runner, healthwatch, autopilot, KnownCombinationMemory(), ProfileMemory(), include_history=req.include_history, share_safe=req.share_safe)


@app.post("/api/doctor/export", response_class=PlainTextResponse)
def doctor_export(req: DoctorRequest, _admin: bool = Depends(require_admin)):
    report = build_diagnostic_report(runner, healthwatch, autopilot, KnownCombinationMemory(), ProfileMemory(), include_history=req.include_history, share_safe=req.share_safe)
    return render_markdown_report(report)


@app.post("/api/autotune/profile-diff")
def autotune_profile_diff(req: ProfileDiffRequest, _admin: bool = Depends(require_admin)):
    pa = _runtime_profile_from_payload(req.profile_a)
    pb = _runtime_profile_from_payload(req.profile_b)
    return {"ok": True, "diff": compare_profiles(pa, pb).to_dict()}


@app.get("/api/status")
def status(_admin: bool = Depends(require_admin)):
    data = runner.status()
    latest = healthwatch.latest()
    if latest:
        data["latest_healthwatch"] = latest
    elif runner.active_profile:
        data["runtime_health"] = check_runtime_health(runner.active_profile, timeout_s=1.5).to_dict()
    data["autopilot"] = autopilot.status()
    data["hot_control_state"] = hot_control_state.to_dict()
    data["request_defaults"] = _effective_request_defaults(requested_max_tokens=None)
    data["hot_control_service"] = hot_control_service.status(max_tokens=DEFAULT_MAX_TOKENS)
    try:
        data["installer_doctor"] = {"status": diagnose_installer().status, "ok": diagnose_installer().ok}
    except Exception as exc:
        data["installer_doctor"] = {"ok": False, "error": str(exc)}
    data["workload_session"] = workload_state.to_dict()
    data["session_learning"] = session_experience.analytics()
    data["orchestrator"] = orchestrator.status()
    data["slot_experience"] = slot_experience.analytics()
    try:
        data["session_autopilot"] = recommend_workload_session(health_window=healthwatch.to_dict().get("window_summary") or {}, hot_control_state=hot_control_state.to_dict(), top_k=3, learning_context=_learning_context_for())
    except Exception as exc:
        data["session_autopilot"] = {"error": str(exc)}
    return data


@app.get("/api/profile-memory")
def profile_memory(_admin: bool = Depends(require_admin)):
    return ProfileMemory().to_dict()


@app.get("/api/experience-db")
def experience_db(_admin: bool = Depends(require_admin)):
    return ExperienceDB().to_dict()


@app.post("/api/profile-memory/success")
def record_success(req: ModelRequest, _admin: bool = Depends(require_admin)):
    _model, profile = _profile_for_request(req)
    ProfileMemory().record_success(profile, metrics={"source": "manual_api"})
    return {"ok": True, "profile": profile.to_dict()}


@app.post("/api/error/analyze")
def analyze_error(req: ErrorRequest, _admin: bool = Depends(require_admin)):
    error = classify_error(req.log_text)
    model = _find_model(req.model_id) if req.model_id else None
    profile = None
    if model:
        profile = choose_profile(model, load_settings(), get_hardware_profile().to_dict())
    suggestions = suggest_for_error(error, model, profile)
    return {
        "classification": error.__dict__,
        "suggestions": [s.to_dict() for s in suggestions],
    }


@app.post("/api/rollback-profile")
def rollback_profile(req: ModelRequest, _admin: bool = Depends(require_admin)):
    manager = RollbackManager()
    last = manager.last_stable(req.model_id)
    if not last:
        raise HTTPException(status_code=404, detail="No stable profile found for this model")
    path = manager.snapshot_profile(last)
    return {"ok": True, "last_stable_profile": last, "snapshot": path}
