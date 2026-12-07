from __future__ import annotations

import threading
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

from aci.autopilot.actions import profile_from_dict
from aci.autopilot.policy import make_action_plan
from aci.autopilot.state import AutopilotActionPlan, AutopilotSettings, normalize_autopilot_mode, now_iso
from aci.benchmark.runtime_health import check_runtime_health
from aci.config import load_settings
from aci.hotcontrol.hot_control import evaluate_hot_control
from aci.memory.experience_db import ExperienceDB
from aci.memory.profile_memory import ProfileMemory


class AutopilotController:
    """Healthwatch -> Policy -> Action pipeline.

    v0.8.0 added the first real Runtime Governor loop; v0.9.0 keeps it active: when enabled, the
    controller periodically evaluates Healthwatch samples. Observe mode only
    reports plans, Assist mode waits for confirmation, and Auto mode may apply
    only explicitly safe recovery/rollback actions after hysteresis/cooldown.
    """

    def __init__(self, runner: Any, healthwatch: Any, hot_control_service: Any = None):
        self.runner = runner
        self.healthwatch = healthwatch
        self.hot_control_service = hot_control_service
        self._lock = threading.RLock()
        settings = self._settings_from_disk()
        self.enabled = bool(settings.enabled)
        self.mode = normalize_autopilot_mode(settings.mode)
        self.last_plan: Optional[AutopilotActionPlan] = None
        self.last_action_result: Optional[Dict[str, Any]] = None
        self.last_hot_control_plan: Optional[Dict[str, Any]] = None
        self.action_history: list[Dict[str, Any]] = []
        self._last_restart_ts: Optional[float] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._loop_stop = threading.Event()
        self._loop_last_tick: Optional[str] = None
        self._loop_last_error: Optional[str] = None
        if self.enabled and settings.loop_enabled:
            self._ensure_loop_locked(settings)

    def configure(self, enabled: Optional[bool] = None, mode: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if enabled is not None:
                self.enabled = bool(enabled)
            if mode is not None:
                self.mode = normalize_autopilot_mode(mode)
            settings = self._settings()
            if self.enabled and settings.loop_enabled:
                self._ensure_loop_locked(settings)
            if not self.enabled:
                self._stop_loop_locked()
            return self.status()

    def start(self, mode: str = "observe") -> Dict[str, Any]:
        return self.configure(enabled=True, mode=mode)

    def stop(self) -> Dict[str, Any]:
        return self.configure(enabled=False)

    def status(self) -> Dict[str, Any]:
        thread_alive = bool(self._loop_thread and self._loop_thread.is_alive())
        return {
            "enabled": self.enabled,
            "mode": self.mode,
            "loop_running": thread_alive,
            "loop_last_tick": self._loop_last_tick,
            "loop_last_error": self._loop_last_error,
            "last_plan": self.last_plan.to_dict() if self.last_plan else None,
            "last_action_result": self.last_action_result,
            "last_hot_control_plan": self.last_hot_control_plan,
            "action_count": len(self.action_history),
            "action_history": self.action_history[-50:],
        }

    def evaluate(self, force_sample: bool = False) -> Dict[str, Any]:
        with self._lock:
            if force_sample:
                self.healthwatch.sample_now()
            data = self.healthwatch.to_dict()
            samples = data.get("history") or []
            if not samples:
                try:
                    samples = [self.healthwatch.sample_now()]
                except Exception:
                    samples = []

            settings = self._settings()
            plan = make_action_plan(
                samples=samples,
                active_profile=self.runner.active_profile,
                runner_status=self.runner.status(),
                memory=ProfileMemory(),
                settings=settings,
                last_restart_ts=self._last_restart_ts,
                restarts_last_hour=self._restarts_last_hour(),
            )
            self.last_plan = plan
            latest = samples[-1] if samples else None
            hot_plan = evaluate_hot_control(latest, history=samples, active_profile=self.runner.active_profile, settings=load_settings())
            if self.hot_control_service is not None:
                hot_result = self.hot_control_service.apply_plan(hot_plan, latest_sample=latest, history=samples)
                self.last_hot_control_plan = {"plan": hot_plan.to_dict(), "state": hot_result.get("state"), "applied_result": hot_result.get("applied_result"), "health_window": hot_result.get("health_window")}
            else:
                self.last_hot_control_plan = hot_plan.to_dict()
            return {"ok": True, "plan": plan.to_dict(), "hot_control": self.last_hot_control_plan, "controller": self.status()}

    def apply(self, confirm: bool = False, plan_id: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            if not self.last_plan:
                self.evaluate(force_sample=True)
            plan = self.last_plan
            if not plan:
                return {"ok": False, "reason": "No action plan available"}
            stale = self._plan_staleness_reason(plan)
            if stale and plan.action not in {"noop", "warn_only"}:
                result = {"ok": False, "applied": False, "reason": stale, "plan": plan.to_dict()}
                self._remember_action(plan, result)
                return result
            if plan_id and plan_id != plan.plan_id:
                return {"ok": False, "reason": "Plan id does not match current plan", "current_plan": plan.to_dict()}
            if plan.action in {"noop", "warn_only"}:
                result = {"ok": True, "applied": False, "reason": "No runtime change required", "plan": plan.to_dict()}
                self._remember_action(plan, result)
                return result
            if not plan.enabled:
                result = {"ok": False, "applied": False, "reason": "Autopilot is disabled", "plan": plan.to_dict()}
                self._remember_action(plan, result)
                return result
            if plan.mode == "observe":
                result = {"ok": False, "applied": False, "reason": "Observe mode does not apply actions", "plan": plan.to_dict()}
                self._remember_action(plan, result)
                return result
            if plan.mode == "assist" and not confirm:
                result = {"ok": False, "applied": False, "reason": "Assist mode requires confirm=true", "plan": plan.to_dict()}
                self._remember_action(plan, result)
                return result
            if plan.mode == "auto" and not plan.auto_allowed:
                result = {"ok": False, "applied": False, "reason": "Action is not allowed in auto mode", "plan": plan.to_dict()}
                self._remember_action(plan, result)
                return result
            if not plan.can_apply_now and plan.requires_restart:
                result = {"ok": False, "applied": False, "reason": "Action cannot be applied now", "plan": plan.to_dict()}
                self._remember_action(plan, result)
                return result

            result = self._apply_plan(plan)
            self._remember_action(plan, result)
            return result

    def _apply_plan(self, plan: AutopilotActionPlan) -> Dict[str, Any]:
        if plan.action == "record_degradation":
            if self.runner.active_profile:
                ProfileMemory().record_failure(self.runner.active_profile, "runtime_degraded", "; ".join(plan.reason))
            return {"ok": True, "applied": True, "action": plan.action, "reason": plan.reason, "requires_restart": False}

        if plan.action in {"switch_to_recovery_profile", "rollback_last_stable", "restart_same_profile"}:
            if plan.action == "rollback_last_stable":
                profile = profile_from_dict(plan.rollback_profile)
            elif plan.action == "restart_same_profile":
                profile = self.runner.active_profile
            else:
                profile = profile_from_dict(plan.candidate_profile)
            if not profile:
                return {"ok": False, "applied": False, "action": plan.action, "reason": "No usable target profile"}
            stop_result = self.runner.stop()
            start_result = self.runner.start(profile)
            validation = self._validate_restart(profile) if start_result.get("ok") else {"ok": False, "reason": "process_start_failed"}
            ok = bool(start_result.get("ok")) and bool(validation.get("ok", False))
            if ok:
                self._last_restart_ts = datetime.now(timezone.utc).timestamp()
                ProfileMemory().record_benchmark(profile, {"source": "autopilot_apply", "action": plan.action, "plan": plan.to_dict(), "start_result": start_result, "validation": validation})
            else:
                ProfileMemory().record_failure(profile, "autopilot_start_failed", str(start_result.get("reason") or validation.get("reason") or "start failed"))
            return {"ok": ok, "applied": True, "action": plan.action, "stop_result": stop_result, "start_result": start_result, "validation": validation, "plan": plan.to_dict()}

        if plan.action == "stop_runtime":
            stop_result = self.runner.stop()
            return {"ok": True, "applied": True, "action": plan.action, "stop_result": stop_result, "plan": plan.to_dict()}

        return {"ok": False, "applied": False, "action": plan.action, "reason": "Unsupported action in current safe-action set", "plan": plan.to_dict()}

    def _validate_restart(self, profile: Any) -> Dict[str, Any]:
        settings = self._settings()
        if not settings.validate_restarts:
            return {"ok": True, "reason": "restart validation disabled"}
        try:
            health = check_runtime_health(profile, timeout_s=2.5).to_dict()
            ready = bool(health.get("ready"))
        except Exception as exc:
            return {"ok": False, "reason": f"health validation failed: {exc}"}
        samples = []
        if ready:
            for _ in range(max(1, settings.post_restart_health_samples)):
                try:
                    samples.append(self.healthwatch.sample_now())
                except Exception as exc:
                    samples.append({"ok": False, "error": str(exc)})
        healthy_samples = [s for s in samples if str(s.get("status_level")) == "healthy"]
        low_vram_samples = [s for s in samples if str(s.get("status_level")) == "low_vram"]
        bad_samples = [s for s in samples if str(s.get("status_level")) in {"critical_vram", "dead", "starting_or_unready"}]
        ok = ready and not bad_samples and (not samples or bool(healthy_samples or low_vram_samples))
        validation_status = "valid" if healthy_samples and not low_vram_samples else "valid_with_warning" if ok and low_vram_samples else "invalid"
        return {
            "ok": ok,
            "status": validation_status,
            "reason": "runtime validated" if validation_status == "valid" else "runtime validated with low VRAM warning" if validation_status == "valid_with_warning" else "runtime health endpoint not ready or bad samples",
            "runtime_health": health,
            "samples_checked": len(samples),
            "healthy_samples": len(healthy_samples),
            "low_vram_samples": len(low_vram_samples),
            "bad_samples": len(bad_samples),
        }

    def _settings(self) -> AutopilotSettings:
        data = load_settings().get("autopilot") or {}
        data = dict(data)
        data["enabled"] = self.enabled if self.enabled is not None else data.get("enabled", False)
        data["mode"] = self.mode or data.get("mode", "observe")
        return AutopilotSettings.from_dict(data)

    def _settings_from_disk(self) -> AutopilotSettings:
        return AutopilotSettings.from_dict(load_settings().get("autopilot") or {})

    def _remember_action(self, plan: AutopilotActionPlan, result: Dict[str, Any]) -> None:
        event = {
            "timestamp": now_iso(),
            "plan_id": plan.plan_id,
            "state": plan.state,
            "action": plan.action,
            "mode": plan.mode,
            "result_ok": bool(result.get("ok")),
            "applied": bool(result.get("applied")),
            "reason": result.get("reason") or plan.reason,
        }
        self.last_action_result = result
        self.action_history.append(event)
        self.action_history = self.action_history[-200:]
        if self.runner.active_profile:
            try:
                ExperienceDB().record_runtime_event(self.runner.active_profile, "autopilot_action", {"event": event, "plan": plan.to_dict(), "result": result})
            except Exception:
                pass

    def _restarts_last_hour(self) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(hours=1)
        count = 0
        for event in self.action_history:
            if event.get("action") not in {"switch_to_recovery_profile", "rollback_last_stable", "restart_same_profile"}:
                continue
            try:
                ts = datetime.fromisoformat(str(event.get("timestamp")))
            except Exception:
                continue
            if ts >= cutoff and event.get("applied"):
                count += 1
        return count

    def _plan_staleness_reason(self, plan: AutopilotActionPlan) -> Optional[str]:
        if plan.is_expired():
            return "Action plan expired; re-evaluate current health before applying."
        active_id = self.runner.active_profile.id if getattr(self.runner, "active_profile", None) else None
        if not plan.matches_active_profile(active_id):
            return "Active profile changed since the plan was created; re-evaluate first."
        return None

    def _ensure_loop_locked(self, settings: AutopilotSettings) -> None:
        if self._loop_thread and self._loop_thread.is_alive():
            return
        self._loop_stop.clear()
        if settings.require_healthwatch_enabled and hasattr(self.healthwatch, "start"):
            try:
                self.healthwatch.start(interval_s=max(1.0, min(settings.loop_interval_s, 60.0)))
            except Exception as exc:
                self._loop_last_error = f"healthwatch_start_failed: {exc}"
        self._loop_thread = threading.Thread(target=self._run_loop, name="aci-autopilot-governor", daemon=True)
        self._loop_thread.start()

    def _stop_loop_locked(self) -> None:
        self._loop_stop.set()

    def _run_loop(self) -> None:
        while not self._loop_stop.is_set():
            settings = self._settings()
            if not self.enabled or not settings.loop_enabled:
                time.sleep(max(1.0, settings.loop_interval_s))
                continue
            try:
                self._loop_last_tick = now_iso()
                self.evaluate(force_sample=False)
                if settings.mode == "auto" and settings.auto_apply_safe_actions and self.last_plan and self.last_plan.auto_allowed and self.last_plan.can_apply_now and self.last_plan.action not in {"noop", "warn_only"}:
                    self.apply(confirm=True, plan_id=self.last_plan.plan_id)
                self._loop_last_error = None
            except Exception as exc:  # defensive: the governor must not kill the API server
                self._loop_last_error = str(exc)
            time.sleep(max(1.0, settings.loop_interval_s))
