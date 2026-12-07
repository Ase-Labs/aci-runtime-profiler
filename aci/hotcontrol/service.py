from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

from aci.config import load_settings
from aci.hotcontrol.hot_control import HotControlPlan, evaluate_hot_control
from aci.hotcontrol.state import HotControlState


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HotControlService:
    """Central service for active Hot-Control.

    v1.2.0 introduced an enforceable in-memory HotControlState. v1.3.0 moves
    refresh/release decisions into a service so the API and the background
    governor share one path:

        Healthwatch -> evaluate_hot_control -> HotControlState -> request defaults

    The service deliberately applies only reversible hot actions. Cold knobs
    such as ctx/ngl/batch/tensor_split still require the Autopilot/Runner path.
    """

    def __init__(self, state: HotControlState, healthwatch: Any, runner: Any, settings_loader: Callable[[], Dict[str, Any]] = load_settings):
        self.state = state
        self.healthwatch = healthwatch
        self.runner = runner
        self.settings_loader = settings_loader
        self.last_plan: Optional[Dict[str, Any]] = None
        self.last_result: Optional[Dict[str, Any]] = None
        self.last_evaluated_at: Optional[str] = None
        self.events: List[Dict[str, Any]] = []

    def settings(self) -> Dict[str, Any]:
        return self.settings_loader()

    def hot_settings(self) -> Dict[str, Any]:
        return dict((self.settings().get("hot_control") or {}))

    def ttl_s(self) -> float:
        return float(self.hot_settings().get("state_ttl_s", 120.0))

    def release_after_healthy_samples(self) -> int:
        return max(1, int(self.hot_settings().get("release_after_healthy_samples", 5)))

    def evaluate_and_apply(
        self,
        prompt: str = "",
        max_tokens: int = 256,
        operating_mode: str = "auto",
        force_sample: bool = False,
        latest_sample: Optional[Dict[str, Any]] = None,
        history: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        latest = latest_sample
        if latest is None:
            if force_sample:
                latest = self.healthwatch.sample_now()
            else:
                latest = self.healthwatch.latest() or self.healthwatch.sample_now()
        hist = history if history is not None else (self.healthwatch.to_dict().get("history") or [])
        if latest and (not hist or hist[-1] != latest):
            # Keep evaluation local; do not mutate Healthwatch history here.
            hist = list(hist) + [latest]

        plan = evaluate_hot_control(
            latest,
            history=hist,
            active_profile=getattr(self.runner, "active_profile", None),
            requested_max_tokens=max_tokens,
            operating_mode=operating_mode,
            settings=self.settings(),
            prompt=prompt,
        )
        result = self.apply_plan(plan, latest_sample=latest, history=hist)
        result["latest_healthwatch"] = latest
        return result

    def apply_plan(self, plan: HotControlPlan | Dict[str, Any], latest_sample: Optional[Dict[str, Any]] = None, history: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        plan_dict = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan or {})
        hist = history if history is not None else (self.healthwatch.to_dict().get("history") or [])
        latest = latest_sample or (hist[-1] if hist else None) or {}
        state_name = str(plan_dict.get("state") or latest.get("status_level") or "unknown")
        status = str(latest.get("status_level") or "idle")
        window = self.healthwatch.to_dict().get("window_summary") or {}
        release_n = self.release_after_healthy_samples()
        healthy_tail = int(window.get("healthy_tail_samples") or 0)
        current_state = self.state.to_dict()
        active_before = bool(current_state.get("active"))

        self.last_plan = plan_dict
        self.last_evaluated_at = _now_iso()

        # No active runtime should not look like a healthy runtime. Release any
        # soft throttle because there is nothing to throttle.
        if state_name == "idle" or status == "idle":
            state = self.state.clear("idle_no_runtime")
            return self._remember(plan_dict, state, "released_idle", window, release_n, latest)

        # A noop/healthy plan must not release too early after one good sample.
        has_enforcing_action = any(
            str(a.get("action")) in {
                "cap_max_tokens",
                "pause_autotuning",
                "pause_canary_tests",
                "block_fast_mode",
                "warn_long_generation",
                "prefer_recovery_next_cold_change",
            }
            for a in (plan_dict.get("actions") or [])
        )
        if not has_enforcing_action:
            if active_before and state_name in {"healthy", "watch"} and healthy_tail < release_n:
                state = current_state
                state["release_pending"] = True
                state["healthy_tail_samples"] = healthy_tail
                state["release_after_healthy_samples"] = release_n
                return self._remember(plan_dict, state, "kept_until_healthy_window", window, release_n, latest)
            if active_before and state_name in {"healthy", "watch"} and healthy_tail >= release_n:
                state = self.state.clear("released_after_healthy_samples")
                return self._remember(plan_dict, state, "released_after_healthy_samples", window, release_n, latest)

        state = self.state.apply_plan(plan_dict, ttl_s=self.ttl_s())
        state["release_after_healthy_samples"] = release_n
        state["healthy_tail_samples"] = healthy_tail
        return self._remember(plan_dict, state, "applied", window, release_n, latest)

    def refresh_if_stale(self, max_tokens: int = 256, max_age_s: float = 5.0, prompt: str = "", operating_mode: str = "auto") -> Dict[str, Any]:
        stale = True
        if self.last_evaluated_at:
            try:
                age = (datetime.now(timezone.utc) - datetime.fromisoformat(self.last_evaluated_at)).total_seconds()
                stale = age > float(max_age_s)
            except Exception:
                stale = True
        if stale:
            return self.evaluate_and_apply(prompt=prompt, max_tokens=max_tokens, operating_mode=operating_mode, force_sample=False)
        return self.status(max_tokens=max_tokens)

    def request_defaults(self, requested_max_tokens: int = 256, refresh: bool = False, prompt: str = "", operating_mode: str = "auto") -> Dict[str, Any]:
        if refresh:
            self.refresh_if_stale(max_tokens=requested_max_tokens, prompt=prompt, operating_mode=operating_mode)
        defaults = self.state.request_defaults(requested_max_tokens)
        defaults["last_evaluated_at"] = self.last_evaluated_at
        defaults["state_age_s"] = self.state_age_s()
        return defaults

    def state_age_s(self) -> Optional[float]:
        generated = self.state.to_dict().get("generated_at")
        if not generated:
            return None
        try:
            return round((datetime.now(timezone.utc) - datetime.fromisoformat(str(generated))).total_seconds(), 3)
        except Exception:
            return None

    def assert_autotuning_allowed(self) -> None:
        self.state.assert_autotuning_allowed()

    def assert_canary_allowed(self) -> None:
        self.state.assert_canary_allowed()

    def fast_mode_allowed(self) -> bool:
        return self.state.fast_mode_allowed()

    def clear(self, reason: str = "manual_clear") -> Dict[str, Any]:
        state = self.state.clear(reason)
        self._event("hot_control_cleared", reason, state=state)
        self.last_result = {"ok": True, "state": state, "applied_result": reason, "last_evaluated_at": self.last_evaluated_at}
        return state

    def status(self, max_tokens: int = 256) -> Dict[str, Any]:
        return {
            "ok": True,
            "hot_control_state": self.state.to_dict(),
            "request_defaults": self.request_defaults(max_tokens, refresh=False),
            "last_plan": self.last_plan,
            "last_result": self.last_result,
            "last_evaluated_at": self.last_evaluated_at,
            "state_age_s": self.state_age_s(),
            "events": self.events[-200:],
        }


    def explain(self, max_tokens: int = 256) -> Dict[str, Any]:
        """Return a UI-friendly explanation of the current Hot-Control state."""
        status = self.status(max_tokens=max_tokens)
        state = status.get("hot_control_state") or {}
        defaults = status.get("request_defaults") or {}
        last_plan = status.get("last_plan") or {}
        result = status.get("last_result") or {}
        reasons: List[str] = []
        if state.get("active"):
            reasons.append(f"Hot-Control ist aktiv wegen: {state.get('source') or 'unknown'}.")
        else:
            reasons.append("Hot-Control erzwingt aktuell keine weiche Drosselung.")
        if defaults.get("effective_max_tokens") != defaults.get("requested_max_tokens"):
            reasons.append(f"max_tokens wird effektiv von {defaults.get('requested_max_tokens')} auf {defaults.get('effective_max_tokens')} begrenzt.")
        if not defaults.get("autotuning_allowed", True):
            reasons.append("Autotuning ist temporär pausiert.")
        if not defaults.get("canary_allowed", True):
            reasons.append("Canary-Tests sind temporär pausiert.")
        if not defaults.get("fast_mode_allowed", True):
            reasons.append("Fast-/Heavy-Modi sind temporär blockiert.")
        if defaults.get("warn_long_generation"):
            reasons.append("Für den aktuellen Request gibt es eine Long-Generation-Warnung.")
        if last_plan.get("reasons"):
            reasons.append("Letzte Policy-Begründung: " + "; ".join(str(r) for r in last_plan.get("reasons") or []))
        release = None
        if result.get("applied_result") == "kept_until_healthy_window":
            release = f"Freigabe nach {result.get('release_after_healthy_samples')} gesunden Samples; aktuell {((result.get('health_window') or {}).get('healthy_tail_samples') or 0)}."
        return {
            "ok": True,
            "state": state,
            "request_defaults": defaults,
            "last_plan": last_plan,
            "last_result": result,
            "state_age_s": status.get("state_age_s"),
            "release_hint": release,
            "explanation": reasons,
            "events": status.get("events") or [],
        }

    def _event(self, event_type: str, summary: str, **payload: Any) -> None:
        event = {
            "timestamp": _now_iso(),
            "source": "hot_control",
            "event_type": event_type,
            "summary": summary,
            "data": payload,
        }
        self.events.append(event)
        self.events = self.events[-500:]

    def _remember(self, plan: Dict[str, Any], state: Dict[str, Any], applied_result: str, window: Dict[str, Any], release_n: int, latest: Dict[str, Any]) -> Dict[str, Any]:
        event_type = f"hot_control_{applied_result}"
        self._event(event_type, applied_result, plan=plan, state=state, window=window, latest=latest)
        self.last_result = {
            "ok": True,
            "plan": plan,
            "state": state,
            "applied_result": applied_result,
            "health_window": window,
            "release_after_healthy_samples": release_n,
            "source_sample_timestamp": latest.get("timestamp"),
            "last_evaluated_at": self.last_evaluated_at,
        }
        return self.last_result
