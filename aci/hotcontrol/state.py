from __future__ import annotations

import threading
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional


@dataclass
class HotControlStateSnapshot:
    # active means an enforcing throttle/guard is active, not merely a request hint.
    active: bool = False
    max_tokens_cap: Optional[int] = None
    autotuning_paused: bool = False
    canary_paused: bool = False
    fast_mode_blocked: bool = False
    warn_long_generation: bool = False
    prefer_recovery_next_cold_change: bool = False
    source: str = "none"
    reasons: List[str] = field(default_factory=list)
    request_advice: List[Dict[str, Any]] = field(default_factory=list)
    generated_at: Optional[str] = None
    expires_at: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HotControlState:
    """Thread-safe process-local active Hot-Control state.

    The plan layer answers "what should happen". This state answers "what is
    currently enforced". v1.3.1 adds a small RLock because the background
    governor, cockpit, request-defaults and benchmark/autotune API paths can
    read/write this state concurrently.

    Request-specific warnings such as `warn_long_generation` are tracked as
    advice but do not by themselves make the global state active/enforcing.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._snapshot = HotControlStateSnapshot()

    def clear(self, reason: str = "manual_clear") -> Dict[str, Any]:
        with self._lock:
            self._snapshot = HotControlStateSnapshot(active=False, source=reason, generated_at=_now())
            return self.to_dict()

    def apply_plan(self, plan: Any, ttl_s: float = 120.0) -> Dict[str, Any]:
        data = plan.to_dict() if hasattr(plan, "to_dict") else dict(plan or {})
        actions = data.get("actions") or []
        state = str(data.get("state") or "unknown")
        reasons = list(data.get("reasons") or [])
        now = datetime.now(timezone.utc)

        with self._lock:
            snap = HotControlStateSnapshot(
                active=False,
                source=state,
                reasons=reasons,
                generated_at=now.isoformat(),
                expires_at=(now + timedelta(seconds=max(0.001, float(ttl_s)))).isoformat(),
            )

            has_request_advice = False
            for action in actions:
                name = str(action.get("action") or "")
                defaults = action.get("request_defaults") or {}
                if name == "cap_max_tokens":
                    cap = defaults.get("max_tokens")
                    if isinstance(cap, (int, float)):
                        cap_int = max(1, int(cap))
                        snap.max_tokens_cap = cap_int if snap.max_tokens_cap is None else min(snap.max_tokens_cap, cap_int)
                        snap.active = True
                elif name == "pause_autotuning":
                    snap.autotuning_paused = True
                    snap.active = True
                elif name == "pause_canary_tests":
                    snap.canary_paused = True
                    snap.active = True
                elif name == "block_fast_mode":
                    snap.fast_mode_blocked = True
                    snap.active = True
                elif name == "warn_long_generation":
                    # Request-scoped advice: visible to cockpit/request-defaults,
                    # but not an enforcing global throttle by itself.
                    snap.warn_long_generation = True
                    has_request_advice = True
                    snap.request_advice.append({
                        "action": name,
                        "severity": action.get("severity") or "info",
                        "reason": action.get("reason") or "Long generation warning.",
                        "request_defaults": defaults,
                    })
                elif name == "prefer_recovery_next_cold_change":
                    snap.prefer_recovery_next_cold_change = True
                    snap.active = True

            # A healthy/noop plan should release previous soft throttles quickly.
            if not snap.active and not has_request_advice:
                self._snapshot = HotControlStateSnapshot(active=False, source=state, reasons=reasons, generated_at=now.isoformat())
            else:
                self._snapshot = snap
            return self.to_dict()

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            snap = self._current_snapshot_locked()
            return snap.to_dict()

    def request_defaults(self, requested_max_tokens: int = 256) -> Dict[str, Any]:
        with self._lock:
            snap = self._current_snapshot_locked()
            effective = max(1, int(requested_max_tokens))
            if snap.active and snap.max_tokens_cap is not None:
                effective = min(effective, int(snap.max_tokens_cap))
            return {
                "active": snap.active,
                "requested_max_tokens": int(requested_max_tokens),
                "effective_max_tokens": effective,
                "max_tokens_cap": snap.max_tokens_cap,
                "autotuning_allowed": not snap.autotuning_paused,
                "canary_allowed": not snap.canary_paused,
                "fast_mode_allowed": not snap.fast_mode_blocked,
                "warn_long_generation": snap.warn_long_generation,
                "request_advice": list(snap.request_advice),
                "prefer_recovery_next_cold_change": snap.prefer_recovery_next_cold_change,
                "source": snap.source,
                "expires_at": snap.expires_at,
                "reasons": list(snap.reasons),
            }

    def assert_autotuning_allowed(self) -> None:
        with self._lock:
            snap = self._current_snapshot_locked()
            if snap.active and snap.autotuning_paused:
                raise RuntimeError("Hot-Control paused autotuning until runtime headroom recovers.")

    def assert_canary_allowed(self) -> None:
        with self._lock:
            snap = self._current_snapshot_locked()
            if snap.active and snap.canary_paused:
                raise RuntimeError("Hot-Control paused canary tests until runtime headroom recovers.")

    def fast_mode_allowed(self) -> bool:
        with self._lock:
            snap = self._current_snapshot_locked()
            return not (snap.active and snap.fast_mode_blocked)

    def _current_snapshot_locked(self) -> HotControlStateSnapshot:
        snap = self._snapshot
        # Expire enforcing state and request advice. The check intentionally
        # respects expires_at even if active=False but request advice is present.
        if snap.expires_at:
            try:
                expires = datetime.fromisoformat(str(snap.expires_at))
                if datetime.now(timezone.utc) >= expires:
                    self._snapshot = HotControlStateSnapshot(active=False, source="expired", generated_at=_now())
            except Exception:
                self._snapshot = HotControlStateSnapshot(active=False, source="invalid_expiry", generated_at=_now())
        return self._snapshot


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
