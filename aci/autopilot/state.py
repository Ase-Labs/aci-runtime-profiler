from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, Optional

AUTOPILOT_MODES = {"observe", "assist", "auto"}

BAD_STATES = {"dead", "critical_vram", "low_vram", "starting_or_unready", "degraded", "unready"}
COLD_ACTIONS = {"restart_same_profile", "switch_to_safe_profile", "switch_to_recovery_profile", "rollback_last_stable", "stop_runtime"}
SAFE_AUTO_ACTIONS = {"noop", "warn_only", "record_degradation", "pause_benchmarking", "switch_to_recovery_profile", "rollback_last_stable"}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_iso(value: str | None) -> Optional[datetime]:
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(str(value))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def normalize_autopilot_mode(value: str | None) -> str:
    value = (value or "observe").strip().lower()
    return value if value in AUTOPILOT_MODES else "observe"


@dataclass
class AutopilotSettings:
    enabled: bool = False
    mode: str = "observe"
    min_bad_samples: int = 3
    min_good_samples: int = 5
    restart_cooldown_s: int = 180
    max_restarts_per_hour: int = 3
    allow_auto_recovery_restart: bool = True
    allow_auto_rollback: bool = True
    allow_auto_fast_upgrade: bool = False
    loop_enabled: bool = True
    loop_interval_s: float = 5.0
    plan_ttl_s: int = 30
    auto_apply_safe_actions: bool = True
    require_healthwatch_enabled: bool = True
    validate_restarts: bool = True
    post_restart_health_samples: int = 3

    @classmethod
    def from_dict(cls, data: Dict[str, Any] | None) -> "AutopilotSettings":
        data = dict(data or {})
        return cls(
            enabled=bool(data.get("enabled", False)),
            mode=normalize_autopilot_mode(str(data.get("mode", "observe"))),
            min_bad_samples=max(1, int(data.get("min_bad_samples", 3))),
            min_good_samples=max(1, int(data.get("min_good_samples", 5))),
            restart_cooldown_s=max(0, int(data.get("restart_cooldown_s", 180))),
            max_restarts_per_hour=max(0, int(data.get("max_restarts_per_hour", 3))),
            allow_auto_recovery_restart=bool(data.get("allow_auto_recovery_restart", True)),
            allow_auto_rollback=bool(data.get("allow_auto_rollback", True)),
            allow_auto_fast_upgrade=bool(data.get("allow_auto_fast_upgrade", False)),
            loop_enabled=bool(data.get("loop_enabled", True)),
            loop_interval_s=max(1.0, float(data.get("loop_interval_s", 5.0))),
            plan_ttl_s=max(5, int(data.get("plan_ttl_s", 30))),
            auto_apply_safe_actions=bool(data.get("auto_apply_safe_actions", True)),
            require_healthwatch_enabled=bool(data.get("require_healthwatch_enabled", True)),
            validate_restarts=bool(data.get("validate_restarts", True)),
            post_restart_health_samples=max(1, int(data.get("post_restart_health_samples", 3))),
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AutopilotActionPlan:
    state: str
    action: str
    confidence: float
    severity: str
    mode: str
    enabled: bool
    requires_restart: bool
    auto_allowed: bool
    can_apply_now: bool
    reason: list[str]
    bad_samples: int = 0
    good_samples: int = 0
    cooldown_remaining_s: float = 0.0
    current_profile: Optional[Dict[str, Any]] = None
    candidate_profile: Optional[Dict[str, Any]] = None
    rollback_profile: Optional[Dict[str, Any]] = None
    created_at: str = ""
    expires_at: str = ""
    plan_id: str = ""
    source_sample_timestamp: Optional[str] = None
    active_profile_id: Optional[str] = None
    plan_ttl_s: int = 30

    def __post_init__(self) -> None:
        if not self.created_at:
            self.created_at = now_iso()
        if not self.expires_at:
            created = parse_iso(self.created_at) or datetime.now(timezone.utc)
            self.expires_at = (created + timedelta(seconds=max(5, int(self.plan_ttl_s or 30)))).isoformat()
        if not self.active_profile_id and self.current_profile:
            self.active_profile_id = self.current_profile.get("id")
        if not self.plan_id:
            # deterministic enough for local UI/action confirmation, without needing a dependency
            self.plan_id = f"{self.created_at}:{self.expires_at}:{self.state}:{self.action}:{self.active_profile_id or 'none'}"

    def is_expired(self, now: Optional[datetime] = None) -> bool:
        expires = parse_iso(self.expires_at)
        if not expires:
            return True
        now = now or datetime.now(timezone.utc)
        return now >= expires

    def matches_active_profile(self, profile_id: Optional[str]) -> bool:
        if not self.active_profile_id:
            return True
        return self.active_profile_id == profile_id

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
