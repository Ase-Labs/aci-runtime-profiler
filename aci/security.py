from __future__ import annotations

import os
import re
import secrets
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import HTTPException, Request

from aci.config import DATA_DIR, load_settings

SAFE_OVERRIDE_FIELDS = {
    "ctx",
    "threads",
    "ngl",
    "batch",
    "ubatch",
    "tensor_split",
    "main_gpu",
    "split_mode",
    "parallel",
    "parallel_flag",
    "flash_attn",
    "jinja",
}

BLOCKED_OVERRIDE_FIELDS = {
    "llama_server",
    "model_path",
    "host",
    "port",
    "extra_args",
    "cuda_visible_devices",
    "backend",
    "id",
    "model_id",
    "label",
}

LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _client_host(request: Request) -> str:
    try:
        return str((request.client or None).host or "")
    except Exception:
        return ""


def query_token_allowed(request: Request) -> bool:
    settings = load_settings()
    security = settings.get("security") or {}
    if not bool(security.get("allow_query_token", True)):
        return False
    if bool(security.get("query_token_localhost_only", True)):
        return _client_host(request).lower() in LOCAL_HOSTS
    return True


def docs_request_allowed(request: Request) -> bool:
    settings = load_settings()
    security = settings.get("security") or {}
    if not bool(security.get("enable_docs", True)):
        return False
    if bool(security.get("docs_localhost_only", True)):
        return _client_host(request).lower() in LOCAL_HOSTS
    return True


@dataclass
class OverrideAudit:
    applied: Dict[str, Any]
    blocked: Dict[str, str]
    warnings: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class OverrideError(ValueError):
    def __init__(self, audit: OverrideAudit):
        self.audit = audit
        super().__init__("Unsafe or invalid profile_override")


def get_admin_token(create: bool = False) -> Optional[str]:
    env_token = os.environ.get("ACI_ADMIN_TOKEN", "").strip()
    if env_token:
        return env_token

    settings = load_settings()
    security = settings.get("security") or {}
    cfg_token = str(security.get("admin_token") or "").strip()
    if cfg_token:
        return cfg_token

    token_path = DATA_DIR / "admin_token.txt"
    if token_path.exists():
        token = token_path.read_text(encoding="utf-8").strip()
        if token:
            return token

    if create:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        token = secrets.token_urlsafe(32)
        token_path.write_text(token, encoding="utf-8")
        return token

    return None


def auth_required() -> bool:
    if os.environ.get("ACI_AUTH_DISABLED", "").strip().lower() in {"1", "true", "yes"}:
        return False
    settings = load_settings()
    security = settings.get("security") or {}
    if str(security.get("auth_required", "auto")).lower() == "false":
        return False
    return get_admin_token(create=False) is not None


def require_admin(request: Request) -> bool:
    """FastAPI dependency for write/sensitive endpoints.

    If an admin token exists, it must be supplied via X-ACI-Admin-Token or Bearer token.
    If no token exists, access is allowed only from localhost as a compatibility fallback.
    run_aci.ps1 creates a token by default for normal use.
    """
    token = get_admin_token(create=False)
    if token and auth_required():
        supplied = request.headers.get("X-ACI-Admin-Token", "").strip()
        auth = request.headers.get("Authorization", "").strip()
        if auth.lower().startswith("bearer "):
            supplied = auth[7:].strip()
        # Browser UI bootstrap fallback: accept token in a query parameter only
        # when enabled by settings and, by default, only for localhost clients.
        # This keeps the convenient run_aci.ps1 Auth-URL for local use while
        # avoiding accidental query-token auth on LAN/remote deployments.
        if not supplied and query_token_allowed(request):
            supplied = str(request.query_params.get("token") or request.query_params.get("aci_token") or "").strip()
        if not secrets.compare_digest(supplied, token):
            raise HTTPException(status_code=401, detail="Admin token required")
        return True

    host = request.client.host if request.client else ""
    if host not in LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="Local access only. Set ACI_ADMIN_TOKEN for remote usage.")
    return True


def security_status() -> Dict[str, Any]:
    token_path = DATA_DIR / "admin_token.txt"
    settings = load_settings()
    security = settings.get("security") or {}
    return {
        "auth_required": auth_required(),
        "token_configured": get_admin_token(create=False) is not None,
        "token_file": str(token_path),
        "query_token_enabled": bool(security.get("allow_query_token", True)),
        "query_token_localhost_only": bool(security.get("query_token_localhost_only", True)),
        "docs_enabled": bool(security.get("enable_docs", True)),
        "docs_localhost_only": bool(security.get("docs_localhost_only", True)),
        "override_whitelist": sorted(SAFE_OVERRIDE_FIELDS),
        "blocked_override_fields": sorted(BLOCKED_OVERRIDE_FIELDS),
    }


def apply_safe_profile_override(profile: Any, override: Optional[Dict[str, Any]]) -> OverrideAudit:
    audit = OverrideAudit(applied={}, blocked={}, warnings=[])
    if not override:
        return audit

    for key, raw_value in override.items():
        if key in BLOCKED_OVERRIDE_FIELDS or key not in SAFE_OVERRIDE_FIELDS:
            audit.blocked[key] = "Field is not allowed in profile_override"
            continue
        if not hasattr(profile, key):
            audit.blocked[key] = "Field does not exist on RuntimeProfile"
            continue
        try:
            value = _validate_override_value(key, raw_value)
        except ValueError as exc:
            audit.blocked[key] = str(exc)
            continue
        setattr(profile, key, value)
        audit.applied[key] = value

    if audit.blocked:
        raise OverrideError(audit)
    return audit


def _validate_override_value(key: str, value: Any) -> Any:
    if key in {"ctx"}:
        return _int_range(value, 512, 262144, key)
    if key in {"threads"}:
        if value is None:
            return None
        return _int_range(value, 1, 512, key)
    if key in {"ngl"}:
        return _int_range(value, 0, 999, key)
    if key in {"batch"}:
        if value is None:
            return None
        return _int_range(value, 1, 8192, key)
    if key in {"ubatch"}:
        if value is None:
            return None
        return _int_range(value, 1, 4096, key)
    if key in {"main_gpu"}:
        if value is None:
            return None
        return _int_range(value, 0, 63, key)
    if key in {"parallel"}:
        if value is None:
            return None
        return _int_range(value, 1, 64, key)
    if key == "split_mode":
        if value is None:
            return ""
        text = str(value).strip()
        if text not in {"", "none", "layer", "row", "tensor"}:
            raise ValueError("split_mode must be one of: layer, row, tensor, none")
        return text
    if key == "tensor_split":
        if value is None:
            return ""
        text = str(value).strip()
        if not text:
            return ""
        if not re.fullmatch(r"\d+(?:\.\d+)?(?:,\d+(?:\.\d+)?){0,15}", text):
            raise ValueError("tensor_split must be a comma separated numeric list, e.g. 0.9,1.1")
        return text
    if key == "parallel_flag":
        text = str(value).strip()
        if text not in {"--parallel", "-np"}:
            raise ValueError("parallel_flag must be --parallel or -np")
        return text
    if key == "flash_attn":
        if isinstance(value, bool) or value is None:
            return value
        text = str(value).strip().lower()
        if text not in {"", "auto", "on", "off", "true", "false", "1", "0"}:
            raise ValueError("flash_attn must be bool, auto, on or off")
        if text == "":
            return None
        if text in {"true", "1"}:
            return True
        if text in {"false", "0", "off"}:
            return False
        return text
    if key == "jinja":
        if isinstance(value, bool):
            return value
        if str(value).strip().lower() in {"true", "1", "yes", "on"}:
            return True
        if str(value).strip().lower() in {"false", "0", "no", "off"}:
            return False
        raise ValueError("jinja must be boolean")
    raise ValueError("Unsupported override field")


def _int_range(value: Any, min_value: int, max_value: int, key: str) -> int:
    try:
        number = int(value)
    except Exception as exc:
        raise ValueError(f"{key} must be an integer") from exc
    if number < min_value or number > max_value:
        raise ValueError(f"{key} must be between {min_value} and {max_value}")
    return number


def redact_sensitive(data: Any) -> Any:
    """Redact obviously sensitive/local details in structures returned to the UI."""
    if isinstance(data, dict):
        redacted: Dict[str, Any] = {}
        for key, value in data.items():
            lower = key.lower()
            if "token" in lower or "secret" in lower or "password" in lower:
                redacted[key] = "<redacted>"
            else:
                redacted[key] = redact_sensitive(value)
        return redacted
    if isinstance(data, list):
        return [redact_sensitive(v) for v in data]
    return data
