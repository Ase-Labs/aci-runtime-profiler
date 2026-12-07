from __future__ import annotations

import json
import socket
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

from aci.models import RuntimeProfile


@dataclass
class EndpointProbe:
    path: str
    ok: bool
    status_code: Optional[int]
    latency_ms: Optional[float]
    error: Optional[str] = None
    payload_preview: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RuntimeHealth:
    ok: bool
    base_url: str
    tcp_open: bool
    ready: bool
    elapsed_ms: float
    checks: Dict[str, Any]
    reason: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def base_url(profile: RuntimeProfile) -> str:
    return f"http://{profile.host}:{int(profile.port)}"


def tcp_port_open(host: str, port: int, timeout_s: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout_s):
            return True
    except OSError:
        return False


def http_get_json(url: str, timeout_s: float = 3.0) -> EndpointProbe:
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            raw = response.read(2048)
            elapsed = (time.perf_counter() - start) * 1000
            text = raw.decode("utf-8", errors="replace")
            return EndpointProbe(
                path=url,
                ok=200 <= int(response.status) < 300,
                status_code=int(response.status),
                latency_ms=round(elapsed, 2),
                payload_preview=text[:1000],
            )
    except urllib.error.HTTPError as exc:
        elapsed = (time.perf_counter() - start) * 1000
        try:
            body = exc.read(512).decode("utf-8", errors="replace")
        except Exception:
            body = ""
        return EndpointProbe(url, False, int(exc.code), round(elapsed, 2), error=body or str(exc))
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        return EndpointProbe(url, False, None, round(elapsed, 2), error=str(exc))


def check_runtime_health(profile: RuntimeProfile, timeout_s: float = 3.0) -> RuntimeHealth:
    start = time.perf_counter()
    url = base_url(profile)
    tcp = tcp_port_open(profile.host, int(profile.port), timeout_s=min(timeout_s, 1.5))

    checks: Dict[str, Any] = {"tcp": tcp}
    if not tcp:
        elapsed = (time.perf_counter() - start) * 1000
        return RuntimeHealth(False, url, False, False, round(elapsed, 2), checks, "TCP port is not open")

    health_probe = http_get_json(url + "/health", timeout_s=timeout_s)
    models_probe = http_get_json(url + "/v1/models", timeout_s=timeout_s)
    checks["/health"] = health_probe.to_dict()
    checks["/v1/models"] = models_probe.to_dict()

    ready = bool(models_probe.ok or health_probe.ok)
    reason = "Runtime responded" if ready else "Runtime TCP port is open, but readiness endpoints did not respond OK"
    elapsed = (time.perf_counter() - start) * 1000
    return RuntimeHealth(ready, url, True, ready, round(elapsed, 2), checks, reason)


def wait_until_ready(profile: RuntimeProfile, timeout_s: float = 120.0, interval_s: float = 2.0) -> RuntimeHealth:
    deadline = time.perf_counter() + max(0.1, timeout_s)
    last: Optional[RuntimeHealth] = None
    while time.perf_counter() < deadline:
        last = check_runtime_health(profile, timeout_s=min(3.0, interval_s))
        if last.ready:
            return last
        time.sleep(max(0.2, interval_s))
    if last is not None:
        return last
    return check_runtime_health(profile, timeout_s=3.0)


def parse_json_preview(probe: EndpointProbe) -> Any:
    if not probe.payload_preview:
        return None
    try:
        return json.loads(probe.payload_preview)
    except Exception:
        return None
