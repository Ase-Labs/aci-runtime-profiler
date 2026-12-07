from __future__ import annotations

import importlib.metadata
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from typing import Any, Dict, Iterable, List, Optional


REQUIRED_PACKAGES = {
    "fastapi": "0.100.0",
    "uvicorn": "0.20.0",
    "pydantic": "2.0.0",
    "psutil": "5.9.0",
}

OPTIONAL_PACKAGES = {
    "pynvml": "11.0.0",
    "packaging": "21.0",
}


@dataclass
class DependencyStatus:
    name: str
    required: str
    installed: Optional[str]
    ok: bool
    optional: bool = False
    message: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EnvironmentStatus:
    python: str
    executable: str
    nvidia_smi_available: bool
    dependencies: List[DependencyStatus]
    ok: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "python": self.python,
            "executable": self.executable,
            "nvidia_smi_available": self.nvidia_smi_available,
            "ok": self.ok,
            "dependencies": [d.to_dict() for d in self.dependencies],
        }


def get_installed_version(package_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def version_satisfies(installed: str, required: str) -> bool:
    try:
        from packaging.version import parse as version_parse
        return version_parse(installed) >= version_parse(required)
    except Exception:
        return installed >= required


def check_dependencies(include_optional: bool = True) -> EnvironmentStatus:
    deps: List[DependencyStatus] = []
    for name, required in REQUIRED_PACKAGES.items():
        deps.append(_check_one(name, required, optional=False))
    if include_optional:
        for name, required in OPTIONAL_PACKAGES.items():
            deps.append(_check_one(name, required, optional=True))

    hard_ok = all(d.ok for d in deps if not d.optional)
    return EnvironmentStatus(
        python=sys.version.split()[0],
        executable=sys.executable,
        nvidia_smi_available=bool(shutil.which("nvidia-smi")),
        dependencies=deps,
        ok=hard_ok,
    )


def _check_one(name: str, required: str, optional: bool) -> DependencyStatus:
    installed = get_installed_version(name)
    if installed is None:
        return DependencyStatus(name, required, None, optional, optional=optional, message="missing optional" if optional else "missing")
    ok = version_satisfies(installed, required)
    return DependencyStatus(name, required, installed, ok or optional, optional=optional, message="ok" if ok else "outdated")


def install_missing(packages: Iterable[DependencyStatus], timeout_s: int = 300) -> Dict[str, Any]:
    """Explicit helper only. ACI never installs packages unless the caller invokes this function."""
    results: Dict[str, Any] = {"attempted": [], "ok": True}
    for dep in packages:
        if dep.ok or dep.optional:
            continue
        spec = f"{dep.name}>={dep.required}" if dep.required else dep.name
        cmd = [sys.executable, "-m", "pip", "install", "--upgrade", spec]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            item = {"package": dep.name, "returncode": proc.returncode, "stderr": proc.stderr[-2000:]}
            results["attempted"].append(item)
            if proc.returncode != 0:
                results["ok"] = False
        except Exception as exc:
            results["attempted"].append({"package": dep.name, "error": str(exc)})
            results["ok"] = False
    return results
