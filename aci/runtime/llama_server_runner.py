from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path
from typing import Dict, Optional

from aci.config import LOG_DIR
from aci.models import RuntimeProfile
from aci.runtime.command_builder import build_llama_command


class LlamaServerRunner:
    def __init__(self):
        self.process: Optional[subprocess.Popen] = None
        self.active_profile: Optional[RuntimeProfile] = None
        self.log_file: Optional[Path] = None
        self._log_handle = None
        self._lock = threading.RLock()

    def is_running(self) -> bool:
        with self._lock:
            return bool(self.process and self.process.poll() is None)

    def preflight(self, profile: RuntimeProfile) -> Dict[str, object]:
        if not profile.llama_server:
            return {"ok": False, "error_class": "llama_server_missing", "reason": "llama_server path is empty"}
        if not Path(profile.llama_server).exists():
            return {"ok": False, "error_class": "llama_server_not_found", "reason": f"llama-server not found: {profile.llama_server}"}
        if not profile.model_path:
            return {"ok": False, "error_class": "model_path_missing", "reason": "model_path is empty"}
        if not Path(profile.model_path).exists():
            return {"ok": False, "error_class": "model_path_not_found", "reason": f"model file not found: {profile.model_path}"}
        return {"ok": True}

    def start(self, profile: RuntimeProfile) -> Dict[str, object]:
        with self._lock:
            if self.process and self.process.poll() is None:
                return {"ok": False, "error_class": "already_running", "reason": "llama-server is already running", "pid": self.process.pid}

            preflight = self.preflight(profile)
            if not preflight.get("ok"):
                return preflight

            built = build_llama_command(profile)
            env = os.environ.copy()
            if profile.cuda_visible_devices:
                env["CUDA_VISIBLE_DEVICES"] = profile.cuda_visible_devices

            LOG_DIR.mkdir(parents=True, exist_ok=True)
            self.log_file = LOG_DIR / "llama_server_runtime.log"
            log_handle = self.log_file.open("a", encoding="utf-8", errors="replace")
            self._log_handle = log_handle
            log_handle.write("\n\n=== ACI llama-server start ===\n")
            log_handle.write(built.powershell + "\n")
            log_handle.flush()

            self.process = subprocess.Popen(
                built.args,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                env=env,
                cwd=str(Path(profile.llama_server).parent) if profile.llama_server else None,
            )
            self.active_profile = profile

            time.sleep(1.0)
            if self.process.poll() is not None:
                returncode = self.process.returncode
                self.process = None
                self.active_profile = None
                if self._log_handle:
                    self._log_handle.close()
                    self._log_handle = None
                return {
                    "ok": False,
                    "error_class": "process_exited_early",
                    "reason": "llama-server exited immediately after start",
                    "returncode": returncode,
                    "profile_id": profile.id,
                    "log_file": str(self.log_file),
                    "powershell": built.powershell,
                }

            return {
                "ok": True,
                "pid": self.process.pid,
                "profile_id": profile.id,
                "log_file": str(self.log_file),
                "powershell": built.powershell,
            }

    def stop(self) -> Dict[str, object]:
        with self._lock:
            if not self.process:
                return {"ok": True, "reason": "No process known"}
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
            pid = self.process.pid
            self.process = None
            self.active_profile = None
            if self._log_handle:
                self._log_handle.close()
                self._log_handle = None
            return {"ok": True, "stopped_pid": pid}

    def status(self) -> Dict[str, object]:
        with self._lock:
            return {
                "running": bool(self.process and self.process.poll() is None),
                "pid": self.process.pid if self.process else None,
                "returncode": self.process.poll() if self.process else None,
                "active_profile": self.active_profile.to_dict() if self.active_profile else None,
                "log_file": str(self.log_file) if self.log_file else None,
            }
