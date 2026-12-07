from __future__ import annotations

import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aci.config import DATA_DIR, load_json, load_settings, save_json
from aci.fingerprint.model_fingerprint import ModelFingerprint
from aci.hardware.hardware_profiler import HardwareProfile, vram_headroom
from aci.models import ModelObject, RuntimeProfile

_KCM_LOCK = threading.RLock()

TRUST_ORDER = {
    "blocked": -100,
    "unstable": -50,
    "untested": 0,
    "stable_candidate": 10,
    "canary_passed": 20,
    "stable_10min": 40,
    "stable_1h": 70,
    "golden": 100,
}

TRUSTED_GRADES = {"canary_passed", "stable_10min", "stable_1h", "golden"}

SUCCESS_STATUSES = {"prompt_passed", "success", "healthy", "stable", "ok", "canary_passed"}
FAILURE_STATUSES = {"failure", "failed", "oom", "timeout", "critical_vram", "start_health_failed"}


@dataclass
class DirtyCheckResult:
    clean: bool
    trust_path: str
    reasons: List[str]
    warnings: List[str]
    requires_canary: bool = False
    full_benchmark_needed: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class KnownCombinationMemory:
    """Persistent memory for known model/workstation/mode/runtime combinations.

    This is deliberately not a full benchmark database. It is the fast-start
    memory: if a combination is already trusted and the environment did not
    change, ACI can start it quickly and rely on Healthwatch instead of running
    an expensive prompt benchmark every time.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "known_combinations.json"
        self.data: Dict[str, Any] = load_json(
            self.path,
            {"version": 1, "combinations": {}, "events": []},
        )

    def combination_key(self, model_fp: ModelFingerprint, hardware: HardwareProfile, operating_mode: str) -> str:
        return f"{model_fp.fingerprint}|{hardware.fingerprint}|{operating_mode}"

    def similar_key(self, model_fp: ModelFingerprint, hardware: HardwareProfile, operating_mode: str) -> str:
        return f"{model_fp.family}:{model_fp.parameter_hint_b}:{model_fp.quantization}|{hardware.hardware_class}|{operating_mode}"

    def record_result(
        self,
        profile: RuntimeProfile,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        operating_mode: str,
        status: str,
        metrics: Optional[Dict[str, Any]] = None,
        grade: Optional[str] = None,
    ) -> Dict[str, Any]:
        metrics = metrics or {}
        now = _now()
        key = self.combination_key(model_fp, hardware, operating_mode)
        sim_key = self.similar_key(model_fp, hardware, operating_mode)
        with _KCM_LOCK:
            combos = self.data.setdefault("combinations", {})
            combo = combos.setdefault(
                key,
                {
                    "combination_id": key,
                    "similarity_key": sim_key,
                    "model_fingerprint": model_fp.to_dict(),
                    "hardware_fingerprint": hardware.to_dict(),
                    "operating_mode": operating_mode,
                    "profiles": {},
                    "best_known_profile_id": None,
                    "golden_profile_id": None,
                    "created_at": now,
                    "updated_at": now,
                },
            )
            combo["updated_at"] = now
            profiles = combo.setdefault("profiles", {})
            record = profiles.setdefault(
                profile.id,
                {
                    "profile_id": profile.id,
                    "profile": profile.to_dict(),
                    "grade": "untested",
                    "success_count": 0,
                    "failure_count": 0,
                    "last_success": None,
                    "last_failure": None,
                    "avg_tokens_per_second": None,
                    "avg_vram_free_mb": None,
                    "last_status": None,
                    "created_at": now,
                    "updated_at": now,
                },
            )
            record["profile"] = profile.to_dict()
            record["last_status"] = status
            record["updated_at"] = now
            if status in SUCCESS_STATUSES:
                record["success_count"] = int(record.get("success_count", 0)) + 1
                record["last_success"] = now
                record["grade"] = _promote_grade(record.get("grade", "untested"), grade or _grade_for_success(record, metrics))
                _update_runtime_grade_markers(record, metrics)
            elif status in FAILURE_STATUSES or not status:
                record["failure_count"] = int(record.get("failure_count", 0)) + 1
                record["last_failure"] = now
                record["grade"] = grade or _grade_for_failure(record)
            elif grade:
                record["grade"] = grade

            tps = _extract_tps(metrics)
            if tps is not None:
                record["avg_tokens_per_second"] = _moving_avg(record.get("avg_tokens_per_second"), tps)
            vram = _extract_vram_free(metrics)
            if vram is not None:
                record["avg_vram_free_mb"] = _moving_avg(record.get("avg_vram_free_mb"), vram)

            combo["best_known_profile_id"] = self._select_best_profile_id(combo)
            event = {
                "timestamp": now,
                "event_type": "known_combination_recorded",
                "combination_id": key,
                "profile_id": profile.id,
                "status": status,
                "grade": record.get("grade"),
            }
            self.data.setdefault("events", []).append(event)
            self._compact()
            save_json(self.path, self.data)
            return {"combination": combo, "profile_record": record, "event": event}

    def mark_golden(
        self,
        profile: RuntimeProfile,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        operating_mode: str,
        note: str = "manual",
    ) -> Dict[str, Any]:
        result = self.record_result(profile, model_fp, hardware, operating_mode, "success", {"note": note}, grade="golden")
        key = self.combination_key(model_fp, hardware, operating_mode)
        with _KCM_LOCK:
            combo = self.data.setdefault("combinations", {}).setdefault(key, result["combination"])
            combo["golden_profile_id"] = profile.id
            combo["best_known_profile_id"] = profile.id
            combo["profiles"][profile.id]["grade"] = "golden"
            save_json(self.path, self.data)
            return combo

    def block_profile(
        self,
        profile: RuntimeProfile,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        operating_mode: str,
        reason: str = "blocked",
    ) -> Dict[str, Any]:
        return self.record_result(profile, model_fp, hardware, operating_mode, "failure", {"reason": reason}, grade="blocked")

    def get_combination(self, model_fp: ModelFingerprint, hardware: HardwareProfile, operating_mode: str) -> Optional[Dict[str, Any]]:
        return self.data.get("combinations", {}).get(self.combination_key(model_fp, hardware, operating_mode))

    def get_best_known(
        self,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        operating_mode: str,
        min_grade: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        min_grade = min_grade or _known_settings().get("fast_start_min_grade", "canary_passed")
        combo = self.get_combination(model_fp, hardware, operating_mode)
        if not combo:
            return None
        best_id = combo.get("golden_profile_id") or combo.get("best_known_profile_id")
        if best_id:
            record = combo.get("profiles", {}).get(best_id)
            if not _record_is_usable(record, min_grade):
                best_id = self._select_best_profile_id(combo)
                if combo.get("golden_profile_id") and combo.get("golden_profile_id") != best_id:
                    combo["golden_profile_id"] = None
                    combo["best_known_profile_id"] = best_id
                    save_json(self.path, self.data)
        if not best_id:
            best_id = self._select_best_profile_id(combo)
        if not best_id:
            return None
        record = combo.get("profiles", {}).get(best_id)
        if not _record_is_usable(record, min_grade):
            return None
        return {"combination": combo, "profile_record": record, "profile": _profile_from_dict(record.get("profile") or {})}


    def get_similar_best(
        self,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        operating_mode: str,
        min_grade: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Return a trusted profile from a similar model/hardware/mode bucket.

        Similar matches are never treated as clean fast-starts by themselves;
        callers should require a Canary before trusting them locally.
        """
        min_grade = min_grade or _known_settings().get("fast_start_min_grade", "canary_passed")
        sim_key = self.similar_key(model_fp, hardware, operating_mode)
        best_score: Tuple[float, Optional[Dict[str, Any]]] = (-9999.0, None)
        for combo in (self.data.get("combinations") or {}).values():
            if combo.get("similarity_key") != sim_key:
                continue
            for pid, rec in (combo.get("profiles") or {}).items():
                grade = rec.get("grade", "untested")
                if grade in {"blocked", "unstable"}:
                    continue
                if TRUST_ORDER.get(grade, 0) < TRUST_ORDER.get(min_grade, 0):
                    continue
                score = float(TRUST_ORDER.get(grade, 0))
                score += min(20, int(rec.get("success_count", 0)) * 2)
                score -= min(50, int(rec.get("failure_count", 0)) * 5)
                if score > best_score[0]:
                    profile = _profile_from_dict(rec.get("profile") or {})
                    best_score = (score, {"combination": combo, "profile_record": rec, "profile": profile, "similar": True})
        return best_score[1]

    def dirty_check(
        self,
        model: ModelObject,
        model_fp: ModelFingerprint,
        hardware: HardwareProfile,
        known: Dict[str, Any] | None,
    ) -> DirtyCheckResult:
        if not known:
            return DirtyCheckResult(False, "no_known_profile", ["Keine bekannte Kombination gefunden."], [], True, True)
        combo = known.get("combination") or {}
        rec = known.get("profile_record") or {}
        reasons: List[str] = []
        warnings: List[str] = []
        clean = True
        requires_canary = False

        stored_model = combo.get("model_fingerprint") or {}
        stored_hw = combo.get("hardware_fingerprint") or {}
        grade = rec.get("grade", "untested")
        cfg = _known_settings()
        min_fast_grade = str(cfg.get("fast_start_min_grade", "canary_passed"))

        if stored_model.get("fingerprint") != model_fp.fingerprint:
            clean = False
            reasons.append("Modell-Fingerprint hat sich geändert.")
            requires_canary = True
        else:
            reasons.append("Modell-Fingerprint unverändert.")

        if stored_hw.get("fingerprint") != hardware.fingerprint:
            clean = False
            reasons.append("Workstation-Fingerprint hat sich geändert.")
            requires_canary = True
        else:
            reasons.append("Workstation-Fingerprint unverändert.")

        path = Path(model.start_shard)
        if not path.exists():
            clean = False
            reasons.append("Modelldatei ist aktuell nicht erreichbar.")
            requires_canary = False
        else:
            reasons.append("Modelldatei ist erreichbar.")
            stored_size = stored_model.get("file_size_gb")
            if stored_size is not None and model_fp.file_size_gb is not None:
                # A tiny tolerance avoids false dirtiness from rounding differences.
                if abs(float(stored_size) - float(model_fp.file_size_gb)) > 0.05:
                    clean = False
                    reasons.append("Modelldateigröße hat sich geändert.")
                    requires_canary = True

        head = vram_headroom(hardware)
        if head.get("available") and head.get("level") in {"critical", "low"}:
            clean = False
            requires_canary = True
            warnings.append(f"Aktueller VRAM-Headroom ist {head.get('level')}.")
        elif head.get("available"):
            reasons.append(f"VRAM-Headroom ist {head.get('level')}.")

        if grade in {"blocked", "unstable"}:
            trust_path = "do_not_start"
            clean = False
            requires_canary = False
        elif grade == "golden" and clean and bool(cfg.get("golden_fast_start", True)):
            trust_path = "fast_start_golden"
        elif TRUST_ORDER.get(grade, 0) >= TRUST_ORDER.get(min_fast_grade, 20) and clean and bool(cfg.get("stable_fast_start", True)):
            trust_path = "fast_start_trusted"
        elif grade == "stable_candidate" and bool(cfg.get("stable_candidate_requires_canary", True)):
            trust_path = "mini_canary_recommended"
            requires_canary = True
        else:
            trust_path = "mini_canary_required"
            requires_canary = True

        return DirtyCheckResult(
            clean=clean,
            trust_path=trust_path,
            reasons=reasons,
            warnings=warnings,
            requires_canary=requires_canary,
            full_benchmark_needed=False,
        )

    def _select_best_profile_id(self, combo: Dict[str, Any]) -> Optional[str]:
        best: Tuple[float, Optional[str]] = (-9999.0, None)
        for pid, rec in (combo.get("profiles") or {}).items():
            grade = rec.get("grade", "untested")
            if grade in {"blocked", "unstable"}:
                continue
            score = float(TRUST_ORDER.get(grade, 0))
            score += min(20, int(rec.get("success_count", 0)) * 2)
            score -= min(50, int(rec.get("failure_count", 0)) * 5)
            tps = rec.get("avg_tokens_per_second")
            if isinstance(tps, (int, float)):
                score += min(15, float(tps) / 2.0)
            if score > best[0]:
                best = (score, pid)
        return best[1]

    def _compact(self) -> None:
        cfg = load_settings().get("memory") or {}
        max_events = max(100, int(cfg.get("max_events", 2000)))
        self.data["events"] = list(self.data.get("events", []))[-max_events:]

    def to_dict(self) -> Dict[str, Any]:
        return self.data


def _profile_from_dict(data: Dict[str, Any]) -> RuntimeProfile:
    fields = RuntimeProfile.__dataclass_fields__.keys()
    clean = {k: v for k, v in data.items() if k in fields}
    return RuntimeProfile(**clean)


def _known_settings() -> Dict[str, Any]:
    return dict((load_settings().get("known_combinations") or {}))


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _promote_grade(current: str, new: str) -> str:
    return new if TRUST_ORDER.get(new, 0) >= TRUST_ORDER.get(current, 0) else current


def _grade_for_success(record: Dict[str, Any], metrics: Optional[Dict[str, Any]] = None) -> str:
    current = record.get("grade", "untested")
    if current == "golden":
        return "golden"
    duration = _extract_healthy_duration_s(metrics or {})
    if duration >= 3600:
        return "stable_1h"
    if duration >= 600:
        return "stable_10min"
    success = int(record.get("success_count", 0))
    if success >= 2:
        return "canary_passed"
    return "stable_candidate"




def _record_is_usable(record: Optional[Dict[str, Any]], min_grade: str) -> bool:
    if not record:
        return False
    grade = record.get("grade", "untested")
    if grade in {"blocked", "unstable"}:
        return False
    return TRUST_ORDER.get(grade, 0) >= TRUST_ORDER.get(min_grade, 0)


def _extract_healthy_duration_s(metrics: Dict[str, Any]) -> float:
    for path in [
        ("health_window", "healthy_duration_s"),
        ("window_summary", "healthy_duration_s"),
        ("benchmark", "health_window", "healthy_duration_s"),
        ("known_combination_fast_start", "health_window", "healthy_duration_s"),
    ]:
        cur: Any = metrics
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)):
            return float(cur)
    # Derive a short healthy duration from timestamped post-start samples when available.
    samples = metrics.get("post_start_samples") if isinstance(metrics, dict) else None
    if isinstance(samples, list) and len(samples) >= 2 and all(str(s.get("status_level")) == "healthy" for s in samples if isinstance(s, dict)):
        try:
            first = datetime.fromisoformat(str(samples[0].get("timestamp")))
            last = datetime.fromisoformat(str(samples[-1].get("timestamp")))
            return max(0.0, (last - first).total_seconds())
        except Exception:
            return 0.0
    return 0.0


def _update_runtime_grade_markers(record: Dict[str, Any], metrics: Dict[str, Any]) -> None:
    duration = _extract_healthy_duration_s(metrics)
    if duration > 0:
        record["last_healthy_duration_s"] = round(duration, 3)
        if duration >= 600:
            record["verified_stable_10min"] = True
        if duration >= 3600:
            record["verified_stable_1h"] = True

def _grade_for_failure(record: Dict[str, Any]) -> str:
    failures = int(record.get("failure_count", 0))
    if failures >= 3:
        return "blocked"
    return "unstable"


def _moving_avg(old: Any, new: float) -> float:
    if isinstance(old, (int, float)):
        return round((float(old) + float(new)) / 2.0, 4)
    return round(float(new), 4)


def _extract_tps(metrics: Dict[str, Any]) -> Optional[float]:
    for path in [
        ("prompt_test", "tokens_per_second"),
        ("prompt_benchmark", "tokens_per_second"),
        ("tokens_per_second",),
    ]:
        cur: Any = metrics
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)):
            return float(cur)
    return None


def _extract_vram_free(metrics: Dict[str, Any]) -> Optional[float]:
    hw = metrics.get("hardware_after") if isinstance(metrics, dict) else None
    if not isinstance(hw, dict):
        return None
    vals = []
    for gpu in hw.get("gpus") or []:
        if isinstance(gpu, dict):
            total = gpu.get("memory_total_mb")
            used = gpu.get("memory_used_mb")
            free = gpu.get("memory_free_mb")
            if isinstance(free, (int, float)):
                vals.append(float(free))
            elif isinstance(total, (int, float)) and isinstance(used, (int, float)):
                vals.append(float(total) - float(used))
    return min(vals) if vals else None
