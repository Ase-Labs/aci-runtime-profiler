from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from aci.adaptive.profile_ladder import build_profile_ladder, profile_summary
from aci.adaptive.request_analyzer import RequestProfile
from aci.adaptive.runtime_score import RuntimeScore, score_profile
from aci.fingerprint.model_fingerprint import ModelFingerprint
from aci.hardware.hardware_profiler import HardwareProfile
from aci.memory.experience_db import ExperienceDB
from aci.memory.known_combinations import KnownCombinationMemory
from aci.models import RuntimeProfile
from aci.modes.operating_modes import get_operating_mode


@dataclass
class AdaptiveDecision:
    selected_profile: RuntimeProfile
    ladder: List[RuntimeProfile]
    scores: List[RuntimeScore]
    mode: str
    operation_mode: str
    operation_label: str
    reason: str
    memory_hint: Dict[str, Any]
    model_fingerprint: ModelFingerprint
    hardware: HardwareProfile
    request: RequestProfile

    def to_dict(self) -> Dict[str, Any]:
        return {
            "selected_profile": self.selected_profile.to_dict(),
            "ladder": [profile_summary(p) for p in self.ladder],
            "scores": [s.to_dict() for s in self.scores],
            "mode": self.mode,
            "operation_mode": self.operation_mode,
            "operation_label": self.operation_label,
            "reason": self.reason,
            "memory_hint": self.memory_hint,
            "model_fingerprint": self.model_fingerprint.to_dict(),
            "hardware": self.hardware.to_dict(),
            "request": self.request.to_dict(),
        }


def decide_runtime_profile(
    base_profile: RuntimeProfile,
    model_fp: ModelFingerprint,
    hardware: HardwareProfile,
    request: RequestProfile,
    experience_db: ExperienceDB | None = None,
) -> AdaptiveDecision:
    experience_db = experience_db or ExperienceDB()
    ladder = build_profile_ladder(base_profile, model_fp, hardware, request)
    scored: List[RuntimeScore] = []
    for profile in ladder:
        hint = experience_db.get_hint(model_fp.fingerprint, hardware.fingerprint, f"{request.mode}:{request.operation_mode}", profile.id)
        scored.append(score_profile(profile, hardware, request, hint))

    pairs = sorted(zip(ladder, scored), key=lambda item: item[1].score, reverse=True)
    selected, selected_score = pairs[0]
    op_mode = get_operating_mode(request.operation_mode)

    memory_hint: Dict[str, Any] = {"used_known_combination": False}
    known = KnownCombinationMemory().get_best_known(model_fp, hardware, op_mode.id, min_grade="canary_passed")
    if known:
        # A trusted known combination is a stronger signal than a fresh heuristic.
        # Full dirty checks are done by the API fast-start path; this policy only
        # biases recommendation away from re-discovering already learned profiles.
        selected = known["profile"]
        memory_hint = {
            "used_known_combination": True,
            "grade": known["profile_record"].get("grade"),
            "success_count": known["profile_record"].get("success_count"),
            "failure_count": known["profile_record"].get("failure_count"),
            "combination_id": known["combination"].get("combination_id"),
        }
        reason = f"Known trusted combination selected for operating mode {op_mode.label}: grade={memory_hint['grade']}."
    else:
        reason = f"Selected {selected.label} for operating mode {op_mode.label} because score={selected_score.score} ({', '.join(selected_score.reasons[:4])})."

    return AdaptiveDecision(
        selected_profile=selected,
        ladder=ladder,
        scores=scored,
        mode="adaptive_recommendation",
        operation_mode=op_mode.id,
        operation_label=op_mode.label,
        reason=reason,
        memory_hint=memory_hint,
        model_fingerprint=model_fp,
        hardware=hardware,
        request=request,
    )
