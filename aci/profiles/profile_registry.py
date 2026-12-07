from __future__ import annotations

from typing import Any, Dict, Optional

from aci.models import ModelObject, RuntimeProfile


def choose_profile(model: ModelObject, settings: Dict[str, Any], hardware: Optional[Dict[str, Any]] = None) -> RuntimeProfile:
    """Return the safest known runtime profile for a model/hardware pair.

    v0.1.1 intentionally prefers explicit known profiles over generic defaults.
    This prevents large or special GGUF models from being started with dangerous
    fallback values such as ngl=99 when they need conservative offload settings.
    """
    label_upper = model.label.upper()
    path_upper = model.start_shard.upper()

    if model.is_sharded and not model.start_shard:
        raise ValueError("Shard model has no valid start shard")

    if _is_glm_52_ud_iq2(label_upper, path_upper):
        return _glm_52_ud_iq2_profile(model, settings)

    if _is_llama_33_coder_70b(label_upper, path_upper):
        return _llama_33_coder_70b_profile(model, settings)

    if _is_qwen_35_122b_a10b(label_upper, path_upper):
        return _qwen_35_122b_profile(model, settings)

    if _is_granite_41_30b(label_upper, path_upper):
        return _granite_41_30b_profile(model, settings)

    if model.is_sharded:
        return _conservative_shard_profile(model, settings)

    gpu_count = _gpu_count(hardware)
    if gpu_count >= 2:
        return _dual_gpu_default_profile(model, settings)
    if gpu_count == 1:
        return _single_gpu_default_profile(model, settings)
    return _cpu_profile(model, settings)


def _base_profile(model: ModelObject, settings: Dict[str, Any], profile_id: str, label: str) -> RuntimeProfile:
    return RuntimeProfile(
        id=profile_id,
        model_id=model.id,
        label=label,
        model_path=model.start_shard,
        llama_server=settings.get("llama_server_path", ""),
        host=settings.get("default_host", "127.0.0.1"),
        port=int(settings.get("default_port", 8080)),
        ctx=int(settings.get("default_ctx", 16384)),
        threads=int(settings.get("default_threads", 32)),
        ngl=int(settings.get("default_ngl", 16)),
        cuda_visible_devices=settings.get("cuda_visible_devices", "0,1"),
        split_mode=settings.get("split_mode", "layer"),
        main_gpu=int(settings.get("main_gpu", 1)),
        tensor_split=settings.get("tensor_split", "1,1"),
        parallel=int(settings.get("parallel", 1)),
        parallel_flag=settings.get("parallel_flag", "--parallel"),
        batch=int(settings.get("default_batch", 512)),
        ubatch=int(settings.get("default_ubatch", 128)),
        flash_attn=settings.get("flash_attn"),
        jinja=bool(settings.get("jinja", True)),
    )


def _glm_52_ud_iq2_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, "glm_5_2_ud_iq2_m_dualgpu_stable", "GLM 5.2 UD-IQ2_M Dual-GPU Stable")
    p.ctx = 16384
    p.threads = 32
    p.ngl = 16
    p.split_mode = "layer"
    p.main_gpu = 1
    # Hotfix v0.1.1: do not inherit default 1,1. GLM needs the explicit split Ahmet tested.
    p.tensor_split = "0.77,1.23"
    p.parallel = 1
    p.batch = 512
    p.ubatch = 128
    p.flash_attn = None
    p.jinja = True
    p.risk_level = "known_stable_candidate"
    p.reason = "Known conservative profile for large GLM-5.2 UD-IQ2_M shard model. Uses ngl=16 and tensor-split 0.77,1.23; blocks risky default-ngl behavior."
    return p


def _llama_33_coder_70b_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, "llama_3_3_coder_70b_q4_k_m_dualgpu", "Llama 3.3 Coder 70B Q4_K_M Dual-GPU")
    p.ctx = 16384
    p.threads = int(settings.get("default_threads", 32))
    p.ngl = 99
    p.split_mode = "layer"
    p.main_gpu = None
    p.tensor_split = "1,1"
    p.parallel = 1
    p.parallel_flag = "-np"
    p.threads = None
    p.batch = None
    p.ubatch = None
    p.flash_attn = "auto"
    p.jinja = False
    p.risk_level = "known_profile"
    p.reason = "Known local profile for Llama3.3-coder-70B Q4_K_M with ngl=99 and flash-attn auto."
    return p



def _qwen_35_122b_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, "qwen_3_5_122b_a10b_q4_k_m_dualgpu_ngl28", "Qwen3.5 122B A10B Q4_K_M Dual-GPU ngl28")
    p.ctx = 16384
    p.threads = int(settings.get("default_threads", 32))
    p.ngl = 28
    p.split_mode = "layer"
    p.main_gpu = 1
    p.tensor_split = "0.9,1.1"
    p.parallel = 1
    p.parallel_flag = "--parallel"
    p.batch = 512
    p.ubatch = 128
    p.flash_attn = "auto"
    p.jinja = True
    p.risk_level = "known_stable_candidate"
    p.reason = "User-validated stable candidate for Qwen3.5 122B A10B Q4_K_M on dual RTX 6000 class: ngl=28, tensor-split 0.9,1.1."
    return p

def _granite_41_30b_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, "granite_4_1_30b_q4_k_m_dualgpu", "Granite 4.1 30B Q4_K_M Dual-GPU")
    p.ctx = 32768
    p.threads = int(settings.get("default_threads", 32))
    p.ngl = 999
    p.split_mode = "layer"
    p.main_gpu = None
    p.tensor_split = "1,1"
    p.parallel = 1
    p.parallel_flag = "-np"
    p.threads = None
    p.batch = None
    p.ubatch = None
    p.flash_attn = "auto"
    p.jinja = False
    p.risk_level = "known_profile"
    p.reason = "Known local profile for Granite 4.1 30B Q4_K_M with full GPU offload and ctx=32768."
    return p


def _conservative_shard_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, f"{model.id}_conservative_shard", "Conservative Shard Profile")
    p.ngl = min(p.ngl, 24)
    p.batch = min(p.batch, 512)
    p.ubatch = min(p.ubatch, 128)
    p.risk_level = "conservative"
    p.reason = "Generic conservative profile for sharded GGUF model."
    return p


def _dual_gpu_default_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, f"{model.id}_dualgpu_default", "Dual-GPU Default Profile")
    p.risk_level = "default_candidate"
    p.reason = "Generated for dual-GPU hardware."
    return p


def _single_gpu_default_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, f"{model.id}_singlegpu_default", "Single-GPU Default Profile")
    p.cuda_visible_devices = "0"
    p.tensor_split = "1"
    p.main_gpu = 0
    p.risk_level = "default_candidate"
    p.reason = "Generated for single-GPU hardware."
    return p


def _cpu_profile(model: ModelObject, settings: Dict[str, Any]) -> RuntimeProfile:
    p = _base_profile(model, settings, f"{model.id}_cpu_default", "CPU Fallback Profile")
    p.ngl = 0
    p.cuda_visible_devices = ""
    p.tensor_split = ""
    p.main_gpu = None
    p.risk_level = "safe_cpu_fallback"
    p.reason = "CPU fallback profile."
    return p


def _gpu_count(hardware: Optional[Dict[str, Any]]) -> int:
    if not hardware:
        return 0
    return len(hardware.get("gpus", []) or [])


def _is_glm_52_ud_iq2(label_upper: str, path_upper: str) -> bool:
    text = f"{label_upper} {path_upper}"
    return ("GLM-5.2" in text or "GLM_5_2" in text) and "UD-IQ2_M" in text


def _is_llama_33_coder_70b(label_upper: str, path_upper: str) -> bool:
    text = f"{label_upper} {path_upper}"
    return "LLAMA3.3-CODER-70B" in text or "LLAMA3_3_CODER_70B" in text or ("LLAMA" in text and "CODER" in text and "70B" in text)


def _is_granite_41_30b(label_upper: str, path_upper: str) -> bool:
    text = f"{label_upper} {path_upper}"
    return ("GRANITE-4.1-30B" in text or "GRANITE_4_1_30B" in text or ("GRANITE" in text and "30B" in text)) and "Q4_K_M" in text


def _is_qwen_35_122b_a10b(label_upper: str, path_upper: str) -> bool:
    text = f"{label_upper} {path_upper}"
    return "QWEN" in text and "122B" in text and "Q4_K_M" in text
