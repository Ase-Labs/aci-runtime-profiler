from aci.models import ModelObject
from aci.profiles.profile_registry import choose_profile
from aci.runtime.command_builder import build_llama_command


def settings():
    return {
        "llama_server_path": r"D:\Tools\llama.cpp-cuda12\llama-server.exe",
        "default_host": "127.0.0.1",
        "default_port": 8080,
        "default_threads": 32,
        "default_batch": 512,
        "default_ubatch": 128,
        "cuda_visible_devices": "0,1",
        "split_mode": "layer",
        "main_gpu": 1,
        "tensor_split": "1,1",
        "parallel": 1,
        "flash_attn": "auto",
        "jinja": True,
    }


def model(label, path, is_sharded=False):
    return ModelObject(
        id="m",
        label=label,
        format="GGUF",
        quantization=None,
        directory=r"D:\Lokal_Modelle",
        is_sharded=is_sharded,
        start_shard=path,
    )


def test_glm_profile_forces_ngl16_and_tensor_split():
    m = model(
        "GLM-5.2-UD-IQ2_M",
        r"D:\Lokal_Modelle\GLM-5.2-GGUF\UD-IQ2_M\GLM-5.2-UD-IQ2_M-00001-of-00006.gguf",
        is_sharded=True,
    )
    p = choose_profile(m, settings(), {"gpus": [{}, {}]})
    assert p.ngl == 16
    assert p.tensor_split == "0.77,1.23"
    assert p.main_gpu == 1
    assert p.batch == 512
    assert p.ubatch == 128
    assert p.jinja is True
    assert p.flash_attn is None


def test_llama_70b_profile_has_ngl99_and_flash_attn_auto():
    m = model("Llama3.3-coder-70b.i1-Q4_K_M", r"C:\Lokal_Modelle\Llama3.3-coder-70b.i1-Q4_K_M.gguf")
    p = choose_profile(m, settings(), {"gpus": [{}, {}]})
    assert p.ngl == 99
    assert p.ctx == 16384
    assert p.tensor_split == "1,1"
    assert p.flash_attn == "auto"
    assert p.jinja is False


def test_granite_profile_has_ngl999_ctx32768_and_flash_attn_auto():
    m = model("granite-4.1-30b.Q4_K_M", r"C:\Lokal_Modelle\granite-4.1-30b.Q4_K_M.gguf")
    p = choose_profile(m, settings(), {"gpus": [{}, {}]})
    assert p.ngl == 999
    assert p.ctx == 32768
    assert p.flash_attn == "auto"
    assert p.jinja is False


def test_command_builder_supports_flash_attn_auto_value():
    m = model("granite-4.1-30b.Q4_K_M", r"C:\Lokal_Modelle\granite-4.1-30b.Q4_K_M.gguf")
    p = choose_profile(m, settings(), {"gpus": [{}, {}]})
    built = build_llama_command(p)
    joined = " ".join(built.args)
    assert "--flash-attn auto" in joined
    assert "--main-gpu" not in built.args
    assert "--jinja" not in built.args
    assert "--flash-attn auto" in built.powershell


def test_command_builder_supports_boolean_flash_attn_without_swallowing_jinja():
    from aci.models import RuntimeProfile

    p = RuntimeProfile(
        id="bool_flash",
        model_id="m",
        label="bool flash",
        model_path=r"C:\Lokal_Modelle\model.gguf",
        llama_server=r"D:\Tools\llama.cpp-cuda12\llama-server.exe",
        flash_attn=True,
        jinja=True,
    )
    built = build_llama_command(p)
    assert "--flash-attn" in built.args
    assert "--jinja" in built.args
    assert "--flash-attn --jinja" not in built.powershell
    assert "  --flash-attn `" in built.powershell
    assert built.powershell.rstrip().endswith("--jinja")
