from aci.models import RuntimeProfile
from aci.runtime.llama_server_runner import LlamaServerRunner


def test_runner_preflight_reports_missing_llama_server():
    runner = LlamaServerRunner()
    profile = RuntimeProfile(
        id="p",
        model_id="m",
        label="x",
        model_path="/definitely/missing/model.gguf",
        llama_server="/definitely/missing/llama-server.exe",
    )
    result = runner.preflight(profile)
    assert result["ok"] is False
    assert result["error_class"] == "llama_server_not_found"
