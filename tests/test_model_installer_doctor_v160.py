from __future__ import annotations

from pathlib import Path

from aci.doctor.installer_doctor import diagnose_installer, render_installer_doctor_markdown
from aci.doctor.model_doctor import diagnose_model, render_model_doctor_markdown
from aci.models import ModelObject, RuntimeProfile, ShardInfo


class FakeGPU:
    index = 0
    name = "Mock GPU"
    memory_total_mb = 24576
    memory_used_mb = 4096
    memory_free_mb = 20480
    utilization_gpu_percent = 0
    compute_capability = "8.6"
    @property
    def pressure(self):
        return 0.166
    def to_dict(self):
        return {
            "index": self.index,
            "name": self.name,
            "memory_total_mb": self.memory_total_mb,
            "memory_used_mb": self.memory_used_mb,
            "memory_free_mb": self.memory_free_mb,
            "utilization_gpu_percent": self.utilization_gpu_percent,
            "compute_capability": self.compute_capability,
            "memory_pressure": self.pressure,
        }


class FakeHW:
    os = "Windows"
    cpu = "Mock CPU"
    logical_cores = 32
    physical_cores = 16
    ram_total_gb = 256
    ram_available_gb = 200
    hardware_class = "single_gpu_24gb_high_ram"
    fingerprint = "hw123"
    gpus = [FakeGPU()]
    def to_dict(self):
        return {
            "os": self.os,
            "cpu": self.cpu,
            "logical_cores": self.logical_cores,
            "physical_cores": self.physical_cores,
            "ram_total_gb": self.ram_total_gb,
            "ram_available_gb": self.ram_available_gb,
            "hardware_class": self.hardware_class,
            "fingerprint": self.fingerprint,
            "gpus": [g.to_dict() for g in self.gpus],
            "vram_total_mb": [24576],
            "vram_free_mb": [20480],
        }


def _sharded_model(tmp_path: Path, count: int = 3) -> ModelObject:
    files = []
    shards = []
    for idx in range(1, count + 1):
        p = tmp_path / f"Qwen3.5-72B-Q4_K_M-{idx:05d}-of-{count:05d}.gguf"
        p.write_bytes(b"0" * 1024)
        files.append(str(p))
        shards.append(ShardInfo(index=idx, total=count, path=str(p), name=p.name, is_start_shard=idx == 1))
    return ModelObject(
        id="qwen_test",
        label="Qwen3.5-72B-Q4_K_M",
        format="GGUF",
        quantization="Q4_K_M",
        directory=str(tmp_path),
        is_sharded=True,
        start_shard=files[0],
        shards=shards,
        source_files=files,
    )


def test_model_doctor_accepts_complete_shard_group(tmp_path):
    model = _sharded_model(tmp_path)
    profile = RuntimeProfile(id="p", model_id=model.id, label="p", model_path=model.start_shard, llama_server="")
    report = diagnose_model(model, hardware=FakeHW(), profile=profile).to_dict()
    assert report["checks"]["shards"]["ok"] is True
    assert any(f["code"] == "shards_ok" for f in report["findings"])
    assert report["status"] in {"ready", "warning"}
    md = render_model_doctor_markdown(report)
    assert "ACI Model Doctor" in md
    assert "Qwen3.5-72B-Q4_K_M" in md


def test_model_doctor_blocks_missing_start_shard(tmp_path):
    model = _sharded_model(tmp_path)
    Path(model.start_shard).unlink()
    report = diagnose_model(model, hardware=FakeHW()).to_dict()
    assert report["ok"] is False
    assert report["status"] == "blocked"
    assert any(f["code"] in {"start_shard_missing", "source_files_missing"} for f in report["findings"])


def test_model_doctor_detects_incomplete_shard_group(tmp_path):
    model = _sharded_model(tmp_path, count=4)
    missing = Path(model.shards[-1].path)
    missing.unlink()
    # Keep metadata as if the scan had seen the original group; the doctor should catch the missing file.
    report = diagnose_model(model, hardware=FakeHW()).to_dict()
    assert report["ok"] is False
    assert any(f["code"] == "source_files_missing" for f in report["findings"])


def test_model_doctor_warns_when_model_exceeds_vram(tmp_path):
    model = _sharded_model(tmp_path, count=1)
    class BigFingerprintHW(FakeHW):
        gpus = [FakeGPU()]
    # Monkeypatch via real sparse-ish file is not needed; set path stat with truncate.
    with Path(model.start_shard).open("wb") as f:
        f.truncate(40 * 1024**3)
    report = diagnose_model(model, hardware=BigFingerprintHW()).to_dict()
    assert any(f["code"] in {"model_larger_than_vram", "model_larger_than_free_vram", "tight_vram_budget"} for f in report["findings"])


def test_installer_doctor_returns_structured_report(monkeypatch, tmp_path):
    import aci.doctor.installer_doctor as installer
    monkeypatch.setattr(installer, "ROOT", tmp_path)
    monkeypatch.setattr(installer, "CONFIG_DIR", tmp_path / "config")
    monkeypatch.setattr(installer, "DATA_DIR", tmp_path / "data")
    (tmp_path / "config").mkdir()
    (tmp_path / "data").mkdir()
    monkeypatch.setattr(installer, "load_settings", lambda: {"default_host": "127.0.0.1", "default_port": 9, "llama_server_path": str(tmp_path / "llama-server.exe")})
    monkeypatch.setattr(installer, "load_model_dirs", lambda: [])
    monkeypatch.setattr(installer, "check_dependencies", lambda include_optional=True: type("D", (), {"to_dict": lambda self: {"ok": True, "dependencies": []}})())
    report = diagnose_installer().to_dict()
    assert report["status"] in {"warning", "blocked"}
    assert "checks" in report
    assert any(f["code"] == "llama_server_path_missing" for f in report["findings"])
    md = render_installer_doctor_markdown(report)
    assert "ACI Installer Doctor" in md
