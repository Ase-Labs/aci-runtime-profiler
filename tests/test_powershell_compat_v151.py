from pathlib import Path


def test_run_aci_uses_powershell_51_compatible_rng():
    script = Path(__file__).resolve().parents[1] / "run_aci.ps1"
    text = script.read_text(encoding="utf-8")
    assert "RandomNumberGenerator]::Fill" not in text
    assert "RandomNumberGenerator]::Create()" in text
    assert ".GetBytes($bytes)" in text
