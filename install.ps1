$ErrorActionPreference = "Stop"

Write-Host "ACI Runtime Profiler v2.3.1 Installation" -ForegroundColor Cyan

if (!(Test-Path ".venv")) {
  python -m venv .venv
}

. .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

if (!(Test-Path "config\settings.json")) {
  Copy-Item "config\settings.example.json" "config\settings.json"
}

if (!(Test-Path "data")) { New-Item -ItemType Directory -Path "data" | Out-Null }

Write-Host "Installation abgeschlossen." -ForegroundColor Green
Write-Host "Passe config\settings.json und config\model_dirs.json an, dann starte .\run_aci.ps1"
