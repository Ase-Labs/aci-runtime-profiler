$ErrorActionPreference = "Stop"

if (!(Test-Path ".venv")) {
  Write-Host "Virtuelle Umgebung fehlt. Starte zuerst install.ps1" -ForegroundColor Yellow
  exit 1
}

if (!(Test-Path "data")) { New-Item -ItemType Directory -Path "data" | Out-Null }
$tokenFile = "data\admin_token.txt"
if (-not $env:ACI_ADMIN_TOKEN) {
  if (!(Test-Path $tokenFile)) {
    $bytes = New-Object byte[] 32
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try {
      $rng.GetBytes($bytes)
    }
    finally {
      if ($rng -ne $null) { $rng.Dispose() }
    }
    $token = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+','-').Replace('/','_')
    Set-Content -Path $tokenFile -Value $token -Encoding UTF8 -NoNewline
  }
  $env:ACI_ADMIN_TOKEN = (Get-Content $tokenFile -Raw).Trim()
}

. .\.venv\Scripts\Activate.ps1
$env:PYTHONPATH = (Get-Location).Path

Write-Host "Starte ACI Runtime Profiler v2.3.1 auf http://127.0.0.1:8765" -ForegroundColor Cyan
Write-Host "Admin Token wurde vorbereitet." -ForegroundColor Yellow
Write-Host "Token steht in $tokenFile. In der UI oben eintragen oder mit: Get-Content $tokenFile" -ForegroundColor DarkYellow
Write-Host "Direkt öffnen mit Token:" -ForegroundColor Green
Write-Host "http://127.0.0.1:8765/?token=$env:ACI_ADMIN_TOKEN" -ForegroundColor Green
Write-Host "Bei alten 401-Fehlern: Browser hart neu laden (Strg+F5) oder Token oben neu speichern." -ForegroundColor DarkYellow
python -m uvicorn aci.api.slot_server:app --host 127.0.0.1 --port 8765
