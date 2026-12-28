param(
  [switch]$Setup,
  [ValidateRange(1,65535)][int]$Port = 8765
)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if ($Setup) {
  python -m venv .venv
  if ($LASTEXITCODE -ne 0) { throw "Virtual environment creation failed" }
  & ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if ($LASTEXITCODE -ne 0) { throw "Python dependency install failed" }
  Push-Location frontend
  try {
    npm ci
    if ($LASTEXITCODE -ne 0) { throw "npm ci failed" }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend build failed" }
  } finally { Pop-Location }
}
if (-not (Test-Path ".venv\Scripts\python.exe") -or -not (Test-Path "frontend\dist\index.html")) { 
  throw "Run .\start.ps1 -Setup first, or follow README.md for manual setup."
}
& ".venv\Scripts\python.exe" -m overthink.cli serve --port $Port
