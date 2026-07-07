$ErrorActionPreference = "Stop"

$env:PYTHONIOENCODING = "utf-8"
$env:NO_PROXY = "localhost,127.0.0.1"
$env:no_proxy = "localhost,127.0.0.1"

Set-Location -LiteralPath $PSScriptRoot

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Virtual environment not found. Running installer first..."
    powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "install.ps1")
}

Write-Host "Starting RoadDefect AI at http://127.0.0.1:7860 ..."
& $VenvPython (Join-Path $PSScriptRoot "start_gradio.py")
