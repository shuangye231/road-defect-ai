# RoadDefect AI installer for Windows PowerShell.

$ErrorActionPreference = "Stop"

Set-Location -LiteralPath $PSScriptRoot

$Python = Get-Command python -ErrorAction SilentlyContinue
if (-not $Python) {
    Write-Host "Python was not found. Please install Python 3.10 or 3.11, then run this script again." -ForegroundColor Red
    exit 1
}

if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv .venv
}

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    Write-Host "Virtual environment was not created correctly." -ForegroundColor Red
    exit 1
}

Write-Host "Upgrading pip..."
& $VenvPython -m pip install --upgrade pip

Write-Host "Installing project dependencies..."
& $VenvPython -m pip install -r requirements.txt

Write-Host ""
Write-Host "Install complete."
Write-Host "Start the app with: powershell -ExecutionPolicy Bypass -File .\run_gradio_server.ps1"
