# Start script for Document Intelligence Pipeline
$ErrorActionPreference = "Stop"

Write-Host "==========================================================" -ForegroundColor Cyan
Write-Host " Starting Document Intelligence & Hybrid Search System... " -ForegroundColor Cyan
Write-Host "==========================================================" -ForegroundColor Cyan

Set-Location $PSScriptRoot

# 1. Setup virtual environment if not present
if (-not (Test-Path "venv\Scripts\python.exe")) {
    Write-Host "[INFO] Creating virtual environment (venv)..." -ForegroundColor Yellow
    python -m venv venv
    Write-Host "[INFO] Installing dependencies from requirements.txt..." -ForegroundColor Yellow
    & .\venv\Scripts\python.exe -m pip install --upgrade pip
    & .\venv\Scripts\python.exe -m pip install -r requirements.txt
}

$pythonExe = ".\venv\Scripts\python.exe"
if (-not (Test-Path $pythonExe)) {
    if (Get-Command python -ErrorAction SilentlyContinue) {
        $pythonExe = "python"
    } elseif (Get-Command py -ErrorAction SilentlyContinue) {
        $pythonExe = "py"
    }
}

Write-Host "Using Python: $pythonExe" -ForegroundColor Green
Write-Host "Opening Dashboard at: http://localhost:8000" -ForegroundColor Yellow
Write-Host "Swagger Docs at:      http://localhost:8000/docs" -ForegroundColor Yellow
Write-Host "Press Ctrl+C to stop the server anytime." -ForegroundColor Gray
Write-Host ""

& $pythonExe -m uvicorn app.main:app --host 0.0.0.0 --port 8000
