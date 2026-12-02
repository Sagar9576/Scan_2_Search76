@echo off
setlocal
cd /d "%~dp0"

echo ==========================================================
echo Starting Document Intelligence & Hybrid Search System...
echo ==========================================================

:: 1. Check if virtual environment exists; if not, create it and install packages
if not exist "venv\Scripts\python.exe" (
    echo [INFO] Creating Python virtual environment (venv)...
    python -m venv venv
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment. Ensure Python is installed.
        pause
        exit /b 1
    )
    echo [INFO] Installing required dependencies from requirements.txt...
    venv\Scripts\python.exe -m pip install --upgrade pip
    venv\Scripts\python.exe -m pip install -r requirements.txt
)

set "PYTHON_EXE=venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

echo.
echo Using: %PYTHON_EXE%
echo Dashboard will be available at: http://localhost:8000
echo Swagger Docs available at:      http://localhost:8000/docs
echo.
"%PYTHON_EXE%" -m uvicorn app.main:app --host 0.0.0.0 --port 8000
pause
