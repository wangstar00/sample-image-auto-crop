@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Missing virtual environment python: .venv\Scripts\python.exe
    echo Please prepare the Python environment first.
    pause
    exit /b 1
)

".venv\Scripts\python.exe" "app.py"
if errorlevel 1 (
    echo.
    echo [ERROR] Failed to start app.
    pause
    exit /b 1
)

endlocal
