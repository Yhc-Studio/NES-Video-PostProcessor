@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if %errorlevel%==0 (
    set PY_CMD=py -3
) else (
    set PY_CMD=python
)

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating virtual environment...
    %PY_CMD% -m venv .venv
    if errorlevel 1 goto :error
)

call ".venv\Scripts\activate.bat"
echo [2/3] Installing/updating required Python packages...
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if errorlevel 1 goto :error

echo [3/3] Starting NES Video Post Processor v0.4.1...
python main.py
if errorlevel 1 goto :error

endlocal
exit /b 0

:error
echo.
echo Failed to start. Check that Python 3.10+ is installed and available in PATH.
pause
endlocal
exit /b 1
