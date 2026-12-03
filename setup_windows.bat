@echo off
setlocal
cd /d "%~dp0"
where py >nul 2>nul
if errorlevel 1 (
  echo Python launcher not found. Install Python 3.11 or 3.12 and enable Add Python to PATH.
  pause
  exit /b 1
)
if not exist .venv py -3.12 -m venv .venv 2>nul
if not exist .venv py -3 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
if errorlevel 1 (
  echo Dependency installation failed. Check your internet connection and Python version.
  pause
  exit /b 1
)
if not exist .env copy .env.example .env
if not exist data\uploads mkdir data\uploads
if not exist data\frames mkdir data\frames
echo.
echo Backend setup complete. Run run_backend.bat next.
pause
