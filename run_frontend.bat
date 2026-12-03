@echo off
setlocal
cd /d "%~dp0frontend"
if not exist node_modules (
  echo Installing frontend dependencies...
  npm ci
  if errorlevel 1 (
    echo npm install failed. Install Node.js 20.19+ or 22.12+ and retry.
    pause
    exit /b 1
  )
)
npm run dev
pause
