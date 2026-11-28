@echo off
setlocal
cd /d "%~dp0"

where bun >nul 2>nul
if errorlevel 1 (
  echo Bun is required. Install it from https://bun.sh then run this again.
  pause
  exit /b 1
)

echo Starting the Kaggle AI Cluster hub...
start "Kaggle AI Cluster (hub)" cmd /k bun src\hub\index.ts

echo Waiting for the hub to answer...
for /l %%i in (1,1,40) do (
  timeout /t 1 >nul
  curl -s -o nul http://127.0.0.1:8789/api/health && goto ready
)
echo Hub did not answer on :8789 - check the hub window for errors.
pause
exit /b 1

:ready
echo Opening the dashboard...
start "" msedge --app=http://127.0.0.1:8789
if errorlevel 1 start "" http://127.0.0.1:8789
exit /b 0
