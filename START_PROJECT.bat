@echo off
cd /d "%~dp0"
echo LFW Facial Recognition - Local Launcher

REM A .venv copied from another laptop does not work, so rebuild it if broken.
".venv\Scripts\python.exe" -c "import sys" >nul 2>&1
if not errorlevel 1 goto install
if exist ".venv" rmdir /s /q ".venv"
set "BASEPY=python"
py -3.12 --version >nul 2>&1
if not errorlevel 1 set "BASEPY=py -3.12"
%BASEPY% -m venv .venv
if errorlevel 1 goto error

:install
if exist ".venv\installed.flag" goto run
echo Installing packages (first run only, needs internet, several minutes)...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error
type nul > ".venv\installed.flag"

:run
echo.
echo Open http://localhost:5500  (opens by itself when ready)
echo Keep this window open. Press Ctrl+C to stop.
echo.
start "" /min powershell -NoProfile -Command "for($i=0;$i -lt 90;$i++){try{Invoke-WebRequest http://127.0.0.1:5500/api/health -UseBasicParsing | Out-Null; Start-Process http://localhost:5500; break}catch{Start-Sleep 1}}"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 5500
pause
exit /b 0

:error
echo ERROR: Setup failed. Install Python 3.11 or 3.12, check internet, run again.
pause
exit /b 1
