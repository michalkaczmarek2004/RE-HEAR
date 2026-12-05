@echo off
setlocal
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" if exist "..\.venv\Scripts\python.exe" set "PY=..\.venv\Scripts\python.exe"
if not exist "%PY%" (
    echo Najpierw uruchom run.bat, zeby utworzyc srodowisko.
    pause
    exit /b 1
)

"%PY%" -c "import sys; from importlib.util import find_spec as f; sys.exit(not f('pyannote.audio'))" >nul 2>&1
if errorlevel 1 (
    echo Instaluje pyannote.audio ...
    "%PY%" -m pip install -r requirements.txt
    if errorlevel 1 goto end
)

"%PY%" src\download_pyannote.py

:end
pause
